"""Compile checked IntentDSL to a native host function."""
import ctypes
from pathlib import Path
import shutil
import subprocess

from .abi import argument_type, argument_value
from .dsl import lower
from .errors import require


HOST_MATH = """\
#include <stdint.h>
#include <math.h>
using __half = _Float16;
constexpr float CUDART_INF_F = INFINITY;
static inline float __half2float(__half x) { return static_cast<float>(x); }
static inline __half __float2half_rn(float x) { return static_cast<__half>(x); }
static inline __half __hadd(__half a, __half b) { return static_cast<__half>(a + b); }
static inline __half __hmul(__half a, __half b) { return static_cast<__half>(a * b); }
// Match the CUDA storage layout and round each operation to BF16.
struct __nv_bfloat16 { uint16_t bits; };
static inline float __bfloat162float(__nv_bfloat16 x) {
    return __builtin_bit_cast(float, static_cast<uint32_t>(x.bits) << 16);
}
static inline __nv_bfloat16 __float2bfloat16_rn(float x) {
    const uint32_t bits = __builtin_bit_cast(uint32_t, x);
    if ((bits & 0x7fffffffU) > 0x7f800000U)
        return {static_cast<uint16_t>((bits >> 16) | 0x40U)};
    return {static_cast<uint16_t>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16)};
}
static inline __nv_bfloat16 __hadd(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16_rn(__bfloat162float(a) + __bfloat162float(b));
}
static inline __nv_bfloat16 __hmul(__nv_bfloat16 a, __nv_bfloat16 b) {
    return __float2bfloat16_rn(__bfloat162float(a) * __bfloat162float(b));
}
static inline float __fdiv_rn(float a, float b) { return a / b; }
static inline float rsqrtf(float x) { return 1.0f / sqrtf(x); }
static inline int __float2int_rz(float x) {
    return x >= -0x1p31f && x < 0x1p31f ? static_cast<int>(x) : INT32_MIN;
}
"""


class CpuProgram:
    def __init__(self, source, contract, work):
        program = lower(source, contract, cpu=True)
        compiler = shutil.which('clang++')
        require(compiler, 'native CPU backend requires clang++ with _Float16 support', 'environment_failure')
        path = Path(work) / 'dsl_cpu.cpp'
        library = path.with_suffix('.so')
        path.write_text(HOST_MATH + program)
        completed = subprocess.run([compiler, '-shared', '-fPIC', '-O2', '-std=c++17',
                                    '-ffp-contract=off', '-fno-fast-math', str(path), '-o', str(library)],
                                   capture_output=True, text=True)
        require(completed.returncode == 0 and library.is_file(),
                'native CPU compilation failed: ' + completed.stderr[-1500:], 'environment_failure')
        self.library = ctypes.CDLL(str(library))
        self.execute = self.library.execute
        self.parameters = contract['parameters']
        self.execute.argtypes = [argument_type(p) for p in self.parameters]
        self.execute.restype = None

    def run(self, arguments):
        self.execute(*(argument_value(a, p) for a, p in zip(arguments, self.parameters)))

    def close(self):
        self.execute = None
        self.library = None
