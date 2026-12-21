"""Compile original CUDA independently and execute via CUDA Driver API."""
import ctypes
import hashlib
from pathlib import Path
import subprocess
from ..core.cuda_input import cubin_command
from .abi import argument_type, argument_value
from .errors import require


def check(result, operation):
    require(int(result[0]) == 0, f"CUDA Driver {operation} failed: {result[0]}", "environment_failure")
    return result[1:]


def kernel_function(driver, module, entry, symbol=None):
    if symbol is not None:
        resolved = driver.cuModuleGetFunction(module, symbol.encode())
        require(resolved[0] != driver.CUresult.CUDA_ERROR_NOT_FOUND,
                f'CUDA module does not contain the selected entry symbol for {entry}', 'source_contract_invalid')
        return check(resolved, 'cuModuleGetFunction')[0]
    entry_name = entry.encode()
    direct = driver.cuModuleGetFunction(module, entry_name)
    if direct[0] != driver.CUresult.CUDA_ERROR_NOT_FOUND:
        return check(direct, 'cuModuleGetFunction')[0]

    # A global CUDA C++ function uses an Itanium ABI length-prefixed name.
    # Match the complete global name and reject ambiguous overloads. Template
    # specializations retain the source function name in their ABI symbol.
    count, = check(driver.cuModuleGetFunctionCount(module), 'cuModuleGetFunctionCount')
    functions, = check(driver.cuModuleEnumerateFunctions(count, module), 'cuModuleEnumerateFunctions')
    prefix = f'_Z{len(entry_name)}'.encode() + entry_name
    matches = []
    for function in functions:
        name, = check(driver.cuFuncGetName(function), 'cuFuncGetName')
        if name.startswith(prefix):
            matches.append(function)
    require(len(matches) == 1, f'CUDA entry {entry} has {len(matches)} matching C++ functions',
            'source_contract_invalid')
    return matches[0]


class CudaProgram:
    def __init__(self, contract, nvcc, work, name='original'):
        import torch
        from cuda.bindings import driver
        self.driver = driver
        self.contract = contract
        require(torch.cuda.is_available(), "CUDA GPU unavailable", "environment_failure")
        major, minor = torch.cuda.get_device_capability()
        arch = f"sm_{major}{minor}"
        self.arch = arch
        require(hashlib.sha256(Path(contract['source']).read_bytes()).hexdigest() == contract['source_sha256'],
                "original CUDA changed after contract creation")
        image = Path(work) / (name + '.cubin')
        command = cubin_command(nvcc, arch, contract, image)
        try:
            compiled = subprocess.run(command, capture_output=True, text=True)
        except OSError as exc:
            raise RuntimeError('CUDA toolchain unavailable') from exc
        (Path(work) / (name + '_cuda_compile.log')).write_text(compiled.stdout + compiled.stderr)
        require(compiled.returncode == 0 and image.is_file(),
                f'{name} CUDA compilation failed: ' + compiled.stderr[-1200:], 'environment_failure')
        torch.cuda.set_device(torch.cuda.current_device())
        torch.empty((), device='cuda')
        check(driver.cuInit(0), 'cuInit')
        self.image = image.read_bytes()
        self.module, = check(driver.cuModuleLoadData(self.image), 'cuModuleLoadData')
        try:
            self.function = kernel_function(driver, self.module, contract['entry'], contract.get('entry_symbol'))
            if hasattr(driver, 'cuFuncGetParamInfo'):
                for slot, parameter in enumerate(contract['parameters']):
                    result = driver.cuFuncGetParamInfo(self.function, slot)
                    require(result[0] != driver.CUresult.CUDA_ERROR_INVALID_VALUE,
                            'extra CUDA argument', 'source_contract_invalid', slot=slot)
                    _, width = check(result, 'cuFuncGetParamInfo')
                    require(width == ctypes.sizeof(argument_type(parameter)),
                            'CUDA argument width mismatch', 'source_contract_invalid', slot=slot,
                            cuda_bytes=width, declared_bytes=ctypes.sizeof(argument_type(parameter)))
                result = driver.cuFuncGetParamInfo(self.function, len(contract['parameters']))
                require(result[0] == driver.CUresult.CUDA_ERROR_INVALID_VALUE,
                        'missing CUDA arguments', 'source_contract_invalid')
        except Exception:
            self.close()
            raise

    def run(self, arguments):
        import torch
        parameters = self.contract['parameters']
        require(len(arguments) == len(parameters), 'CUDA argument count mismatch')
        types = tuple(argument_type(p) for p in parameters)
        values = tuple(argument_value(a, p) for a, p in zip(arguments, parameters))
        check(self.driver.cuLaunchKernel(self.function, *self.contract['grid'], *self.contract['block'],
                                         self.contract['shared_mem'], 0, (values, types), 0), 'cuLaunchKernel')
        torch.cuda.synchronize()

    def close(self):
        if getattr(self, 'module', None) is not None:
            check(self.driver.cuModuleUnload(self.module), 'cuModuleUnload')
            self.module = None
