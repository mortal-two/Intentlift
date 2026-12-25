"""Independent CPU reference semantics for the verified bundled snapshots."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np
from ml_dtypes import bfloat16

from .errors import require
from .numerics import default_policy


@dataclass(frozen=True)
class Expected:
    value: np.ndarray
    fp64_value: np.ndarray | None = None
    dual_reference: bool = False
    preserve: np.ndarray | None = None


def select_maxima(logits, count):
    """Match the specified tie rule and the value used to mask selected entries."""
    logits = logits.copy()
    values, indices = [], []
    for _ in range(count):
        peak = np.fmax.reduce(logits, axis=1, initial=-np.inf)
        selected = logits == peak[:, None]
        values.append(peak)
        indices.append(np.max(np.where(selected, np.arange(logits.shape[1]), -1), axis=1))
        logits[selected] = -10000.0
    return np.stack(values, axis=1), np.stack(indices, axis=1).astype(np.int32)


def weights(a):
    peak = np.fmax.reduce(a, axis=-1, initial=-np.inf, keepdims=True)
    return np.exp(a - peak)


def softmax(a):
    w = weights(a)
    return w / np.sum(w, axis=-1, keepdims=True)


def attention(k, q, v):
    # The source has separate multiply, add and scaling operations. In
    # particular, subtracting before scaling changes FP16 weight rounding.
    score = ordered_product(q, k.swapaxes(-1, -2))
    log2_scale = np.float32(np.log2(np.e) / np.sqrt(q.shape[-1]))
    peak = np.max(score, axis=-1, keepdims=True)
    w = np.exp2(score * log2_scale - peak * log2_scale)
    rounded = w.astype(np.float16).astype(q.dtype)
    mass = np.cumsum(w, axis=-1)[..., -1:]
    return ordered_product(rounded, v) / mass


def ordered_product(lhs, rhs):
    """Accumulate a contraction in increasing inner-axis order on the CPU."""
    result = np.zeros((*lhs.shape[:-1], rhs.shape[-1]), dtype=lhs.dtype)
    for inner in range(lhs.shape[-1]):
        result += lhs[..., inner:inner + 1] * rhs[..., inner:inner + 1, :]
    return result


def convolution(data, filt):
    height, width = filt.shape[:2]
    padded = np.pad(data, ((0, 0), (height // 2, height // 2),
                           (width // 2, width // 2), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (height, width), axis=(1, 2))
    windows = np.moveaxis(windows, 3, -1)
    terms = windows[..., None] * filt
    terms = terms.reshape(*windows.shape[:3], -1, filt.shape[-1])
    return np.sum(terms, axis=-2)


def matmul(a, b):
    return np.sum(a[:, :, None] * b[None, :, :], axis=1)


def row_dot(a, b):
    return np.sum(a * b, axis=-1)


def gelu_bias_half(a, bias):
    value = (a + bias).astype(np.float16).astype(a.dtype)
    cubic = float(np.float32(0.044715))
    scale = float(np.float32(0.79788456))
    return 0.5 * value * (1 + np.tanh(scale * (value + cubic * value**3)))


def silu_gradient(dy, x):
    sigmoid = 1.0 / (1.0 + np.exp(-x))
    return dy * sigmoid * (1.0 + x * (1.0 - sigmoid))


def exclusive_scan(a):
    initial = np.zeros_like(a[:, :1])
    return np.concatenate((initial, np.cumsum(a[:, :-1], axis=1)), axis=1)


def upsample_gradient(a):
    batch, channels, h, w = a.shape
    tiles = a.reshape(batch, channels, h // 2, 2, w // 2, 2).swapaxes(3, 4)
    return np.sum(tiles.reshape(batch, channels, h // 2, w // 2, 4), axis=-1)


def layernorm_affine(a, weight, bias):
    mean = np.mean(a, axis=-1, keepdims=True)
    centered = a - mean
    rstd = 1.0 / np.sqrt(np.mean(centered**2, axis=-1, keepdims=True) + float(np.float32(1e-5)))
    return centered * rstd * weight + bias, mean[:, 0], rstd[:, 0]


def box_filter(a, axis):
    # The selected upstream kernels use radius two and repeat the edge pixel.
    pad = [(0, 0)] * a.ndim
    pad[axis] = (2, 2)
    terms = np.lib.stride_tricks.sliding_window_view(np.pad(a, pad, mode='edge'), 5, axis=axis)
    return np.mean(terms, axis=-1)


STREAM_SCALAR = float(np.float32(0.4))


OPERATIONS = {
    'abs': np.abs,
    'add': np.add,
    'axpy': lambda a, b: 2.0 * a + b,
    'cast_i32': lambda a: np.trunc(a).astype(np.int32),
    'clamp': lambda a: np.fmin(np.fmax(a, -1.0), 1.0),
    'box_filter_columns': lambda a: box_filter(a, axis=0),
    'box_filter_rows': lambda a: box_filter(a, axis=1),
    'concat_axis1': lambda a, b: np.concatenate((a, b), axis=1),
    'copy': np.copy,
    'convolution_nhwc': convolution,
    'cos': np.cos,
    'cube': lambda a: a * a * a,
    'div': np.divide,
    'dot': lambda a, b: np.sum(a * b, axis=0),
    'exp': np.exp,
    'exp2': np.exp2,
    'exclusive_scan_i32': exclusive_scan,
    'attention': attention,
    'gelu_bias_half': gelu_bias_half,
    'multiply_add': lambda a, b, c: a * b + c,
    'gemv': row_dot,
    'layernorm_affine': layernorm_affine,
    'log_one_plus': lambda a: np.log(a + 1.0),
    'matmul': matmul,
    'matmul_public_tiled': matmul,
    'max': np.fmax,
    'min': np.fmin,
    'mul': np.multiply,
    'neg': np.negative,
    'prefix_sum_axis_one': lambda a: np.cumsum(a, axis=1),
    'relu': lambda a: np.fmax(a, 0),
    'relu_gradient': lambda dy, a: np.where(a > 0, dy, 0),
    'rms_norm': lambda a: a / np.sqrt(np.mean(a * a, axis=1, keepdims=True) + float(np.float32(1e-12))),
    'row_max': lambda a: np.fmax.reduce(a, axis=1, initial=float(np.float32(-1e20))),
    'row_sum': lambda a: np.sum(a, axis=1),
    'rsqrt_offset': lambda a: 1.0 / np.sqrt(a + float(np.float32(1e-4))),
    'scale_half': lambda a: a * 0.5,
    'scale_two': lambda a: a * 2.0,
    'select': lambda a, b: np.where(a > 0, a, b),
    'sigmoid': lambda a: 1.0 / (1.0 + np.exp(-a)),
    'silu_forward': lambda a: a / (1.0 + np.exp(-a)),
    'silu_gradient': silu_gradient,
    'sin': np.sin,
    'softmax': softmax,
    'softmax_online': softmax,
    'segmented_dot_public': row_dot,
    'square': np.square,
    'sub': np.subtract,
    'stream_scale': lambda a: a * STREAM_SCALAR,
    'stream_triad': lambda a, b: a + b * STREAM_SCALAR,
    'stream_nstream': lambda a, b, c: a + b + c * STREAM_SCALAR,
    'topk_masked': select_maxima,
    'transpose': np.transpose,
    'triad_two': lambda a, b: a + b * 2.0,
    'upsample_gradient': upsample_gradient,
    'upsample_nearest': lambda a: a.repeat(2, axis=-2).repeat(2, axis=-1),
    'vector_sum': lambda a: np.sum(a, axis=-1),
}

# Exact reordering, selection and index semantics. Floating arithmetic uses
# independent error limits even for operations that often agree exactly.
EXACT = {'abs', 'cast_i32', 'clamp', 'concat_axis1', 'copy', 'max', 'min', 'neg', 'relu',
         'relu_gradient', 'row_max', 'select', 'topk_masked', 'transpose', 'upsample_nearest'}
INTEGER_DTYPES = {'i8': np.int8, 'u8': np.uint8, 'i32': np.int32, 'i64': np.int64, 'u64': np.uint64}
FLOAT_DTYPES = {'f16': np.float16, 'bf16': bfloat16, 'f32': np.float32}
# FP8 is an opaque one-byte storage view in the author language.  The ordered
# frontend permits transport and stores while leaving arithmetic to a backend
# that explicitly defines FP8 conversion semantics.
STORAGE_DTYPES = {**FLOAT_DTYPES, **INTEGER_DTYPES, 'bool': np.bool_, 'f8e4m3fn': np.uint8}
SNAPSHOTS = Path(__file__).with_name('reference_snapshots.json')


def validation_reference(digest, parameters):
    operation = json.loads(SNAPSHOTS.read_text()).get(digest)
    require(operation in OPERATIONS, 'no independent reference registered for this CUDA snapshot',
            'reference_unavailable')
    outputs = {}
    for p in parameters:
        if p['mode'] == 'input':
            continue
        dtype = p['dtype']
        if operation in EXACT or dtype in INTEGER_DTYPES:
            outputs[str(p['position'])] = {'mode': 'exact_numeric'}
        else:
            outputs[str(p['position'])] = default_policy(STORAGE_DTYPES[dtype])
    inputs = [p for p in parameters if p['mode'] != 'output']
    arithmetic = 'int64' if all(p['dtype'] in INTEGER_DTYPES for p in inputs) else 'float64'
    reference = {'operation': operation, 'arithmetic': arithmetic, 'outputs': outputs}
    # Registered floating snapshots compute in FP32 or narrower storage with
    # explicit casts. A second CPU evaluation supplies work-precision results
    # without using either program under test as the error baseline.
    if (all(p['dtype'] in {'f16', 'bf16', 'f32'} for p in inputs)
            and any(policy['mode'] == 'dtype_default' for policy in outputs.values())):
        reference['working_arithmetic'] = 'float32'
    return reference


def evaluate(contract, values, storage_dtypes):
    """Evaluate independent references from the original stored ABI inputs."""
    reference = contract['validation']['reference']
    operation = reference['operation']
    output = [p for p in contract['parameters'] if p['mode'] != 'input']
    def compute(arithmetic):
        args = [values[slot].astype(arithmetic) for slot in sorted(values)]
        if operation == 'topk_masked':
            args.append(output[0]['shape'][1])
        results = OPERATIONS[operation](*args)
        if not isinstance(results, tuple):
            results = (results,)
        require(len(results) == len(output), 'reference output count differs from the ABI')
        return results

    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        high = compute(reference['arithmetic'])
        working = reference.get('working_arithmetic')
        stored = compute(working) if working is not None else high
        expected = {}
        for parameter, result, high_result in zip(output, stored, high):
            shape = parameter['shape']
            slot = parameter['position']
            dual = working is not None and reference['outputs'][str(slot)]['mode'] == 'dtype_default'
            chosen = result if dual else high_result
            require(np.size(chosen) == np.prod(shape), 'reference output extent differs from the ABI')
            value = np.asarray(chosen, dtype=storage_dtypes[parameter['dtype']]).reshape(shape)
            fp64 = np.asarray(high_result, dtype=np.float64).reshape(shape) if dual else None
            expected[slot] = Expected(value, fp64_value=fp64, dual_reference=dual)
        return expected
