"""Independent CPU reference semantics for the verified bundled snapshots."""
from dataclasses import dataclass
import json
from pathlib import Path

import numpy as np

from .errors import require


@dataclass(frozen=True)
class Expected:
    value: np.ndarray
    rounding_budget: float | np.ndarray = 0.0


def gamma(operations):
    """Bound for separately rounded FP32 arithmetic in a reduction."""
    error = operations * (np.finfo(np.float32).eps / 2)
    return error / (1 - error)


def sum_terms(terms, axis=-1, *, product=False):
    count = terms.shape[axis]
    budget = gamma(count + int(product)) * np.sum(np.abs(terms), axis=axis)
    return Expected(np.sum(terms, axis=axis), budget)


def prefix_sum(a):
    count = np.arange(1, a.shape[1] + 1, dtype=np.float64)[None, :, None]
    budget = gamma(count) * np.cumsum(np.abs(a), axis=1)
    return Expected(np.cumsum(a, axis=1), budget)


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
    root = np.sqrt(q.shape[-1])
    kt = k.swapaxes(-1, -2)
    score = (q @ kt) / root
    w = weights(score)
    # The input kernel explicitly narrows the weights for PV, while the
    # denominator uses the weights before that conversion.
    rounded = w.astype(np.float16).astype(np.float64)
    value = (rounded @ v) / np.sum(w, axis=-1, keepdims=True)

    # Enclose FP32 dot products, the log2(e) scale and subtraction before
    # exponentiation. Use separate maxima of score endpoints for the row peak.
    score_error = gamma(q.shape[-1]) * (np.abs(q) @ np.abs(kt)) / root
    score_error += gamma(2) * (np.abs(score) + score_error)
    low_score = score - score_error
    high_score = score + score_error
    low = low_score - np.max(high_score, axis=-1, keepdims=True)
    high = np.minimum(0, high_score - np.max(low_score, axis=-1, keepdims=True))
    low -= gamma(1) * np.abs(low)
    high += gamma(1) * np.abs(high)

    # exp2f's two-FP32-ULP envelope, including underflow, is applied before
    # rounding either endpoint to binary16. Weights only gain a half-code
    # allowance when the computed interval actually crosses a rounding boundary.
    exp_error = 2 * float(np.finfo(np.float32).eps)
    smallest = float(np.finfo(np.float32).smallest_subnormal)
    lo_w = np.maximum(0, np.exp(low) * (1 - exp_error) - 2 * smallest)
    hi_w = np.exp(high) * (1 + exp_error) + 2 * smallest
    lo_half = lo_w.astype(np.float16).astype(np.float64)
    hi_half = hi_w.astype(np.float16).astype(np.float64)
    positive, negative = np.maximum(v, 0), np.minimum(v, 0)
    lo_sum = lo_half @ positive + hi_half @ negative
    hi_sum = hi_half @ positive + lo_half @ negative
    accumulation = gamma(v.shape[-2])
    sum_error = accumulation * (hi_half @ np.abs(v))
    lo_sum -= sum_error
    hi_sum += sum_error
    lo_mass = np.sum(lo_w, axis=-1, keepdims=True) * (1 - accumulation)
    hi_mass = np.sum(hi_w, axis=-1, keepdims=True) * (1 + accumulation)
    lo_value = np.minimum(lo_sum / lo_mass, lo_sum / hi_mass)
    hi_value = np.maximum(hi_sum / lo_mass, hi_sum / hi_mass)
    lo_value -= gamma(1) * np.abs(lo_value)
    hi_value += gamma(1) * np.abs(hi_value)
    stored = value.astype(np.float16).astype(np.float64)
    budget = np.maximum(stored - lo_value.astype(np.float16), hi_value.astype(np.float16) - stored)
    return Expected(value, np.where(np.isfinite(budget), budget, 0))


def convolution(data, filt):
    height, width = filt.shape[:2]
    padded = np.pad(data, ((0, 0), (height // 2, height // 2),
                           (width // 2, width // 2), (0, 0)))
    windows = np.lib.stride_tricks.sliding_window_view(padded, (height, width), axis=(1, 2))
    windows = np.moveaxis(windows, 3, -1)
    terms = windows[..., None] * filt
    terms = terms.reshape(*windows.shape[:3], -1, filt.shape[-1])
    return sum_terms(terms, axis=-2, product=True)


STREAM_SCALAR = float(np.float32(0.4))


OPERATIONS = {
    'abs': np.abs,
    'add': np.add,
    'axpy': lambda a, b: 2.0 * a + b,
    'cast_i32': lambda a: np.trunc(a).astype(np.int32),
    'clamp': lambda a: np.fmin(np.fmax(a, -1.0), 1.0),
    'copy': np.copy,
    'convolution_nhwc': convolution,
    'cos': np.cos,
    'cube': lambda a: a * a * a,
    'div': np.divide,
    'dot': lambda a, b: sum_terms(a * b, axis=0, product=True),
    'exp': np.exp,
    'exp2': np.exp2,
    'attention': attention,
    'multiply_add': lambda a, b, c: a * b + c,
    'gemv': lambda a, b: sum_terms(a * b, product=True),
    'log_one_plus': lambda a: np.log(a + 1.0),
    'matmul': lambda a, b: sum_terms(a[:, :, None] * b[None, :, :], axis=1, product=True),
    'max': np.fmax,
    'min': np.fmin,
    'mul': np.multiply,
    'neg': np.negative,
    'prefix_sum_axis_one': prefix_sum,
    'relu': lambda a: np.fmax(a, 0),
    'rms_norm': lambda a: a / np.sqrt(np.mean(a * a, axis=1, keepdims=True) + float(np.float32(1e-12))),
    'row_max': lambda a: np.fmax.reduce(a, axis=1, initial=float(np.float32(-1e20))),
    'row_sum': lambda a: sum_terms(a, axis=1),
    'rsqrt_offset': lambda a: 1.0 / np.sqrt(a + float(np.float32(1e-4))),
    'scale_half': lambda a: a * 0.5,
    'scale_two': lambda a: a * 2.0,
    'select': lambda a, b: np.where(a > 0, a, b),
    'sigmoid': lambda a: 1.0 / (1.0 + np.exp(-a)),
    'sin': np.sin,
    'softmax': softmax,
    'square': np.square,
    'sub': np.subtract,
    'stream_scale': lambda a: a * STREAM_SCALAR,
    'stream_triad': lambda a, b: a + b * STREAM_SCALAR,
    'stream_nstream': lambda a, b, c: a + b + c * STREAM_SCALAR,
    'topk_masked': select_maxima,
    'transpose': np.transpose,
    'triad_two': lambda a, b: a + b * 2.0,
    'vector_sum': sum_terms,
}

# Exact reordering, selection and index semantics. Floating arithmetic uses
# independent error limits even for operations that often agree exactly.
EXACT = {'abs', 'cast_i32', 'clamp', 'copy', 'max', 'min', 'neg', 'relu', 'row_max', 'select',
         'topk_masked', 'transpose'}
TOLERANCES = {'f16': (1e-5, 1e-3), 'bf16': (1e-5, 1.6e-2), 'f32': (1e-6, 1e-5)}
INTEGER_DTYPES = {'i8': np.int8, 'u8': np.uint8, 'i32': np.int32, 'i64': np.int64}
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
            atol, rtol = TOLERANCES[dtype]
            outputs[str(p['position'])] = {'mode': 'tolerance', 'atol': atol, 'rtol': rtol}
            if operation == 'attention':
                outputs[str(p['position'])]['rounding_budget'] = 'fp32_reductions_and_fp16_weight_cast'
    inputs = [p for p in parameters if p['mode'] != 'output']
    arithmetic = 'int64' if all(p['dtype'] in INTEGER_DTYPES for p in inputs) else 'float64'
    return {'operation': operation, 'arithmetic': arithmetic, 'outputs': outputs}


def evaluate(contract, values, storage_dtypes):
    """Evaluate from ABI inputs alone, then round once to the output storage type."""
    reference = contract['validation']['reference']
    operation = reference['operation']
    output = [p for p in contract['parameters'] if p['mode'] != 'input']
    args = [values[slot].astype(reference['arithmetic']) for slot in sorted(values)]
    if operation == 'topk_masked':
        args.append(output[0]['shape'][1])
    with np.errstate(over='ignore', under='ignore', invalid='ignore', divide='ignore'):
        results = OPERATIONS[operation](*args)
        if not isinstance(results, tuple):
            results = (results,)
        require(len(results) == len(output), 'reference output count differs from the ABI')
        expected = {}
        for parameter, result in zip(output, results):
            if not isinstance(result, Expected):
                result = Expected(result)
            value = np.asarray(result.value, dtype=storage_dtypes[parameter['dtype']])
            require(value.size == np.prod(parameter['shape']), 'reference output extent differs from the ABI')
            budget = np.asarray(result.rounding_budget)
            if budget.ndim:
                budget = budget.reshape(parameter['shape'])
            expected[parameter['position']] = Expected(value.reshape(parameter['shape']), budget)
        return expected
