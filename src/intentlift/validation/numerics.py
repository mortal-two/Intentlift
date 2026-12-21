"""Intent-Bench numerical criteria for a single CUDA ABI output."""

import numpy as np


# PyTorch defaults used by Intent-Bench, ordered as (rtol, base_atol).
DTYPE_TOLERANCES = {
    'float64': (1e-7, 1e-7),
    'float32': (1.3e-6, 1e-5),
    'float16': (1e-3, 1e-5),
    'bfloat16': (1.6e-2, 1e-5),
}


def default_policy(dtype):
    name = np.dtype(dtype).name
    if name not in DTYPE_TOLERANCES:
        return {'mode': 'exact_numeric'}
    rtol, base_atol = DTYPE_TOLERANCES[name]
    return {'mode': 'dtype_default', 'rtol': rtol, 'base_atol': base_atol}


def dynamo_k(dtype, shape):
    count = np.prod(shape)
    if count <= 10:
        return 10
    if count <= 500:
        return 8
    if count < 1000 or (len(shape) == 4 and shape[-2:] == (1, 1)):
        return 3
    return 3 if dtype in ('float16', 'bfloat16') else 2


def rms(values):
    if not values.size:
        return 0.0
    peak = np.max(np.abs(values))
    return float(peak * np.sqrt(np.mean((values / peak) ** 2))) if peak else 0.0


def ulp_summary(actual, reference):
    unsigned = {2: np.uint16, 4: np.uint32, 8: np.uint64}[actual.dtype.itemsize]
    sign = unsigned(1 << (8 * actual.dtype.itemsize - 1))

    def ordered(values):
        bits = values.view(unsigned)
        return np.where(bits & sign, ~(bits - unsigned(1)), bits | sign)

    left, right = ordered(actual), ordered(reference)
    distance = np.maximum(left, right) - np.minimum(left, right)
    # Sort integer distances to avoid losing precision for 64-bit ULP counts.
    distance.sort()
    count = int(distance.size)
    return {'count': count, 'median': int(distance[count // 2]),
            'p99': int(distance[((count - 1) * 99 + 99) // 100]), 'max': int(distance[-1])}


def mismatch(actual, reference, bad, criterion, **details):
    indices = np.flatnonzero(bad)
    result = {'passed': not indices.size, 'criterion': criterion,
              'mismatch_count': int(indices.size), **details}
    if indices.size:
        index = int(indices[0])
        result.update(first_mismatch=index, actual_value=str(actual.flat[index]),
                      reference_value=str(reference.flat[index]))
    return result


def compare(actual, expected, policy):
    reference = expected.value
    if actual.shape != reference.shape or actual.dtype != reference.dtype:
        return {'passed': False, 'criterion': 'shape_or_dtype', 'reason': 'shape_or_dtype'}

    floating = actual.dtype.name in DTYPE_TOLERANCES
    if not floating:
        return mismatch(actual, reference, actual != reference, 'exact_numeric')

    a = actual.astype(np.float64)
    ref = reference.astype(np.float64)
    fp64 = expected.fp64_value
    finite = np.isfinite(a) & np.isfinite(ref)
    equality = (a == ref) | (np.isnan(a) & np.isnan(ref))
    nonfinite_bad = ~finite & ~equality
    if nonfinite_bad.any():
        return mismatch(actual, reference, nonfinite_bad, 'hard_nan_inf',
                        nonfinite_mismatch_count=int(nonfinite_bad.sum()))

    details = {'nonfinite_mismatch_count': 0, 'has_fp64_reference': fp64 is not None,
               'has_dual_reference': expected.dual_reference}
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        difference = np.abs(a[finite] - ref[finite])
        magnitude = np.abs(ref[finite])
        if difference.size:
            relative = np.divide(difference, magnitude, out=np.zeros_like(difference), where=magnitude != 0)
            max_relative = float(relative.max())
            details.update(max_abs_error=json_number(float(difference.max())),
                           max_rel_error='inf' if np.any((magnitude == 0) & (difference != 0)) else json_number(max_relative),
                           ulp=ulp_summary(actual[finite], reference[finite]))
        if policy['mode'] == 'exact_numeric':
            return mismatch(actual, reference, ~equality, 'exact_numeric', **details)

        override = policy['mode'] == 'tolerance'
        if fp64 is None:
            fp64 = ref
        scale = rms(fp64[np.isfinite(fp64)])
        rtol = policy['rtol']
        atol = policy['atol'] if override else policy['base_atol'] * scale
        details.update(rtol=rtol, atol=atol, fp64_rms=scale,
                       tolerance_source='contract' if override else 'dtype_default')
        bad = np.zeros(a.shape, dtype=bool)
        bad[finite] = difference > atol + rtol * magnitude

        # Only an independently computed pair supplies a useful error ratio.
        if expected.dual_reference and not override and finite.any() and np.all(np.isfinite(fp64[finite])):
            error = np.abs(a[finite] - fp64[finite])
            ref_error = np.abs(ref[finite] - fp64[finite])
            error_rms, ref_rms = rms(error), rms(ref_error)
            error_max, ref_max = float(error.max()), float(ref_error.max())
            k = dynamo_k(actual.dtype.name, actual.shape)
            slack = 1e-5 * scale
            details.update(compiled_rmse=json_number(error_rms), reference_rmse=json_number(ref_rms),
                           compiled_max_abs=json_number(error_max), reference_max_abs=json_number(ref_max),
                           k_multiplier=k)
            if (bad.any() and np.isfinite([error_rms, ref_rms, error_max, ref_max, slack]).all()
                    and error_rms <= k * ref_rms + slack and error_max <= 10 * ref_max + slack):
                return mismatch(actual, reference, np.zeros_like(bad), 'dynamo_same', **details)
    criterion = 'override_assert_close' if override else 'dtype_assert_close'
    return mismatch(actual, reference, bad, criterion, **details)


def json_number(value):
    return value if np.isfinite(value) else str(value)


def validation_verdict(conditions):
    failed = []
    failed_outputs = 0
    for condition in conditions:
        for output in condition['outputs']:
            if output['passed']:
                continue
            failed_outputs += 1
            if len(failed) < 4:
                failed.append({'condition': condition['condition'], **output})
    return {
        'cuda_passed': all(output['cuda']['passed'] for row in conditions for output in row['outputs']),
        'dsl_passed': all(output['dsl']['passed'] for row in conditions for output in row['outputs']),
        'conditions': len(conditions),
        'passed_conditions': sum(row['passed'] for row in conditions),
        'failed_outputs': failed_outputs,
        'first_failed_outputs': failed,
    }
