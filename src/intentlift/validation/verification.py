"""Load fixed independent inputs and expected outputs from a CUDA contract."""
from hashlib import sha256
from io import BytesIO
from pathlib import Path
import re
from zipfile import BadZipFile

import numpy as np

from .abi import bind_layout
from .cases import STORAGE_DTYPES, inputs
from .errors import require
from .numerics import default_policy
from .reference import Expected, FLOAT_DTYPES, INTEGER_DTYPES, evaluate


def output_policies(parameters, overrides):
    outputs = {str(p['position']): p['dtype'] for p in parameters if p['mode'] != 'input'}
    require(isinstance(overrides, dict) and overrides.keys() <= outputs.keys(),
            'verification output policies must identify declared output slots', 'source_contract_invalid')
    policies = {}
    for slot, dtype in outputs.items():
        policy = overrides.get(slot)
        if policy is None:
            policies[slot] = default_policy(STORAGE_DTYPES[dtype])
            continue
        require(isinstance(policy, dict), 'output policy must be an object', 'source_contract_invalid')
        if policy.get('mode') == 'exact_numeric':
            require(policy.keys() == {'mode'}, 'invalid exact output policy', 'source_contract_invalid')
        else:
            require(dtype in FLOAT_DTYPES and policy.get('mode') == 'tolerance'
                    and policy.keys() == {'mode', 'atol', 'rtol'}
                    and all(type(policy[key]) in (int, float) and 0 <= policy[key] < float('inf')
                            for key in ('atol', 'rtol')),
                    'floating tolerance requires finite nonnegative atol and rtol', 'source_contract_invalid')
        policies[slot] = policy
    return policies


def read_case(path):
    try:
        return Path(path).read_bytes()
    except OSError:
        require(False, 'verification case data is unavailable', 'reference_unavailable')


def check_input_ranges(parameters, name, values):
    for parameter in parameters:
        bounds = parameter.get('input_range')
        if bounds is not None:
            slot = parameter['position']
            low, high = int(values[slot].min()), int(values[slot].max())
            require(bounds[0] <= low <= high <= bounds[1], 'verification input violates its declared range',
                    'source_contract_invalid', verification_case=name, parameter=slot,
                    expected=bounds, observed=[low, high])


def decode_case(data, parameters, name):
    input_keys = {f"input_{p['position']}": p for p in parameters if p['mode'] != 'output'}
    expected_keys = {f"expected_{p['position']}": p for p in parameters if p['kind'] == 'pointer' and p['mode'] != 'input'}
    fp64_keys = {f"fp64_expected_{p['position']}" for p in expected_keys.values() if p['dtype'] in FLOAT_DTYPES}
    preserve_keys = {f"preserve_{p['position']}" for p in expected_keys.values() if p['mode'] == 'inout'}
    values, expected = {}, {}
    try:
        with np.load(BytesIO(data), allow_pickle=False) as arrays:
            required = input_keys.keys() | expected_keys.keys()
            require(required <= set(arrays.files) <= required | fp64_keys | preserve_keys,
                    f'{name} must provide the declared inputs and expected outputs', 'source_contract_invalid')
            parameters = bind_layout(parameters, arrays, name)
            for key, parameter in (input_keys | expected_keys).items():
                parameter = parameters[parameter['position']]
                array = arrays[key]
                dtype = np.dtype(STORAGE_DTYPES[parameter['dtype']])
                if parameter['dtype'] == 'bf16' and array.dtype == np.uint16:
                    array = array.view(dtype)
                shape = tuple(parameter.get('shape', []))
                require(array.dtype == dtype and
                        ((parameter['kind'] == 'scalar' and array.shape in ((), (1,))) or
                         (parameter['kind'] == 'pointer' and array.shape == shape)),
                        f'{name}/{key} differs from its CUDA dtype or shape', 'source_contract_invalid')
                slot = parameter['position']
                if key in input_keys:
                    values[slot] = (np.asarray(array).reshape(()).copy() if parameter['kind'] == 'scalar' else np.ascontiguousarray(array))
                else:
                    fp64_key = f'fp64_expected_{slot}'
                    preserve_key = f'preserve_{slot}'
                    fp64 = arrays[fp64_key] if fp64_key in arrays.files else None
                    preserve = arrays[preserve_key] if preserve_key in arrays.files else None
                    for optional, dtype, label in ((fp64, np.float64, 'FP64 reference'),
                                                   (preserve, np.bool_, 'preserve mask')):
                        require(optional is None or (optional.dtype == dtype and optional.shape == array.shape),
                                f'{name}/{key} has an invalid {label}', 'source_contract_invalid')
                    expected[slot] = Expected(np.ascontiguousarray(array), fp64_value=fp64,
                                              dual_reference=fp64 is not None, preserve=preserve)
            for slot, output in expected.items():
                mask = output.preserve
                if mask is not None:
                    require(output.value[mask].tobytes() == values[slot][mask].tobytes(),
                            f'{name} expects a change at a protected InOut position', 'source_contract_invalid',
                            slot=slot)
    except (AttributeError, EOFError, OSError, ValueError, BadZipFile):
        require(False, f'{name} must be an NPZ archive of numeric arrays', 'source_contract_invalid')
    check_input_ranges(parameters, name, values)
    return values, expected, parameters


def configure(contract, verification, base):
    require(isinstance(verification, dict) and verification.keys() <= {'cases', 'outputs'},
            'verification must contain cases and optional output policies', 'source_contract_invalid')
    cases = verification.get('cases')
    require(isinstance(cases, dict) and cases, 'provide at least one independent verification case',
            'reference_unavailable')
    files, digests = {}, {}
    parameters = contract['parameters']
    policies = output_policies(parameters, verification.get('outputs', {}))
    for name, path in cases.items():
        require(re.fullmatch(r'[A-Za-z0-9_-]+', name) and isinstance(path, str) and path,
                'verification cases require a named NPZ file', 'source_contract_invalid')
        path = (base / path).resolve()
        data = read_case(path)
        values, _, bound = decode_case(data, parameters, name)
        bind_contract(contract, bound, values)
        files[name] = str(path)
        digests[name] = sha256(data).hexdigest()
    contract['case_files'] = files
    contract['validation'] = {
        'comparison': 'independent_reference',
        'reference': {'kind': 'provided_outputs', 'outputs': policies},
        'conditions': list(files), 'case_sha256': digests,
        'equal_nan': True, 'signed_zero': 'numeric_equal',
    }


def bind_contract(contract, parameters, values):
    symbols = {symbol: size for p, bound in zip(contract['parameters'], parameters)
               for symbol, size in zip(p['shape'], bound['shape']) if isinstance(symbol, str)}
    symbols.update({p['name']: int(values[p['position']].item()) for p in parameters
                    if p['kind'] == 'scalar' and p['dtype'] in INTEGER_DTYPES})
    result = dict(contract, parameters=parameters)
    for field in ('grid', 'block'):
        dims = [symbols.get(d, d) for d in contract[field]]
        require(all(type(d) is int and 0 < d <= 2147483647 for d in dims),
                'launch requires a positive dimension or a bound integer symbol', 'source_contract_invalid')
        result[field] = dims
    return result


def validation_cases(contract):
    files = contract.get('case_files')
    if files is None:
        for name, values in inputs(contract):
            check_input_ranges(contract['parameters'], name, values)
            yield contract, name, values, evaluate(contract, values, STORAGE_DTYPES)
        return
    for name, path in files.items():
        data = read_case(path)
        require(sha256(data).hexdigest() == contract['validation']['case_sha256'][name],
                f'verification data changed for {name}', 'source_contract_invalid')
        values, expected, parameters = decode_case(data, contract['parameters'], name)
        yield bind_contract(contract, parameters, values), name, values, expected
