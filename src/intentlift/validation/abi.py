"""Resolve logical view dimensions and element layouts for one validation input."""
import ctypes
import re

import numpy as np

from .errors import require
from .reference import INTEGER_DTYPES, STORAGE_DTYPES


SCALAR_TYPES = {
    'i8': ctypes.c_int8, 'u8': ctypes.c_uint8, 'i16': ctypes.c_int16,
    'i32': ctypes.c_int32, 'i64': ctypes.c_int64, 'u64': ctypes.c_uint64,
    'f16': ctypes.c_uint16, 'bf16': ctypes.c_uint16, 'f32': ctypes.c_float,
    'f64': ctypes.c_double, 'bool': ctypes.c_bool,
}
INVALID = 'source_contract_invalid'


def validate_parameters(parameters, explicit):
    def dimension(value):
        return (type(value) is int and value > 0 or
                explicit and isinstance(value, str) and re.fullmatch(r'[A-Za-z_]\w*', value))

    for slot, p in enumerate(parameters):
        require(isinstance(p, dict) and isinstance(p.get('dtype'), str)
                and p['dtype'] in STORAGE_DTYPES and p.get('mode') in ('input', 'output', 'inout'),
                'unsupported ABI type or direction', 'bench_unsupported', slot=slot)
        require(not {'alias', 'alias_of', 'storage_id', 'storage', 'base', 'byte_strides'} & p.keys(),
                'expected independent allocations with element strides', 'bench_unsupported', slot=slot)
        if p.get('kind') == 'scalar':
            require(explicit and p['mode'] == 'input' and p.setdefault('shape', []) == []
                    and 'offset' not in p and 'strides' not in p,
                    'by-value arguments require scalar inputs and explicit verification', INVALID, slot=slot)
            continue
        shape = p.get('shape')
        require(p.get('kind') == 'pointer' and isinstance(shape, list) and shape
                and all(dimension(d) for d in shape), 'invalid pointer shape', INVALID, slot=slot)
        if 'strides' in p:
            strides = p['strides']
            require(explicit and isinstance(strides, list) and len(strides) == len(shape)
                    and all(dimension(d) for d in strides), 'expected positive element strides', INVALID, slot=slot)
        offset = p.get('offset', 0)
        require(type(offset) is int and offset == 0 or explicit and dimension(offset),
                'invalid view offset', INVALID, slot=slot)


def bind_layout(parameters, arrays, condition):
    symbols = {}
    for p in parameters:
        if p['kind'] == 'scalar':
            value = arrays[f"input_{p['position']}"]
            require(value.shape in ((), (1,)), 'expected one scalar', INVALID, parameter=p['name'])
            if p['dtype'] in INTEGER_DTYPES:
                require(value.dtype == STORAGE_DTYPES[p['dtype']], 'integer scalar dtype mismatch',
                        INVALID, parameter=p['name'])
                symbols[p['name']] = int(value.item())
    non_integer = {p['name'] for p in parameters if p['kind'] == 'scalar'} - symbols.keys()
    for p in parameters:
        if not any(isinstance(d, str) for d in p['shape']):
            continue
        prefix = 'expected' if p['mode'] == 'output' else 'input'
        actual = arrays[f"{prefix}_{p['position']}"].shape
        require(len(actual) == len(p['shape']), 'view rank mismatch', INVALID, parameter=p['name'])
        for dim, size in zip(p['shape'], actual):
            if isinstance(dim, str):
                require(dim not in non_integer and size > 0 and symbols.setdefault(dim, size) == size,
                        'inconsistent dynamic dimension', INVALID, symbol=dim, parameter=p['name'],
                        validation_condition=condition, expected=symbols.get(dim), actual=size)

    bound = []
    for p in parameters:
        view = dict(p)
        if any(isinstance(d, str) for d in p['shape']):
            view['declared_shape'] = p['shape']
            view['shape'] = [symbols[d] if isinstance(d, str) else d for d in p['shape']]
        if 'strides' in p or 'offset' in p:
            offset = symbols.get(p.get('offset'), p.get('offset', 0))
            require(type(offset) is int and offset >= 0, 'unbound or negative offset', INVALID, parameter=p['name'])
            view['offset'] = offset
            strides = [symbols.get(d, d) for d in p.get('strides', [])]
            span = 1
            if not strides:
                for size in view['shape']:
                    span *= size
            if strides:
                require(all(type(d) is int and d > 0 for d in strides),
                        'unbound or nonpositive stride', INVALID, parameter=p['name'])
                for stride, size in sorted(zip(strides, view['shape'])):
                    require(size == 1 or stride >= span, 'potentially overlapping view', INVALID,
                            parameter=p['name'])
                    span += (size - 1) * stride
                view['strides'] = strides
            require(offset + span < 2**31, 'view exceeds index range', 'bench_unsupported')
        bound.append(view)
    return bound


def argument_type(parameter):
    if parameter['kind'] == 'scalar':
        return SCALAR_TYPES[parameter['dtype']]
    return ctypes.c_void_p


def argument_value(value, parameter):
    if parameter['kind'] == 'pointer':
        return value.data_ptr()
    if parameter['dtype'] in ('f16', 'bf16'):
        return value.view(np.uint16).item()
    return value.item()
