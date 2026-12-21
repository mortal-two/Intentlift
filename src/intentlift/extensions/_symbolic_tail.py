"""Finite quantification of guarded member proofs over bounded ABI dimensions.

Instantiation is proof-only: emitted views keep their original symbolic shapes.
No validation cases or sampled values participate in the proof.
"""
import copy
import itertools
import math
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type
from . import tail_pointwise


def capture(parsed, context, registry):
    abi = parsed['contract']['parameters']
    params = [p for p in children(parsed['function']) if p['kind'] == 'ParmVarDecl']
    if len(params) != len(abi):
        return registry.decline('symbolic member ABI count mismatch')
    all_scalars = [i for i, p in enumerate(abi) if p.get('kind') == 'scalar']
    scalars = [i for i in all_scalars if abi[i]['dtype'] == 'i32']
    views = [i for i in range(len(abi)) if i not in all_scalars]
    retained = [i for i in range(len(abi)) if i not in scalars]
    body = next((p for p in children(parsed['function']) if p['kind'] == 'CompoundStmt'), None)
    ss = children(body) if body else []
    if not scalars or not views or not ss or ss[-1]['kind'] != 'IfStmt' or any(s['kind'] != 'DeclStmt' for s in ss[:-1]):
        return registry.decline('symbolic member proof requires bounded scalars and guarded stores')
    ranges = []
    for i in scalars:
        p, d = abi[i], params[i]
        r = p.get('input_range', [])
        require(p['dtype'] == 'i32' and p['mode'] == 'input' and p['shape'] == []
                and qual_type(d) == 'int' and p['name'] == d['name']
                and len(r) == 2 and all(type(v) is int for v in r)
                and -(1 << 31) <= r[0] <= r[1] < (1 << 31),
                'symbolic members need bounded input i32 scalars')
        ranges.append(range(r[0], r[1] + 1))
    names = {abi[i]['name'] for i in scalars}
    for i in views:
        p = abi[i]
        require(p['dtype'] == 'f32' and p['mode'] in {'input', 'output', 'inout'}
                and len(p['shape']) in {1, 2}
                and all((type(d) is int and d > 0) or (type(d) is str and d in names) for d in p['shape'])
                and all((type(s) is int and s > 0) or (type(s) is str and s in names)
                        for s in p.get('strides', [])),
                'symbolic guarded proof needs contiguous f32 views and bound dimensions')
    c = parsed['contract']
    require(all(type(v) is int and v > 0 for v in c['grid'] + c['block']),
            'symbolic member proof requires a static launch')
    count = math.prod(len(r) for r in ranges)
    require(count * math.prod(c['grid']) * math.prod(c['block']) <= 16777216,
            'symbolic member proof exceeds finite enumeration budget')
    common = None
    for values in itertools.product(*ranges):
        by_name = {abi[i]['name']: v for i, v in zip(scalars, values)}
        by_id = {params[i]['id']: v for i, v in zip(scalars, values)}
        def instantiate(x):
            if isinstance(x, list):
                return [instantiate(y) for y in x]
            if not isinstance(x, dict):
                return x
            if x.get('kind') == 'DeclRefExpr' and x.get('referencedDecl', {}).get('id') in by_id:
                return {'kind': 'IntegerLiteral', 'type': {'qualType': 'int'},
                        'value': str(by_id[x['referencedDecl']['id']])}
            return {k: instantiate(v) if k == 'inner' else copy.deepcopy(v) for k, v in x.items()}
        trial = dict(parsed)
        trial['function'] = instantiate(parsed['function'])
        trial['function']['inner'] = [x for x in trial['function']['inner']
                                      if not (x.get('kind') == 'ParmVarDecl' and x['id'] in by_id)]
        static_abi = []
        for i in retained:
            p = copy.deepcopy(abi[i])
            p['shape'] = [by_name.get(d, d) if isinstance(d, str) else d for d in p['shape']]
            require(all(d > 0 for d in p['shape']), 'symbolic extent must remain positive throughout its range')
            if p.get('strides'):
                p['strides'] = [by_name.get(s, s) if isinstance(s, str) else s for s in p['strides']]
            static_abi.append(p)
        trial['contract'] = dict(c, parameters=static_abi)
        proof = registry.run_component(tail_pointwise.capture, trial, context, registry)
        # Slots in this proof refer to the view-only ABI, not the original ABI.
        def remap(x):
            if isinstance(x, list): return [remap(y) for y in x]
            if not isinstance(x, dict): return x
            return {k: retained[v] if k == 'slot' else remap(v) for k, v in x.items()}
        result = {'store': retained[proof['store']], 'expression': remap(proof['expression'])}
        if common is None: common = result
        require(result == common, 'symbolic dimension changes the logical member computation')
    return dict(common, parameters=abi, shape=tuple(abi[common['store']]['shape']))
