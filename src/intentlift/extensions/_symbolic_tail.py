"""Bounded symbolic proofs and composition of independent guarded updates."""
import copy
import itertools
import math
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type, unwrap, walk
from . import tail_pointwise, _algebraic_tail


def capture(parsed, context, registry):
    abi = parsed['contract']['parameters']
    fn = parsed['function']
    params = [p for p in children(fn) if p['kind'] == 'ParmVarDecl']
    if len(params) != len(abi): return registry.decline('symbolic ABI count mismatch')
    body = next((p for p in children(fn) if p['kind'] == 'CompoundStmt'), None)
    ss = children(body) if body else []
    if (not ss or ss[-1]['kind'] != 'IfStmt' or len(children(ss[-1])) != 2
            or any(s['kind'] != 'DeclStmt' for s in ss[:-1])):
        return registry.decline('symbolic proof requires integer prefix and ownership guard')
    outputs = [i for i,p in enumerate(abi) if p['mode'] != 'input']
    if len(outputs) > 1:
        guard, region = children(ss[-1])
        effects = children(region) if region['kind'] == 'CompoundStmt' else [region]
        stores = {}
        output_ids = {params[i]['id']: i for i in outputs}
        for stmt in effects:
            if stmt['kind'] == 'IfStmt':
                require(len(children(stmt)) == 2, 'independent pointer guard cannot have else')
                test, stmt = children(stmt)
                while test['kind'] == 'ParenExpr': test = children(test)[0]
                require(test['kind'] == 'ImplicitCastExpr' and test.get('castKind') == 'PointerToBoolean'
                        and len(children(test)) == 1, 'independent guard must be direct pointer truth')
                ptr = unwrap(children(test)[0])
                require(ptr['kind'] == 'DeclRefExpr' and ptr.get('referencedDecl', {}).get('id')
                        in {p['id'] for i,p in enumerate(params) if abi[i].get('kind') != 'scalar'},
                        'pointer guard requires a valid ABI view')
                if stmt['kind'] == 'CompoundStmt':
                    require(len(children(stmt)) == 1, 'pointer guard needs one effect')
                    stmt = children(stmt)[0]
            require(stmt['kind'] in {'BinaryOperator', 'CompoundAssignOperator'}
                    and stmt.get('opcode') in {'=', '+=', '-=', '*=', '/='}
                    and len(children(stmt)) == 2, 'independent region must contain only stores')
            lhs = unwrap(children(stmt)[0])
            require(lhs['kind'] == 'ArraySubscriptExpr', 'independent target must be a view member')
            base = unwrap(children(lhs)[0])
            key = base.get('referencedDecl', {}).get('id')
            require(base['kind'] == 'DeclRefExpr' and key in output_ids, 'store target must be ABI output')
            slot = output_ids[key]
            require(slot not in stores, 'independent targets must have one store each')
            other_ids = set(output_ids) - {key}
            require(not any(x.get('kind') == 'DeclRefExpr' and x.get('referencedDecl', {}).get('id') in other_ids
                            for x in walk(stmt)), 'independent update cannot read another mutable view')
            stores[slot] = stmt
        require(set(stores) == set(outputs), 'all observable effects must be accounted for')
        require(not any(x.get('kind') == 'DeclRefExpr' and x.get('referencedDecl', {}).get('id') in output_ids
                        for s in ss[:-1] for x in walk(s)), 'independent prefix cannot read mutable views')
        members = []
        for slot in outputs:
            new_body = dict(body, inner=ss[:-1] + [dict(ss[-1], inner=[guard, stores[slot]])])
            trial_fn = dict(fn, inner=[new_body if x is body else x for x in children(fn)])
            trial_abi = [dict(p, mode='input') if i in outputs and i != slot else p
                         for i,p in enumerate(abi)]
            trial = dict(parsed, function=trial_fn, contract=dict(parsed['contract'], parameters=trial_abi))
            member = registry.run_component(_algebraic_tail.capture, trial, context, registry)
            members.append(dict(member, parameters=abi))
        require(all(m['shape'] == members[0]['shape'] for m in members), 'independent members need equal logical shapes')
        return dict(parameters=abi, shape=members[0]['shape'], store=outputs[0],
                    expression=dict(op='independent_members', members=members))

    all_scalars = [i for i,p in enumerate(abi) if p.get('kind') == 'scalar']
    scalars = [i for i in all_scalars if abi[i]['dtype'] == 'i32']
    views = [i for i in range(len(abi)) if i not in all_scalars]
    retained = [i for i in range(len(abi)) if i not in scalars]
    if not scalars or not views: return registry.decline('symbolic proof needs bounded dimensions')
    ranges = []
    for i in scalars:
        p,d = abi[i],params[i]
        r = p.get('input_range', [])
        require(p['mode'] == 'input' and p['shape'] == [] and qual_type(d) == 'int'
                and p['name'] == d['name'] and len(r) == 2 and all(type(v) is int for v in r)
                and -(1<<31) <= r[0] <= r[1] < (1<<31), 'symbolic members need bounded input i32 scalars')
        ranges.append(range(r[0], r[1]+1))
    names = {abi[i]['name'] for i in scalars}
    for i in views:
        p = abi[i]
        require(p['dtype'] == 'f32' and p['mode'] in {'input','output','inout'} and len(p['shape']) in {1,2}
                and all((type(d) is int and d > 0) or (type(d) is str and d in names) for d in p['shape'])
                and all((type(s) is int and s > 0) or (type(s) is str and s in names) for s in p.get('strides', [])),
                'symbolic guarded proof needs bounded f32 dimensions')
    c = parsed['contract']
    require(all(type(v) is int and v > 0 for v in c['grid'] + c['block']), 'symbolic proof needs static launch')
    require(math.prod(len(r) for r in ranges) * math.prod(c['grid']) * math.prod(c['block']) <= 16777216,
            'symbolic proof exceeds enumeration budget')
    common = None
    for values in itertools.product(*ranges):
        by_name = {abi[i]['name']: v for i,v in zip(scalars,values)}
        by_id = {params[i]['id']: v for i,v in zip(scalars,values)}
        def instantiate(x):
            if isinstance(x,list): return [instantiate(y) for y in x]
            if not isinstance(x,dict): return x
            if x.get('kind') == 'DeclRefExpr' and x.get('referencedDecl',{}).get('id') in by_id:
                return dict(kind='IntegerLiteral', type=dict(qualType='int'), value=str(by_id[x['referencedDecl']['id']]))
            return {k: instantiate(v) if k == 'inner' else copy.deepcopy(v) for k,v in x.items()}
        trial_fn = instantiate(fn)
        trial_fn['inner'] = [x for x in trial_fn['inner'] if not (x.get('kind') == 'ParmVarDecl' and x['id'] in by_id)]
        static_abi = []
        for i in retained:
            p = copy.deepcopy(abi[i])
            p['shape'] = [by_name.get(d,d) if isinstance(d,str) else d for d in p['shape']]
            require(all(d > 0 for d in p['shape']), 'symbolic extents must remain positive')
            if p.get('strides'): p['strides'] = [by_name.get(s,s) if isinstance(s,str) else s for s in p['strides']]
            static_abi.append(p)
        proof = registry.run_component(tail_pointwise.capture,
                    dict(parsed, function=trial_fn, contract=dict(c, parameters=static_abi)), context, registry)
        def remap(x):
            if isinstance(x,list): return [remap(y) for y in x]
            if not isinstance(x,dict): return x
            return {k: retained[v] if k == 'slot' else remap(v) for k,v in x.items()}
        result = dict(store=retained[proof['store']], expression=remap(proof['expression']))
        if common is None: common = result
        require(common == result, 'symbolic dimension changes member computation')
    return dict(common, parameters=abi, shape=tuple(abi[common['store']]['shape']))
