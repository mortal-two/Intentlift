"""Decompose pure guarded multi-result regions into checked member trees."""
import copy
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type, unwrap, assignment, walk
from . import _algebraic_tail, intentdsl


def capture(parsed, context, registry):
    abi = parsed['contract']['parameters']
    outputs = [i for i, p in enumerate(abi) if p['mode'] == 'output']
    if not outputs or any(p['mode'] not in {'input', 'output'} for p in abi):
        return registry.decline('pure branch members require independent input/output views')
    fn = parsed['function']
    params = [p for p in children(fn) if p['kind'] == 'ParmVarDecl']
    if len(params) != len(abi): return registry.decline('branch ABI count mismatch')
    body = next(p for p in children(fn) if p['kind'] == 'CompoundStmt')
    ss = children(body)
    if not ss or ss[-1]['kind'] != 'IfStmt' or len(children(ss[-1])) != 2:
        return registry.decline('branch members require an outer ownership guard')
    guard, region = children(ss[-1])
    output_ids = {params[i]['id']: i for i in outputs}
    probes = []
    def expand(node, env):
        if node['kind'] == 'DeclRefExpr':
            key = node.get('referencedDecl', {}).get('id')
            require(key not in output_ids, 'branch expressions cannot read output views')
            if key in env: return copy.deepcopy(env[key])
        return dict(node, inner=[expand(x, env) for x in children(node)])
    def key(dst):
        dst = unwrap(dst)
        require(dst['kind'] == 'ArraySubscriptExpr', 'branch destination needs direct view access')
        base = unwrap(children(dst)[0])
        require(base['kind'] == 'DeclRefExpr' and base['referencedDecl']['id'] in output_ids,
                'branch write must target an output parameter')
        return output_ids[base['referencedDecl']['id']]
    def sequence(node, env):
        env = dict(env); stores = {}
        for s in children(node) if node['kind'] == 'CompoundStmt' else [node]:
            if s['kind'] == 'DeclStmt':
                require(len(children(s)) == 1, 'branch locals need single declarations')
                d = children(s)[0]
                require(d['kind'] == 'VarDecl' and not d.get('storageClass') and
                        qual_type(d) in {'float', 'const float'} and len(children(d)) == 1,
                        'branch locals must be initialized automatic f32')
                env[d['id']] = expand(children(d)[0], env)
                probes.append(env[d['id']])
            elif s['kind'] == 'IfStmt':
                require(len(children(s)) == 3, 'branch member selection needs both arms')
                cond, yes, no = children(s)
                cond = expand(cond, env)
                a, b = sequence(yes, env), sequence(no, env)
                require(a.keys() == b.keys() and a, 'both arms must write identical output sets')
                for slot in a:
                    dst, x = a[slot]; other, y = b[slot]
                    # Address equivalence is checked independently in both arms
                    # by the algebraic ownership proof, not by source spelling.
                    probes_for_addresses.append((slot, other, y))
                    require(slot not in stores, 'branch output written more than once')
                    stores[slot] = (dst, dict(kind='ConditionalOperator', type={'qualType':'float'}, inner=[cond, x, y]))
            else:
                dst, value = assignment(s)
                slot = key(dst)
                require(slot not in stores, 'branch output written more than once')
                stores[slot] = (dst, expand(value, env))
        return stores
    probes_for_addresses = []
    stores = sequence(region, {})
    require(set(stores) == set(outputs), 'guarded branch must cover all output parameters')
    def prove(slot, dst, value):
        update = dict(kind='BinaryOperator', opcode='=', type={'qualType':'float'}, inner=[dst, value])
        new_body = dict(body, inner=ss[:-1] + [dict(ss[-1], inner=[guard, update])])
        trial = dict(parsed, function=dict(fn, inner=[new_body if x is body else x for x in children(fn)]))
        trial_abi = [dict(p, mode='input') if i in outputs and i != slot else p for i,p in enumerate(abi)]
        trial['contract'] = dict(parsed['contract'], parameters=trial_abi)
        result = registry.run_component(_algebraic_tail.capture, trial, context, registry)
        return dict(result, parameters=abi)
    members = [prove(slot, *stores[slot]) for slot in outputs]
    require(all(m['shape'] == members[0]['shape'] for m in members),
            'fused branch members require a common logical output shape')
    for slot, dst, value in probes_for_addresses: prove(slot, dst, value)
    # Even unused local initializers must pass the same typed expression and
    # full-domain address checks; they cannot conceal calls or memory effects.
    slot = outputs[0]
    for value in probes: prove(slot, stores[slot][0], value)
    return dict(parameters=abi, shape=members[0]['shape'], store=outputs[0],
                expression=dict(op='independent_members', members=members))


def emit(program, context, registry):
    sources = [registry.run_component(intentdsl.emit, m, context, registry)
               for m in program['expression']['members']]
    lines = sources[0].splitlines()
    for source in sources[1:]:
        part = source.splitlines()
        start = next(i for i, line in enumerate(part) if line.startswith('def lifted('))
        # Equal logical shapes have been proven in capture. Reuse the first
        # owner's domain and retain each independent same-coordinate store.
        rank = len(program['shape'])
        lines.extend(part[start+1+rank:])
    return '\n'.join(lines) + '\n'
