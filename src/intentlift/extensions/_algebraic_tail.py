"""Algebraic ownership proof for bounded symbolic rank-one member maps.

Nonnegative integer polynomials are normalized by declaration identity. Every
intermediate is range checked, so normalization never hides CUDA wraparound.
"""
import math
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type, unwrap, walk, assignment
from ._cuda_math import capture_math


def add(a, b):
    c = dict(a)
    for k, v in b.items(): c[k] = c.get(k, 0) + v
    return {k: v for k, v in c.items() if v}


def mul(a, b):
    c = {}
    for k, v in a.items():
        for l, w in b.items():
            key = tuple(sorted(k + l))
            c[key] = c.get(key, 0) + v * w
    return {k: v for k, v in c.items() if v}


def capture(parsed, context, registry):
    abi = parsed['contract']['parameters']
    params = [p for p in children(parsed['function']) if p['kind'] == 'ParmVarDecl']
    ss = children(next(p for p in children(parsed['function']) if p['kind'] == 'CompoundStmt'))
    if (not ss or ss[-1]['kind'] != 'IfStmt'
            or any(s['kind'] != 'DeclStmt' for s in ss[:-1])):
        return registry.decline('algebraic members need integer locals followed by a guarded store')
    require(len(params) == len(abi), 'algebraic ABI count mismatch')
    c = parsed['contract']
    require(c['shared_mem'] == 0 and len(c['grid']) == len(c['block']) == 3
            and all(type(d) is int and d > 0 for d in c['grid'] + c['block']),
            'algebraic ownership requires a static launch without shared memory')
    bounds, env, bindings, names = {}, {}, {}, {}
    for name, dims in [('threadIdx', c['block']), ('blockIdx', c['grid'])]:
        for axis, extent in zip('xyz', dims): bounds[name + axis] = (0, extent - 1)
    def const(v):
        require(type(v) is int and v >= 0, 'algebraic proof requires nonnegative constants')
        return {(): v} if v else {}
    def variable(key):
        lo, hi = bounds[key]
        return const(lo) if lo == hi else {(key,): 1}
    for slot, (d, p) in enumerate(zip(params, abi)):
        ty = qual_type(d).replace('__restrict', '').strip()
        require(d['name'] == p['name'], 'algebraic ABI name mismatch')
        bindings[d['id']] = dict(p, slot=slot)
        if p.get('kind') == 'scalar':
            require(p['mode'] == 'input' and p['shape'] == [] and
                    (p['dtype'], ty) in {('i32', 'int'), ('f32', 'float')},
                    'algebraic members support input i32/f32 scalars')
            if p['dtype'] == 'i32':
                r = p.get('input_range', [])
                require(len(r) == 2 and all(type(v) is int for v in r)
                        and 0 <= r[0] <= r[1] < 2**31,
                        'algebraic integer scalars need nonnegative bounded ranges')
                bounds[d['id']] = tuple(r)
                env[d['id']] = variable(d['id'])
                names[p['name']] = d['id']
        else:
            require(p['dtype'] == 'f32' and ty.removeprefix('const ') == 'float *'
                    and p['mode'] in {'input', 'output', 'inout'} and len(p['shape']) == 1
                    and (p['mode'] == 'input' or not ty.startswith('const ')),
                    'algebraic members need rank-one f32 views')
    def limits(poly):
        return tuple(sum(v * math.prod(bounds[x][side] for x in key)
                         for key, v in poly.items()) for side in (0, 1))
    def check(poly, ty):
        lo, hi = limits(poly)
        require(ty in {'int', 'unsigned int'} and 0 <= lo <= hi <
                (2**32 if ty == 'unsigned int' else 2**31),
                'algebraic integer intermediate exceeds its CUDA type')
        return poly
    def integer(node):
        kind = node['kind']; ty = qual_type(node).removeprefix('const ')
        if kind in {'ParenExpr', 'ImplicitCastExpr', 'CStyleCastExpr', 'ConstantExpr'}:
            require(len(children(node)) == 1 and (kind in {'ParenExpr', 'ConstantExpr'}
                    or node.get('castKind') in {'NoOp', 'LValueToRValue', 'IntegralCast'}),
                    'unsupported algebraic integer conversion')
            result = integer(children(node)[0])
        elif kind == 'IntegerLiteral': result = const(int(node['value']))
        elif kind == 'DeclRefExpr':
            key = node['referencedDecl']['id']
            require(key in env, 'unknown algebraic integer reference')
            result = env[key]
        elif kind == 'PseudoObjectExpr':
            refs = {(x.get('referencedDecl', {}).get('name'), qual_type(x))
                    for x in walk(node) if x['kind'] == 'DeclRefExpr'}
            members = {x.get('name') for x in walk(node) if x['kind'] == 'MemberExpr'}
            require(len(refs) == len(members) == 1, 'ambiguous launch builtin')
            name, dtype = next(iter(refs)); member = next(iter(members))
            require(name in {'threadIdx', 'blockIdx', 'blockDim', 'gridDim'}
                    and dtype == 'const __cuda_builtin_' + name + '_t'
                    and member in {'__fetch_builtin_x', '__fetch_builtin_y', '__fetch_builtin_z'},
                    'unrecognized launch declaration')
            axis = member[-1]
            if name in {'threadIdx', 'blockIdx'}: result = variable(name + axis)
            else: result = const(c['block' if name == 'blockDim' else 'grid']['xyz'.index(axis)])
        else:
            require(kind == 'BinaryOperator' and node.get('opcode') in {'+', '*'}
                    and len(children(node)) == 2, 'unsupported algebraic index operation')
            a, b = (integer(x) for x in children(node))
            result = (add if node['opcode'] == '+' else mul)(a, b)
        return check(result, ty)
    for s in ss[:-1]:
        require(len(children(s)) == 1, 'expected one initialized integer declaration')
        d = children(s)[0]
        require(d['kind'] == 'VarDecl' and not d.get('storageClass')
                and len(children(d)) == 1 and qual_type(d).removeprefix('const ') in {'int', 'unsigned int'},
                'algebraic locals must be automatic initialized integers')
        env[d['id']] = check(integer(children(d)[0]), qual_type(d).removeprefix('const '))
    require(len(children(ss[-1])) == 2, 'algebraic guard cannot have else')
    guard, body = children(ss[-1]); guard = unwrap(guard)
    require(guard['kind'] == 'BinaryOperator' and guard.get('opcode') == '<'
            and len(children(guard)) == 2, 'algebraic ownership needs exclusive upper guard')
    owner, bound = (integer(x) for x in children(guard))
    # A positive mixed-radix linear form is a bijection over the full launch.
    axes = {k: v[1] + 1 for k, v in bounds.items()
            if k.startswith(('threadIdx', 'blockIdx')) and v[1] > 0}
    require(set(owner) == {(k,) for k in axes}, 'owner must use all nontrivial launch axes once')
    extent = 1
    for key in sorted(axes, key=lambda k: owner[(k,)]):
        require(owner[(key,)] == extent, 'owner coefficients are not a dense mixed-radix map')
        extent *= axes[key]
    require(1 <= limits(bound)[0] <= limits(bound)[1] <= extent,
            'launch does not cover every possible runtime extent')
    updates = children(body) if body['kind'] == 'CompoundStmt' else [body]
    require(len(updates) == 1, 'algebraic guard needs one store')
    update = updates[0]
    compound = update['kind'] == 'CompoundAssignOperator'
    if compound:
        require(update.get('opcode') in {'+=', '-=', '*=', '/='}, 'unsupported compound store')
        dst, value = children(update)
    else: dst, value = assignment(update)
    def dimension(v):
        require(type(v) is int or v in names, 'unbound symbolic extent or stride')
        return const(v) if type(v) is int else env[names[v]]
    outputs = [i for i, p in enumerate(abi) if p['mode'] != 'input']
    require(len(outputs) == 1, 'algebraic members need one observable target')
    def access(node, mode):
        node = unwrap(node)
        require(node['kind'] == 'ArraySubscriptExpr' and qual_type(node) in {'float', 'const float'},
                'expected direct f32 member subscript')
        base, index = children(node); base = unwrap(base)
        require(base['kind'] == 'DeclRefExpr' and base['referencedDecl']['id'] in bindings,
                'algebraic access must bind an ABI view')
        info = bindings[base['referencedDecl']['id']]
        require(info.get('kind') != 'scalar' and info['mode'] in {mode, 'inout'}, 'member access effect mismatch')
        require(dimension(info['shape'][0]) == bound, 'member extent differs from guarded domain')
        strides = info.get('strides', [1])
        require(len(strides) == 1, 'rank-one stride required')
        stride = dimension(strides[0])
        require(limits(stride)[0] > 0 and integer(index) == mul(owner, stride),
                'physical index is not logical owner times ABI stride')
        return info
    target = access(dst, 'output')
    require(target['slot'] == outputs[0], 'store does not target sole observable view')
    def expression(node):
        node = unwrap(node)
        require(qual_type(node) in {'float', 'const float'}, 'member expression must remain f32')
        kind = node['kind']
        if kind == 'ArraySubscriptExpr': return dict(op='read', slot=access(node, 'input')['slot'], axes=(0,))
        if kind == 'DeclRefExpr':
            info = bindings.get(node['referencedDecl']['id'], {})
            require(info.get('kind') == 'scalar' and info['dtype'] == 'f32', 'unknown f32 scalar')
            return dict(op='scalar', slot=info['slot'])
        if kind == 'FloatingLiteral':
            v = float(node['value']); require(math.isfinite(v), 'nonfinite member literal')
            return dict(op='literal', value=v)
        if kind == 'CallExpr': return capture_math(node, expression)
        if kind == 'UnaryOperator' and node.get('opcode') in {'+', '-'}:
            x = expression(children(node)[0])
            return x if node['opcode'] == '+' else dict(op='neg', args=[x])
        require(kind == 'BinaryOperator' and node.get('opcode') in registry.binary
                and len(children(node)) == 2, 'unsupported f32 member expression')
        rule = registry.binary[node['opcode']]
        require(rule['spelling'] == node['opcode'], 'operator spelling mismatch')
        return dict(op=rule['intent'], spelling=rule['spelling'], args=[expression(x) for x in children(node)])
    result = expression(value)
    if compound:
        require(target['mode'] == 'inout' and qual_type(update) == 'float', 'compound update needs f32 inout')
        rule = registry.binary[update['opcode'][:-1]]
        result = dict(op=rule['intent'], spelling=rule['spelling'], args=[expression(dst), result])
    return dict(parameters=abi, shape=tuple(target['shape']), store=target['slot'], expression=result)
