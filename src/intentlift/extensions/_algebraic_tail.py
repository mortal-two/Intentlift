"""Algebraic ownership proof for bounded symbolic rank-one member maps.

Nonnegative integer polynomials are normalized by declaration identity. Every
intermediate is range checked, so normalization never hides CUDA wraparound.
"""
import math
import itertools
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
    # Normalize an early exit into the same positive guarded region. No
    # statements are moved across the guard; its prefix is checked separately.
    exits = [i for i, s in enumerate(ss) if s['kind'] == 'IfStmt']
    if len(exits) == 1:
        pos = exits[0]
        parts = children(ss[pos])
        if (len(parts) == 2 and parts[1]['kind'] == 'ReturnStmt'
                and not children(parts[1]) and pos + 1 < len(ss)):
            test = unwrap(parts[0])
            if test['kind'] == 'BinaryOperator' and test.get('opcode') == '>=':
                positive = dict(test, opcode='<')
                ss = ss[:pos] + [dict(kind='IfStmt', inner=[positive,
                    dict(kind='CompoundStmt', inner=ss[pos + 1:])])]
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
                env[d['id']] = {(d['id'],): 1}
                names[p['name']] = d['id']
        else:
            require(p['dtype'] == 'f32' and ty.removeprefix('const ') == 'float *'
                    and p['mode'] in {'input', 'output', 'inout'} and 1 <= len(p['shape']) <= 4
                    and (p['mode'] == 'input' or not ty.startswith('const ')),
                    'algebraic members need rank-one through rank-four f32 views')
    def signature(poly): return tuple(sorted(poly.items()))
    known_ranges, quotients, quotient_sources = {}, {}, {}
    def limits(poly):
        if signature(poly) in known_ranges: return known_ranges[signature(poly)]
        return tuple(sum(v * math.prod(bounds[x][side if v >= 0 else 1-side] for x in key)
                         for key, v in poly.items()) for side in (0, 1))
    def divide(a, b, remainder=False):
        alo, ahi = limits(a); blo, bhi = limits(b)
        require(alo >= 0 and blo > 0, 'quotient proof needs nonnegative dividend and positive divisor')
        if b == const(1): return {} if remainder else a
        if ahi < blo: return a if remainder else {}
        original_a, original_b = a, b
        # floor(floor(x/a)/b) == floor(x/(a*b)) for positive a,b.
        if len(a) == 1:
            (term, coefficient), = a.items()
            if coefficient == 1 and len(term) == 1 and term[0] in quotient_sources:
                a, denominator = quotient_sources[term[0]]
                b = mul(denominator, b)
        key = (signature(a), signature(b))
        if key not in quotients:
            name = 'quotient_' + str(len(quotients))
            quotients[key] = {(name,): 1}
            quotient_sources[name] = (a, b)
            bounds[name] = (limits(a)[0] // limits(b)[1], limits(a)[1] // limits(b)[0])
        q = quotients[key]
        if not remainder: return q
        r = add(original_a, {k: -v for k, v in mul(q, original_b).items()})
        known_ranges[signature(r)] = (0, min(ahi, bhi - 1))
        return r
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
            require(kind == 'BinaryOperator' and node.get('opcode') in {'+', '-', '*', '/', '%'}
                    and len(children(node)) == 2, 'unsupported algebraic index operation')
            a, b = (integer(x) for x in children(node))
            op = node['opcode']
            result = (divide(a, b, op == '%') if op in {'/', '%'} else
                      add(a, {k: -v for k, v in b.items()}) if op == '-' else
                      (add if op == '+' else mul)(a, b))
        return check(result, ty)
    pending_floats = []
    def equivalent(a, b):
        def fixed(poly):
            result = {}
            for term, coefficient in poly.items():
                remaining = []
                for key in term:
                    lo, hi = bounds[key]
                    if lo == hi: coefficient *= lo
                    else: remaining.append(key)
                key = tuple(remaining)
                result[key] = result.get(key, 0) + coefficient
            return {k:v for k,v in result.items() if v}
        return fixed(a) == fixed(b)
    def local(s):
        if s['kind'] == 'DeclStmt' and len(children(s)) == 1:
            d = children(s)[0]
            if qual_type(d) in {'float', 'const float'}:
                require(d['kind'] == 'VarDecl' and not d.get('storageClass') and len(children(d)) == 1,
                        'prefix float must be initialized automatic storage')
                pending_floats.append(d)
                return
        if s['kind'] == 'CompoundAssignOperator':
            require(s.get('opcode') in {'/=', '%='} and len(children(s)) == 2,
                    'only integer quotient/remainder local updates are supported')
            lhs, rhs = children(s); lhs = unwrap(lhs)
            require(lhs['kind'] == 'DeclRefExpr' and lhs['referencedDecl']['id'] in env
                    and lhs['referencedDecl']['id'] not in bindings
                    and qual_type(lhs) in {'int', 'unsigned int'}, 'quotient update must target an automatic local')
            key = lhs['referencedDecl']['id']
            env[key] = check(divide(env[key], integer(rhs), s['opcode'] == '%='), qual_type(lhs))
            return
        require(s['kind'] == 'DeclStmt' and len(children(s)) == 1, 'expected one initialized integer declaration')
        d = children(s)[0]
        require(d['kind'] == 'VarDecl' and not d.get('storageClass')
                and len(children(d)) == 1 and qual_type(d).removeprefix('const ') in {'int', 'unsigned int'},
                'algebraic locals must be automatic initialized integers')
        env[d['id']] = check(integer(children(d)[0]), qual_type(d).removeprefix('const '))
    prefix_uninitialized = set()
    for s in ss[:-1]:
        for d in children(s):
            require(d.get('kind') == 'VarDecl', 'prefix must contain automatic variables')
            if qual_type(d) == 'int' and not children(d) and not d.get('storageClass'):
                prefix_uninitialized.add(d['id'])
            else:
                local(dict(kind='DeclStmt', inner=[d]))
    require(len(children(ss[-1])) == 2, 'algebraic guard cannot have else')
    guard, body = children(ss[-1])
    def conjuncts(node):
        node = unwrap(node)
        if (node['kind'] == 'BinaryOperator' and node.get('opcode') == '&&'
                and qual_type(node) == 'bool' and len(children(node)) == 2):
            left, right = children(node)
            return conjuncts(left) + conjuncts(right)
        return [node]
    # Split only in source short-circuit order. The first conjunct must prove
    # ownership before any data predicate is considered. Remaining conjuncts
    # are checked as pure same-member f32 comparisons below.
    guard_terms = conjuncts(guard)
    guard = guard_terms[0]
    require(guard['kind'] == 'BinaryOperator' and guard.get('opcode') == '<'
            and len(children(guard)) == 2, 'algebraic ownership needs exclusive upper guard')
    owner, bound = (integer(x) for x in children(guard))
    # A positive mixed-radix linear form is a bijection over the full launch.
    axes = {k: v[1] + 1 for k, v in bounds.items()
            if k.startswith(('threadIdx', 'blockIdx')) and v[1] > 0}
    owner_axes = {k[0] for k in owner if len(k) == 1 and k[0] in axes}
    require(set(owner) == {(k,) for k in owner_axes}, 'guard owner must be linear in launch axes')
    extent = 1
    for key in sorted(owner_axes, key=lambda k: owner[(k,)]):
        require(owner[(key,)] == extent, 'owner coefficients are not a dense mixed-radix map')
        extent *= axes[key]
    require(1 <= limits(bound)[0] <= limits(bound)[1] <= extent,
            'launch does not cover every possible runtime extent')
    require(owner_axes == set(axes) or not quotients, 'quotient ownership needs a complete linear launch')
    known_ranges[signature(owner)] = (0, min(extent - 1, limits(bound)[1] - 1))
    # Subsequent private-loop address proofs occur inside the ownership guard.
    # Narrow the launch owner axes to the guarded domain, while retaining the
    # complete-launch proof above for ownership and coverage.
    for key in owner_axes:
        if owner.get((key,), 0):
            bounds[key] = (0, limits(bound)[1] - 1)
    updates = children(body) if body['kind'] == 'CompoundStmt' else [body]
    serial = any(s['kind'] == 'ForStmt' for s in updates[:-1])
    prefix = updates[:-1] if serial else []
    if not serial:
        for s in updates[:-1]: local(s)
    updates = updates[-1:]
    float_locals, declared_ints, loop_axes, serial_ir = {}, set(prefix_uninitialized), [], []
    require(len(updates) == 1, 'algebraic guard needs one store')
    update = updates[0]
    predicates = guard_terms[1:]
    while update['kind'] == 'IfStmt':
        require(len(children(update)) == 2, 'conditional member store cannot have else')
        condition, nested = children(update)
        predicates.extend(conjuncts(condition))
        nested_body = children(nested) if nested['kind'] == 'CompoundStmt' else [nested]
        require(len(nested_body) == 1, 'conditional member branch needs one effect')
        update = nested_body[0]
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
    target_info = abi[outputs[0]]
    rank = len(target_info['shape'])
    # Partition the remaining launch axes into dense mixed-radix coordinates.
    # Search is over at most six launch axes, never runtime parameter values.
    remaining = set(axes) - owner_axes
    candidates = [(owner, bound, owner_axes, True), ({}, const(1), set(), False)]
    for length in range(1, len(remaining) + 1):
        for order in itertools.permutations(sorted(remaining), length):
            poly, scale = {}, 1
            for key in order:
                poly[(key,)] = scale
                scale *= axes[key]
            candidates.append((poly, const(scale), set(order), False))
    def strides(info):
        dims = [dimension(d) for d in info['shape']]
        require(all(limits(d)[0] > 0 for d in dims), 'view dimensions must stay positive')
        if info.get('strides') is not None:
            result = [dimension(s) for s in info['strides']]
            require(len(result) == len(dims), 'ABI stride rank mismatch')
        else:
            result, scale = [], const(1)
            for d in reversed(dims):
                result.insert(0, scale)
                scale = mul(scale, d)
        require(all(limits(s)[0] > 0 for s in result), 'ABI strides must stay positive')
        # A sufficient nonoverlap proof for positive row-major/padded layouts.
        span = const(1)
        for d, s in reversed(list(zip(dims, result))):
            require(limits(s)[0] >= limits(span)[1] or s == span,
                    'view strides may overlap logical members')
            span = mul(s, d)
        return dims, result
    target_dims, target_strides = strides(target_info)
    def physical(coords, steps):
        result = {}
        for coord, step in zip(coords, steps): result = add(result, mul(coord, step))
        return result
    dest_index = integer(children(unwrap(dst))[1]) if unwrap(dst)['kind'] == 'ArraySubscriptExpr' else None
    def choose(axis, used, guarded, coords):
        if axis == rank:
            if used == set(axes) and guarded and equivalent(physical(coords, target_strides), dest_index):
                return coords
            return None
        for poly, dim, used_here, is_guard in candidates:
            if not equivalent(dim, target_dims[axis]) or used & used_here or (guarded and is_guard): continue
            found = choose(axis + 1, used | used_here, guarded or is_guard, coords + [poly])
            if found is not None: return found
        return None
    coordinates = choose(0, set(), False, [])
    # A contiguous flattened owner may be decomposed into arbitrary logical
    # rank by Euclidean division, independently of CUDA launch partitioning.
    total = const(1)
    for dim in target_dims: total = mul(total, dim)
    if (coordinates is None and owner_axes == set(axes) and total == bound
            and dest_index == owner and not target_info.get('strides')):
        coordinates = [None] * rank
        rest = owner
        for axis in reversed(range(1, rank)):
            coordinates[axis] = divide(rest, target_dims[axis], True)
            rest = divide(rest, target_dims[axis])
        coordinates[0] = rest
    sparse = coordinates is None
    def owner_affine(poly):
        # Extract an affine polynomial in the complete mixed-radix owner.
        require(owner_axes == set(axes) and owner_axes and not quotients,
                'sparse members require a complete nontrivial linear owner')
        pivot = min(owner_axes)
        coefficient = owner[(pivot,)]
        step = {}
        for term, value in poly.items():
            if pivot in term:
                require(term.count(pivot) == 1 and value % coefficient == 0,
                        'nonintegral sparse owner coefficient')
                rest = list(term); rest.remove(pivot)
                require(not set(rest) & set(axes), 'nonlinear sparse owner')
                step[tuple(rest)] = value // coefficient
        offset = {term: value for term, value in poly.items() if not set(term) & set(axes)}
        require(add(mul(owner, step), offset) == poly,
                'address is not affine in the guarded owner')
        return step, offset
    scalar_slots = {key: info['slot'] for key, info in bindings.items()
                    if info.get('kind') == 'scalar' and info['dtype'] == 'i32'}
    def index_ir(poly):
        require(all(set(term) <= set(scalar_slots) for term in poly),
                'sparse address depends on non-ABI state')
        return [(value, [scalar_slots[key] for key in term]) for term, value in sorted(poly.items())]
    if sparse:
        require(rank == 1 and target_info['mode'] == 'inout' and not predicates
                and target_strides == [const(1)] and dest_index is not None,
                'sparse stores require a contiguous rank-one inout target')
        sparse_step, sparse_offset = owner_affine(dest_index)
        require(limits(sparse_step)[0] > 0 and limits(sparse_offset)[0] >= 0
                and limits(sparse_step)[1] * (limits(bound)[1] - 1)
                    + limits(sparse_offset)[1] < limits(target_dims[0])[0],
                'sparse write address exceeds target view')
        sparse_map = dict(step=index_ir(sparse_step), offset=index_ir(sparse_offset), bound=index_ir(bound))
    def access(node, mode):
        node = unwrap(node)
        require(node['kind'] == 'ArraySubscriptExpr' and qual_type(node) in {'float', 'const float'},
                'expected direct f32 member subscript')
        base, index = children(node); base = unwrap(base)
        require(base['kind'] == 'DeclRefExpr' and base['referencedDecl']['id'] in bindings,
                'algebraic access must bind an ABI view')
        info = bindings[base['referencedDecl']['id']]
        require(info.get('kind') != 'scalar' and info['mode'] in {mode, 'inout'}, 'member access effect mismatch')
        dims, steps = strides(info)
        observed = integer(index)
        if sparse:
            require(len(dims) == 1 and steps == [const(1)],
                    'sparse accesses require contiguous rank-one views')
            step, offset = owner_affine(observed)
            require(limits(step)[0] >= 0 and limits(offset)[0] >= 0
                    and limits(step)[1] * (limits(bound)[1] - 1)
                        + limits(offset)[1] < limits(dims[0])[0],
                    'sparse read address exceeds view')
            if info['mode'] != 'input':
                require(info['slot'] == outputs[0] and observed == dest_index,
                        'sparse mutable access must remain same-owner')
                return info, (0,)
            require(mode == 'input', 'sparse store must target inout view')
            return info, dict(step=index_ir(step), offset=index_ir(offset))
        available_dims = target_dims + [d for p, d in loop_axes]
        available_coords = coordinates + [p for p, d in loop_axes]
        for mapping in itertools.permutations(range(len(available_dims)), len(dims)):
            if (all(d == available_dims[a] for d, a in zip(dims, mapping))
                    and physical([available_coords[a] for a in mapping], steps) == observed):
                require(info['mode'] == 'input' or mapping == tuple(range(rank)),
                        'mutable reads must remain same-owner identity accesses')
                return info, mapping
        require(False, 'read address is not a checked logical coordinate projection')
    target, _ = access(dst, 'output')
    require(target['slot'] == outputs[0], 'store does not target sole observable view')
    private_output = [False]
    def expression(node):
        if (qual_type(node) == 'double' or
                (node.get('kind') in {'ImplicitCastExpr', 'CStyleCastExpr'}
                 and node.get('castKind') == 'FloatingCast'
                 and any(qual_type(x) == 'double' for x in children(node)))):
            from ._double_expression import capture as capture_double
            return capture_double(node, expression, registry)
        # Fold only explicit integer-literal to f32 conversions. Python's
        # binary64 represents every i32 exactly; the emitter rounds to f32.
        while node['kind'] == 'ParenExpr':
            node = children(node)[0]
        if node['kind'] == 'ImplicitCastExpr' and node.get('castKind') == 'IntegralToFloating':
            require(qual_type(node) == 'float' and len(children(node)) == 1,
                    'literal conversion must produce f32')
            def converted(term):
                term = unwrap(term)
                require(qual_type(term) == 'int', 'literal selection must have signed int type')
                if term['kind'] == 'ConditionalOperator' and len(children(term)) == 3:
                    cond, yes, no = children(term)
                    return dict(op='select', args=[predicate(cond), converted(yes), converted(no)])
                sign = 1
                if term['kind'] == 'UnaryOperator' and term.get('opcode') in {'+', '-'}:
                    sign = -1 if term['opcode'] == '-' else 1
                    require(len(children(term)) == 1, 'integer literal unary arity')
                    term = unwrap(children(term)[0])
                require(term['kind'] == 'IntegerLiteral' and qual_type(term) == 'int'
                        and 0 <= int(term['value']) < 2**31,
                        'only signed integer literal selections can fold to f32')
                return dict(op='literal', value=float(sign * int(term['value'])))
            operand = children(node)[0]
            try:
                poly = integer(operand)
            except Exception as error:
                from intentlift.core.errors import LiftError
                if not isinstance(error, LiftError) or error.kind != 'capability_missing': raise
                return converted(operand)
            require(all(set(term) <= set(scalar_slots) for term in poly),
                    'integer-to-float polynomial must be uniform ABI state')
            return dict(op='index_float', polynomial=index_ir(poly))
        node = unwrap(node)
        require(qual_type(node) in {'float', 'const float'}, 'member expression must remain f32')
        kind = node['kind']
        if kind == 'ConditionalOperator':
            require(len(children(node)) == 3, 'member selection requires three operands')
            cond, yes, no = children(node)
            # A pointer-to-bool conditional is a CUDA null-pointer guard.
            # Contract pointer views are valid, non-null ABI objects, so the
            # guard is provably true and the selected expression is equivalent
            # without introducing an unrepresentable pointer predicate.  Keep
            # this limited to a direct ABI pointer reference; arbitrary pointer
            # expressions and side effects still decline below.
            raw_cond = cond
            if (raw_cond.get('kind') == 'ImplicitCastExpr'
                    and raw_cond.get('castKind') == 'PointerToBoolean'
                    and len(children(raw_cond)) == 1):
                pointer = unwrap(children(raw_cond)[0])
                require(pointer['kind'] == 'DeclRefExpr'
                        and pointer['referencedDecl']['id'] in bindings,
                        'pointer selection must bind an ABI view')
                info = bindings[pointer['referencedDecl']['id']]
                require(info.get('kind') != 'scalar' and info.get('shape')
                        and info.get('mode') in {'input', 'inout', 'output'},
                        'pointer selection requires a valid ABI view')
                return expression(yes)
            return dict(op='select', args=[predicate(cond), expression(yes), expression(no)])
        if kind == 'ArraySubscriptExpr':
            base, idx = children(node); base = unwrap(base)
            info = bindings.get(base.get('referencedDecl', {}).get('id'), {})
            if info.get('slot') == outputs[0] and private_output[0]:
                checked, mapping = access(node, 'output')
                require(integer(idx) == dest_index, 'private output read must use the exact owned address')
                return dict(op='local', name='private_output')
            if (info.get('mode') == 'input' and len(info['shape']) == 1
                    and not info.get('strides') and loop_axes):
                observed = integer(idx)
                step, offset = owner_affine(observed)
                lo, hi = limits(observed)
                require(0 <= lo <= hi < limits(dimension(info['shape'][0]))[1],
                        'flat private-loop read exceeds complete view')
                loop_slots = {term[0]: 'k' + str(rank + axis)
                              for axis, (poly, limit) in enumerate(loop_axes)
                              for term in poly if len(term) == 1}
                def flat_ir(poly):
                    slots = dict(scalar_slots, **loop_slots)
                    require(all(set(term) <= set(slots) for term in poly), 'flat read has unbound state')
                    return [(v, [slots[k] for k in term]) for term,v in sorted(poly.items())]
                require(rank == 1 and coordinates == [owner], 'flat loop reads need a rank-one dense owner')
                return dict(op='serial_affine_read', slot=info['slot'], step=flat_ir(step), offset=flat_ir(offset))
            info, mapping = access(node, 'input')
            if isinstance(mapping, dict):
                return dict(op='affine_read', slot=info['slot'], **mapping)
            return dict(op='read', slot=info['slot'], axes=mapping)
        if kind == 'DeclRefExpr':
            key = node['referencedDecl']['id']
            if key in float_locals:
                return dict(op='local', name=float_locals[key])
            info = bindings.get(key, {})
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
    def predicate(node):
        # Floating contextual truth conversion is false for either signed
        # zero and true for all other values, including NaNs. Do not erase
        # this cast with the structural AST unwrap helper.
        while node['kind'] == 'ParenExpr':
            require(len(children(node)) == 1, 'predicate parenthesis arity')
            node = children(node)[0]
        if node['kind'] == 'ImplicitCastExpr' and node.get('castKind') == 'FloatingToBoolean':
            require(qual_type(node) == 'bool' and len(children(node)) == 1
                    and qual_type(children(node)[0]) in {'float', 'const float'},
                    'floating truth conversion requires one f32 operand')
            return dict(op='compare', spelling='!=', args=[expression(children(node)[0]),
                        dict(op='literal', value=0.0)])
        node = unwrap(node)
        require(node['kind'] == 'BinaryOperator' and qual_type(node) == 'bool'
                and node.get('opcode') in {'<', '<=', '>', '>=', '==', '!='}
                and len(children(node)) == 2, 'member selection needs a floating comparison')
        return dict(op='compare', spelling=node['opcode'], args=[expression(x) for x in children(node)])
    def private_statements(statements, depth=0):
        require(depth <= 4, 'private loop nesting exceeds proof budget')
        result = []
        for stmt in statements:
            xs = children(stmt); kind = stmt['kind']
            if kind == 'DeclStmt':
                if len(xs) > 1:
                    for d in xs:
                        result.extend(private_statements([dict(kind='DeclStmt', inner=[d])], depth))
                    continue
                require(len(xs) == 1, 'private declarations must be single')
                d = xs[0]; init = children(d)
                require(d['kind'] == 'VarDecl' and not d.get('storageClass')
                        and len(init) <= 1, 'expected automatic private scalar')
                if qual_type(d) == 'float':
                    require(len(init) == 1, 'private float must be initialized')
                    rhs = expression(init[0])
                    name = 'private_' + str(len(float_locals))
                    float_locals[d['id']] = name
                    result.append(dict(op='assign', name=name, value=rhs))
                else:
                    require(qual_type(d) in {'int', 'unsigned int'}, 'unsupported private type')
                    declared_ints.add(d['id'])
                    if init: local(stmt)
            elif kind == 'ForStmt':
                require(len(xs) == 5 and xs[1] == {}, 'private loop requires ordinary for control')
                init, _, cond, step, body = xs
                if init['kind'] == 'DeclStmt':
                    require(len(children(init)) == 1, 'single loop iterator required')
                    d = children(init)[0]
                    require(qual_type(d) == 'int' and not d.get('storageClass')
                            and len(children(d)) == 1, 'private iterator must be signed int')
                    key = d['id']; declared_ints.add(key); start = integer(children(d)[0])
                else:
                    require(init['kind'] == 'BinaryOperator' and init.get('opcode') == '='
                            and len(children(init)) == 2, 'private loop needs assignment initialization')
                    lhs, rhs = children(init); lhs = unwrap(lhs)
                    require(lhs['kind'] == 'DeclRefExpr' and qual_type(lhs) == 'int', 'signed iterator required')
                    key = lhs['referencedDecl']['id']; start = integer(rhs)
                require(key in declared_ints and key not in bindings and start == {},
                        'private loops require automatic zero-based iterator')
                require(cond['kind'] == 'BinaryOperator' and cond.get('opcode') == '<'
                        and qual_type(cond) == 'bool' and len(children(cond)) == 2,
                        'private loop requires exclusive bound')
                lhs, rhs = children(cond); lhs = unwrap(lhs)
                require(lhs['kind'] == 'DeclRefExpr' and lhs['referencedDecl']['id'] == key,
                        'private loop condition must use iterator')
                limit = integer(rhs)
                require(limits(limit)[0] > 0 and limits(limit)[1] < 2**31,
                        'private loop bound must be positive and increment representable')
                require(all(set(term) <= set(names.values()) for term in limit),
                        'private loop bound must be uniform ABI polynomial')
                require(step['kind'] == 'UnaryOperator' and step.get('opcode') == '++'
                        and len(children(step)) == 1 and unwrap(children(step)[0]).get('referencedDecl', {}).get('id') == key,
                        'private loop must increment its iterator once')
                require(body['kind'] == 'CompoundStmt', 'private loop needs compound body')
                require(not any(z.get('kind') in {'UnaryOperator', 'BinaryOperator', 'CompoundAssignOperator'}
                        and (z.get('opcode') in {'=', '+=', '-=', '*=', '/=', '++', '--'})
                        and children(z) and unwrap(children(z)[0]).get('referencedDecl', {}).get('id') == key
                        for z in walk(body)), 'private body may not change iterator')
                saved = dict(env)
                bounds[key] = (0, limits(limit)[1] - 1)
                env[key] = {(key,): 1}
                loop_axes.append((env[key], limit))
                nested = private_statements(children(body), depth + 1)
                loop_axes.pop(); env.clear(); env.update(saved)
                result.append(dict(op='loop', axis=rank + depth, bound=index_ir(limit), body=nested))
            else:
                require(kind in {'BinaryOperator', 'CompoundAssignOperator'}
                        and stmt.get('opcode') in {'=', '+=', '-=', '*=', '/='}
                        and len(xs) == 2 and qual_type(stmt) == 'float', 'unsupported private effect')
                lhs, rhs = xs; lhs = unwrap(lhs)
                if lhs['kind'] == 'ArraySubscriptExpr':
                    info, mapping = access(lhs, 'output')
                    require(info['slot'] == outputs[0] and integer(children(lhs)[1]) == dest_index,
                            'private global updates must use the exact sole owned address')
                    require(private_output[0] or stmt['opcode'] == '=', 'private output must be initialized before use')
                    v = expression(rhs); name = 'private_output'
                    private_output[0] = True
                else:
                    require(lhs['kind'] == 'DeclRefExpr' and lhs['referencedDecl']['id'] in float_locals,
                            'private prefix cannot write unrelated storage')
                    v = expression(rhs); name = float_locals[lhs['referencedDecl']['id']]
                if stmt['opcode'] != '=':
                    v = dict(op='binary', spelling=stmt['opcode'][0], args=[dict(op='local', name=name), v])
                result.append(dict(op='assign', name=name, value=v))
        return result
    for d in pending_floats:
        rhs = expression(children(d)[0])
        name = 'private_' + str(len(float_locals))
        float_locals[d['id']] = name
        serial_ir.append(dict(op='assign', name=name, value=rhs))
    if serial:
        require(not sparse and not predicates, 'private loops need dense unpredicated output owners')
        serial_ir.extend(private_statements(prefix))
    result = expression(value)
    if compound:
        require((target['mode'] == 'inout' or private_output[0]) and qual_type(update) == 'float', 'compound update needs initialized f32 state')
        rule = registry.binary[update['opcode'][:-1]]
        result = dict(op=rule['intent'], spelling=rule['spelling'], args=[expression(dst), result])
    for condition in reversed(predicates):
        require(target['mode'] == 'inout', 'partial member stores need initialized inout state')
        condition = unwrap(condition)
        require(condition['kind'] == 'BinaryOperator'
                and condition.get('opcode') in {'<', '<=', '>', '>=', '==', '!='}
                and qual_type(condition) == 'bool' and len(children(condition)) == 2,
                'conditional member predicate must compare f32 operands')
        predicate = dict(op='compare', spelling=condition['opcode'],
                         args=[expression(x) for x in children(condition)])
        # All accesses, including predicates, pass the same owner/stride proof.
        # False paths preserve the old member; there are no other effects or
        # cross-owner reads in this representation.
        result = dict(op='select', args=[predicate, result, expression(dst)])
    if sparse:
        result = dict(op='sparse_member', value=result, **sparse_map)
    if serial_ir:
        result = dict(op='private_serial', statements=serial_ir, value=result)
    return dict(parameters=abi, shape=tuple(target['shape']), store=target['slot'], expression=result)
