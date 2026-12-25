"""Finite independent-owner effect DAG capture and member-local emission."""
import math
import itertools
from intentlift.core.errors import require
from . import bounded_f32
from ._dsl_emit import parallel_headers, select_ranges


def dependencies(v):
    op = v[0]
    if op in {'read', 'literal', 'int_literal', 'infinity', 'scalar_equal'}: return ()
    if op in {'binary', 'compare', 'math2'}: return v[2:4]
    if op in {'select', 'fma'}: return v[1:4]
    if op == 'neg': return v[1:2]
    return v[2:3]


def capture(parsed, context, registry):
    abi = parsed['contract']['parameters']
    for a in abi:
        if a.get('kind') == 'scalar': continue
        if a.get('strides') is not None or a.get('offset', 0) != 0:
            return registry.decline('Finite private DAG requires contiguous views')
    # The symbolic address components have already declined at this fallback.
    # Exhaustively cover small bounded scalar domains, never sample them. Each
    # specialization still executes the complete source and launch through the
    # typed interpreter, and the emitted result selects using runtime scalars.
    varying = []
    for i, a in enumerate(abi):
        if a.get('kind') != 'scalar': continue
        r = a.get('input_range')
        if (a['dtype'] != 'i32' or not r or len(r) != 2
                or not all(type(v) is int for v in r)
                or not -(1 << 31) <= r[0] <= r[1] < (1 << 31)):
            return registry.decline('finite scalar domains require bounded input i32')
        if r[0] != r[1]: varying.append((i, range(r[0], r[1] + 1)))
    if varying:
        count = math.prod(len(r) for i, r in varying)
        launch = math.prod(parsed['contract']['grid']) * math.prod(parsed['contract']['block'])
        require(count <= 32 and count * launch <= 65536,
                'exhaustive scalar/launch domain exceeds private proof budget')
        variants = []
        for values in itertools.product(*(r for i, r in varying)):
            specialized = [dict(a) for a in abi]
            for (slot, domain), value in zip(varying, values):
                specialized[slot]['input_range'] = [value, value]
            trial = dict(parsed, contract=dict(parsed['contract'], parameters=specialized))
            variant = capture(trial, context, registry)
            if variant is None: return None
            variants.append((values, variant))
        nodes, writes_by_case = [], []
        for values, variant in variants:
            e = variant['expression']; offset = len(nodes)
            for v in e['nodes']:
                deps = set(dependencies(v))
                # Positions, not values: literal/address integers must never
                # be rebased merely because they equal a dependency node ID.
                op = v[0]
                positions = ({2, 3} if op in {'binary', 'compare', 'math2'} else
                             {1, 2, 3} if op in {'select', 'fma'} else
                             {1} if op == 'neg' else
                             set() if op in {'read', 'literal', 'int_literal', 'infinity', 'scalar_equal'} else {2})
                nodes.append(tuple(x + offset if j in positions else x for j, x in enumerate(v)))
            writes_by_case.append({target: root + offset for target, root in e['writes']})
        targets = set().union(*(set(w) for w in writes_by_case))
        merged = []
        def append(v):
            nodes.append(v); return len(nodes) - 1
        for target in sorted(targets):
            slot, address = target
            roots = []
            for w in writes_by_case:
                if target in w: roots.append(w[target])
                else:
                    require(abi[slot]['mode'] == 'inout', 'scalar variant misses Out store')
                    roots.append(append(('read', slot, address)))
            root = roots[-1]
            for (values, variant), selected in reversed(list(zip(variants[:-1], roots[:-1]))):
                # Nested selects express short-circuit conjunction without a
                # Python logical chain or a new DSL operation.
                choice = selected
                for (scalar, domain), value in reversed(list(zip(varying, values))):
                    pred = append(('scalar_equal', scalar, value))
                    choice = append(('select', pred, choice, root))
                root = choice
            merged.append((target, root))
        require(len(nodes) <= 8192, 'merged private effect DAG budget')
        first = variants[0][1]
        return dict(first, parameters=abi, expression=dict(op='private_effect_dag', nodes=nodes, writes=merged))
    program = bounded_f32.capture_f32(parsed, context, registry, raw=True)
    if program is None: return None
    outputs = [i for i, a in enumerate(abi) if a['mode'] != 'input']
    require(all(1 <= len(abi[i]['shape']) for i in outputs),
            'private member emission requires positive-rank targets')
    e = program['expression']; nodes = e['nodes']
    # CUDA thread independence alone is insufficient when the DSL parallel
    # domain is a target address: one CUDA thread could own several addresses.
    # Every root must therefore read only its own mutable target member.
    for target, root in e['writes']:
        seen = set(); pending = [root]
        while pending:
            index = pending.pop()
            if index in seen: continue
            seen.add(index); v = nodes[index]
            if v[0] == 'read' and abi[v[1]]['mode'] != 'input':
                require((v[1], v[2]) == target,
                        'target-address owners cannot read another mutable member')
            pending.extend(dependencies(v))
    owner = max(outputs, key=lambda i: math.prod(abi[i]['shape']))
    if any(len(abi[i]['shape']) != 1 for i in outputs):
        require(all(abi[i]['shape'] == abi[owner]['shape'] for i in outputs),
                'multidimensional private targets require a common logical shape')
    return dict(program, store=owner, shape=tuple(abi[owner]['shape']))


def emit(program, context, registry):
    abi = program['parameters']; e = program['expression']; out = program['store']
    outputs = [i for i,a in enumerate(abi) if a['mode'] != 'input']
    if len(outputs) == 1 and len(e['nodes']) > 128:
        return emit_ssa(program)
    def annotation(i, a):
        if a.get('kind') == 'scalar': return f'arg{i}: I.{a["dtype"]}'
        mode = {'input':'In', 'output':'Out', 'inout':'InOut'}[a['mode']]
        return f'arg{i}: I.{mode}[I.{a["dtype"]}, {tuple(a["shape"])}]'
    def at(slot, pos):
        shape = abi[slot]['shape']
        coords = [(pos // math.prod(shape[j+1:])) % dim for j, dim in enumerate(shape)]
        return f'arg{slot}[' + ', '.join(map(str, coords)) + ']'
    owner_shape = tuple(abi[out]['shape'])
    owner_coords = tuple(f'owner{axis}' for axis in range(len(owner_shape)))
    flat_terms = []
    for axis, dim in enumerate(owner_shape):
        suffix = math.prod(owner_shape[axis + 1:])
        flat_terms.append(f'owner{axis} * {suffix}' if suffix != 1 else f'owner{axis}')
    flat_owner = '(' + ' + '.join(flat_terms) + ')' if len(flat_terms) > 1 else flat_terms[0]
    lines = ['import intentdsl as I', '', '@I.kernel(fast_math=False, denormal_fp_math="ieee")',
             'def lifted(' + ', '.join(annotation(i,a) for i,a in enumerate(abi)) + '):',
             *parallel_headers(f'arg{out}', owner_coords)]
    by_slot = {}
    for (slot, address), value in e['writes']:
        by_slot.setdefault(slot, {})[address] = value
    for slot, items in sorted(by_slot.items()):
        cache = {}
        def expression(index):
            if index in cache: return cache[index]
            v = e['nodes'][index]; op = v[0]
            args = [expression(x) for x in dependencies(v)]
            if op == 'read':
                # Capture proved all mutable leaves to be exactly this root's
                # target address; remap those leaves to the logical owner.
                if abi[v[1]]['mode'] != 'input':
                    target_shape = tuple(abi[v[1]]['shape'])
                    target_coords = [flat_owner] if len(target_shape) == 1 else list(owner_coords)
                    text = f'arg{slot}[' + ', '.join(target_coords) + ']'
                else:
                    text = at(v[1], v[2])
            elif op == 'scalar_equal': text = f'(arg{v[1]} == I.cast({v[2]}, I.i32))'
            elif op == 'literal': text = f'I.f32({v[1]!r})'
            elif op == 'int_literal': text = f'I.cast({v[1]}, I.i32)'
            elif op == 'infinity': text = 'I.inf'
            elif op in {'binary', 'compare'}: text = f'({args[0]} {v[1]} {args[1]})'
            elif op == 'select': text = f'({args[1]} if {args[0]} else {args[2]})'
            elif op == 'fma': text = 'I.fma(' + ', '.join(args) + ')'
            elif op == 'math2': text = f'I.{v[1]}({args[0]}, {args[1]})'
            elif op == 'neg': text = f'(-{args[0]})'
            else: text = f'I.{v[1]}({args[0]})'
            require(len(text) <= 262144, 'private member expression expansion exceeds budget')
            cache[index] = text
            return text
        # Fill holes only for InOut views. Out coverage was checked over the
        # entire launch by the interpreter. Each conditional expression reads
        # only its chosen member, not all other concurrently updated members.
        alternatives = []
        for address in range(math.prod(abi[slot]['shape'])):
            if address in items: text = expression(items[address])
            else:
                require(abi[slot]['mode'] == 'inout', 'Out member has no source store')
                target_coords = [flat_owner] if len(abi[slot]['shape']) == 1 else list(owner_coords)
                text = f'arg{slot}[' + ', '.join(target_coords) + ']'
            alternatives.append((address + 1, text))
        selected = select_ranges(flat_owner, alternatives)
        target_shape = tuple(abi[slot]['shape'])
        if len(target_shape) == 1:
            target_index = flat_owner
            target_guard = (f'if {flat_owner} < arg{slot}.dim(0):'
                            if math.prod(target_shape) < math.prod(owner_shape) else None)
            target_store = f'arg{slot}[{target_index}]'
        else:
            target_coords = list(owner_coords)
            target_guard = None
            target_store = f'arg{slot}[' + ', '.join(target_coords) + ']'
        if target_guard is not None:
            require(abi[slot]['mode'] == 'inout', 'guarded shorter target must be InOut')
            lines.extend([f'        {target_guard}', f'            {target_store} = {selected}'])
        else:
            lines.append(f'        {target_store} = {selected}')
    if not e['writes']: lines.append('        pass')
    # Statements below the parallel headers were built at rank-one depth.
    # Shift the entire member body to the actual output-domain depth.
    start = 4 + len(owner_coords)
    extra = '    ' * (len(owner_coords) - 1)
    lines[start:] = [extra + line for line in lines[start:]]
    return '\n'.join(lines) + '\n'


def emit_ssa(program):
    """Topological member-local emission avoids deep nested expression trees.

    Capture proved every reachable mutable read equals its root target. With
    one target view we can evaluate the DAG using the current logical owner,
    then select the source-address root without speculative cross-owner reads.
    All read-only leaves were bounds checked over the complete source domain.
    """
    abi=program['parameters']; e=program['expression']; out=program['store']
    shape=tuple(abi[out]['shape']); coords=tuple(f'owner{j}' for j in range(len(shape)))
    flat='('+' + '.join(f'{v} * {math.prod(shape[j+1:])}' for j,v in enumerate(coords))+')'
    def annotation(i,a):
        if a.get('kind')=='scalar': return f'arg{i}: I.{a["dtype"]}'
        mode={'input':'In','output':'Out','inout':'InOut'}[a['mode']]
        return f'arg{i}: I.{mode}[I.{a["dtype"]}, {tuple(a["shape"])}]'
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',
           'def lifted('+', '.join(annotation(i,a) for i,a in enumerate(abi))+'):',
           *parallel_headers(f'arg{out}',coords)]
    indent='    '*(len(coords)+1)
    pending=[root for target,root in e['writes']]; reachable=set()
    while pending:
        index=pending.pop()
        if index in reachable: continue
        reachable.add(index); pending.extend(dependencies(e['nodes'][index]))
    for index in sorted(reachable):
        v=e['nodes'][index]; op=v[0]; args=[f'v{x}' for x in dependencies(v)]
        if op=='read':
            slot,address=v[1:]
            if abi[slot]['mode']!='input': subs=list(coords)
            else:
                dims=abi[slot]['shape']
                subs=[str((address//math.prod(dims[j+1:]))%d) for j,d in enumerate(dims)]
            text=f'arg{slot}['+', '.join(subs)+']'
        elif op=='literal': text=f'I.f32({v[1]!r})'
        elif op=='int_literal': text=f'I.cast({v[1]}, I.i32)'
        elif op=='scalar_equal': text=f'(arg{v[1]} == I.cast({v[2]}, I.i32))'
        elif op=='infinity': text='I.inf'
        elif op in {'binary','compare'}: text=f'({args[0]} {v[1]} {args[1]})'
        elif op=='select': text=f'({args[1]} if {args[0]} else {args[2]})'
        elif op=='fma': text='I.fma('+', '.join(args)+')'
        elif op=='math2': text=f'I.{v[1]}({args[0]}, {args[1]})'
        elif op=='neg': text=f'(-{args[0]})'
        else: text=f'I.{v[1]}({args[0]})'
        lines.append(indent+f'v{index} = {text}')
    items={address:root for (slot,address),root in e['writes']}
    target=f'arg{out}['+', '.join(coords)+']'
    alternatives=[]
    for address in range(math.prod(shape)):
        if address in items: text=f'v{items[address]}'
        else:
            require(abi[out]['mode']=='inout','unwritten Out member')
            text=target
        alternatives.append((address+1,text))
    lines.append(indent+target+' = '+select_ranges(flat,alternatives))
    return '\n'.join(lines)+'\n'
