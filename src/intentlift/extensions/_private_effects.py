"""Finite independent-owner effect DAG capture and member-local emission."""
import math
from intentlift.core.errors import require
from . import bounded_f32
from ._dsl_emit import parallel_headers, select_ranges


def dependencies(v):
    op = v[0]
    if op in {'read', 'literal'}: return ()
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
    program = bounded_f32.capture_f32(parsed, context, registry, raw=True)
    if program is None: return None
    outputs = [i for i, a in enumerate(abi) if a['mode'] != 'input']
    require(all(len(abi[i]['shape']) == 1 for i in outputs),
            'private member emission requires rank-one targets')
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
    owner = max(outputs, key=lambda i: abi[i]['shape'][0])
    return dict(program, store=owner, shape=tuple(abi[owner]['shape']))


def emit(program, context, registry):
    abi = program['parameters']; e = program['expression']; out = program['store']
    def annotation(i, a):
        if a.get('kind') == 'scalar': return f'arg{i}: I.{a["dtype"]}'
        mode = {'input':'In', 'output':'Out', 'inout':'InOut'}[a['mode']]
        return f'arg{i}: I.{mode}[I.{a["dtype"]}, {tuple(a["shape"])}]'
    def at(slot, pos):
        shape = abi[slot]['shape']
        coords = [(pos // math.prod(shape[j+1:])) % dim for j, dim in enumerate(shape)]
        return f'arg{slot}[' + ', '.join(map(str, coords)) + ']'
    lines = ['import intentdsl as I', '', '@I.kernel(fast_math=False, denormal_fp_math="ieee")',
             'def lifted(' + ', '.join(annotation(i,a) for i,a in enumerate(abi)) + '):',
             *parallel_headers(f'arg{out}', ('owner',))]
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
                text = f'arg{slot}[owner]' if abi[v[1]]['mode'] != 'input' else at(v[1], v[2])
            elif op == 'literal': text = f'I.f32({v[1]!r})'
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
        for address in range(abi[slot]['shape'][0]):
            if address in items: text = expression(items[address])
            else:
                require(abi[slot]['mode'] == 'inout', 'Out member has no source store')
                text = f'arg{slot}[owner]'
            alternatives.append((address + 1, text))
        selected = select_ranges('owner', alternatives)
        if abi[slot]['shape'][0] < abi[out]['shape'][0]:
            require(abi[slot]['mode'] == 'inout', 'guarded shorter target must be InOut')
            lines.extend([f'        if owner < arg{slot}.dim(0):',
                          f'            arg{slot}[owner] = {selected}'])
        else:
            lines.append(f'        arg{slot}[owner] = {selected}')
    if not e['writes']: lines.append('        pass')
    return '\n'.join(lines) + '\n'
