"""Full-launch checked row atomic effects and returned-old-value stores."""
import math
from ._cuda_ast import children, walk, unwrap, qual_type, callee, callee_declaration, index_values
from intentlift.core.errors import require


def capture(parsed, context, registry):
    fn, c = parsed['function'], parsed['contract']
    abi = c['parameters']
    ps = [p for p in children(fn) if p.get('kind') == 'ParmVarDecl']
    calls = [n for n in walk(fn) if n.get('kind') == 'CallExpr']
    if not any(z.get('kind') == 'DeclRefExpr' and z.get('referencedDecl', {}).get('name') in {'atomicAdd', 'atomicExch', 'atomicCAS', 'atomicMax', 'atomicMin', 'atomicAnd', 'atomicOr', 'atomicXor', 'atomicSub'} for n in calls for z in walk(n)):
        return registry.decline('No supported atomic effects')
    def need(ok, message):
        require(ok, message, 'capability_missing')
    need(len(ps) == len(abi) and bool(abi), 'atomic ABI count mismatch')
    bindings = {}
    for s, (p, a) in enumerate(zip(ps, abi)):
        need(a['name'] == p.get('name') and a['dtype'] == 'i32'
             and qual_type(p) in {'int *', 'const int *'}
             and a['mode'] in {'input', 'output', 'inout'}
             and (qual_type(p) != 'const int *' or a['mode'] == 'input')
             and len(a['shape']) in {1, 2} and all(type(d) is int and d > 0 for d in a['shape']),
             'atomic ABI requires positive i32 pointer views')
        bindings[p['id']] = s
    outs = [s for s,a in enumerate(abi) if a['mode'] == 'output']
    need(bool(outs) and all(len(abi[s]['shape']) == 2 for s in outs), 'atomic old values require rank-two owners')
    owner = outs[0]; shape = abi[owner]['shape']; total = math.prod(shape)
    need(all(abi[s]['shape'] == shape for s in outs), 'atomic old-value owner domains differ')
    need(c['grid'][1:] == c['block'][1:] == [1,1] and c['shared_mem'] == 0
         and all(type(d) is int and d > 0 for d in c['grid']+c['block'])
         and total == c['grid'][0]*c['block'][0] and total <= 4096,
         'atomic capture requires bounded complete one-dimensional launch')
    env = {}; expected = tuple(range(total))
    def concrete(n):
        # Materialize launch constants and bound automatic locals, then use the
        # common typed 32-bit index evaluator on each physical CUDA thread.
        result = []
        for lane in range(total):
            def subst(x):
                k = x.get('kind')
                if k == 'DeclRefExpr' and x.get('referencedDecl',{}).get('id') in env:
                    v = env[x['referencedDecl']['id']]
                    need(v[0] == 'index', 'data-dependent index is not concrete')
                    return {'kind':'IntegerLiteral','type':{'qualType':qual_type(x).removeprefix('const ')},'value':str(v[1][lane])}
                if k == 'PseudoObjectExpr':
                    refs = {(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind') == 'DeclRefExpr'}
                    members = {z.get('name') for z in walk(x) if z.get('kind') == 'MemberExpr'}
                    need(len(refs) == len(members) == 1, 'ambiguous atomic launch builtin')
                    name, ty = next(iter(refs)); axis = next(iter(members))
                    need(name in {'threadIdx','blockIdx','blockDim','gridDim'} and ty == 'const __cuda_builtin_'+name+'_t'
                         and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'}, 'unbound atomic launch builtin')
                    values = {'threadIdx':(lane%c['block'][0],0,0), 'blockIdx':(lane//c['block'][0],0,0), 'blockDim':c['block'], 'gridDim':c['grid']}
                    return {'kind':'IntegerLiteral','type':{'qualType':'unsigned int'},'value':str(values[name]['xyz'.index(axis[-1])])}
                y = dict(x)
                if 'inner' in x: y['inner'] = [subst(z) for z in children(x)]
                return y
            result.append(index_values(subst(n),1)[0])
        return tuple(result)
    def access(n):
        n = unwrap(n)
        need(n.get('kind') == 'ArraySubscriptExpr' and len(children(n)) == 2, 'atomic access requires direct subscript')
        b, idx = children(n); b = unwrap(b)
        need(b.get('kind') == 'DeclRefExpr' and b.get('referencedDecl',{}).get('id') in bindings, 'atomic access requires bound parameter')
        return bindings[b['referencedDecl']['id']], idx
    def key(n):
        n = unwrap(n)
        if n.get('kind') == 'DeclRefExpr' and n.get('referencedDecl',{}).get('id') in env:
            v = env[n['referencedDecl']['id']]
            need(v[0] == 'key', 'atomic key local is not an immutable input read')
            return v[1]
        s, idx = access(n)
        need(abi[s]['mode'] == 'input' and abi[s]['shape'] == shape and concrete(idx) == expected, 'atomic key read must preserve complete owner coordinates')
        return s
    def scalar(n):
        n = unwrap(n); sign = 1
        if n.get('kind') == 'UnaryOperator' and n.get('opcode') in {'+','-'}:
            sign = -1 if n['opcode'] == '-' else 1; n = unwrap(children(n)[0])
        need(n.get('kind') == 'IntegerLiteral' and qual_type(n) == 'int', 'atomic scalar update requires an i32 constant')
        v = sign*int(n['value']); need(-(1<<31) <= v < (1<<31), 'atomic constant outside i32')
        return v
    effects = []; targets = set(); written = set()
    body = next(n for n in children(fn) if n.get('kind') == 'CompoundStmt')
    for stmt in children(body):
        if stmt.get('kind') == 'DeclStmt':
            for d in children(stmt):
                init = children(d)
                need(d.get('kind') == 'VarDecl' and not d.get('storageClass') and len(init) == 1
                     and qual_type(d) in {'int','const int','unsigned int','const unsigned int'}, 'unsupported automatic atomic local')
                n = unwrap(init[0])
                if n.get('kind') == 'ArraySubscriptExpr': env[d['id']] = ('key',key(n))
                else: env[d['id']] = ('index',concrete(init[0]))
            continue
        dest = None
        if stmt.get('kind') == 'BinaryOperator' and stmt.get('opcode') == '=':
            lhs, call = children(stmt); dest, idx = access(lhs)
            need(abi[dest]['mode'] == 'output' and dest not in written and concrete(idx) == expected, 'atomic old-value store must cover independent owner domain once')
            written.add(dest)
        else: call = stmt
        ref, args = callee(unwrap(call)); d = callee_declaration(ref)
        ops = {'atomicAdd':('atomic_add',2), 'atomicExch':('atomic_exchange',2), 'atomicCAS':('atomic_cas',3),
               'atomicMax':('max',2), 'atomicMin':('min',2),
               'atomicAnd':('and',2), 'atomicOr':('or',2), 'atomicXor':('xor',2),
               'atomicSub':('sub',2)}
        need(d['name'] in ops, 'unsupported call in atomic member body')
        op, count = ops[d['name']]
        need(len(args) == count and qual_type(d) == 'int (int *'+', int'*(count-1)+')' and qual_type(call) == 'int', 'atomic overload signature mismatch')
        ptr = unwrap(args[0]); need(ptr.get('kind') == 'UnaryOperator' and ptr.get('opcode') == '&', 'atomic target requires address of subscript')
        target, idx = access(children(ptr)[0]); ks = key(idx)
        need(abi[target]['mode'] == 'inout' and len(abi[target]['shape']) == 1 and target not in targets, 'atomic target must be an independent rank-one InOut')
        r = abi[ks].get('input_range')
        need(isinstance(r, (list,tuple)) and len(r) == 2 and 0 <= r[0] <= r[1] < abi[target]['shape'][0], 'immutable key range does not prove atomic bounds')
        targets.add(target)
        values = [scalar(a) for a in args[1:]]
        if op == 'sub':
            # CUDA integer atomic subtraction is modulo 2**32, including INT_MIN.
            values[0] = ((-values[0] + (1 << 31)) % (1 << 32)) - (1 << 31)
            op = 'atomic_add'
        effects.append((op,target,ks,values,dest))
    need(written == set(outs) and targets == {s for s,a in enumerate(abi) if a['mode'] == 'inout'}, 'atomic body does not account for observable views')
    return {'parameters':abi,'shape':shape,'store':owner,'expression':{'op':'indexed_atomic_effects','effects':effects}}


def emit(program, context, registry):
    abi = program['parameters']; owner = program['store']
    modes = {'input':'In','output':'Out','inout':'InOut'}
    anns = ', '.join(f"arg{s}: I.{modes[a['mode']]}[I.i32, {tuple(a['shape'])}]" for s,a in enumerate(abi))
    lines = ['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',f'    for row in I.parallel(arg{owner}.dim(0)):']
    for op,target,ks,vals,dest in program['expression']['effects']:
        args = ', '.join([f'arg{target}',f'arg{ks}[row, :]']+[f'I.cast({v}, I.i32)' for v in vals])
        if op in {'max', 'min', 'and', 'or', 'xor'}:
            call = f'I.atomic_rmw({args}, kind="{op}", order="relaxed", in_bounds=True)'
        else:
            call = f'I.{op}({args}, order="relaxed", in_bounds=True)'
        lines.append('        '+(f'arg{dest}[row, :] = ' if dest is not None else '')+call)
    return '\n'.join(lines)+'\n'
