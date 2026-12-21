"""Independent address members for static single-participant atomic bodies."""
from ._cuda_ast import children, walk, qual_type, unwrap, callee, callee_declaration, index_values
from intentlift.core.errors import require


def capture(parsed, context, registry):
    fn, c = parsed['function'], parsed['contract']
    ps = [p for p in children(fn) if p.get('kind') == 'ParmVarDecl']
    abi = c['parameters']
    if len(ps) != 1 or len(abi) != 1:
        return registry.decline('static atomic members require one nonaliasing target view')
    a, p = abi[0], ps[0]
    if not (a['name'] == p.get('name') and a['dtype'] == 'i32' and a['mode'] == 'inout'
            and qual_type(p) == 'int *' and len(a['shape']) == 1
            and type(a['shape'][0]) is int and a['shape'][0] > 0
            and c['grid'] == c['block'] == [1,1,1] and c['shared_mem'] == 0):
        return registry.decline('static atomic members require an i32 InOut and a single physical participant')
    def need(ok, msg):
        require(ok, msg, 'capability_missing')
    env = {}
    def literal(v, ty):
        return {'kind':'IntegerLiteral','type':{'qualType':ty},'value':str(v)}
    def value(n):
        ty = qual_type(n)
        need(ty in {'int','unsigned int','const int','const unsigned int'}, 'static atomic operand must be 32-bit integer')
        ty = ty.removeprefix('const ')
        k = n.get('kind'); cs = children(n)
        if k == 'DeclRefExpr':
            ident = n.get('referencedDecl',{}).get('id')
            need(ident in env, 'atomic operand reads nonconstant storage')
            return env[ident]
        if k == 'PseudoObjectExpr':
            refs = {(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(n) if z.get('kind') == 'DeclRefExpr'}
            members = {z.get('name') for z in walk(n) if z.get('kind') == 'MemberExpr'}
            need(len(refs) == len(members) == 1, 'ambiguous launch builtin')
            name, typ = next(iter(refs)); axis = next(iter(members))
            need(name in {'threadIdx','blockIdx','blockDim','gridDim'} and typ == 'const __cuda_builtin_'+name+'_t'
                 and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'}, 'unbound launch builtin')
            return 1 if name in {'blockDim','gridDim'} else 0
        if k in {'ImplicitCastExpr','CStyleCastExpr','ParenExpr'}:
            need(len(cs) == 1 and (k == 'ParenExpr' or n.get('castKind') in {'NoOp','IntegralCast','LValueToRValue'}), 'unsupported static atomic conversion')
            v = value(cs[0]) % (1<<32)
            return v if ty == 'unsigned int' or v < (1<<31) else v-(1<<32)
        if k == 'UnaryOperator' and n.get('opcode') in {'+','-'}:
            v = value(cs[0]) * (-1 if n['opcode'] == '-' else 1)
            need(ty == 'unsigned int' or -(1<<31) <= v < (1<<31), 'signed static operand overflow')
            return v % (1<<32) if ty == 'unsigned int' else v
        copied = dict(n)
        if cs:
            need(k == 'BinaryOperator', 'unsupported static atomic expression')
            copied['inner'] = [literal(value(z), qual_type(z).removeprefix('const ')) for z in cs]
        return index_values(copied, 1)[0]
    ops = {'atomicAdd':2,'atomicSub':2,'atomicExch':2,'atomicMin':2,'atomicMax':2,
           'atomicCAS':3,'atomicInc':2,'atomicDec':2,'atomicAnd':2,'atomicOr':2,'atomicXor':2}
    groups = {}
    body = next(n for n in children(fn) if n.get('kind') == 'CompoundStmt')
    for stmt in children(body):
        if stmt.get('kind') == 'DeclStmt':
            for d in children(stmt):
                need(d.get('kind') == 'VarDecl' and not d.get('storageClass') and len(children(d)) == 1
                     and qual_type(d) in {'int','unsigned int','const int','const unsigned int'}, 'unsupported local in static atomic body')
                env[d['id']] = value(children(d)[0])
            continue
        # Only discarded-result calls are admitted: used old values must take
        # another capture path, never silently disappear.
        need(stmt.get('kind') == 'CallExpr', 'static atomic body contains non-discarded effect')
        ref, args = callee(stmt); d = callee_declaration(ref); name = d['name']
        need(name in ops and len(args) == ops[name], 'unsupported static atomic call')
        unsigned = name in {'atomicInc','atomicDec'}
        t = 'unsigned int' if unsigned else 'int'
        need(qual_type(d) == t+' ('+t+' *'+(', '+t)*(ops[name]-1)+')' and qual_type(stmt) == t,
             'static atomic overload mismatch')
        ptr = args[0]
        if unsigned:
            need(ptr.get('kind') == 'CStyleCastExpr' and ptr.get('castKind') == 'BitCast'
                 and qual_type(ptr) == 'unsigned int *' and len(children(ptr)) == 1
                 and qual_type(children(ptr)[0]) == 'int *', 'unsigned atomic requires same-width pointer reinterpretation')
            ptr = children(ptr)[0]
        ptr = unwrap(ptr)
        need(ptr.get('kind') == 'UnaryOperator' and ptr.get('opcode') == '&' and len(children(ptr)) == 1, 'atomic address must be direct subscript address')
        sub = unwrap(children(ptr)[0])
        need(sub.get('kind') == 'ArraySubscriptExpr' and len(children(sub)) == 2 and qual_type(sub) == 'int', 'atomic requires i32 element')
        base, idx = children(sub); base = unwrap(base)
        need(base.get('kind') == 'DeclRefExpr' and base.get('referencedDecl',{}).get('id') == p['id'], 'atomic target not bound to ABI')
        address = value(idx)
        need(0 <= address < a['shape'][0], 'static atomic target out of bounds')
        vals = [value(z) for z in args[1:]]
        vals = [((v+(1<<31)) % (1<<32))-(1<<31) for v in vals]
        groups.setdefault(address, []).append((name, vals))
    need(bool(groups), 'no static atomic effects')
    return {'parameters':abi,'shape':a['shape'],'store':0,'expression':{'op':'static_atomic_members','groups':sorted(groups.items())}}


def emit(program, context, registry):
    a = program['parameters'][0]
    lines = ['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',
             f"def lifted(arg0: I.InOut[I.i32, {tuple(a['shape'])}]):",
             '    for address in I.parallel(arg0.dim(0)):', '        value = arg0[address]']
    def const(v): return f'I.cast({v}, I.i32)'
    zero, one, bias = const(0), const(1), const(-2147483648)
    for address, updates in program['expression']['groups']:
        for name, vals in updates:
            v = const(vals[0])
            if name in {'atomicAdd','atomicSub','atomicAnd','atomicOr','atomicXor'}:
                sym = {'atomicAdd':'+','atomicSub':'-','atomicAnd':'&','atomicOr':'|','atomicXor':'^'}[name]
                expr = f'(value {sym} {v})'
            elif name == 'atomicExch': expr = v
            elif name in {'atomicMin','atomicMax'}:
                cmp = '<' if name == 'atomicMin' else '>'
                expr = f'({v} if {v} {cmp} value else value)'
            elif name == 'atomicCAS': expr = f'({const(vals[1])} if value == {v} else value)'
            elif name == 'atomicInc': expr = f'({zero} if (value ^ {bias}) >= ({v} ^ {bias}) else value + {one})'
            else:
                expr = f'({v} if value == {zero} else ({v} if (value ^ {bias}) > ({v} ^ {bias}) else value - {one}))'
            lines.append(f'        value = {expr} if address == {address} else value')
    lines.append('        arg0[address] = value')
    return '\n'.join(lines)+'\n'
