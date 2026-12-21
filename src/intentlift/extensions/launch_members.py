"""Typed straight-line launch expressions with full-grid ownership proof."""
from .simt_members import Interpreter, need, ty
from ._cuda_ast import children, qual_type, walk, unwrap
from ._dsl_emit import parallel_headers, select_ranges


class Proof(Interpreter):
    def __init__(self, *args):
        super().__init__(*args)
        self.owners = {}

    def val(self, x, lane):
        v = super().val(x, lane)
        if ty(x) in {'int', 'unsigned int'}:
            need(type(v) is int and -(1 << 31) <= v < (1 << 31),
                 'launch expression outside exact i32 representation')
            if x.get('kind') == 'BinaryOperator':
                a, b = (self.val(z, lane) for z in children(x))
                op = x.get('opcode')
                need(op in {'+', '-', '*'}, 'unsupported launch arithmetic', opcode=op)
                raw = {'+': lambda: a+b, '-': lambda: a-b, '*': lambda: a*b}[op]()
                need(raw == v, 'launch arithmetic requires unsigned wrapping')
        return v

    def store(self, x, lane, v):
        kind, p = self.loc(x, lane)
        super().store(x, lane, v)
        if kind == 'memory' and type(p.slot) is int:
            self.owners[p.slot, p.offset] = self.bx * self.c['block'][0] + lane


def capture(parsed, context, registry):
    from . import _launch_copy
    result = registry.run_component(_launch_copy.capture, parsed, context, registry, optional=True)
    if result is not None: return result
    c = parsed['contract']; abi = c['parameters']; fn = parsed['function']
    ps = [p for p in children(fn) if p.get('kind') == 'ParmVarDecl']
    if len(abi) != 1 or len(ps) != 1: return None
    a, p = abi[0], ps[0]
    if (a['dtype'] != 'i32' or a['mode'] != 'output' or ty(p) != 'int *'
            or qual_type(p).startswith('const ') or p.get('name') != a['name']
            or len(a['shape']) != 1 or type(a['shape'][0]) is not int or a['shape'][0] <= 0): return None
    if (c['shared_mem'] != 0 or c['grid'][1:] != [1, 1] or c['block'][1:] != [1, 1]
            or not all(type(d) is int and d > 0 for d in c['grid'] + c['block'])
            or c['block'][0] > 1024 or c['grid'][0] * c['block'][0] > 4096): return None
    body = next((p for p in children(fn) if p.get('kind') == 'CompoundStmt'), None)
    ss = children(body) if body else []
    if not ss or any(s.get('kind') != 'DeclStmt' for s in ss[:-1]): return None
    store = ss[-1]
    if store.get('kind') != 'BinaryOperator' or store.get('opcode') != '=': return None
    dest, rhs = children(store)
    if dest.get('kind') != 'ArraySubscriptExpr' or qual_type(rhs) != 'int': return None
    base = unwrap(children(dest)[0])
    if base.get('kind') != 'DeclRefExpr' or base.get('referencedDecl', {}).get('id') != p['id']: return None
    for s in ss[:-1]:
        ds = children(s)
        if len(ds) != 1: return None
        d = ds[0]
        if (d.get('kind') != 'VarDecl' or ty(d) not in {'int', 'unsigned int'}
                or d.get('storageClass') or len(children(d)) != 1): return None
    it = Proof(parsed, abi, ps)
    for bx in range(c['grid'][0]):
        it.bx = bx; it.env = [{} for _ in range(c['block'][0])]
        it.statement(body, list(range(c['block'][0])))
    n = a['shape'][0]
    need(sorted(off for slot, off in it.writes) == list(range(n)),
         'launch stores must cover every output member exactly once')
    owners = [it.owners[0, i] for i in range(n)]
    local = {}; lines = []
    def expr(x):
        k = x.get('kind'); cs = children(x); t = ty(x)
        need(t in {'int', 'unsigned int'}, 'unsupported launch expression type', dtype=t)
        if k in {'ParenExpr', 'ImplicitCastExpr', 'CStyleCastExpr', 'CXXStaticCastExpr'}:
            need(len(cs) == 1, 'launch wrapper arity')
            ck = x.get('castKind')
            need(k == 'ParenExpr' or ck in {'NoOp', 'LValueToRValue', 'IntegralCast'},
                 'unsupported launch conversion', cast_kind=ck)
            value = expr(cs[0])
            return f'I.cast({value}, I.i32)' if ck == 'IntegralCast' else value
        if k == 'IntegerLiteral': return f"I.i32({int(x['value'])})"
        if k == 'DeclRefExpr':
            key = x['referencedDecl']['id']
            need(key in local, 'unbound launch local')
            return local[key]
        if k == 'PseudoObjectExpr':
            refs = {(z.get('referencedDecl', {}).get('name'), qual_type(z)) for z in walk(x) if z.get('kind') == 'DeclRefExpr'}
            members = {z.get('name') for z in walk(x) if z.get('kind') == 'MemberExpr'}
            need(len(refs) == len(members) == 1, 'ambiguous launch builtin')
            name, dt = next(iter(refs)); axis = next(iter(members))
            need(dt == 'const __cuda_builtin_' + name + '_t' and axis in {'__fetch_builtin_x', '__fetch_builtin_y', '__fetch_builtin_z'}, 'unbound launch builtin')
            ax = 'xyz'.index(axis[-1]); b = c['block'][0]
            if name == 'threadIdx': text = 'launch_lane' if ax == 0 else '0'
            elif name == 'blockIdx': text = 'launch_block' if ax == 0 else '0'
            else:
                need(name in {'blockDim', 'gridDim'}, 'unknown launch builtin')
                text = str(c['block' if name == 'blockDim' else 'grid'][ax])
            return f'I.cast({text}, I.i32)'
        need(k == 'BinaryOperator' and x.get('opcode') in {'+', '-', '*'} and len(cs) == 2,
             'unsupported launch value node', node_kind=k)
        need(all(ty(z) == t for z in cs), 'launch binary operand type mismatch')
        return f'({expr(cs[0])} {x["opcode"]} {expr(cs[1])})'
    for i, s in enumerate(ss[:-1]):
        d = children(s)[0]; value = expr(children(d)[0])
        name = f'local{i}'; local[d['id']] = name
        lines.append(f'        {name} = {value}')
    value = expr(rhs)
    return {'parameters': abi, 'shape': tuple(a['shape']), 'store': 0,
            'expression': {'op': 'launch_members', 'owners': owners, 'block_width': c['block'][0], 'lines': lines, 'value': value}}


def emit(program, context, registry):
    a = program['parameters'][0]; e = program['expression']; owners = e['owners']
    text = 'member' if owners == list(range(len(owners))) else select_ranges('member', ((i+1, str(v)) for i, v in enumerate(owners)))
    lines = ['import intentdsl as I', '', '@I.kernel(fast_math=False, denormal_fp_math="ieee")',
             f"def lifted(arg0: I.Out[I.i32, {tuple(a['shape'])}]):",
             *parallel_headers('arg0', ('member',)), f'        owner = {text}',
             f"        launch_block = owner // {e['block_width']}",
             f"        launch_lane = owner % {e['block_width']}",
             *e['lines'], f"        arg0[member] = {e['value']}"]
    return '\n'.join(lines) + '\n'


def register(registry):
    registry.stage('cuda.launch_members', 'cuda_ast', 'pointwise', capture)
    registry.stage('intentdsl.launch_members', 'pointwise', 'intentdsl_source', emit)
