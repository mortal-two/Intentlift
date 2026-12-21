"""Execute the formal row-oriented i32 indexed atomics independently."""
import ast
from dataclasses import dataclass

from ..core.dsl_output import view_dimension
from ..core.errors import LiftError
from .errors import require
from .math_ops import call_location


OPERATIONS = {
    'atomic_add': (3, 'atomicAdd', 'lift_atomic_add'),
    'atomic_exchange': (3, 'atomicExch', 'lift_atomic_exchange'),
    'atomic_cas': (4, 'atomicCAS', 'lift_atomic_cas'),
}

RMW_OPERATIONS = {
    'add': OPERATIONS['atomic_add'],
    'exchange': OPERATIONS['atomic_exchange'],
    'max': (3, 'atomicMax', 'lift_atomic_max'),
    'min': (3, 'atomicMin', 'lift_atomic_min'),
    'and': (3, 'atomicAnd', 'lift_atomic_and'),
    'or': (3, 'atomicOr', 'lift_atomic_or'),
    'xor': (3, 'atomicXor', 'lift_atomic_xor'),
}

HOST_ATOMICS = """\
static inline int lift_atomic_add(int *ptr, int value) {
    return __atomic_fetch_add(ptr, value, __ATOMIC_RELAXED);
}
static inline int lift_atomic_exchange(int *ptr, int value) {
    return __atomic_exchange_n(ptr, value, __ATOMIC_RELAXED);
}
static inline int lift_atomic_cas(int *ptr, int expected, int value) {
    __atomic_compare_exchange_n(ptr, &expected, value, false, __ATOMIC_RELAXED, __ATOMIC_RELAXED);
    return expected;
}
static inline int lift_atomic_max(int *ptr, int value) {
    int old = __atomic_load_n(ptr, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(ptr, &old, old < value ? value : old,
                                       false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
static inline int lift_atomic_min(int *ptr, int value) {
    int old = __atomic_load_n(ptr, __ATOMIC_RELAXED);
    while (!__atomic_compare_exchange_n(ptr, &old, old > value ? value : old,
                                       false, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
    return old;
}
static inline int lift_atomic_and(int *ptr, int value) { return __atomic_fetch_and(ptr, value, __ATOMIC_RELAXED); }
static inline int lift_atomic_or(int *ptr, int value) { return __atomic_fetch_or(ptr, value, __ATOMIC_RELAXED); }
static inline int lift_atomic_xor(int *ptr, int value) { return __atomic_fetch_xor(ptr, value, __ATOMIC_RELAXED); }
"""


def atomic_name(node, namespace):
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == namespace
            and (node.func.attr in {'atomic_rmw', 'atomic_update'} or node.func.attr in OPERATIONS)):
        return node.func.attr
    return None


@dataclass(frozen=True)
class Member:
    code: str
    row: bool
    bounds: tuple | None = None


class IndexedAtomics:
    def __init__(self, function, namespace, views, cpu):
        self.namespace = namespace
        self.views = views
        self.cpu = cpu
        self.locals = {}
        self.atomic_targets = set()
        self.outputs = set()
        self.lines = []
        self.start(function)

    def start(self, function):
        require(len(function.body) == 1, 'atomics require one parallel row domain', 'bench_unsupported')
        loop = function.body[0]
        require(isinstance(loop, ast.For) and isinstance(loop.target, ast.Name) and self.call(loop.iter, 'parallel', 1)
                and not loop.orelse, 'atomics require one parallel row domain', 'bench_unsupported')
        reference = view_dimension(loop.iter.args[0])
        require(reference is not None and reference[0] in self.views and reference[1] == 0,
                'atomic row owner must be a rank-two view', 'bench_unsupported')
        self.owner = reference[0]
        self.row_name = loop.target.id
        self.shape = self.views[self.owner]['shape']
        require(len(self.shape) == 2 and self.shape[0] * self.shape[1] < (1 << 31)
                and self.row_name not in {*self.views, self.namespace}
                and all(p['dtype'] == 'i32' for p in self.views.values()),
                'atomic executor requires bounded i32 views and a rank-two owner', 'bench_unsupported')
        for stmt in loop.body:
            if isinstance(stmt, ast.Expr) and atomic_name(stmt.value, self.namespace):
                self.atomic(stmt.value)
                continue
            require(isinstance(stmt, ast.Assign) and len(stmt.targets) == 1,
                    'unsupported indexed atomic statement', 'bench_unsupported', line=stmt.lineno)
            target = stmt.targets[0]
            value = (self.atomic(stmt.value) if atomic_name(stmt.value, self.namespace)
                     else self.member(stmt.value))
            if isinstance(target, ast.Name):
                require(target.id not in {*self.views, self.namespace, self.row_name},
                        'invalid atomic row local', 'generated_program_invalid', line=stmt.lineno)
                local = f'v{len(self.lines)}'
                self.lines.append(f'int {local} = {value.code};')
                self.locals[target.id] = Member(local, value.row, value.bounds)
            else:
                view = self.row_view(target, 'output')
                require(value.row and view['position'] not in self.outputs,
                        'atomic row output must receive exactly one row value', 'generated_program_invalid')
                self.outputs.add(view['position'])
                self.lines.append(f'p{view["position"]}[linear] = {value.code};')

    def call(self, node, name, argc):
        from .dsl import attr
        return (isinstance(node, ast.Call) and attr(node.func, self.namespace, name)
                and len(node.args) == argc and not node.keywords)

    def row_view(self, node, mode):
        require(isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id in self.views and isinstance(node.slice, ast.Tuple)
                and len(node.slice.elts) == 2, 'expected an entire atomic row', 'bench_unsupported')
        row, members = node.slice.elts
        view = self.views[node.value.id]
        require(isinstance(row, ast.Name) and row.id == self.row_name and isinstance(members, ast.Slice)
                and members.lower is members.upper is members.step is None
                and view['mode'] == mode and view['shape'] == self.shape,
                'atomic row access must follow the owner and view direction', 'generated_program_invalid')
        return view

    def member(self, node):
        from .dsl import attr

        if isinstance(node, ast.Name) and node.id in self.locals:
            return self.locals[node.id]
        if isinstance(node, ast.Subscript):
            view = self.row_view(node, 'input')
            return Member(f'p{view["position"]}[linear]', True, view.get('input_range'))
        if self.call(node, 'column_index', 2):
            owner, row = node.args
            require(isinstance(owner, ast.Name) and owner.id == self.owner
                    and isinstance(row, ast.Name) and row.id == self.row_name,
                    'column_index must use the atomic row owner', 'generated_program_invalid')
            return Member('column', True, (0, self.shape[1] - 1))
        if self.call(node, 'cast', 2) and attr(node.args[1], self.namespace, 'i32'):
            literal = node.args[0]
            negative = isinstance(literal, ast.UnaryOp) and isinstance(literal.op, ast.USub)
            operand = literal.operand if negative else literal
            if isinstance(operand, ast.Constant) and type(operand.value) is int:
                value = -operand.value if negative else operand.value
                require(-(1 << 31) <= value < (1 << 31), 'atomic i32 literal out of range', 'generated_program_invalid')
                return Member(f'int({value})', False, (value, value))
        raise LiftError('bench_unsupported', 'unsupported atomic row operand', line=node.lineno,
                        expression=ast.unparse(node)[:120])

    def atomic(self, node):
        name = atomic_name(node, self.namespace)
        location = call_location(node)
        flags = {kw.arg: kw.value.value for kw in node.keywords if isinstance(kw.value, ast.Constant)}
        rmw = name == 'atomic_rmw'
        if rmw:
            kind = flags.pop('kind', None)
            require(isinstance(kind, str) and kind in RMW_OPERATIONS,
                    'unsupported atomic RMW kind', 'generated_program_invalid', **location)
            arity, cuda_op, host_op = RMW_OPERATIONS[kind]
        elif name == 'atomic_update':
            arity = 3
        else:
            arity, cuda_op, host_op = OPERATIONS[name]
        require(len(node.keywords) == 2 + rmw and flags.keys() == {'order', 'in_bounds'}
                and flags['order'] == 'relaxed' and flags['in_bounds'] is True,
                'atomic calls require order="relaxed" and in_bounds=True', 'generated_program_invalid', **location)
        require(len(node.args) == arity and isinstance(node.args[0], ast.Name)
                and node.args[0].id in self.views, 'invalid indexed atomic arguments', 'generated_program_invalid', **location)
        view = self.views[node.args[0].id]
        slot = view['position']
        require(view['mode'] == 'inout' and len(view['shape']) == 1,
                'indexed atomics require a rank-one i32 InOut view', 'generated_program_invalid', **location)
        require(slot not in self.atomic_targets or self.shape[1] == 1,
                'multiple atomic operations on one view require a single member per row', 'bench_unsupported', **location)
        key = self.member(node.args[1])
        require(key.row and key.bounds is not None and 0 <= key.bounds[0] <= key.bounds[1] < view['shape'][0],
                'atomic key must have a proven in-bounds i32 row range', 'bench_unsupported', **location)
        self.atomic_targets.add(slot)
        address = f'&p{slot}[{key.code}]'
        if name == 'atomic_update':
            return self.update(node.args[2], address)
        operands = [self.member(arg) for arg in node.args[2:]]
        require(all(not value.row for value in operands), 'atomic update values must be scalar i32',
                'generated_program_invalid', **location)
        op = host_op if self.cpu else cuda_op
        result = f'v{len(self.lines)}'
        arguments = ', '.join([address, *(value.code for value in operands)])
        self.lines.append(f'int {result} = {op}({arguments});')
        return Member(result, True)

    def update(self, transform, address):
        from .ordered import OrderedKernel

        require(isinstance(transform, ast.Lambda) and len(transform.args.args) == 1
                and not (transform.args.posonlyargs or transform.args.kwonlyargs or transform.args.defaults
                         or transform.args.vararg or transform.args.kwarg),
                'atomic update requires one old-value argument', 'generated_program_invalid',
                line=transform.lineno)
        old_arg = transform.args.args[0].arg
        result = f'v{len(self.lines)}'
        expected = f'{result}_expected'
        evaluator = OrderedKernel(self.namespace, None, {}, cpu=self.cpu)
        evaluator.values[old_arg] = (expected, 'i32', None)
        self.check_replacement(transform.body, old_arg)
        replacement, dtype = evaluator.expression(transform.body)
        require(dtype == 'i32', 'atomic replacement must be i32', 'generated_program_invalid',
                line=transform.lineno)
        cas = 'lift_atomic_cas' if self.cpu else 'atomicCAS'
        self.lines.extend([
            f'int {result} = 0;', f'int {expected};', 'do {',
            f'    {expected} = {result};',
            f'    {result} = {cas}({address}, {expected}, {replacement});',
            f'}} while ({result} != {expected});',
        ])
        return Member(result, True)

    def check_replacement(self, node, old_arg):
        if isinstance(node, ast.Call):
            require(self.call(node, 'cast', 2) and not self.member(node).row,
                    'atomic update constants must use I.cast(literal, I.i32)',
                    'generated_program_invalid', **call_location(node))
            return
        if isinstance(node, ast.Name) and node.id == old_arg:
            return
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return
        if isinstance(node, ast.IfExp):
            children = (node.test, node.body, node.orelse)
        elif isinstance(node, ast.Compare) and len(node.ops) == 1:
            children = (node.left, node.comparators[0])
        elif isinstance(node, ast.BinOp) and isinstance(
                node.op, (ast.Add, ast.Sub, ast.Mult, ast.BitAnd, ast.BitOr, ast.BitXor)):
            children = (node.left, node.right)
        else:
            raise LiftError('generated_program_invalid', 'atomic replacement must be pure i32 or boolean',
                            line=node.lineno, column=node.col_offset + 1)
        for child in children:
            self.check_replacement(child, old_arg)

    def lower(self):
        require(self.outputs | self.atomic_targets == {p['position'] for p in self.views.values() if p['mode'] != 'input'},
                'atomic program must update all observable views', 'generated_program_invalid')
        size = self.shape[0] * self.shape[1]
        params = ', '.join(f'int *p{view["position"]}' for view in self.views.values())
        body = '\n'.join(f'        {line}' for line in [f'int column = linear % {self.shape[1]};', *self.lines])
        if self.cpu:
            return (HOST_ATOMICS + f'extern "C" void execute({params}) {{\n'
                    f'    for (int linear = 0; linear < {size}; ++linear) {{\n{body}\n    }}\n}}\n')
        native = (f'extern "C" __global__ void execute({params}) {{\n'
                  f'    int linear = blockIdx.x * blockDim.x + threadIdx.x;\n'
                  f'    if (linear < {size}) {{\n{body}\n    }}\n}}\n')
        return native, ((size + 127) // 128, 1, 1), (128, 1, 1)
