"""Execute the formal row-oriented indexed atomics independently.

The public contract currently permits ``atomic_add`` for both i32 and f32.
The other indexed atomic operations remain i32-only until their public DSL
contracts are expanded separately.
"""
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
#include <stdint.h>
static inline int lift_atomic_add(int *ptr, int value) {
    return __atomic_fetch_add(ptr, value, __ATOMIC_RELAXED);
}
static inline float lift_atomic_add_f32(float *ptr, float value) {
    union { uint32_t bits; float value; } expected, desired;
    expected.bits = __atomic_load_n(reinterpret_cast<uint32_t *>(ptr), __ATOMIC_RELAXED);
    for (;;) {
        desired.value = expected.value + value;
        uint32_t expected_bits = expected.bits;
        if (__atomic_compare_exchange_n(reinterpret_cast<uint32_t *>(ptr), &expected_bits,
                                        desired.bits, false,
                                        __ATOMIC_RELAXED, __ATOMIC_RELAXED))
            return expected.value;
        expected.bits = expected_bits;
    }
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


def private_atomic_name(node, namespace):
    """Recognize backend lowering spellings without treating them as DSL APIs."""
    if (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name) and node.func.value.id == namespace
            and node.func.attr.endswith('_at')):
        return node.func.attr
    return None


@dataclass(frozen=True)
class Member:
    code: str
    row: bool
    bounds: tuple | None = None
    dtype: str | None = None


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
        # A composed CUDA effect program may publish independent views in
        # separate row-domain loops. They share one logical launch domain and
        # can be lowered into one ordered member loop without losing the
        # source statement order.
        loops = [node for node in function.body
                 if isinstance(node, ast.For) and isinstance(node.target, ast.Name)
                 and self.call(node.iter, 'parallel', 1) and not node.orelse]
        require(loops and len(loops) == len(function.body),
                'atomics require one or more parallel row domains', 'bench_unsupported')
        references = [view_dimension(loop.iter.args[0]) for loop in loops]
        require(all(ref is not None and ref[0] in self.views and ref[1] == 0 for ref in references),
                'atomic row owner must be a rank-two view', 'bench_unsupported')
        self.owner = references[0][0]
        self.shape = self.views[self.owner]['shape']
        pointer_views = [view for view in self.views.values() if view.get('kind') == 'pointer']
        require(len(self.shape) >= 2 and __import__('math').prod(self.shape) < (1 << 31)
                and all(self.views[ref[0]]['shape'] == self.shape for ref in references)
                and all(loop.target.id not in {*self.views, self.namespace} for loop in loops)
                and all(p.get('dtype') in {'i32', 'f32'} for p in pointer_views),
                'atomic executor requires bounded i32/f32 views and a shared rank-two-or-higher owner',
                'bench_unsupported')
        for loop in loops:
            self.row_name = loop.target.id
            self.process_statements(loop.body)

    def process_statements(self, statements):
        for stmt in statements:
            private_call = None
            if isinstance(stmt, ast.Expr):
                private_call = private_atomic_name(stmt.value, self.namespace)
            elif isinstance(stmt, ast.Assign) and len(stmt.targets) == 1:
                private_call = private_atomic_name(stmt.value, self.namespace)
            if private_call:
                raise LiftError(
                    'dsl_expression_obstacle',
                    f'backend-specific {private_call} is not a public IntentDSL primitive',
                    line=stmt.lineno,
                )
            if isinstance(stmt, ast.If):
                require(not stmt.orelse or all(isinstance(node, (ast.Assign, ast.Expr)) for node in stmt.orelse),
                        'conditional atomic effects require simple branches', 'bench_unsupported', line=stmt.lineno)
                predicate = self.member(stmt.test)
                require(not predicate.row, 'conditional atomic predicate must be scalar',
                        'generated_program_invalid', line=stmt.lineno)
                self.lines.append(f'if ({predicate.code}) {{')
                self.process_statements(stmt.body)
                if stmt.orelse:
                    self.lines.append('} else {')
                    self.process_statements(stmt.orelse)
                self.lines.append('}')
                continue
            if isinstance(stmt, ast.Expr) and atomic_name(stmt.value, self.namespace):
                self.atomic(stmt.value)
                continue
            if isinstance(stmt, ast.AugAssign):
                view = self.row_view(stmt.target, 'input')
                value = self.member(stmt.value)
                require(not value.row and isinstance(stmt.op, (ast.Add, ast.Sub, ast.Mult)),
                        'unsupported indexed compound assignment', 'bench_unsupported', line=stmt.lineno)
                symbol = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*'}[type(stmt.op)]
                self.outputs.add(view['position'])
                self.lines.append(f'p{view["position"]}[linear] = p{view["position"]}[linear] {symbol} {value.code};')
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
                ctype = {'f32': 'float', 'i32': 'int'}.get(value.dtype, 'int')
                self.lines.append(f'{ctype} {local} = {value.code};')
                self.locals[target.id] = Member(local, value.row, value.bounds, value.dtype)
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
                and node.value.id in self.views and isinstance(node.slice, ast.Tuple),
                'expected an entire atomic owner row', 'bench_unsupported')
        indices = node.slice.elts
        view = self.views[node.value.id]
        require(len(indices) == len(view['shape']) and len(indices) >= 2,
                'atomic owner row rank differs from its view', 'generated_program_invalid')
        row, members = indices[0], indices[1:]
        require(isinstance(row, ast.Name) and row.id == self.row_name
                and all(isinstance(member, ast.Slice) and member.lower is member.upper is member.step is None
                        for member in members)
                and view['mode'] in ((mode, 'inout') if mode == 'input' else (mode,))
                and view['shape'] == self.shape,
                'atomic row access must follow the owner and view direction', 'generated_program_invalid')
        return view

    def member(self, node):
        from .dsl import attr

        if isinstance(node, ast.Name) and node.id in self.locals:
            return self.locals[node.id]
        if isinstance(node, ast.Name) and node.id in self.views and self.views[node.id].get('kind') == 'scalar':
            return Member(f'p{self.views[node.id]["position"]}', False,
                          dtype=self.views[node.id].get('dtype'))
        if isinstance(node, ast.Subscript):
            view = self.row_view(node, 'input')
            return Member(f'p{view["position"]}[linear]', True, view.get('input_range'))
        if self.call(node, 'column_index', 2):
            owner, row = node.args
            require(isinstance(owner, ast.Name) and owner.id == self.owner
                    and isinstance(row, ast.Name) and row.id == self.row_name,
                    'column_index must use the atomic row owner', 'generated_program_invalid')
            return Member('column', True, (0, __import__('math').prod(self.shape[1:]) - 1))
        if self.call(node, 'cast', 2) and attr(node.args[1], self.namespace, 'i32'):
            literal = node.args[0]
            negative = isinstance(literal, ast.UnaryOp) and isinstance(literal.op, ast.USub)
            operand = literal.operand if negative else literal
            if isinstance(operand, ast.Constant) and type(operand.value) is int:
                value = -operand.value if negative else operand.value
                require(-(1 << 31) <= value < (1 << 31), 'atomic i32 literal out of range', 'generated_program_invalid')
                return Member(f'int({value})', False, (value, value), 'i32')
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
        dtype = view.get('dtype')
        require(view['mode'] == 'inout' and len(view['shape']) == 1
                and dtype in {'i32', 'f32'},
                'formal IntentDSL indexed atomics require a rank-one i32 or f32 InOut view',
                'dsl_expression_obstacle' if dtype not in {'i32', 'f32'} else 'generated_program_invalid', **location)
        require(dtype == 'i32' or name == 'atomic_add',
                'formal IntentDSL exposes FP32 only for atomic_add',
                'dsl_expression_obstacle', **location)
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
        require(all(not value.row and value.code is not None and value.dtype == dtype for value in operands),
                f'atomic update values must be scalar {dtype}', 'generated_program_invalid', **location)
        op = host_op if self.cpu else cuda_op
        result = f'v{len(self.lines)}'
        arguments = ', '.join([address, *(value.code for value in operands)])
        ctype = 'float' if dtype == 'f32' else 'int'
        if dtype == 'f32' and name == 'atomic_add':
            op = 'lift_atomic_add_f32' if self.cpu else 'atomicAdd'
        self.lines.append(f'{ctype} {result} = {op}({arguments});')
        return Member(result, True, dtype=dtype)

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
        replacement, result_dtype = evaluator.expression(transform.body)
        require(result_dtype == 'i32', 'atomic replacement must be i32', 'generated_program_invalid', line=transform.lineno)
        cas = 'lift_atomic_cas' if self.cpu else 'atomicCAS'
        self.lines.extend([f'int {result} = 0;', f'int {expected};', 'do {',
            f'    {expected} = {result};',
            f'    {result} = {cas}({address}, {expected}, {replacement});',
            f'}} while ({result} != {expected});'])
        return Member(result, True)

    def check_replacement(self, node, old_arg):
        if isinstance(node, ast.Call):
            require(self.call(node, 'cast', 2) and not self.member(node).row,
                    'atomic update constants must use I.cast(literal, target dtype)',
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
        require(self.outputs | self.atomic_targets == {p['position'] for p in self.views.values()
                                                       if p.get('kind') == 'pointer' and p['mode'] != 'input'},
                'atomic program must update all observable views', 'generated_program_invalid')
        import math
        size = math.prod(self.shape)
        scalar_types = {'i32': 'int', 'u64': 'uint64_t', 'f32': 'float',
                        'i8': 'int8_t', 'u8': 'uint8_t', 'i64': 'int64_t'}
        params = ', '.join(
            f'{scalar_types.get(view["dtype"], "int")} *p{view["position"]}' if view.get('kind') == 'pointer'
            else f'{scalar_types[view["dtype"]]} p{view["position"]}'
            for view in sorted(self.views.values(), key=lambda value: value['position']))
        body = '\n'.join(f'        {line}' for line in [f'int column = linear % {self.shape[1]};', *self.lines])
        if self.cpu:
            return (HOST_ATOMICS + f'extern "C" void execute({params}) {{\n'
                    f'    for (int linear = 0; linear < {size}; ++linear) {{\n{body}\n    }}\n}}\n')
        native = (f'extern "C" __global__ void execute({params}) {{\n'
                  f'    int linear = blockIdx.x * blockDim.x + threadIdx.x;\n'
                  f'    if (linear < {size}) {{\n{body}\n    }}\n}}\n')
        return native, ((size + 127) // 128, 1, 1), (128, 1, 1)
