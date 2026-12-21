"""Independent CUDA lowering for the scalar, ordered IntentDSL subset."""
import ast
import math

from ..core.dsl_output import dimension_expression, view_dimension
from ..core.errors import LiftError
from .errors import require
from .math_ops import MATH_OPERATIONS, call_location, check_math_call


TYPES = {'f16': '__half', 'bf16': '__nv_bfloat16', 'f32': 'float', 'f64': 'double',
         'i8': 'int8_t', 'u8': 'uint8_t', 'i16': 'int16_t', 'i32': 'int',
         'i64': 'int64_t', 'u64': 'uint64_t', 'index': 'int', 'bool': 'bool'}
UNSIGNED_TYPES = {'i32': 'unsigned', 'i64': 'uint64_t'}
BINARY = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/',
          ast.BitAnd: '&', ast.BitOr: '|', ast.BitXor: '^'}
NARROW_BINARY = {ast.Add: '__hadd', ast.Mult: '__hmul'}
INDEX_OPS = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.FloorDiv: '/', ast.Mod: '%'}
INDEX_MIN, INDEX_MAX = -(1 << 31), (1 << 31) - 1
COMPARE = {ast.Lt: '<', ast.LtE: '<=', ast.Gt: '>', ast.GtE: '>=', ast.Eq: '==', ast.NotEq: '!='}
FLOAT_CASTS = {('f16', 'f32'): '__half2float', ('f32', 'f16'): '__float2half_rn',
               ('bf16', 'f32'): '__bfloat162float', ('f32', 'bf16'): '__float2bfloat16_rn'}
NATIVE_CASTS = {('f32', 'f64'), ('f64', 'f32'), ('index', 'i32'), ('index', 'i64'),
                ('i32', 'i64'), ('i64', 'i32'),
                ('i8', 'i32'), ('u8', 'i32'), ('index', 'f32'), ('i32', 'f32'), ('i64', 'f32')}
CUDA_BITCASTS = {('f32', 'i32'): '__float_as_int', ('i32', 'f32'): '__int_as_float',
                 ('f64', 'i64'): '__double_as_longlong', ('i64', 'f64'): '__longlong_as_double'}
FLOAT_ARITHMETIC = {'f32', 'f64'}


class OrderedKernel:
    def __init__(self, namespace, function, views, *, cpu=False):
        self.namespace = namespace
        self.function = function
        self.views = views
        self.cpu = cpu
        self.coordinates = []
        self.values = {name: (f"p{p['position']}", p['dtype'], None)
                       for name, p in views.items() if p.get('kind') == 'scalar'}
        self.written = set()
        self.parallel_owners = ()
        self.parallel_owner_rank = 0
        self.inout_projections = {}
        self.partial_inout = set()
        self.lines = []
        self.indent = 1
        self.serial_depth = 0
        self.sequential_owner_rank = None
        self.counter = 0

    def op(self, node, name):
        return (isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name)
                and node.value.id == self.namespace and node.attr == name)

    def emit(self, text):
        self.lines.append('    ' * self.indent + text)

    def fresh(self):
        self.counter += 1
        return f'v{self.counter}'

    def dimension(self, node):
        reference = view_dimension(node)
        if reference is None:
            return None
        view, axis = reference
        if view not in self.views:
            return None
        shape = self.views[view]['shape']
        require(0 <= axis < len(shape), 'invalid ordered dimension', 'generated_program_invalid')
        return shape[axis]

    def parallel_bound(self, node):
        bound = self.dimension(node)
        if bound is not None:
            return bound
        axis = len(self.coordinates)
        output = next((name for name, view in self.views.items()
                       if view['mode'] != 'input' and axis < len(view['shape'])), None)
        if output is not None and isinstance(node, ast.Constant) and type(node.value) is int:
            raise LiftError('bench_unsupported', 'parallel bound must be a static view dimension',
                            diagnostic_code='parallel_literal_extent', line=node.lineno,
                            actual=node.value, expected=dimension_expression(output, axis))
        raise LiftError('bench_unsupported', 'parallel bound must be a static view dimension', line=node.lineno)

    def index(self, node):
        """An integer expression and its inclusive range under this launch."""
        if isinstance(node, ast.Name):
            code, dtype, bounds = self.values.get(node.id, (None, None, None))
            if dtype == 'index':
                return code, bounds
        if isinstance(node, ast.Constant) and type(node.value) is int and 0 <= node.value < (1 << 31):
            return str(node.value), (node.value, node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub) and self.index(node.operand) is not None:
            raise LiftError('generated_program_invalid', 'ordered index negation uses subtraction from zero',
                            operator='-', operand_type='index', line=node.lineno, column=node.col_offset + 1)
        dim = self.dimension(node)
        if dim is not None:
            return str(dim), (dim, dim)
        if isinstance(node, ast.IfExp):
            unreachable = object()
            yes = self.conditional_value(node.test, node.body, True, self.index, unreachable)
            no = self.conditional_value(node.test, node.orelse, False, self.index, unreachable)
            if yes is None or no is None:
                return None
            condition, dtype = self.expression(node.test)
            require(dtype == 'bool', 'conditional index requires a boolean', 'generated_program_invalid')
            if yes is unreachable:
                return no
            if no is unreachable:
                return yes
            lhs, (a, b) = yes
            rhs, (c, d) = no
            return f'({condition} ? {lhs} : {rhs})', (min(a, c), max(b, d))
        if not isinstance(node, ast.BinOp) or type(node.op) not in INDEX_OPS:
            return None
        left, right = self.index(node.left), self.index(node.right)
        if left is None or right is None:
            return None
        lhs, (a, b) = left
        rhs, (c, d) = right
        op = type(node.op)
        if op is ast.Add:
            bounds = a + c, b + d
        elif op is ast.Sub:
            bounds = a - d, b - c
        elif op is ast.Mult:
            products = (a * c, a * d, b * c, b * d)
            bounds = min(products), max(products)
        else:
            require(a >= 0 and c > 0, 'integer divisor or dividend cannot be used safely',
                    'generated_program_invalid')
            bounds = (a // d, b // c) if op is ast.FloorDiv else (0, min(b, d - 1))
        require(-(1 << 31) <= bounds[0] <= bounds[1] < (1 << 31),
                'index expression exceeds signed 32-bit range', 'bench_unsupported')
        return f'({lhs} {INDEX_OPS[op]} {rhs})', bounds

    def access(self, node, store=False):
        require(isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)
                and node.value.id in self.views, 'ordered access must name a declared view', 'bench_unsupported')
        name = node.value.id
        view = self.views[name]
        require(view['mode'] in ({'output', 'inout'} if store else {'input', 'inout'}),
                'ordered access violates view direction', 'generated_program_invalid')
        require(math.prod(view['shape']) <= (1 << 31),
                'ordered view exceeds the signed index range', 'bench_unsupported')
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        require(len(indices) == len(view['shape']), 'ordered access rank mismatch', 'generated_program_invalid')
        names = [index.id if isinstance(index, ast.Name) else None for index in indices]
        independent = len(self.coordinates) != self.sequential_owner_rank
        complete = not self.serial_depth and names == self.coordinates and name not in self.written
        offset = '0'
        for axis, (index, extent) in enumerate(zip(indices, view['shape'])):
            checked = self.index(index)
            if checked is None:
                raise LiftError('bench_unsupported', 'ordered access requires a proven index',
                                diagnostic_code='ordered_index_not_proven',
                                view=name, index=ast.unparse(index)[:160], extent=extent,
                                line=index.lineno, column=index.col_offset + 1)
            code, (lo, hi) = checked
            require(0 <= lo <= hi < extent,
                    'ordered member coordinate is outside the view extent', 'generated_program_invalid')
            complete &= lo == 0 and hi + 1 == extent
            if 'strides' in view:
                offset = f"({offset} + ({code}) * {view['strides'][axis]}LL)"
            else:
                offset = f'(({offset}) * {extent} + {code})'
        if store and independent and not complete:
            require(view['mode'] == 'inout' and len(self.coordinates) == self.parallel_owner_rank,
                    'output must be written once at the complete parallel coordinate',
                    'generated_program_invalid', view=name, line=node.lineno, column=node.col_offset + 1)
            self.partial_inout.add(name)
        if view['mode'] == 'inout' and self.parallel_owners:
            # Each varying owner must be recoverable from the same address axis
            # in every access to a view with partial writes, including reads.
            projection = {owner: {axis for axis, coordinate in enumerate(names) if coordinate == owner}
                          for owner in self.parallel_owners}
            previous = self.inout_projections.setdefault(name, projection)
            if previous is not projection:
                for owner in self.parallel_owners:
                    previous[owner].intersection_update(projection[owner])
        return f"p{view['position']}[{offset}]", view['dtype']

    def expression(self, node):
        index = self.index(node)
        if index is not None:
            return index[0], 'index'
        if isinstance(node, ast.Name) and node.id in self.values:
            code, dtype, _ = self.values[node.id]
            return code, dtype
        if isinstance(node, ast.Name):
            raise LiftError('generated_program_invalid', 'ordered expression reads an unbound local',
                            name=node.id, line=node.lineno, column=node.col_offset + 1)
        if isinstance(node, ast.Constant) and type(node.value) is bool:
            return ('true' if node.value else 'false'), 'bool'
        if isinstance(node, ast.Constant) and type(node.value) is float:
            from .dsl import f32_literal
            return float(f32_literal(node)).hex() + 'f', 'f32'
        if isinstance(node, ast.Subscript):
            return self.access(node)
        if self.op(node, 'inf'):
            return 'CUDART_INF_F', 'f32'
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            code, dtype = self.expression(node.operand)
            if dtype not in FLOAT_ARITHMETIC:
                details = {'operator': '-', 'operand_type': dtype, 'line': node.lineno,
                           'column': node.col_offset + 1}
                if dtype == 'f16':
                    details.update(
                        diagnostic_code='f16_unary_negation',
                        hint='Use I.cast(-I.inf, I.f16) for proven FP16 negative infinity. '
                             'For a general FP16 value, widen to f32, negate, then narrow to f16.',
                    )
                raise LiftError('bench_unsupported', 'unsupported unary operand type', **details)
            return f'(-{code})', dtype
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            left, ltype = self.expression(node.left)
            right, rtype = self.expression(node.right)
            operation = type(node.op)
            operator = BINARY[operation]
            details = {'operator': operator, 'operand_types': [ltype, rtype],
                       'line': node.lineno, 'column': node.col_offset + 1}
            require(ltype == rtype, 'ordered arithmetic requires matching operand types',
                    'generated_program_invalid', **details)
            if ltype in {'f16', 'bf16'} and operation in NARROW_BINARY:
                return f'{NARROW_BINARY[operation]}({left}, {right})', ltype
            if ltype in UNSIGNED_TYPES and operation in (ast.Add, ast.Sub, ast.Mult):
                unsigned = UNSIGNED_TYPES[ltype]
                return (f'static_cast<{TYPES[ltype]}>('
                        f'static_cast<{unsigned}>({left}) {operator} '
                        f'static_cast<{unsigned}>({right}))', ltype)
            if operation in (ast.BitAnd, ast.BitOr, ast.BitXor):
                require(ltype in {'i32', 'i64'}, 'ordered bitwise operator requires an integer type',
                        'bench_unsupported', **details)
                return f'({left} {operator} {right})', ltype
            require(ltype in FLOAT_ARITHMETIC, 'ordered arithmetic operator is unsupported for this type',
                    'bench_unsupported', **details)
            return f'({left} {operator} {right})', ltype
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            left, ltype = self.expression(node.left)
            right, rtype = self.expression(node.comparators[0])
            require(ltype == rtype and ltype in FLOAT_ARITHMETIC | {'i32', 'i64', 'index'},
                    'comparison type mismatch', 'generated_program_invalid')
            return f'({left} {COMPARE[type(node.ops[0])]} {right})', 'bool'
        if isinstance(node, ast.IfExp):
            cond, ctype = self.expression(node.test)
            require(ctype == 'bool', 'conditional requires a boolean', 'generated_program_invalid')
            yes = self.conditional_value(node.test, node.body, True)
            no = self.conditional_value(node.test, node.orelse, False)
            if yes is None or no is None:
                return yes or no
            yes, ytype = yes
            no, ntype = no
            require(ctype == 'bool' and ytype == ntype, 'invalid typed conditional', 'generated_program_invalid')
            return f'({cond} ? {yes} : {no})', ytype
        if isinstance(node, ast.BoolOp) or isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            raise LiftError('generated_program_invalid',
                            'ordered IntentDSL predicates use comparisons and conditional expressions',
                            node_kind=type(node).__name__, line=node.lineno, column=node.col_offset + 1)
        if not isinstance(node, ast.Call):
            raise LiftError('bench_unsupported', 'unsupported ordered DSL expression',
                            node_kind=type(node).__name__, expression=ast.unparse(node)[:160],
                            line=node.lineno, column=node.col_offset + 1)
        if isinstance(node.func, ast.Attribute) and self.op(node.func, node.func.attr):
            name = node.func.attr
            if name == 'i64':
                raise LiftError('generated_program_invalid', 'I.i64 is a dtype; use I.cast(index_value, I.i64)',
                                diagnostic_code='ordered_i64_constructor', **call_location(node))
            require(name not in {'f16', 'bf16'},
                    f'I.{name} is a dtype; use I.cast(value, I.{name})',
                    'generated_program_invalid')
            if name in MATH_OPERATIONS:
                return self.math_call(MATH_OPERATIONS[name], node)
        if node.keywords:
            raise LiftError('bench_unsupported', 'unsupported ordered DSL keywords', **call_location(node))
        if (self.op(node.func, 'f32') and len(node.args) == 1) or (
            self.op(node.func, 'cast') and len(node.args) == 2
            and isinstance(node.args[0], ast.Constant) and self.op(node.args[1], 'f32')
        ):
            from .dsl import f32_literal
            return float(f32_literal(node.args[0])).hex() + 'f', 'f32'
        if self.op(node.func, 'i32') and len(node.args) == 1:
            try:
                value = ast.literal_eval(node.args[0])
            except (ValueError, TypeError) as exc:
                raise LiftError('generated_program_invalid', 'expected an i32 literal') from exc
            require(type(value) is int and -(1 << 31) <= value < (1 << 31),
                    'i32 literal out of range', 'generated_program_invalid')
            return f'({value})', 'i32'
        if self.op(node.func, 'cast') and len(node.args) == 2:
            target = self.dtype_tag(node.args[1])
            operand = node.args[0]
            negative = isinstance(operand, ast.UnaryOp) and isinstance(operand.op, ast.USub)
            literal = operand.operand if negative else operand
            if target in UNSIGNED_TYPES and isinstance(literal, ast.Constant) and type(literal.value) is int:
                value = -literal.value if negative else literal.value
                require(-(1 << 63) <= value < (1 << 63),
                        'integer cast literal exceeds the signed index type',
                        'generated_program_invalid', **call_location(node))
                bits = int(target[1:])
                value = (value + (1 << (bits - 1))) % (1 << bits) - (1 << (bits - 1))
                if value == -(1 << 63):
                    return '(-9223372036854775807LL - 1LL)', target
                return f'static_cast<{TYPES[target]}>({value})', target
            code, source = self.expression(operand)
            if target == source:
                return code, source
            conversion = FLOAT_CASTS.get((source, target))
            if conversion is not None:
                return f'{conversion}({code})', target
            if (source, target) in NATIVE_CASTS:
                return f'static_cast<{TYPES[target]}>({code})', target
            if (source, target) == ('f32', 'i32'):
                return f'__float2int_rz({code})', 'i32'
            raise LiftError('bench_unsupported', 'unsupported ordered cast', source_dtype=source,
                            target_dtype=ast.unparse(node.args[1])[:120], **call_location(node))
        if self.op(node.func, 'bitcast'):
            require(len(node.args) == 2, 'I.bitcast requires a value and dtype',
                    'generated_program_invalid', **call_location(node))
            code, source = self.expression(node.args[0])
            target = self.dtype_tag(node.args[1])
            conversion = CUDA_BITCASTS.get((source, target))
            require(conversion is not None, 'I.bitcast requires matching integer and float widths',
                    'generated_program_invalid', source_dtype=source, target_dtype=target, **call_location(node))
            if self.cpu:
                return f'__builtin_bit_cast({TYPES[target]}, {code})', target
            return f'static_cast<{TYPES[target]}>({conversion}({code}))', target
        raise LiftError('bench_unsupported', 'unsupported ordered DSL call', **call_location(node))

    def dtype_tag(self, node):
        if isinstance(node, ast.Attribute) and self.op(node, node.attr):
            return 'bool' if node.attr == 'bool_' else node.attr
        return None

    def math_call(self, operation, node):
        check_math_call(operation, node, LiftError)
        operands = [self.expression(arg) for arg in node.args]
        operand_types = [dtype for _, dtype in operands]
        if any(dtype != 'f32' for dtype in operand_types):
            details = call_location(node)
            raise LiftError('generated_program_invalid', f"{details['callee']} requires f32 scalar operands",
                            expected_operand_type='f32', operand_types=operand_types, **details)
        args = ', '.join(code for code, _ in operands)
        return f'{operation.native}({args})', operation.result_type

    def conditional_value(self, predicate, expression, taken, lower=None, unreachable=None):
        """Refine simple signed bounds in each executable arm of a selection."""
        lower = lower or self.expression
        if (not isinstance(predicate, ast.Compare) or len(predicate.ops) != 1
                or not isinstance(predicate.left, ast.Name)):
            return lower(expression)
        name = predicate.left.id
        prior = self.values.get(name)
        rhs = self.index(predicate.comparators[0])
        if prior is None or prior[1] != 'index' or rhs is None or rhs[1][0] != rhs[1][1]:
            return lower(expression)
        op = type(predicate.ops[0])
        limit = rhs[1][0]
        lo, hi = prior[2]
        if op is ast.Lt or op is ast.LtE:
            boundary = limit + (op is ast.LtE)
            lo, hi = (lo, min(hi, boundary - 1)) if taken else (max(lo, boundary), hi)
        elif op is ast.Gt or op is ast.GtE:
            boundary = limit + (op is ast.Gt)
            lo, hi = (max(lo, boundary), hi) if taken else (lo, min(hi, boundary - 1))
        elif (op is ast.Eq and taken) or (op is ast.NotEq and not taken):
            lo, hi = max(lo, limit), min(hi, limit)
        if lo > hi:
            return unreachable
        self.values[name] = (prior[0], prior[1], (lo, hi))
        try:
            return lower(expression)
        finally:
            self.values[name] = prior

    def parallel(self, loop):
        return (isinstance(loop, ast.For) and isinstance(loop.iter, ast.Call)
                and self.op(loop.iter.func, 'parallel'))

    def bind_parallel(self, loop):
        if loop.orelse or len(loop.iter.args) != 1 or loop.iter.keywords:
            raise LiftError('generated_program_invalid',
                            'I.parallel requires one positional extent and no keywords or for-else',
                            positional_operands=len(loop.iter.args), has_else=bool(loop.orelse),
                            keywords=[keyword.arg for keyword in loop.iter.keywords],
                            **call_location(loop.iter))
        extent = loop.iter.args[0]
        if isinstance(loop.target, ast.Tuple):
            require(isinstance(extent, ast.Tuple) and 1 <= len(extent.elts) == len(loop.target.elts),
                    'parallel coordinate and extent tuples differ', 'generated_program_invalid')
            selection = next((node for statement in loop.body for node in ast.walk(statement)
                              if isinstance(node, ast.IfExp)), None)
            if selection is not None:
                raise LiftError(
                    'generated_program_invalid', 'indexed capture cannot use scalar conditionals under tuple owners',
                    diagnostic_code='tuple_parallel_scalar_condition',
                    condition_line=selection.lineno, **call_location(loop.iter),
                    hint='Emit one nested I.parallel per owner axis, preserving extents and store coordinates. '
                         'In the ordered body, use I.f32(-0.0) - x to express ordinary FP32 negation.',
                )
            targets, bounds = loop.target.elts, extent.elts
        else:
            targets, bounds = [loop.target], [extent]
        require(len(self.coordinates) + len(targets) <= 32,
                'unsupported ordered execution domain', 'bench_unsupported')
        extents = []
        for target, extent in zip(targets, bounds):
            require(isinstance(target, ast.Name), 'parallel coordinate must be a name',
                    'generated_program_invalid')
            name = target.id
            require(name not in self.values and name not in self.views and name != self.namespace,
                    'parallel coordinate shadows a binding', 'generated_program_invalid')
            bound = self.parallel_bound(extent)
            require(0 < bound < (1 << 30), 'parallel extent outside supported range', 'bench_unsupported')
            self.coordinates.append(name)
            extents.append(bound)
            self.values[name] = (self.fresh(), 'index', (0, bound - 1))
        return extents

    def nested_parallel(self, loop):
        require(not self.serial_depth, 'parallel domain inside an ordered loop is unsupported', 'bench_unsupported')
        outer_rank = len(self.coordinates)
        outer_values = self.values.copy()
        extents = self.bind_parallel(loop)
        for name, extent in zip(self.coordinates[outer_rank:], extents):
            coordinate = self.values[name][0]
            # Each outer member owns its own nested domain. Its independent
            # points can run serially in the verification backend.
            self.emit(f'for (int {coordinate} = 0; {coordinate} < {extent}; ++{coordinate}) {{')
            self.indent += 1
        self.statements(loop.body, immutable=outer_values.keys())
        for _ in extents:
            self.indent -= 1
            self.emit('}')
        del self.coordinates[outer_rank:]
        self.values = outer_values

    def statements(self, statements, immutable=frozenset()):
        for stmt in statements:
            if self.parallel(stmt):
                self.nested_parallel(stmt)
                continue
            if isinstance(stmt, ast.For):
                static = isinstance(stmt.iter, ast.Call) and self.op(stmt.iter.func, 'static_range')
                require(isinstance(stmt.target, ast.Name) and isinstance(stmt.iter, ast.Call)
                        and (static and len(stmt.iter.args) == 1
                             or self.op(stmt.iter.func, 'ordered') and len(stmt.iter.args) in (1, 2))
                        and not stmt.iter.keywords and not stmt.orelse,
                        'expected an explicitly ordered loop', 'bench_unsupported')
                name = stmt.target.id
                require(name not in self.values and name not in self.views and name != self.namespace,
                        'loop index shadows a binding', 'generated_program_invalid')
                bound = stmt.iter.args[-1]
                if static:
                    require(isinstance(bound, ast.Constant) and type(bound.value) is int,
                            'static_range requires an integer literal', 'generated_program_invalid')
                start = self.index(stmt.iter.args[0]) if len(stmt.iter.args) == 2 else ('0', (0, 0))
                stop = self.index(bound)
                details = call_location(stmt.iter)
                require(start is not None and stop is not None,
                        'ordered loop needs bounded integer endpoints', 'bench_unsupported', **details)
                first, first_range = start
                last, last_range = stop
                require(INDEX_MIN <= first_range[0] <= first_range[1] <= INDEX_MAX
                        and INDEX_MIN <= last_range[0] <= last_range[1] <= INDEX_MAX,
                        'ordered loop endpoint exceeds the signed index range', 'bench_unsupported',
                        start_bounds=first_range, stop_bounds=last_range, **details)
                if first_range[0] >= last_range[1]:
                    continue
                saved = self.values.copy()
                counter = self.fresh()
                self.values[name] = (counter, 'index', (first_range[0], last_range[1] - 1))
                self.emit(f'for (int {counter} = {first}; {counter} < {last}; ++{counter}) {{')
                self.serial_depth += 1
                self.indent += 1
                self.statements(stmt.body, immutable)
                self.indent -= 1
                self.serial_depth -= 1
                self.emit('}')
                self.values = saved
                continue
            if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
                details = {'node_kind': type(stmt).__name__, 'line': stmt.lineno, 'column': stmt.col_offset + 1}
                if isinstance(stmt, ast.If):
                    details.update(
                        diagnostic_code='ordered_if_statement',
                        hint='Use a conditional expression for a typed value. For an output with fewer axes, '
                             'store it in its enclosing parallel domain and nest the remaining axes.',
                    )
                raise LiftError('bench_unsupported', 'unsupported ordered DSL statement', **details)
            target = stmt.targets[0]
            source, dtype = self.expression(stmt.value)
            if isinstance(target, ast.Subscript):
                dest, target_dtype = self.access(target, store=True)
                require(dtype == target_dtype, 'ordered output dtype mismatch', 'generated_program_invalid')
                self.emit(f'{dest} = {source};')
                self.written.add(target.value.id)
                continue
            require(isinstance(target, ast.Name) and target.id not in self.views and target.id != self.namespace,
                    'invalid scalar assignment', 'generated_program_invalid')
            old = self.values.get(target.id)
            if old is None:
                dest = self.fresh()
                bounds = self.index(stmt.value)[1] if dtype == 'index' else None
                self.values[target.id] = (dest, dtype, bounds)
                self.emit(f'{TYPES[dtype]} {dest} = {source};')
            else:
                dest, previous, bound = old
                require(target.id not in immutable, 'parallel loop cannot update an enclosing local',
                        'generated_program_invalid')
                require(dtype == previous and bound is None, 'cannot retype a local or change an index', 'generated_program_invalid')
                self.emit(f'{dest} = {source};')

    def lower(self):
        body, extents = self.function.body, []
        while len(body) == 1 and self.parallel(body[0]):
            loop = body[0]
            extents.extend(self.bind_parallel(loop))
            body = loop.body
        if not extents and len(body) > 1 and all(self.parallel(loop) for loop in body):
            unit_extent = next((dimension_expression(name, axis) for name, view in self.views.items()
                                if view['mode'] != 'input' for axis, extent in enumerate(view['shape'])
                                if extent == 1), None)
            if unit_extent is not None:
                raise LiftError('bench_unsupported',
                                'Sibling top-level parallel loops require a common owner in the ordered executor. '
                                'Use the unit view dimension for one outer I.parallel and preserve bounded writes '
                                'and existing InOut values under that owner.',
                                diagnostic_code='ordered_parallel_owner', line=body[0].lineno,
                                parallel_lines=[loop.lineno for loop in body], owner_extent=unit_extent)
        size = math.prod(extents)
        require(0 < len(extents) <= 32 and 0 < size < (1 << 30),
                'unsupported ordered execution domain', 'bench_unsupported')
        if size == 1:
            self.sequential_owner_rank = len(extents)
        self.parallel_owner_rank = len(extents)
        self.parallel_owners = tuple(name for name, extent in zip(self.coordinates, extents) if extent > 1)
        if not self.cpu:
            self.emit('int linear = blockIdx.x * blockDim.x + threadIdx.x;')
            self.emit(f'if (linear >= {size}) return;')
        for axis, name in enumerate(self.coordinates):
            stride = math.prod(extents[axis + 1:])
            self.emit(f'int {self.values[name][0]} = (linear / {stride}) % {extents[axis]};')
        self.statements(body)
        for view in sorted(self.partial_inout):
            unproven = [owner for owner in self.parallel_owners if not self.inout_projections[view][owner]]
            require(not unproven, 'partial InOut access does not preserve independent parallel owners',
                    'generated_program_invalid', diagnostic_code='ordered_inout_owner', view=view,
                    owner_coordinates=list(self.parallel_owners), unproven_coordinates=unproven)
        require(self.written == {name for name, view in self.views.items() if view['mode'] != 'input'},
                'ordered program must write all observable views', 'generated_program_invalid')
        arguments = []
        for p in self.views.values():
            name = f"p{p['position']}"
            if self.cpu and p['kind'] == 'scalar' and p['dtype'] == 'f16':
                arguments.append(f'uint16_t bits_{name}')
                self.lines.insert(0, f'    const __half {name} = __builtin_bit_cast(__half, bits_{name});')
            else:
                arguments.append(f"{TYPES[p['dtype']]} {'*' if p['kind'] == 'pointer' else ''}{name}")
        params = ', '.join(arguments)
        if self.cpu:
            require(not any(self.op(node, 'bf16') for node in ast.walk(self.function)),
                    'native CPU backend does not implement bfloat16', 'bench_unsupported')
            lines = '\n'.join('    ' + line for line in self.lines)
            return (f'extern "C" void execute({params}) {{\n'
                    f'    for (int linear = 0; linear < {size}; ++linear) {{\n{lines}\n    }}\n}}\n')
        native = ('#include <stdint.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n#include <math_constants.h>\n'
                  f'extern "C" __global__ void execute({params}) {{\n' + '\n'.join(self.lines) + '\n}\n')
        return native, ((size + 127) // 128, 1, 1), (128, 1, 1)
