"""Independent native lowering of ordered IntentDSL scalars and whole-axis rows."""
import ast
import math
from dataclasses import dataclass

from ..core.dsl_output import dimension_expression, view_dimension
from ..core.errors import LiftError
from .errors import require
from .math_ops import MATH_OPERATIONS, call_location, check_math_call


TYPES = {'f16': '__half', 'bf16': '__nv_bfloat16', 'f32': 'float', 'f64': 'double',
         'i8': 'int8_t', 'u8': 'uint8_t', 'i16': 'int16_t', 'i32': 'int',
         'i64': 'int64_t', 'u64': 'uint64_t', 'index': 'int', 'bool': 'bool'}
UNSIGNED_TYPES = {'i32': 'unsigned', 'i64': 'uint64_t'}
BINARY = {ast.Add: '+', ast.Sub: '-', ast.Mult: '*', ast.Div: '/',
          ast.FloorDiv: '//', ast.Mod: '%',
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
INTEGER_LIMITS = {'index': (INDEX_MIN, INDEX_MAX), 'i32': (INDEX_MIN, INDEX_MAX),
                  'i64': (-(1 << 63), (1 << 63) - 1)}
FLOAT_ARITHMETIC = {'f32', 'f64'}


def signed_division_bounds(operation, lhs, rhs, minimum, **details):
    lo, hi = lhs
    divisor_lo, divisor_hi = rhs
    require(not divisor_lo <= 0 <= divisor_hi and
            (lo > minimum or not divisor_lo <= -1 <= divisor_hi),
            'cannot exclude a zero divisor or signed division overflow',
            'bench_unsupported', diagnostic_code='ordered_division_domain', **details)
    if operation is ast.FloorDiv:
        endpoints = [a // b for a in lhs for b in rhs]
        return min(endpoints), max(endpoints)
    magnitude = max(abs(divisor_lo), abs(divisor_hi)) - 1
    return min(0, max(lo, -magnitude)), max(0, min(hi, magnitude))


def signed_division_code(operation, lhs, rhs, dtype):
    if operation is ast.Mod:
        return f'(static_cast<{TYPES[dtype]}>({lhs}) % static_cast<{TYPES[dtype]}>({rhs}))'
    return f'intentlift_floor_div<{TYPES[dtype]}>({lhs}, {rhs})'


FLOOR_DIVISION = """template <typename T>
{qualifier}static inline T intentlift_floor_div(T a, T b) {{
    const T quotient = a / b;
    const T remainder = a % b;
    return quotient - (remainder != 0 && (remainder < 0) != (b < 0));
}}
"""


@dataclass(frozen=True)
class Row:
    dtype: str
    extent: int

    @property
    def native_type(self):
        return f'IntentliftRow<{TYPES[self.dtype]}, {self.extent}>'


class OrderedKernel:
    def __init__(self, namespace, function, views, *, cpu=False, denormal="ieee"):
        self.namespace = namespace
        self.function = function
        self.views = views
        self.cpu = cpu
        self.denormal = denormal
        self.output_denormal, _, self.input_denormal = denormal.partition(',')
        self.input_denormal = self.input_denormal or self.output_denormal
        self.coordinates = []
        self.values = {name: (f"p{p['position']}", p['dtype'],
                              tuple(p['input_range']) if p['dtype'] in INTEGER_LIMITS and 'input_range' in p else None)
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
        self.uses_floor_division = False
        self.uses_rows = False
        self.uses_flush = False
        self.index_facts = {}
        self.nonnegative_differences = set()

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
        result = self.lower_index(node)
        if result is None:
            return None
        key = ast.dump(node)
        if key not in self.index_facts:
            return result
        code, (lo, hi) = result
        floor, ceiling = self.index_facts[key]
        return code, (max(lo, floor), min(hi, ceiling))

    def lower_index(self, node):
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
        if isinstance(node, ast.Call) and self.op(node.func, 'cast') and len(node.args) == 2 \
                and not node.keywords and self.op(node.args[1], 'index'):
            code, dtype = self.expression(node.args[0])
            if dtype in INTEGER_LIMITS:
                bounds = self.integer_bounds(node.args[0], dtype)
                require(INDEX_MIN <= bounds[0] <= bounds[1] <= INDEX_MAX,
                        'index cast exceeds the supported signed range', 'bench_unsupported',
                        **call_location(node))
                return f'static_cast<int>({code})', bounds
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
            if (ast.dump(node.left), ast.dump(node.right)) in self.nonnegative_differences:
                bounds = max(0, bounds[0]), bounds[1]
        elif op is ast.Mult:
            products = (a * c, a * d, b * c, b * d)
            bounds = min(products), max(products)
        else:
            bounds = signed_division_bounds(op, (a, b), (c, d), INDEX_MIN,
                                            operator=BINARY[op], line=node.lineno,
                                            column=node.col_offset + 1)
        require(INDEX_MIN <= bounds[0] <= bounds[1] <= INDEX_MAX,
                'index expression exceeds signed 32-bit range', 'bench_unsupported')
        if op in (ast.FloorDiv, ast.Mod):
            self.uses_floor_division |= op is ast.FloorDiv
            return signed_division_code(op, lhs, rhs, 'index'), bounds
        return f'({lhs} {INDEX_OPS[op]} {rhs})', bounds

    def integer_bounds(self, node, dtype):
        limits = INTEGER_LIMITS[dtype]
        indexed = self.index(node)
        if indexed is not None:
            return indexed[1]
        if isinstance(node, ast.Name):
            return self.values[node.id][2] or limits
        if isinstance(node, ast.Call) and self.op(node.func, 'i32'):
            value = ast.literal_eval(node.args[0])
            return value, value
        if isinstance(node, ast.Call) and self.op(node.func, 'cast'):
            operand = node.args[0]
            try:
                value = ast.literal_eval(operand)
            except (ValueError, TypeError):
                _, source = self.expression(operand)
                if source in INTEGER_LIMITS:
                    lo, hi = self.integer_bounds(operand, source)
                    if limits[0] <= lo <= hi <= limits[1]:
                        return lo, hi
            else:
                if type(value) is int:
                    width = limits[1] - limits[0] + 1
                    narrowed = (value - limits[0]) % width + limits[0]
                    return narrowed, narrowed
        if isinstance(node, ast.BinOp):
            op = type(node.op)
            a, b = self.integer_bounds(node.left, dtype)
            c, d = self.integer_bounds(node.right, dtype)
            if op is ast.Add:
                bounds = a + c, b + d
            elif op is ast.Sub:
                bounds = a - d, b - c
            elif op is ast.Mult:
                products = a * c, a * d, b * c, b * d
                bounds = min(products), max(products)
            elif op in (ast.FloorDiv, ast.Mod):
                bounds = signed_division_bounds(op, (a, b), (c, d), limits[0],
                                                operator=BINARY[op], line=node.lineno,
                                                column=node.col_offset + 1)
            else:
                return limits
            if limits[0] <= bounds[0] <= bounds[1] <= limits[1]:
                return bounds
        return limits

    def access(self, node, store=False, row_axis=None):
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
        owner_names = names if row_axis is None else names[:row_axis] + names[row_axis + 1:]
        complete = not self.serial_depth and owner_names == self.coordinates and name not in self.written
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
                    'ordered member coordinate is outside the view extent', 'generated_program_invalid',
                    view=name, index=ast.unparse(index)[:160], extent=extent,
                    actual_bounds=[lo, hi], line=index.lineno, column=index.col_offset + 1)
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

    def slice_axis(self, node):
        indices = node.slice.elts if isinstance(node.slice, ast.Tuple) else [node.slice]
        axes = [(axis, index) for axis, index in enumerate(indices) if isinstance(index, ast.Slice)]
        if not axes:
            return None
        require(len(axes) == 1 and all(v is None for v in (axes[0][1].lower, axes[0][1].upper, axes[0][1].step)),
                'ordered rows require a single whole-axis slice', 'generated_program_invalid')
        return axes[0][0]

    def slice_member(self, node, axis):
        require(isinstance(node.value, ast.Name) and node.value.id in self.views,
                'ordered slice requires a declared view', 'generated_program_invalid')
        view = self.views[node.value.id]
        indices = list(node.slice.elts) if isinstance(node.slice, ast.Tuple) else [node.slice]
        require(len(indices) == len(view['shape']), 'ordered slice rank mismatch', 'generated_program_invalid')
        row = Row(view['dtype'], view['shape'][axis])
        lane = self.fresh()
        while lane in self.values or lane in self.views or lane == self.namespace:
            lane = self.fresh()
        indices[axis] = ast.copy_location(ast.Name(id=lane, ctx=ast.Load()), indices[axis])
        member = ast.copy_location(
            ast.Subscript(value=node.value, slice=ast.Tuple(elts=indices, ctx=ast.Load()), ctx=node.ctx), node)
        self.values[lane] = (lane, 'index', (0, row.extent - 1))
        return member, lane, row

    def map_row(self, row, operands, scalar, *, lane=None):
        self.uses_rows = True
        lane = lane or self.fresh()
        captures, values = [], []
        for code, dtype in operands:
            local = self.fresh()
            captures.append(f'const auto {local} = {code};')
            values.append(f'{local}.data[{lane}]' if isinstance(dtype, Row) else local)
        result = self.fresh()
        return ('([&]() { ' + ' '.join(captures) + f' {row.native_type} {result}; '
                f'for (int {lane} = 0; {lane} < {row.extent}; ++{lane}) {{ '
                f'{result}.data[{lane}] = {scalar(values)}; }} return {result}; }}())')

    def row_call(self, node):
        if self.op(node.func, 'zeros'):
            require(len(node.args) == 2 and not node.keywords and self.op(node.args[1], 'f32'),
                    'ordered zeros requires a view dimension and I.f32', 'generated_program_invalid',
                    **call_location(node))
            extent = self.dimension(node.args[0])
            require(extent is not None and extent > 0, 'ordered zeros requires a view dimension',
                    'generated_program_invalid', **call_location(node))
            row = Row('f32', extent)
            self.uses_rows = True
            return f'{row.native_type}{{}}', row
        require(len(node.args) == 1 and not node.keywords, 'ordered sum requires a row',
                'generated_program_invalid', **call_location(node))
        code, row = self.expression(node.args[0])
        require(isinstance(row, Row) and row.dtype == 'f32', 'ordered sum requires f32 members',
                'generated_program_invalid', **call_location(node))
        value, lane, total = self.fresh(), self.fresh(), self.fresh()
        add = self.float_binary(total, f'{value}.data[{lane}]', '+', 'f32')
        return (f'([&]() {{ const auto {value} = {code}; float {total} = 0.0f; '
                f'for (int {lane} = 0; {lane} < {row.extent}; ++{lane}) '
                f'{total} = {add}; return {total}; }}())', 'f32')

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
            row_axis = self.slice_axis(node)
            if row_axis is None:
                return self.access(node)
            member, lane, row = self.slice_member(node, row_axis)
            value, _ = self.access(member, row_axis=row_axis)
            del self.values[lane]
            return self.map_row(row, (), lambda _: value, lane=lane), row
        if isinstance(node, ast.Call) and self.op(node.func, 'gather'):
            require(len(node.args) == 2 and len(node.keywords) == 2,
                    'I.gather requires a view, an index, valid and fill', 'generated_program_invalid',
                    **call_location(node))
            options = {keyword.arg: keyword.value for keyword in node.keywords}
            require(set(options) == {'valid', 'fill'},
                    'I.gather requires valid and fill keywords', 'generated_program_invalid',
                    **call_location(node))
            view, index = node.args
            require(isinstance(view, ast.Name) and view.id in self.views,
                    'I.gather requires a declared view', 'generated_program_invalid',
                    **call_location(node))
            loaded = ast.Subscript(value=view, slice=index, ctx=ast.Load())
            guarded = ast.IfExp(test=options['valid'], body=loaded, orelse=options['fill'])
            return self.expression(ast.copy_location(guarded, node))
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
            code = self.flush(code, dtype, self.input_denormal)
            return self.flush(f'(-{code})', dtype, self.output_denormal), dtype
        if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
            left, ltype = self.expression(node.left)
            right, rtype = self.expression(node.right)
            operation = type(node.op)
            operator = BINARY[operation]
            if isinstance(ltype, Row) or isinstance(rtype, Row):
                row = ltype if isinstance(ltype, Row) else rtype
                require(all(dtype in (row, row.dtype) for dtype in (ltype, rtype))
                        and operation in (ast.Add, ast.Sub, ast.Mult, ast.Div),
                        'incompatible ordered row arithmetic', 'bench_unsupported')
                code = self.map_row(row, [(left, ltype), (right, rtype)],
                                    lambda operands: self.row_binary(operands, operation, row.dtype))
                return code, row
            details = {'operator': operator, 'operand_types': [ltype, rtype],
                       'line': node.lineno, 'column': node.col_offset + 1}
            require(ltype == rtype, 'ordered arithmetic requires matching operand types',
                    'generated_program_invalid', **details)
            if operation in (ast.FloorDiv, ast.Mod):
                require(ltype in INTEGER_LIMITS, 'ordered division and remainder require integers',
                        'generated_program_invalid', **details)
                self.integer_bounds(node, ltype)
                self.uses_floor_division |= operation is ast.FloorDiv
                return signed_division_code(operation, left, right, ltype), ltype
            if ltype in {'f16', 'bf16'} and operation in NARROW_BINARY:
                return self.narrow_binary(left, right, operation, ltype), ltype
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
            return self.float_binary(left, right, operator, ltype), ltype
        if isinstance(node, ast.Compare) and len(node.ops) == 1 and type(node.ops[0]) in COMPARE:
            left, ltype = self.expression(node.left)
            right, rtype = self.expression(node.comparators[0])
            require(ltype == rtype and ltype in FLOAT_ARITHMETIC | {'i32', 'i64', 'index'},
                    'comparison type mismatch', 'generated_program_invalid')
            left = self.flush(left, ltype, self.input_denormal)
            right = self.flush(right, rtype, self.input_denormal)
            return f'({left} {COMPARE[type(node.ops[0])]} {right})', 'bool'
        if isinstance(node, ast.IfExp):
            cond, ctype = self.expression(node.test)
            require(ctype == 'bool', 'conditional requires a boolean', 'generated_program_invalid')
            unreachable = object()
            yes = self.conditional_value(node.test, node.body, True, unreachable=unreachable)
            no = self.conditional_value(node.test, node.orelse, False, unreachable=unreachable)
            if yes is unreachable:
                return no
            if no is unreachable:
                return yes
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
            if name in {'zeros', 'sum'}:
                return self.row_call(node)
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
            require(target in TYPES, 'unknown ordered cast dtype', 'generated_program_invalid',
                    **call_location(node))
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
            if isinstance(source, Row):
                row = Row(target, source.extent)
                code = self.map_row(
                    row, [(code, source)],
                    lambda members: self.cast_scalar(members[0], source.dtype, target, node),
                )
                return code, row
            return self.cast_scalar(code, source, target, node), target
        if self.op(node.func, 'bitcast'):
            require(len(node.args) == 2, 'I.bitcast requires a value and dtype',
                    'generated_program_invalid', **call_location(node))
            code, source = self.expression(node.args[0])
            target = self.dtype_tag(node.args[1])
            if isinstance(source, Row):
                require((source.dtype, target) in CUDA_BITCASTS,
                        'I.bitcast requires matching integer and float widths',
                        'generated_program_invalid', **call_location(node))
                row = Row(target, source.extent)
                return self.map_row(row, [(code, source)],
                                    lambda members: self.bitcast_scalar(members[0], source.dtype, target)), row
            require((source, target) in CUDA_BITCASTS,
                    'I.bitcast requires matching integer and float widths',
                    'generated_program_invalid', source_dtype=source, target_dtype=target, **call_location(node))
            return self.bitcast_scalar(code, source, target), target
        raise LiftError('bench_unsupported', 'unsupported ordered DSL call', **call_location(node))

    def bitcast_scalar(self, code, source, target):
        if self.cpu:
            return f'__builtin_bit_cast({TYPES[target]}, {code})'
        conversion = CUDA_BITCASTS[(source, target)]
        return f'static_cast<{TYPES[target]}>({conversion}({code}))'

    def dtype_tag(self, node):
        if isinstance(node, ast.Attribute) and self.op(node, node.attr):
            return 'bool' if node.attr == 'bool_' else node.attr
        return None

    def cast_scalar(self, code, source, target, node):
        if target == source:
            return code
        conversion = FLOAT_CASTS.get((source, target))
        if conversion is not None:
            return f'{conversion}({code})'
        if (source, target) in NATIVE_CASTS:
            return f'static_cast<{TYPES[target]}>({code})'
        if (source, target) == ('f32', 'i32'):
            return f'__float2int_rz({code})'
        raise LiftError('bench_unsupported', 'unsupported ordered cast', source_dtype=source,
                        target_dtype=ast.unparse(node.args[1])[:120], **call_location(node))

    def flush(self, code, dtype, mode):
        if mode not in ('preserve-sign', 'positive-zero'):
            return code
        signed_zero = 'true' if mode == 'preserve-sign' else 'false'
        if dtype in ('f16', 'bf16'):
            widen = FLOAT_CASTS[(dtype, 'f32')]
            narrow = FLOAT_CASTS[('f32', dtype)]
            minimum = '0x1p-14f' if dtype == 'f16' else 'FLT_MIN'
            self.uses_flush = True
            return f'{narrow}(intentlift_flush<float>({widen}({code}), {minimum}, {signed_zero}))'
        if dtype in FLOAT_ARITHMETIC:
            minimum = 'FLT_MIN' if dtype == 'f32' else 'DBL_MIN'
            self.uses_flush = True
            return f'intentlift_flush<{TYPES[dtype]}>({code}, {minimum}, {signed_zero})'
        return code

    def float_binary(self, left, right, operator, dtype):
        left = self.flush(left, dtype, self.input_denormal)
        right = self.flush(right, dtype, self.input_denormal)
        return self.flush(f'({left} {operator} {right})', dtype, self.output_denormal)

    def narrow_binary(self, left, right, operation, dtype):
        left = self.flush(left, dtype, self.input_denormal)
        right = self.flush(right, dtype, self.input_denormal)
        code = f'{NARROW_BINARY[operation]}({left}, {right})'
        return self.flush(code, dtype, self.output_denormal)

    def row_binary(self, operands, operation, dtype):
        if dtype in FLOAT_ARITHMETIC:
            return self.float_binary(*operands, BINARY[operation], dtype)
        if dtype in ('f16', 'bf16') and operation in NARROW_BINARY:
            return self.narrow_binary(*operands, operation, dtype)
        if dtype in UNSIGNED_TYPES and operation in (ast.Add, ast.Sub, ast.Mult):
            left, right = operands
            unsigned = UNSIGNED_TYPES[dtype]
            return (f'static_cast<{TYPES[dtype]}>('
                    f'static_cast<{unsigned}>({left}) {BINARY[operation]} '
                    f'static_cast<{unsigned}>({right}))')
        raise LiftError('bench_unsupported', 'unsupported ordered row arithmetic type or operator',
                        dtype=dtype, operator=BINARY[operation])

    def math_call(self, operation, node):
        flags = check_math_call(operation, node, LiftError, native=True)
        operands = [self.expression(arg) for arg in node.args]
        rows = {dtype for _, dtype in operands if isinstance(dtype, Row)}
        require(len(rows) <= 1, 'ordered math row extents differ', 'generated_program_invalid',
                **call_location(node))
        row = next(iter(rows), None)
        types = [dtype.dtype if isinstance(dtype, Row) else dtype for _, dtype in operands]
        name = node.func.attr
        dtype = types[0]
        supported = FLOAT_ARITHMETIC | {'f16', 'bf16'} if name == 'fdiv' else {'f32'}
        require(dtype in supported and all(t == dtype for t in types), 'ordered math operand types differ or are unsupported',
                'generated_program_invalid', operand_types=types, **call_location(node))
        require(not row or name in {'sin', 'cos', 'log2', 'exp2', 'tanh', 'log', 'rsqrt',
                                    'pow', 'fma', 'isnan', 'isfinite', 'fdiv'},
                'ordered math does not support this row operation', 'bench_unsupported',
                **call_location(node))
        result_type = dtype if name == 'fdiv' else operation.result_type
        input_mode, output_mode = self.input_denormal, self.output_denormal
        if 'flush_to_zero' in flags:
            if not flags['flush_to_zero']:
                input_mode = output_mode = 'ieee'
            elif self.denormal == 'ieee':
                input_mode = output_mode = 'preserve-sign'

        def scalar(codes):
            # Approximate mode permits the reference implementation to retain higher accuracy.
            args = [self.flush(code, dtype, input_mode) for code in codes]
            if name == 'fdiv' and dtype in ('f16', 'bf16'):
                wide = [FLOAT_CASTS[(dtype, 'f32')] + '(' + arg + ')' for arg in args]
                narrowed = FLOAT_CASTS[('f32', dtype)]
                code = f'{narrowed}(__fdiv_rn({wide[0]}, {wide[1]}))'
            elif name == 'fdiv' and dtype == 'f64':
                code = f'({args[0]} / {args[1]})'
            else:
                code = f"{operation.native}({', '.join(args)})"
            return self.flush(code, result_type, output_mode)

        if row is not None:
            result = Row(result_type, row.extent)
            return self.map_row(result, operands, scalar), result
        return scalar([code for code, _ in operands]), result_type

    def conditional_value(self, predicate, expression, taken, lower=None, unreachable=None):
        """Refine index bounds under the selected comparison arm."""
        lower = lower or self.expression
        if not isinstance(predicate, ast.Compare) or len(predicate.ops) != 1:
            return lower(expression)
        lhs = self.index(predicate.left)
        rhs_node = predicate.comparators[0]
        rhs = self.index(rhs_node)
        if lhs is None or rhs is None:
            return lower(expression)
        op = type(predicate.ops[0])
        if not taken:
            op = {ast.Lt: ast.GtE, ast.LtE: ast.Gt, ast.Gt: ast.LtE,
                  ast.GtE: ast.Lt, ast.Eq: ast.NotEq, ast.NotEq: ast.Eq}.get(op)
        lo, hi = lhs[1]
        rhs_lo, rhs_hi = rhs[1]
        left_key, right_key = ast.dump(predicate.left), ast.dump(rhs_node)
        difference = None
        if op in (ast.Lt, ast.LtE):
            hi = min(hi, rhs_hi - (op is ast.Lt))
            difference = right_key, left_key
        elif op in (ast.Gt, ast.GtE):
            lo = max(lo, rhs_lo + (op is ast.Gt))
            difference = left_key, right_key
        elif op is ast.Eq:
            lo, hi = max(lo, rhs_lo), min(hi, rhs_hi)
        if lo > hi:
            return unreachable if unreachable is not None else lower(expression)
        previous = self.index_facts.get(left_key)
        added = difference is not None and difference not in self.nonnegative_differences
        self.index_facts[left_key] = lo, hi
        if added:
            self.nonnegative_differences.add(difference)
        try:
            return lower(expression)
        finally:
            if previous is None:
                del self.index_facts[left_key]
            else:
                self.index_facts[left_key] = previous
            if added:
                self.nonnegative_differences.remove(difference)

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
                             or (self.op(stmt.iter.func, 'ordered') or self.op(stmt.iter.func, 'fold'))
                             and len(stmt.iter.args) in (1, 2))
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
            if isinstance(stmt, ast.If) and not stmt.orelse and len(stmt.body) == 1:
                store = stmt.body[0]
                if (isinstance(store, ast.Assign) and len(store.targets) == 1
                        and isinstance(store.targets[0], ast.Subscript)):
                    target = store.targets[0].value
                    require(isinstance(target, ast.Name) and target.id in self.views
                            and self.views[target.id]['mode'] == 'inout',
                            'ordered guarded write requires an InOut view', 'generated_program_invalid')
                    guard, dtype = self.expression(stmt.test)
                    require(dtype == 'bool', 'ordered guarded write requires a boolean',
                            'generated_program_invalid')
                    self.emit(f'if ({guard}) {{')
                    self.indent += 1
                    skipped = object()
                    result = self.conditional_value(
                        stmt.test, store, True, lambda expr: self.statements([expr], immutable), skipped)
                    self.indent -= 1
                    self.emit('}')
                    if result is skipped:
                        self.written.add(target.id)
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
                axis = self.slice_axis(target)
                if axis is None:
                    dest, target_dtype = self.access(target, store=True)
                    require(dtype == target_dtype, 'ordered output dtype mismatch', 'generated_program_invalid')
                    self.emit(f'{dest} = {source};')
                else:
                    member, lane, row = self.slice_member(target, axis)
                    dest, _ = self.access(member, store=True, row_axis=axis)
                    del self.values[lane]
                    require(dtype == row, 'ordered row output dtype or extent mismatch',
                            'generated_program_invalid')
                    local = self.fresh()
                    self.emit(f'const auto {local} = {source};')
                    self.emit(f'for (int {lane} = 0; {lane} < {row.extent}; ++{lane}) {{')
                    self.indent += 1
                    self.emit(f'{dest} = {local}.data[{lane}];')
                    self.indent -= 1
                    self.emit('}')
                self.written.add(target.value.id)
                continue
            require(isinstance(target, ast.Name) and target.id not in self.views and target.id != self.namespace,
                    'invalid scalar assignment', 'generated_program_invalid')
            old = self.values.get(target.id)
            if old is None:
                dest = self.fresh()
                bounds = self.index(stmt.value)[1] if dtype == 'index' else None
                self.values[target.id] = (dest, dtype, bounds)
                native_type = dtype.native_type if isinstance(dtype, Row) else TYPES[dtype]
                self.emit(f'{native_type} {dest} = {source};')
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
            if self.cpu and p['kind'] == 'scalar' and p['dtype'] in ('f16', 'bf16'):
                arguments.append(f'uint16_t bits_{name}')
                dtype = TYPES[p['dtype']]
                self.lines.insert(0, f'const {dtype} {name} = __builtin_bit_cast({dtype}, bits_{name});')
            else:
                arguments.append(f"{TYPES[p['dtype']]} {'*' if p['kind'] == 'pointer' else ''}{name}")
        params = ', '.join(arguments)
        helpers = (FLOOR_DIVISION.format(qualifier='' if self.cpu else '__device__ ')
                   if self.uses_floor_division else '')
        if self.uses_flush:
            qualifier = '' if self.cpu else '__device__ '
            helpers += (
                '#include <float.h>\n#include <math.h>\n'
                'template <typename T>\n'
                f'{qualifier}static inline T intentlift_flush(T value, T minimum, bool preserve_sign) {{\n'
                '    return value != T(0) && fabs(value) < minimum\n'
                '        ? (preserve_sign ? T(copysign(T(0), value)) : T(0)) : value;\n'
                '}\n'
            )
        if self.uses_rows:
            helpers += 'template <typename T, int N> struct IntentliftRow { T data[N]; };\n'
        if self.cpu:
            lines = '\n'.join('    ' + line for line in self.lines)
            return (helpers + f'extern "C" void execute({params}) {{\n'
                    f'    for (int linear = 0; linear < {size}; ++linear) {{\n{lines}\n    }}\n}}\n')
        native = ('#include <stdint.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n#include <math_constants.h>\n'
                  + helpers + f'extern "C" __global__ void execute({params}) {{\n' + '\n'.join(self.lines) + '\n}\n')
        return native, ((size + 127) // 128, 1, 1), (128, 1, 1)
