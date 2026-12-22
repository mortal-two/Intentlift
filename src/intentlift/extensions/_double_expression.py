"""Typed binary64 expression capture; no implicit erasure of float rounding."""
import math
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type, callee


def capture(node, expression, registry):
    kind = node['kind']; xs = children(node); ty = qual_type(node)
    if kind == 'ParenExpr':
        return expression(xs[0])
    if kind in {'ImplicitCastExpr', 'CStyleCastExpr'}:
        require(len(xs) == 1, 'floating conversion arity')
        source = qual_type(xs[0]).removeprefix('const ')
        if node.get('castKind') == 'FloatingCast':
            require((source, ty) in {('float', 'double'), ('double', 'float')},
                    'only binary32/binary64 floating casts supported')
            return dict(op='cast', dtype='f64' if ty == 'double' else 'f32', args=[expression(xs[0])])
        if node.get('castKind') in {'LValueToRValue', 'NoOp'}:
            return expression(xs[0])
        require(False, 'unsupported binary64 conversion')
    require(ty == 'double', 'expected binary64 expression')
    if kind == 'FloatingLiteral':
        value = float(node['value'])
        require(math.isfinite(value), 'nonfinite double literal')
        return dict(op='literal64', value=value)
    if kind == 'UnaryOperator' and node.get('opcode') in {'+', '-'}:
        value = expression(xs[0])
        return value if node['opcode'] == '+' else dict(op='neg64', args=[value])
    if kind == 'CallExpr':
        ref, args = callee(node)
        require(ref['referencedDecl']['name'] == 'log'
                and qual_type(ref['referencedDecl']) == 'double (double)'
                and len(args) == 1 and qual_type(args[0]) == 'double',
                'unsupported binary64 math declaration')
        return dict(op='log64', args=[expression(args[0])])
    require(kind == 'BinaryOperator' and node.get('opcode') in registry.binary
            and len(xs) == 2 and all(qual_type(x) == 'double' for x in xs),
            'unsupported binary64 expression')
    rule = registry.binary[node['opcode']]
    return dict(op=rule['intent'], spelling=rule['spelling'], args=[expression(x) for x in xs])
