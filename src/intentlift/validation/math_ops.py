"""Independently maintained scalar math bindings for the IntentDSL author API."""

import ast
from dataclasses import dataclass


@dataclass(frozen=True)
class MathOperation:
    native: str
    arity: int = 1
    flags: frozenset[str] = frozenset()
    cutile: str | None = None
    result_type: str = 'f32'


APPROXIMATE = frozenset({'approximate'})
APPROXIMATE_WITH_FTZ = APPROXIMATE | {'flush_to_zero'}

# IntentDSL's scalar math signatures here take f32. Classification returns a
# Boolean and explicit FMA remains fused even with implicit contraction off.
MATH_OPERATIONS = {
    'abs': MathOperation('fabsf'),
    'asin': MathOperation('asinf'),
    'cos': MathOperation('cosf', cutile='cos'),
    'erf': MathOperation('erff'),
    'erfc': MathOperation('erfcf'),
    'exp': MathOperation('expf', flags=APPROXIMATE_WITH_FTZ),
    'exp2': MathOperation('exp2f', flags=APPROXIMATE_WITH_FTZ),
    'fdiv': MathOperation('__fdiv_rn', arity=2, flags=APPROXIMATE_WITH_FTZ),
    'fma': MathOperation('fmaf', arity=3),
    'floor': MathOperation('floorf'),
    'isfinite': MathOperation('isfinite', result_type='bool'),
    'isnan': MathOperation('isnan', result_type='bool'),
    'lgamma': MathOperation('lgammaf'),
    'log': MathOperation('logf', flags=APPROXIMATE_WITH_FTZ),
    'log1p': MathOperation('log1pf'),
    'log2': MathOperation('log2f', cutile='log2'),
    'maximum_num': MathOperation('fmaxf', arity=2),
    'pow': MathOperation('powf', arity=2),
    'rsqrt': MathOperation('rsqrtf'),
    'sin': MathOperation('sinf', cutile='sin'),
    'sqrt': MathOperation('sqrtf', flags=APPROXIMATE_WITH_FTZ),
    'tanh': MathOperation('tanhf', flags=APPROXIMATE),
}


def call_location(node):
    return {
        'callee': ast.unparse(node.func)[:160],
        'line': node.lineno,
        'column': node.col_offset + 1,
    }


def check_math_call(operation, node, error, *, native=False):
    details = call_location(node)
    if len(node.args) != operation.arity:
        raise error('generated_program_invalid',
                    f"{details['callee']} requires {operation.arity} positional operands", **details)
    flags = {}
    for keyword in node.keywords:
        if (keyword.arg not in operation.flags or keyword.arg in flags
                or not isinstance(keyword.value, ast.Constant) or type(keyword.value.value) is not bool):
            raise error('generated_program_invalid',
                        f"{details['callee']} requires supported boolean math flags", **details)
        flags[keyword.arg] = keyword.value.value
    if not native and any(flags.values()):
        raise error('bench_unsupported',
                    f"{details['callee']} requests approximate or flush-to-zero execution", **details)
    return flags
