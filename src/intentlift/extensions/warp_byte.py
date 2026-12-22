"""General CUDA warp stage dispatcher."""
from . import cuda
from . import _indexed_atomics
from . import _static_atomic_members
from . import _symbolic_tail
from . import _algebraic_tail
from . import _branch_members
from . import _private_effects


def capture(parsed, context, registry):
    result = registry.first_applicable([
        (_static_atomic_members.capture, (parsed, context, registry)),
        (_indexed_atomics.capture, (parsed, context, registry)),
        (_branch_members.capture, (parsed, context, registry)),
        (_algebraic_tail.capture, (parsed, context, registry)),
        (_symbolic_tail.capture, (parsed, context, registry)),
        (_private_effects.capture, (parsed, context, registry)),
    ])
    if result is not None:
        return result
    return registry.run_component(cuda.capture, parsed, context, registry)


def emit(program, context, registry):
    op = program.get('expression', {}).get('op')
    if op == 'private_effect_dag':
        return registry.run_component(_private_effects.emit, program, context, registry)
    if op == 'static_atomic_members':
        return registry.run_component(_static_atomic_members.emit, program, context, registry)
    if op == 'indexed_atomic_effects':
        return registry.run_component(_indexed_atomics.emit, program, context, registry)
    if op == 'independent_members':
        return registry.run_component(_branch_members.emit, program, context, registry)
    return registry.run_component(registry.stages['intentdsl.emit'].run, program, context, registry)


def register(registry):
    registry.stage('cuda.warp_byte', 'cuda_ast', 'pointwise', capture)
    registry.stage('intentdsl.warp_byte', 'pointwise', 'intentdsl_source', emit)
