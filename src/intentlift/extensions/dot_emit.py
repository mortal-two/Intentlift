"""Emit an explicitly ordered tree for checked one-block f32 dot programs."""
from . import intentdsl

def emit(program, context, registry):
    e=program['expression']
    if e['op']!='shared_dot':return intentdsl.emit(program,context,registry)
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',
           'def lifted(arg0: I.In[I.f32, '+str(tuple(program['parameters'][0]['shape']))+'], '
           'arg1: I.In[I.f32, '+str(tuple(program['parameters'][1]['shape']))+'], '
           'arg2: I.Out[I.f32, (1,)]):',
           '    for i in I.parallel(arg2.dim(0)):']
    for lane,row in enumerate(e['sources']):
        lines.append(f'        lane_{lane} = I.f32(0.0)')
        for pos in row:
            lines.append(f'        lane_{lane} = lane_{lane} + (arg0[{pos}] * arg1[{pos}])')
    for level,offset in enumerate(e['offsets']):
        for lane in range(offset):
            # Snapshot the preceding level so all reads match the synchronized tree.
            a=f'lane_{lane}' if level==0 else f'tree_{level-1}_{lane}'
            b=f'lane_{lane+offset}' if level==0 else f'tree_{level-1}_{lane+offset}'
            lines.append(f'        tree_{level}_{lane} = {a} + {b}')
        if level+1<len(e['offsets']):
            for lane in range(offset, e['lanes']):
                prev=f'lane_{lane}' if level==0 else f'tree_{level-1}_{lane}'
                lines.append(f'        tree_{level}_{lane} = {prev}')
    result=f'tree_{len(e["offsets"])-1}_0' if e['offsets'] else 'lane_0'
    lines.append(f'        arg2[i] = {result}')
    return '\n'.join(lines)+'\n'

def register(registry):
    registry.stage('intentdsl.dot_or_emit','pointwise','intentdsl_source',emit)
