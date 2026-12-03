"""Emit checked warp-local schedules and shared-dot schedules."""
from intentlift.core.dsl_output import parallel_headers
from . import intentdsl

def emit(program, context, registry):
    e=program['expression']
    if e['op']=='warp_locals':
        params=program['parameters']
        types={'input':'In','output':'Out','inout':'InOut'}
        args=', '.join(f"arg{i}: I.{types[p['mode']]}[I.{p['dtype']}, {tuple(p['shape'])}]"
                       for i,p in enumerate(params))
        out=f"arg{program['store']}"
        lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',
               f'def lifted({args}):',*parallel_headers(out, ('row','col'))]
        lines.extend('            '+line for line in e['lines'])
        values=e['values']
        result=values[-1]
        for lane in reversed(range(len(values)-1)):
            result=f'({values[lane]} if col == {lane} else {result})'
        lines.append(f'            {out}[row, col] = {result}')
        return '\n'.join(lines)+'\n'
    if e['op']!='shared_dot':return intentdsl.emit(program,context,registry)
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',
           'def lifted(arg0: I.In[I.f32, '+str(tuple(program['parameters'][0]['shape']))+'], '
           'arg1: I.In[I.f32, '+str(tuple(program['parameters'][1]['shape']))+'], '
           'arg2: I.Out[I.f32, (1,)]):',
           *parallel_headers('arg2', ('i',))]
    for lane,row in enumerate(e['sources']):
        lines.append(f'        lane_{lane} = I.f32(0.0)')
        for pos in row:
            lines.append(f'        lane_{lane} = lane_{lane} + (arg0[{pos}] * arg1[{pos}])')
    for level,offset in enumerate(e['offsets']):
        for lane in range(offset):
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
