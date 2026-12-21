"""Trailing-axis equivalence proof for concrete scalar DAGs and sparse stores."""
import math
import itertools
from . import simt_members as S
from ._dsl_emit import parallel_headers, select_ranges


def normalize(abi, graph, stores):
    if len(stores)!=1:return None
    s=next(iter(stores));shape=tuple(abi[s]['shape'])
    if len(shape)<2:return None
    width=shape[-1];mapping=stores[s]
    # This optional emitter does not model old InOut dependencies.
    seen=set()
    def immutable(r):
        if r.id in seen:return True
        seen.add(r.id)
        op,t,meta,args=graph.nodes[r.id]
        return (op!='read' or abi[meta[0]]['mode']=='input') and all(immutable(a) for a in args)
    if not all(immutable(r) for r in mapping.values()):return None
    prefixes=sorted({off//width for off in mapping})
    if any(any(p*width+j not in mapping for j in range(width)) for p in prefixes):return None
    g=S.Graph();memo={}
    def convert(r,col):
        key=(r.id,col)
        if key in memo:return memo[key]
        op,t,meta,args=graph.nodes[r.id]
        if op=='read':
            slot,off=meta;dims=abi[slot]['shape']
            if dims[-1]==width and off%width==col:
                op='axis_read';meta=(slot,off//width)
            elif abi[slot]['mode']=='inout':
                raise ValueError('nonuniform inout read')
        z=g.node(op,t,meta,tuple(convert(a,col) for a in args));memo[key]=z;return z
    # Sparse domains must be Cartesian products of full axes or fixed points.
    domains=[sorted({p//math.prod(shape[j+1:-1])%n for p in prefixes}) for j,n in enumerate(shape[:-1])]
    if any(len(ds) not in {1,n} for ds,n in zip(domains,shape)):return None
    actual={sum(v*math.prod(shape[j+1:-1]) for j,v in enumerate(co)) for co in itertools.product(*domains)}
    if actual!=set(prefixes):return None
    values={}
    try:
        for p in prefixes:
            first=convert(mapping[p*width],0)
            if any(convert(mapping[p*width+j],j)!=first for j in range(1,width)):return None
            values[p]=first
    except ValueError:return None
    return {'parameters':abi,'shape':shape,'store':s,'expression':{'op':'block_scalar_ssa','nodes':g.nodes,'stores':stores,'uniform_values':values,'uniform_domains':domains}}


def emit(p):
    abi=p['parameters'];shape=p['shape'];s=p['store'];e=p['expression'];values=e['uniform_values'];nodes=e['nodes']
    domains=e['uniform_domains']
    # Full axes include extent-one dimensions: Out stores must carry the
    # complete parallel coordinate even when that coordinate is unique.
    axes=[j for j,ds in enumerate(domains) if len(ds)==shape[j]]+[len(shape)-1]
    coords=tuple('c'+str(j) if j in axes else str(domains[j][0]) for j in range(len(shape)))
    anns=', '.join(f"arg{i}: I.{'In' if a['mode']=='input' else 'InOut' if a['mode']=='inout' else 'Out'}[I.{a['dtype']}, {tuple(a['shape'])}]" for i,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*parallel_headers('arg'+str(s),tuple(coords[j] for j in axes),axes=axes)]
    linear='(' + (' + '.join(f'{coords[j]} * {math.prod([len(ds) for ds in domains[j+1:]])}' for j in axes[:-1]) or '0') + ')'
    dense=[]
    for co in itertools.product(*domains):
        prefix=sum(v*math.prod(shape[j+1:-1]) for j,v in enumerate(co))
        dense.append(values[prefix])
    indent='    '*(len(axes)+1)
    live=set()
    def visit(r):
        if r.id in live:return
        live.add(r.id)
        for a in nodes[r.id][3]:visit(a)
    for r in values.values():visit(r)
    for i,(op,t,meta,args) in enumerate(nodes):
        if i not in live:continue
        if op in {'read','axis_read'}:
            slot,off=meta;dims=abi[slot]['shape']
            if op=='axis_read':
                subs=[str(off//math.prod(dims[j+1:-1])%d) for j,d in enumerate(dims[:-1])]+[coords[-1]]
            else:subs=[str(off//math.prod(dims[j+1:])%d) for j,d in enumerate(dims)]
            text=f"arg{slot}[{', '.join(subs)}]"
            S.need(abi[slot]['mode']=='input','uniform emitter currently requires immutable dependencies')
        elif op=='const':
            S.need(t in {'float','int'},'uniform scalar constant type');text=f"I.{'f32' if t=='float' else 'i32'}({meta!r})"
        elif op=='binary':text=f'(v{args[0].id} {meta} v{args[1].id})'
        elif op=='neg':
            S.need(t=='float' and len(args)==1 and nodes[args[0].id][1]=='float','uniform FP32 negation types')
            text=f'(I.f32(-0.0) - v{args[0].id})'
        else:S.need(False,'uniform scalar DAG operation',op=op)
        lines.append(indent+f'v{i} = {text}')
    value=select_ranges(linear,[(i+1,f'v{r.id}') for i,r in enumerate(dense)])
    lines.append(indent+f"arg{s}[{', '.join(coords)}] = {value}")
    return '\n'.join(lines)+'\n'
