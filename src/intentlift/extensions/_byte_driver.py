"""Complete-launch proof and row quotient for byte SIMT engines."""
import math
from . import _byte_simt as B
from . import async_members
from ._cuda_ast import children,walk,qual_type
need=B.need
ty=B.ty

def capture_with(parsed,context,registry,engine):
    abi=parsed['contract']['parameters']; fn=parsed['function']; c=parsed['contract']
    ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']
    if not abi or len(ps)!=len(abi): return async_members.capture(parsed,context,registry)
    for a,p in zip(abi,ps):
        if a['dtype']!='f16' or a['mode'] not in {'input','output'} or ty(p)!='half_t *' or a['name']!=p.get('name') or not a['shape'] or any(type(d) is not int or d<=0 for d in a['shape']) or a['mode']=='output' and (qual_type(p) or '').startswith('const '):
            return async_members.capture(parsed,context,registry)
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None or not any(z.get('kind')=='CUDASharedAttr' for z in walk(body)): return async_members.capture(parsed,context,registry)
    outs=[s for s,a in enumerate(abi) if a['mode']=='output']
    need(outs and len({tuple(abi[s]['shape']) for s in outs})==1,'byte SIMT output domains differ')
    shape=abi[outs[0]]['shape']
    need(len(shape)>=2 and all(d==1 for d in shape[:-2]),'byte SIMT row reuse requires singleton leading dimensions')
    need(c['grid'][1:]==c['block'][1:]==[1,1] and 0<c['block'][0]<=1024 and 0<c['grid'][0]*c['block'][0]<=4096,'byte SIMT launch proof bound')
    it=engine(parsed,abi,ps)
    for bx in range(c['grid'][0]):
        it.bx=bx; it.env=[{} for _ in range(c['block'][0])]
        it.memory={}; it.ready={}; it.epoch=set(); it.shared_reads=set()
        it.statement(body,list(range(c['block'][0])))
        need(not it.groups and not it.pending,'outstanding async copies at return')
    for s in outs:
        need(sorted(off for slot,off in it.writes if slot==s)==list(range(math.prod(abi[s]['shape']))),'byte SIMT output coverage is not exactly once',slot=s)
    rows,cols=shape[-2:]; graph=B.Graph(); stores={}; lives=[]; readsets=[]
    for row in range(rows):
        live=set(); stack=[it.writes[s,row*cols+j] for s in outs for j in range(cols)]
        reads={s:set() for s,a in enumerate(abi) if a['mode']=='input'}
        while stack:
            r=stack.pop()
            if r.id in live: continue
            live.add(r.id); op,t,meta,args=it.g.nodes[r.id]
            if op=='read': reads[meta[0]].add(meta[1])
            stack.extend(args)
        lives.append(live); readsets.append(reads)
    row_slots=set()
    for s,a in enumerate(abi):
        sh=a['shape']
        if a['mode']!='input' or len(sh)<2 or any(d!=1 for d in sh[:-2]) or sh[-2]!=rows: continue
        first=readsets[0][s]; stride=sh[-1]
        if first and all(0<=off<stride for off in first) and all(readsets[row][s]=={row*stride+off for off in first} for row in range(rows)):
            row_slots.add(s)
    for row,live in enumerate(lives):
        memo={}
        for i in sorted(live):
            op,t,meta,args=it.g.nodes[i]
            if op=='read':
                s,off=meta; sh=abi[s]['shape']; coords=[]; rem=off
                for d in reversed(sh): coords.append(rem%d); rem//=d
                coords=list(reversed(coords))
                if s in row_slots:
                    need(coords[-2]==row,'row read address quotient mismatch')
                    op='row_read'; meta=(s,tuple(coords[:-2]),coords[-1])
                else: op='fixed_read'; meta=(s,tuple(coords))
            memo[i]=graph.node(op,t,meta,tuple(memo[a.id] for a in args))
        for s in outs:
            vs=tuple(memo[it.writes[s,row*cols+j].id] for j in range(cols))
            if row==0: stores[s]=vs
            else: need(vs==stores[s],'byte SIMT row dependencies not uniform',slot=s,row=row)
    return {'parameters':abi,'shape':tuple(shape),'store':outs[0],'expression':{'op':'byte_ssa','nodes':graph.nodes,'stores':stores}}
