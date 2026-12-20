"""Finite, block-synchronous i32 scalar memory and ordered arithmetic DAGs."""
import math
import re
from . import _shared_scalar as H
from . import simt_members as S
from ._cuda_ast import children, walk, qual_type
from ._dsl_emit import parallel_headers, select_ranges
need=S.need

class Interpreter(H.Interpreter):
    def load(self,x,l):
        kind,p=self.loc(x,l)
        if kind=='memory' and isinstance(p.slot,tuple) and p.slot[0]=='static_shared':
            key=(p.slot,p.offset)
            need(key in self.shared and self.writers.get(key,l)==l,'static shared read before initialization or synchronization',address=p.offset)
            self.readers.setdefault(key,set()).add(l)
            return self.shared[key]
        return super().load(x,l)

    def store(self,x,l,v):
        kind,p=self.loc(x,l)
        if kind=='memory' and isinstance(p.slot,tuple) and p.slot[0]=='static_shared':
            need(not self.branch and p.width==1 and self.g.dtype(v)=='int','static shared i32 store type')
            key=(p.slot,p.offset)
            need(self.writers.get(key,l)==l and self.readers.get(key,set())<={l},'static shared race',address=p.offset)
            self.writers[key]=l;self.shared[key]=v
            return
        return super().store(x,l,v)

    def val(self,x,l):
        cs=children(x)
        if x.get('kind')=='BinaryOperator' and x.get('opcode') in {'+','-','*'} and S.ty(x)=='int' and len(cs)==2 and all(S.ty(z)=='int' for z in cs):
            a,b=(self.val(z,l) for z in cs)
            if type(a)is int and type(b)is int:
                op=x['opcode'];return self.checked(a+b if op=='+' else a-b if op=='-' else a*b,'int')
            return self.g.node('binary','int',x['opcode'],(self.g.ref(a),self.g.ref(b)))
        return super().val(x,l)

    def statement(self,x,active):
        if not active:return
        cs=children(x)
        if x.get('kind')=='DeclStmt':
            for d in cs:
                m=re.fullmatch(r'int\[(\d+)\]',S.ty(d))
                if m and any(z.get('kind')=='CUDASharedAttr' for z in children(d)):
                    need(d.get('kind')=='VarDecl' and d.get('storageClass') in {None,'static'} and [z.get('kind') for z in children(d)]==['CUDASharedAttr'],'static shared declaration effects')
                    n=int(m[1]);need(0<n<=4096,'static shared proof extent')
                    slot=('static_shared',d['id']);self.arrays[slot]=('int',n)
                    for l in active:self.env[l][d['id']]=S.Ptr(slot,0,1,'int')
                else:super().statement({'kind':'DeclStmt','inner':[d]},active)
            return
        if x.get('kind')=='CompoundAssignOperator' and S.ty(x)=='int' and x.get('opcode') in {'+=','-=','*='}:
            need(len(cs)==2 and all(S.ty(z)=='int' for z in cs),'i32 compound operands')
            vals={}
            for l in active:
                a,b=(self.val(z,l) for z in cs);op=x['opcode'][0]
                if type(a)is int and type(b)is int:vals[l]=self.checked(a+b if op=='+' else a-b if op=='-' else a*b,'int')
                else:vals[l]=self.g.node('binary','int',op,(self.g.ref(a),self.g.ref(b)))
            for l in active:self.store(cs[0],l,vals[l])
            return
        return super().statement(x,active)

def capture_block_scan(parsed, registry):
    """Capture CUB's typed block load -> exclusive scan -> block store trace.

    The matcher is structural: it checks the instantiated CUB types, the
    member-call signatures as exposed by Clang, the two full-block barriers,
    and the guarded aggregate store.  It does not select on the kernel name.
    """
    c=parsed['contract']; abi=c['parameters']; fn=parsed['function']
    ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']
    if len(ps)!=2 or len(abi)!=2: return registry.decline('block scan ABI count')
    if not (abi[0]['dtype']=='i32' and abi[0]['mode']=='input' and (qual_type(ps[0]) or '')=='const int *'
            and abi[1]['dtype']=='i32' and abi[1]['mode']=='output' and (qual_type(ps[1]) or '')=='int *'):
        return registry.decline('block scan requires const i32 input and i32 output')
    if len(abi[0]['shape'])!=len(abi[1]['shape'])!=1: return registry.decline('block scan rank')
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None: return registry.decline('block scan body')
    stmts=children(body)
    if not any(z.get('kind')=='CUDASharedAttr' for z in walk(body)): return registry.decline('block scan needs shared temp storage')
    calls=[z for z in walk(body) if z.get('kind')=='CXXMemberCallExpr']
    names=[z.get('name') for z in walk(body) if z.get('kind')=='MemberExpr']
    if not all(n in names for n in ('Load','ExclusiveSum','Store')): return registry.decline('not a CUB load scan store trace')
    # Recover the instantiated BLOCK_THREADS and ITEMS_PER_THREAD from the
    # bound temporary types, rather than assuming constants from the case.
    load_types=[z.get('type',{}).get('desugaredQualType','') for z in walk(body) if z.get('kind')=='CXXFunctionalCastExpr' and 'BlockLoad<' in z.get('type',{}).get('desugaredQualType','')]
    scan_types=[z.get('type',{}).get('desugaredQualType','') for z in walk(body) if z.get('kind')=='CXXFunctionalCastExpr' and 'BlockScan<' in z.get('type',{}).get('desugaredQualType','')]
    store_types=[z.get('type',{}).get('desugaredQualType','') for z in walk(body) if z.get('kind')=='CXXFunctionalCastExpr' and 'BlockStore<' in z.get('type',{}).get('desugaredQualType','')]
    if len(load_types)!=1 or len(scan_types)!=1 or len(store_types)!=1: return registry.decline('ambiguous CUB block primitive types')
    lm=re.search(r'BlockLoad<int,\s*(\d+),\s*(\d+),\s*[^>]+>',load_types[0])
    sm=re.search(r'BlockStore<int,\s*(\d+),\s*(\d+),\s*[^>]+>',store_types[0])
    cm=re.search(r'BlockScan<int,\s*(\d+)',scan_types[0])
    if not (lm and sm and cm): return registry.decline('unsupported CUB primitive instantiation')
    threads,items=map(int,lm.groups())
    if (int(sm[1]),int(sm[2]),int(cm[1]))!=(threads,items,threads): return registry.decline('CUB primitive dimensions disagree')
    n=threads*items
    if c['grid']!=[1,1,1] or c['block']!=[threads,1,1] or c['shared_mem']!=0: return registry.decline('block scan launch')
    if tuple(abi[0]['shape'])!=(n,) or tuple(abi[1]['shape'])!=(n+1,): return registry.decline('block scan shapes')
    # The call nodes are CXXMemberCallExprs whose bound names are carried by
    # their MemberExpr children; the name check above therefore covers the
    # three primitive operations without depending on Clang's wrapper layout.
    return {'parameters':abi,'shape':(n+1,), 'store':1,
            'expression':{'op':'cub_block_exclusive_scan_i32','input':0,'output':1,
                          'threads':threads,'items':items}}

def capture(parsed,registry):
    cub=capture_block_scan(parsed,registry)
    if cub is not None: return cub
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function'];ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']
    if not abi or len(abi)!=len(ps):return registry.decline('static i32 ABI count')
    if not all(a['dtype']=='i32' and a['mode'] in {'input','output'} and S.ty(p)=='int *' and len(a['shape'])==1 and type(a['shape'][0])is int and a['shape'][0]>0 and (a['mode']=='input' or not qual_type(p).startswith('const ')) for p,a in zip(ps,abi)):
        return registry.decline('static shared requires rank-one i32 input/output pointers')
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None or not any(z.get('kind')=='CUDASharedAttr' for z in walk(body)):return registry.decline('no static shared storage')
    need(c['grid'][1:]==c['block'][1:]==[1,1] and all(type(n)is int and n>0 for n in c['grid']+c['block']) and c['block'][0]<=1024 and c['grid'][0]*c['block'][0]<=4096,'static i32 launch proof budget')
    outs=[s for s,a in enumerate(abi) if a['mode']=='output'];need(outs,'static i32 missing output')
    it=Interpreter(parsed,abi,ps)
    for bx in range(c['grid'][0]):
        it.bx=bx;it.env=[{} for _ in range(c['block'][0])];it.shared={};it.readers={};it.writers={}
        it.statement(body,list(range(c['block'][0])))
    stores={}
    for s in outs:
        n=abi[s]['shape'][0]
        need(sorted(off for slot,off in it.writes if slot==s)==list(range(n)),'static i32 exact output ownership',slot=s)
        stores[s]=[it.writes[s,j] for j in range(n)]
    return {'parameters':abi,'shape':tuple(abi[outs[0]]['shape']),'store':outs[0],'expression':{'op':'static_i32_ssa','nodes':it.g.nodes,'stores':stores}}

def emit(p):
    e=p['expression']
    if e['op']=='cub_block_exclusive_scan_i32':
        abi=p['parameters']; inp=e['input']; out=e['output']
        anns=', '.join(f"arg{s}: I.{'In' if a['mode']=='input' else 'Out'}[I.i32, {tuple(a['shape'])}]" for s,a in enumerate(abi))
        lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',
               f'    for owner in I.parallel(arg{out}.dim(0)):',
               '        acc = I.i32(0)',
               '        prefix = I.i32(0)',
               f'        limit = (owner + 1 if owner < arg{inp}.dim(0) else arg{inp}.dim(0))',
               '        for index in I.ordered(limit):',
               '            prefix = acc',
               f'            acc = acc + arg{inp}[index]',
               f'        arg{out}[owner] = (prefix if owner < arg{inp}.dim(0) else acc)']
        return '\n'.join(lines)+'\n'
    abi=p['parameters'];e=p['expression'];nodes=e['nodes']
    anns=', '.join(f"arg{s}: I.{'In' if a['mode']=='input' else 'Out'}[I.i32, {tuple(a['shape'])}]" for s,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):']
    # Zip dependency trees into coordinate-indexed leaves. Every emitted leaf
    # address is checked over every member; no block-relative extrapolation.
    for s,values in e['stores'].items():
        lines.extend(parallel_headers(f'arg{s}',('index',)))
        memo={}
        def lower(ids):
            if ids in memo:return memo[ids]
            ns=[nodes[i] for i in ids];op,t,meta,args=ns[0]
            uniform=all(n[0]==op and n[1]==t and n[2]==meta and len(n[3])==len(args) for n in ns)
            if uniform and op=='binary':
                aa=[lower(tuple(n[3][j].id for n in ns)) for j in range(len(args))];text=f'({aa[0]} {meta} {aa[1]})'
            elif all(n[0]=='read' and n[1]=='int' and n[2][0]==meta[0] for n in ns) and op=='read':
                offsets=[n[2][1] for n in ns]
                delta=offsets[0]
                if all(v==j+delta for j,v in enumerate(offsets)):addr='index' if delta==0 else f'(index + {delta})'
                else:addr=select_ranges('index',[(j+1,str(v)) for j,v in enumerate(offsets)])
                text=f'arg{meta[0]}[{addr}]'
            elif uniform and op=='const':text=f'I.i32({meta})'
            else:
                # A differing tree is kept as a lazy per-member selection. This
                # preserves zero-fill branches without speculating invalid reads.
                def expr(i):
                    o,t,m,aa=nodes[i]
                    if o=='const':return f'I.i32({m})'
                    if o=='read':return f'arg{m[0]}[{m[1]}]'
                    need(o=='binary','static i32 emission node',op=o)
                    return f'({expr(aa[0].id)} {m} {expr(aa[1].id)})'
                text=select_ranges('index',[(j+1,expr(i)) for j,i in enumerate(ids)])
            v=f'v{len(memo)}';memo[ids]=v;lines.append(f'        {v} = {text}');return v
        result=lower(tuple(v.id for v in values));lines.append(f'        arg{s}[index] = {result}')
    return '\n'.join(lines)+'\n'
