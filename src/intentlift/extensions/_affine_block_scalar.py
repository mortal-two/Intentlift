"""Symbolic affine block domains composed with bounded scalar SIMT epochs.

Only block coordinates are symbolic. Control and shared addresses must remain
static. Undefined shared cells are poison and may never reach a global store.
"""
import math
import re
import struct
from dataclasses import dataclass
from . import simt_members as S
from . import _shared_scalar as H
from ._cuda_ast import children, walk, callee, callee_declaration, qual_type
from ._dsl_emit import parallel_headers
need=S.need
ty=S.ty

@dataclass(frozen=True)
class Affine:
    coefficients: tuple
    dtype: str

class Interpreter(H.Interpreter):
    def __init__(self, parsed, abi, ps):
        super().__init__(parsed,abi,ps)
        self.launch=parsed['contract']
        self.c=dict(self.launch,block=[math.prod(self.launch['block']),1,1])
        self.symbolic_stores={}
        self.call_stack=[]

    def bounds(self,a):
        c=a.coefficients
        lo=hi=c[3]
        for x,n in zip(c[:3],self.launch['grid']):
            lo+=min(0,x*(n-1));hi+=max(0,x*(n-1))
        return lo,hi

    def affine(self,v,t):
        return v if isinstance(v,Affine) else Affine((0,0,0,self.integer(v)),t)

    def make_affine(self,c,t):
        a=Affine(tuple(c),t);lo,hi=self.bounds(a)
        # Unsigned affine values are bit-pattern expressions. Keep a signed
        # representative only within i32; consumers needing unsigned numeric
        # order must separately prove a nonnegative representative.
        need(-(1<<31)<=lo<=hi<(1<<31),'affine i32 representation range',lower=lo,upper=hi)
        return a

    def store(self,x,l,v):
        kind,p=self.loc(x,l)
        if kind=='scalar' and ty(x) in {'int','unsigned int'} and isinstance(v,Affine):
            need(v.dtype==ty(x),'affine assignment type');self.env[l][p]=v;return
        if kind=='memory' and type(p.slot)is int:
            need(not self.branch and self.abi[p.slot]['mode']=='output' and p.width==1 and self.g.dtype(v)==p.base,'affine global store effects')
            a=self.affine(p.offset,'unsigned int');key=(p.slot,a.coefficients)
            need(key not in self.symbolic_stores,'duplicate affine output write')
            self.symbolic_stores[key]=self.g.ref(v);return
        return super().store(x,l,v)

    def loc(self,x,l):
        if x.get('kind')=='ArraySubscriptExpr':
            cs=children(x);p=self.val(cs[0],l);a=self.val(cs[1],l)
            if isinstance(p,S.Ptr) and type(p.slot)is int and isinstance(a,Affine):
                need(p.offset==0 and p.width==1 and ty(x)==p.base,'affine direct scalar subscript')
                lo,hi=self.bounds(a)
                need(0<=lo<=hi<math.prod(self.abi[p.slot]['shape']),'affine global address range',lower=lo,upper=hi)
                return 'memory',S.Ptr(p.slot,a,1,p.base)
        return super().loc(x,l)

    def load(self,x,l):
        kind,p=self.loc(x,l)
        if kind=='memory' and type(p.slot)is tuple and p.slot[0]=='static_shared':
            key=(p.slot,p.offset)
            if key not in self.shared:
                need(self.writers.get(key,l)==l,'unsynchronized shared cell')
                self.readers.setdefault(key,set()).add(l)
                return self.g.node('poison','float',key)
        return super().load(x,l)

    def val(self,x,l):
        k=x.get('kind');cs=children(x);t=ty(x)
        if k=='PseudoObjectExpr':
            refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind')=='DeclRefExpr'}
            ms={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
            need(len(refs)==len(ms)==1,'ambiguous affine launch builtin')
            name,dt=next(iter(refs));axis=next(iter(ms))
            need(dt=='const __cuda_builtin_'+name+'_t' and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'affine builtin declaration')
            j='xyz'.index(axis[-1]);b=self.launch['block']
            if name=='blockIdx':return self.make_affine(tuple(int(i==j) for i in range(3))+(0,),'unsigned int')
            if name=='threadIdx':return (l%b[0],l//b[0]%b[1],l//(b[0]*b[1]))[j]
            need(name in {'blockDim','gridDim'},'unknown affine builtin')
            return self.launch['block' if name=='blockDim' else 'grid'][j]
        if k=='CXXFunctionalCastExpr':
            need(len(cs)==1 and x.get('castKind') in {'IntegralCast','NoOp'} and t in {'int','unsigned int'},'functional integer conversion')
            return self.val(dict(x,kind='CStyleCastExpr'),l)
        if k in {'ImplicitCastExpr','CStyleCastExpr','CXXStaticCastExpr'} and len(cs)==1:
            ck=x.get('castKind')
            if ck in {'IntegralCast','IntegralToFloating'}:
                v=self.val(cs[0],l)
                if isinstance(v,Affine):
                    if ck=='IntegralCast':
                        need(t in {'int','unsigned int'} and v.dtype in {'int','unsigned int'},'affine integer cast')
                        return self.make_affine(v.coefficients,t)
                    lo,hi=self.bounds(v)
                    need(t=='float' and (v.dtype=='int' or lo>=0),'affine float conversion unsigned range')
                    a=self.g.node('affine','int',v.coefficients)
                    return self.g.node('cast','float',args=(a,))
        if k=='BinaryOperator' and x.get('opcode')!='=' and len(cs)==2:
            a,b=(self.val(z,l) for z in cs);op=x.get('opcode')
            if isinstance(a,Affine) or isinstance(b,Affine):
                need(ty(cs[0])==ty(cs[1])==t and t in {'int','unsigned int'} and op in {'+','-','*'},'non-affine block-dependent operation',opcode=op)
                aa,bb=self.affine(a,t),self.affine(b,t)
                if op in {'+','-'}:c=tuple(v+(1 if op=='+' else -1)*w for v,w in zip(aa.coefficients,bb.coefficients))
                else:
                    need(not any(aa.coefficients[:3]) or not any(bb.coefficients[:3]),'nonlinear affine product')
                    if any(bb.coefficients[:3]):aa,bb=bb,aa
                    c=tuple(v*bb.coefficients[3] for v in aa.coefficients)
                return self.make_affine(c,t)
            if op=='/' and t=='float':
                need(all(self.g.nodes[z.id][0]=='const' and self.g.dtype(z)=='float' for z in (a,b)),'only constant FP32 division supported')
                av,bv=(self.g.nodes[z.id][2] for z in (a,b));need(bv!=0,'constant float division zero')
                value=struct.unpack('f',struct.pack('f',av/bv))[0]
                return self.g.node('const','float',value)
        if k=='CallExpr':
            f,args=callee(x);d=callee_declaration(f);key=d.get('id');name=d['name']
            if key in self.functions:
                fn=self.functions[key];ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl'];bs=[z for z in children(fn) if z.get('kind')=='CompoundStmt']
                need(key not in self.call_stack and len(args)==len(ps) and len(bs)==1 and t=='float' and all(ty(p)==ty(a) and ty(p) in {'int','unsigned int','float'} for p,a in zip(ps,args)),'affine scalar helper signature',declaration=key)
                ss=children(bs[0]);need(ss and ss[-1].get('kind')=='ReturnStmt' and len(children(ss[-1]))==1 and all(z.get('kind')=='DeclStmt' for z in ss[:-1]),'scalar helper must contain locals and return')
                values=[self.val(a,l) for a in args];old=self.env[l];active,cache=self.active,self.cache
                self.env[l]={p['id']:v for p,v in zip(ps,values)};self.call_stack.append(key)
                try:
                    for z in ss[:-1]:self.statement(z,[l])
                    return self.val(children(ss[-1])[0],l)
                finally:
                    self.call_stack.pop();self.env[l]=old;self.active,self.cache=active,cache
            if name in {'__shfl_down_sync','__shfl_up_sync'}:
                need(key not in self.functions and t=='float' and qual_type(d)=='float (unsigned int, float, unsigned int, int)' and len(args)==4 and [ty(a) for a in args]==['unsigned int','float','unsigned int','int'],'relative shuffle declaration',declaration=key)
                epoch=id(x)
                if epoch not in self.cache:
                    active=set(self.active)
                    need(not self.branch and all(l//32*32+q in active for l in active for q in range(32)),'relative shuffle requires complete warps')
                    sources={}
                    for q in self.active:
                        need(self.integer(self.val(args[0],q))==0xffffffff,'relative shuffle full mask required')
                        width_arg=args[3]
                        if width_arg.get('kind')=='CXXDefaultArgExpr':
                            refs=[z for z in walk(width_arg) if z.get('kind')=='DeclRefExpr']
                            need(len(refs)==1 and refs[0].get('referencedDecl',{}).get('name')=='warpSize' and qual_type(refs[0])=='const int','relative shuffle SDK default width')
                            width=32
                        else:width=self.integer(self.val(width_arg,q))
                        delta=self.integer(self.val(args[2],q));need(width in {1,2,4,8,16,32} and delta>=0,'relative shuffle width/delta')
                        pos=q%width;dst=pos+(delta if name=='__shfl_down_sync' else -delta)
                        sources[q]=q-pos+dst if 0<=dst<width else q
                    vs={q:self.val(args[1],q) for q in self.active}
                    self.cache[epoch]={q:vs[sources[q]] for q in self.active}
                return self.cache[epoch][l]
        return super().val(x,l)

    def statement(self,x,active):
        if not active:return
        k=x.get('kind');cs=children(x)
        if k=='DeclStmt':
            for d in cs:
                m=re.fullmatch(r'float\[(\d+)\]',ty(d));init=children(d)
                if m and any(z.get('kind')=='CUDASharedAttr' for z in init):
                    need(d.get('storageClass') in {None,'static'} and len(init)==1 and active==list(range(self.c['block'][0])),'static shared array declaration')
                    n=int(m[1]);need(0<n<=4096,'static shared array extent');slot=('static_shared',d['id']);self.arrays[slot]=('float',n)
                    for l in active:self.env[l][d['id']]=S.Ptr(slot,0,1,'float')
                else:super().statement({'kind':'DeclStmt','inner':[d]},active)
            return
        if k=='CompoundAssignOperator' and x.get('opcode')=='/=':
            need(len(cs)==2 and ty(x)==ty(cs[0])==ty(cs[1])=='int','private integer division assignment')
            vals={}
            for l in active:
                a,b=(self.integer(self.val(z,l)) for z in cs)
                need(b!=0,'integer division assignment zero divisor');v=abs(a)//abs(b);vals[l]=self.checked(-v if (a<0)!=(b<0) else v,'int')
            for l,v in vals.items():self.store(cs[0],l,v)
            return
        return super().statement(x,active)


def capture(parsed,context,registry):
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function'];ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']
    if len(abi)!=1 or len(ps)!=1:return registry.decline('affine block executor requires one output')
    a,p=abi[0],ps[0]
    if a['dtype']!='f32' or a['mode']!='output' or ty(p)!='float *' or qual_type(p).startswith('const ') or len(a['shape'])!=1 or any(type(n)is not int or n<=0 for n in a['shape']):return registry.decline('affine block executor requires rank-one FP32 output ABI')
    if not any(z.get('kind')=='CUDASharedAttr' for z in walk(fn)):return registry.decline('no block shared state')
    need(c['shared_mem']==0 and all(type(n)is int and n>0 for n in c['grid']+c['block']) and math.prod(c['block'])<=1024 and math.prod(c['block'])%32==0,'affine block launch domain')
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None);need(body is not None,'affine kernel body')
    it=Interpreter(parsed,abi,ps);it.env=[{} for _ in range(math.prod(c['block']))]
    it.statement(body,list(range(math.prod(c['block']))))
    count=math.prod(c['grid']);n=math.prod(a['shape']);need(n%count==0,'affine output block extent');stride=n//count
    base=(stride,stride*c['grid'][0],stride*c['grid'][0]*c['grid'][1]);stores={}
    for (slot,coeff),r in it.symbolic_stores.items():
        need(slot==0 and coeff[:3]==base and 0<=coeff[3]<stride,'affine output ownership mapping',coefficients=coeff)
        stores[coeff[3]]=r
    need(sorted(stores)==list(range(stride)),'affine output exact full-grid coverage')
    live=set()
    def visit(r):
        if r.id in live:return
        live.add(r.id);op,t,meta,args=it.g.nodes[r.id]
        need(op!='poison','uninitialized shared cell reaches output',address=meta)
        for z in args:visit(z)
    for r in stores.values():visit(r)
    return {'parameters':abi,'store':0,'shape':tuple(a['shape']),'expression':{'op':'affine_block_ssa','nodes':it.g.nodes,'live':live,'stores':stores,'grid':tuple(c['grid']),'stride':stride}}


def emit(program,context,registry):
    e=program['expression'];nodes=e['nodes'];g=e['grid'];stride=e['stride']
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f"def lifted(arg0: I.Out[I.f32, {program['shape']}]):",*parallel_headers('arg0',('member',)),f'        block = member // {stride}',f'        bx = I.cast(block % {g[0]}, I.i32)',f'        by = I.cast((block // {g[0]}) % {g[1]}, I.i32)',f'        bz = I.cast(block // {g[0]*g[1]}, I.i32)']
    for i,(op,t,meta,args) in enumerate(nodes):
        if i not in e['live']:continue
        ns=[f'v{z.id}' for z in args]
        if op=='affine':text='('+' + '.join([f'{v} * I.i32({c})' for v,c in zip(('bx','by','bz'),meta[:3]) if c]+[f'I.i32({meta[3]})'])+')'
        elif op=='const':text=f'I.f32({meta!r})' if t=='float' else f'I.i32({meta})' if t=='int' else str(bool(meta))
        elif op=='cast':text=f'I.cast({ns[0]}, I.f32)'
        elif op=='binary':text=f'({ns[0]} {meta} {ns[1]})'
        elif op=='neg':text=f'(-{ns[0]})'
        elif op=='select':text=f'({ns[1]} if {ns[0]} else {ns[2]})'
        else:need(False,'affine block unsupported graph emission',operation=op)
        lines.append(f'        v{i} = {text}')
    from ._dsl_emit import select_ranges
    value=select_ranges(f'(member % {stride})',[(off+1,f'v{r.id}') for off,r in sorted(e['stores'].items())])
    lines.append(f'        arg0[member] = {value}')
    return '\n'.join(lines)+'\n'
