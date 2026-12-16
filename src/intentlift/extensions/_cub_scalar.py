"""Bounded scalar CUB block sums composed with the member DAG executor."""
import re
from . import cooperative_members as b
from ._cuda_ast import children as ch, walk, qual_type as qt, callee, callee_declaration

class Machine(b.Machine):
    def integer(self,v,ty):
        ty=ty.removeprefix('const ')
        if ty in {'size_t','unsigned long'}:
            b.check(type(v) in {int,bool},'concrete unsigned schedule')
            return int(v) % (1<<64)
        return super().integer(v,ty)
    def binary(self,op,a,c,ty):
        if ty in {'size_t','unsigned long'}:
            b.check(type(a)==type(c)==int,'concrete wide schedule')
            if op in {'+','-','*'}:
                return self.integer({'+':lambda:a+c,'-':lambda:a-c,'*':lambda:a*c}[op](),ty)
        return super().binary(op,a,c,ty)
    def local(self,n,t):
        cs=ch(n);a=self.expr(cs[0],t);i=self.expr(cs[1],t)
        b.check(isinstance(a,list) and type(i)==int and 0<=i<len(a),'private array bounds')
        return a,i
    def expr(self,n,t):
        k=n.get('kind');cs=ch(n)
        if k=='InitListExpr' and qt(n)=='float' and not cs:return self.constant(0)
        if k=='ImplicitCastExpr' and n.get('castKind')=='ArrayToPointerDecay':
            b.check(len(cs)==1 and isinstance(self.expr(cs[0],t),list),'private array decay')
            return self.expr(cs[0],t)
        if k=='PseudoObjectExpr':
            refs=[x for x in walk(n) if x.get('kind')=='DeclRefExpr']
            names={x.get('referencedDecl',{}).get('name') for x in refs}
            if names in ({'blockDim'},{'gridDim'}):
                name=next(iter(names))
                b.check(all(b.canonical_type(x)=='const __cuda_builtin_'+name+'_t' for x in refs) and {x.get('name') for x in walk(n) if x.get('kind')=='MemberExpr'}=={'__fetch_builtin_x'},'launch dimension binding')
                return self.ct['block' if name=='blockDim' else 'grid'][0]
        if k=='ArraySubscriptExpr':
            a=self.expr(cs[0],t)
            if isinstance(a,list):
                a,i=self.local(n,t);b.check(self.isv(a[i]),'initialized private element');return a[i]
        if k=='CXXMemberCallExpr' and cs and cs[0].get('name')=='Sum':
            args=cs[1:]
            b.check(cs[0].get('referencedMemberDecl') and len(ch(cs[0]))==1 and len(args)==1 and qt(args[0])=='float' and qt(n)=='float','CUB scalar Sum signature')
            recv=ch(cs[0])[0]
            ty=b.canonical_type(recv)
            b.check(ty==f'cub::BlockReduce<float, {self.width}>' and self.width%32==0,'default CUB warp reduction type')
            while recv.get('kind') in {'MaterializeTemporaryExpr','CXXFunctionalCastExpr'}:
                b.check(len(ch(recv))==1,'CUB receiver wrapper');recv=ch(recv)[0]
            b.check(recv.get('kind')=='CXXConstructExpr' and recv.get('ctorType',{}).get('qualType')=='void (TempStorage &)' and len(ch(recv))==1,'CUB storage constructor')
            storage=self.expr(ch(recv)[0],t)
            b.check(isinstance(storage,tuple) and storage[0]=='storage' and storage[2]==ty+'::TempStorage','CUB storage binding')
            start=t//self.width*self.width;ts=list(range(start,start+self.width))
            b.check(set(ts)<=self.active,'complete block participation')
            vals=[self.expr(args[0],u) for u in ts]
            b.check(all(self.isv(v) for v in vals),'CUB f32 values')
            aggregates=[]
            for base in range(0,self.width,32):
                vs=vals[base:base+32]
                for off in (1,2,4,8,16):vs=[self.node('+',v[1],vs[i+off][1]) if i+off<32 else v for i,v in enumerate(vs)]
                aggregates.append(vs[0])
            total=aggregates[0]
            for v in aggregates[1:]:total=self.node('+',total[1],v[1])
            return total if t==start else None
        return super().expr(n,t)
    def statement(self,n,tids):
        k=n.get('kind');cs=ch(n)
        if k=='AttributedStmt':
            ss=[x for x in cs if not x.get('kind','').endswith('Attr')]
            b.check(len(ss)==1,'loop attribute wrapper');return self.statement(ss[0],tids)
        if k=='DeclStmt':
            for d in cs:
                if d.get('kind')=='TypedefDecl':continue
                ty=b.canonical_type(d);xs=ch(d)
                if any(x.get('kind')=='CUDASharedAttr' for x in xs):
                    b.check(ty==f'cub::BlockReduce<float, {self.width}>::TempStorage' and len(xs)==2 and xs[0].get('kind')=='CXXConstructExpr' and not ch(xs[0]) and xs[0].get('ctorType',{}).get('qualType')=='void () noexcept','opaque SDK shared storage')
                    for t in tids:self.env[t][d['id']]=('storage',d['id'],ty)
                elif re.fullmatch(r'float\[\d+\]',ty):
                    count=int(ty[6:-1]);b.check(not xs and 0<count<=1024,'bounded uninitialized private array')
                    for t in tids:self.env[t][d['id']]=[None]*count
                else:super().statement(dict(n,inner=[d]),tids)
            return
        if k=='UnaryOperator' and n.get('opcode')=='++':
            b.check(len(cs)==1 and cs[0].get('kind')=='DeclRefExpr','local increment')
            key=cs[0]['referencedDecl']['id']
            for t in tids:self.env[t][key]=self.integer(self.expr(cs[0],t)+1,qt(n))
            return
        if k=='BinaryOperator' and n.get('opcode')=='=' and cs[0].get('kind')=='ArraySubscriptExpr':
            for t in tids:
                v=self.expr(cs[1],t);a=self.expr(ch(cs[0])[0],t)
                if isinstance(a,list):
                    a,i=self.local(cs[0],t);b.check(self.isv(v),'private f32 assignment');a[i]=v
                else:self.store(self.binary('+',a,self.expr(ch(cs[0])[1],t),'float *'),v,t)
            return
        return super().statement(n,tids)

def capture(parsed,context,registry):
    if not any(x.get('kind')=='CXXMemberCallExpr' and ch(x) and ch(x)[0].get('name')=='Sum' for x in walk(parsed['function'])):return None
    try:return Machine(parsed).capture()
    except b.Unmatched as e:
        from intentlift.core.errors import require
        require(False,'CUB scalar member proof failed',kind='capability_missing',check=str(e))
