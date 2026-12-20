"""Direct warp register gathers composed with the bounded typed SIMT executor."""
import math
from . import simt_members as S
from . import _shared_scalar
from ._cuda_ast import children, walk, callee, callee_declaration, qual_type
need=S.need
ty=S.ty

class Interpreter(S.Interpreter):
    def checked(self, v, t):
        if t == 'unsigned long': return int(v) % (1 << 64)
        return super().checked(v, t)

    def integer(self, v):
        if isinstance(v, S.Ref):
            op,t,meta,args = self.g.nodes[v.id]
            need(t == 'int', 'static integer proof requires integer SSA')
            if op == 'const': return meta
            need(op == 'binary' and meta in {'+', '-', '*'}, 'integer SSA is not statically provable')
            a,b = (self.integer(z) for z in args)
            return self.checked({'+':lambda:a+b, '-':lambda:a-b, '*':lambda:a*b}[meta](), t)
        return super().integer(v)

    def statement(self, x, active):
        cs=children(x); k=x.get('kind')
        if not active: return
        if k == 'DeclStmt' and all(d.get('type',{}).get('desugaredQualType',ty(d))=='unsigned long' for d in cs):
            for d in cs:
                need(d.get('kind')=='VarDecl' and not d.get('storageClass') and len(children(d))==1, 'unsigned address local declaration')
                for l in active: self.env[l][d['id']]=self.val(children(d)[0],l)
            return
        if k == 'ForStmt':
            need(len(cs)==5 and cs[1]=={} and cs[0].get('kind')=='DeclStmt' and cs[2].get('kind')=='BinaryOperator' and (cs[3].get('kind')=='CompoundAssignOperator' or cs[3].get('kind')=='UnaryOperator' and cs[3].get('opcode')=='++'), 'bounded shuffle loop structure')
            self.statement(cs[0],active)
            for count in range(1025):
                live=[l for l in active if self.integer(self.val(cs[2],l))]
                if not live: return
                need(count<1024,'shuffle loop proof budget')
                self.statement(cs[4],live)
                self.statement(cs[3],live)
            return
        if k == 'CompoundAssignOperator':
            self.steps+=len(active); need(self.steps<=1000000,'shuffle statement proof budget')
            self.active=active; self.cache={}
            op=x.get('opcode')
            need(len(cs)==2 and op in {'+=','-=','*='} and ty(x)==ty(cs[0])==ty(cs[1])=='int' and cs[0].get('kind')=='DeclRefExpr', 'typed private integer compound assignment')
            # Compute every RHS before any write: collective operands are a
            # snapshot of the whole participating epoch, including the LHS.
            vals={}
            for l in active:
                a,b=self.val(cs[0],l),self.val(cs[1],l)
                av,bv=self.integer(a),self.integer(b)
                z=self.checked({'+=':lambda:av+bv,'-=':lambda:av-bv,'*=':lambda:av*bv}[op](),'int')
                vals[l]=self.g.node('binary','int',op[0],(self.g.ref(a),self.g.ref(b))) if isinstance(a,S.Ref) or isinstance(b,S.Ref) else z
            for l in active: self.store(cs[0],l,vals[l])
            return
        return super().statement(x,active)

    def val(self,x,lane):
        if x.get('type',{}).get('desugaredQualType')=='unsigned long' and x.get('kind') in {'ImplicitCastExpr','CStyleCastExpr','CXXStaticCastExpr'}:
            cs=children(x); need(len(cs)==1,'unsigned address cast arity')
            ck=x.get('castKind')
            need(ck in {'IntegralCast','LValueToRValue','NoOp'},'unsigned address cast kind')
            v=self.val(cs[0],lane)
            return self.checked(self.integer(v),'unsigned long') if ck=='IntegralCast' else v
        if x.get('kind')=='CallExpr':
            f,args=callee(x);d=callee_declaration(f)
            if d['name'] in {'__shfl_sync','__shfl_xor_sync'}:
                t=ty(x)
                need(t in {'float','int'} and qual_type(d)==f'{t} (unsigned int, {t}, int, int)' and len(args)==4 and [ty(a) for a in args]==['unsigned int',t,'int','int'],'direct shuffle signature',declaration=d.get('id'))
                need(d.get('id') not in self.functions,'source-defined shuffle is not an SDK intrinsic')
                key=id(x)
                if key not in self.cache:
                    active=set(self.active)
                    need(not self.branch and all((l//32*32+q) in active for l in active for q in range(32)),'shuffle requires complete active warps')
                    src={}
                    for l in self.active:
                        mask=self.integer(self.val(args[0],l))
                        a=args[3]
                        if a.get('kind')=='CXXDefaultArgExpr':
                            cc=children(a)
                            need(len(cc)==1 and cc[0].get('kind')=='ImplicitCastExpr' and cc[0].get('castKind')=='LValueToRValue' and len(children(cc[0]))==1,'shuffle default width wrapper')
                            ref=children(cc[0])[0];decl=ref.get('referencedDecl',{})
                            need(ref.get('kind')=='DeclRefExpr' and decl.get('name')=='warpSize' and qual_type(ref)=='const int' and decl.get('id') not in self.local_ids,'shuffle default must be CUDA warpSize')
                            width=32
                        else: width=self.integer(self.val(a,l))
                        need(mask==0xffffffff and width in {1,2,4,8,16,32},'unsupported shuffle participation mask or width',mask=mask,width=width)
                        index=self.integer(self.val(args[2],l))
                        need(index>=0,'negative shuffle source lane unsupported')
                        if d['name']=='__shfl_xor_sync':
                            need(width==32 and index<32,'XOR shuffle requires full width and in-warp mask')
                            src[l]=l ^ index
                        else: src[l]=l//32*32+(l%32//width)*width+index%width
                    # Snapshot all register operands before any destination is
                    # assigned. Nested gathers share the statement epoch cache.
                    values={l:self.val(args[1],l) for l in self.active}
                    need(all(self.g.dtype(v)==t for v in values.values()),'shuffle register operand type')
                    if t=='int': values={l:self.g.ref(v) for l,v in values.items()}
                    self.cache[key]={l:values[src[l]] for l in self.active}
                return self.cache[key][lane]
        return super().val(x,lane)


def capture(parsed,context,registry):
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function']
    ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']
    if not abi or len(ps)!=len(abi):return registry.decline('shuffle ABI count mismatch')
    for p,a in zip(ps,abi):
        if a['dtype'] not in {'f32','i32'} or a['mode'] not in {'input','output'} or ty(p)!= {'f32':'float *','i32':'int *'}[a['dtype']] or p.get('name')!=a['name'] or not 1<=len(a['shape'])<=4 or any(type(n)is not int or n<=0 for n in a['shape']) or a['mode']=='output' and qual_type(p).startswith('const '):return registry.decline('not an immutable-input FP32 shuffle ABI')
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None or not any(z.get('kind')=='DeclRefExpr' and z.get('referencedDecl',{}).get('kind')=='FunctionDecl' and z.get('referencedDecl',{}).get('name')in {'__shfl_sync','__shfl_xor_sync'} for z in walk(body)):return registry.decline('no direct warp gather')
    # The initial domain is straight-line private scalar work. Other control
    # belongs to existing executors until its collective epochs are proved.
    if any(z.get('kind') in {'WhileStmt','DoStmt','IfStmt','ConditionalOperator'} or z.get('storageClass') for z in walk(body)):return registry.decline('shuffle executor requires straight-line private work')
    need(c['shared_mem']==0 and c['grid'][1:]==[1,1] and c['block'][1:]==[1,1] and all(type(n)is int and n>0 for n in c['grid']+c['block']) and c['block'][0]<=1024 and c['block'][0]%32==0 and c['grid'][0]*c['block'][0]<=4096,'shuffle finite launch domain')
    outs=[i for i,a in enumerate(abi) if a['mode']=='output'];need(outs,'shuffle needs output')
    it=Interpreter(parsed,abi,ps);it.functions=parsed.get('device_functions',{});it.local_ids={z['id'] for z in walk(fn) if z.get('kind') in {'VarDecl','ParmVarDecl'} and 'id' in z}
    for bx in range(c['grid'][0]):
        it.bx=bx;it.env=[{} for _ in range(c['block'][0])]
        it.statement(body,list(range(c['block'][0])))
    stores={}
    for s in outs:
        n=math.prod(abi[s]['shape']);need(n<=4096 and sorted(off for slot,off in it.writes if slot==s)==list(range(n)),'shuffle exact output coverage',slot=s)
        stores[s]={i:it.writes[s,i] for i in range(n)}
    s=outs[0]
    return {'parameters':abi,'shape':tuple(abi[s]['shape']),'store':s,'expression':{'op':'block_scalar_ssa','nodes':it.g.nodes,'stores':stores}}
