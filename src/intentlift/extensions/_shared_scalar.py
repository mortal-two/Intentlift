"""Bounded block-synchronous scalar memory lowering, preserving typed DAGs."""
import math
from . import simt_members as S
from ._cuda_ast import children, walk, callee, callee_declaration, qual_type, source_spelling
from ._dsl_emit import parallel_headers, select_ranges
need=S.need
ty=S.ty

def canonical(x):
    return x.get('type',{}).get('desugaredQualType',qual_type(x)).removeprefix('const ').strip()

class Interpreter(S.Interpreter):
    def __init__(self,parsed,abi,ps):
        super().__init__(parsed,abi,ps)
        self.functions=parsed.get('device_functions',{})
        self.parsed_records=parsed.get('records',[])
        self.accessor_locals={}
        constants=parsed.get('constants',{})
        self.constants=constants if isinstance(constants,dict) else {d['id']:d for d in constants}
        self.shared={};self.readers={};self.writers={}
    def accessor_record(self,method):
        records=[r for r in self.parsed_records if any(z.get('id')==method for z in children(r))]
        need(len(records)==1,'shared accessor record binding',records=len(records))
        r=records[0];data=r.get('definitionData',{})
        need(not r.get('bases') and not any(z.get('kind')=='FieldDecl' for z in children(r)) and data.get('defaultCtor',{}).get('trivial') and data.get('dtor',{}).get('trivial'),'shared accessor requires trivial stateless record',definition_data=data)
        return r
    def shared_ptr(self,x):
        cs=children(x)
        need(len(cs)==1 and cs[0].get('kind')=='MemberExpr','shared conversion receiver')
        member=cs[0]; key=member.get('referencedMemberDecl');fn=self.functions.get(key)
        need(fn is not None and fn.get('kind') in {'CXXConversionDecl','CXXMethodDecl'} and qual_type(fn)=='float *()','shared conversion definition missing')
        if fn.get('kind')=='CXXMethodDecl':
            r=self.accessor_record(key)
            recv=children(member)
            need(len(recv)==1 and recv[0].get('kind')=='DeclRefExpr' and self.accessor_locals.get(recv[0].get('referencedDecl',{}).get('id'))==r['id'],'shared accessor receiver binding')
        body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),{})
        ss=children(body)
        need(len(ss)==2 and ss[0].get('kind')=='DeclStmt' and ss[1].get('kind')=='ReturnStmt','shared conversion must only return allocation')
        ds=children(ss[0]);rs=children(ss[1])
        need(len(ds)==1 and ds[0].get('kind')=='VarDecl' and ty(ds[0]) in {'int[]','float[]'} and ds[0].get('storageClass')=='extern' and [z.get('kind') for z in children(ds[0])]==['CUDASharedAttr'],'shared conversion allocation')
        need(len(rs)==1,'shared conversion return arity');r=rs[0];cc=children(r)
        if ty(ds[0])=='int[]':
            need(r.get('kind')=='CStyleCastExpr' and r.get('castKind')=='BitCast' and ty(r)=='float *' and len(cc)==1,'shared return bitcast')
            decay=cc[0]
        else: decay=r
        cc=children(decay)
        need(decay.get('kind')=='ImplicitCastExpr' and decay.get('castKind')=='ArrayToPointerDecay' and ty(decay)==ty(ds[0])[:-2]+' *' and len(cc)==1 and cc[0].get('kind')=='DeclRefExpr' and cc[0].get('referencedDecl',{}).get('id')==ds[0]['id'],'shared return allocation binding')
        # Receiver is a stateless aggregate temporary; no constructor effects.
        if fn.get('kind')=='CXXConversionDecl':
            recv=children(member)
            need(len(recv)==1 and recv[0].get('kind')=='MaterializeTemporaryExpr','shared temporary receiver')
            ctor=children(recv[0]);need(len(ctor)==1 and ctor[0].get('kind')=='CXXTemporaryObjectExpr' and ctor[0].get('ctorType',{}).get('qualType')=='void () noexcept' and not children(ctor[0]),'shared receiver constructor')
        n=self.c['shared_mem'];need(type(n)is int and n>0 and n%4==0,'shared byte extent')
        slot=('dynamic_shared',);self.arrays[slot]=('float',n//4)
        return S.Ptr(slot,0,1,'float')
    def val(self,x,l):
        k=x.get('kind');cs=children(x)
        if k=='DeclRefExpr' and x.get('referencedDecl',{}).get('id') in self.constants:
            d=self.constants[x['referencedDecl']['id']]; init=[z for z in children(d) if z.get('kind')!='CUDAConstantAttr']
            need(ty(d) in {'int','unsigned int'} and qual_type(d).startswith('const ') and len(init)==1,'shared integer constant binding')
            return self.checked(self.integer(self.val(init[0],l)),ty(d))
        if k=='ImplicitCastExpr' and x.get('castKind')=='NoOp' and canonical(x)=='cooperative_groups::__v1::thread_block':
            need(len(cs)==1 and canonical(cs[0])==canonical(x),'block group alias wrapper');return self.val(cs[0],l)
        if k=='CXXMemberCallExpr' and ty(x)=='float *':return self.shared_ptr(x)
        if k=='ImplicitCastExpr' and x.get('castKind')=='UserDefinedConversion':
            need(len(cs)==1 and cs[0].get('kind')=='CXXMemberCallExpr' and ty(cs[0])==ty(x)=='float *','shared user conversion');return self.val(cs[0],l)
        if k=='ImplicitCastExpr' and x.get('castKind')=='IntegralToFloating':
            need(len(cs)==1 and ty(x)=='float' and ty(cs[0]) in {'int','unsigned int'},'integer float conversion');v=self.integer(self.val(cs[0],l));need(abs(v)<=1<<24,'exact integer float constant');return self.g.node('const','float',float(v))
        if k=='BinaryOperator' and x.get('opcode')=='=':
            # Built-in scalar assignment is also a value expression. Keep the
            # effect in the lane environment, then forward the assigned value.
            # Memory destinations are deliberately left to statement lowering
            # so per-lane evaluation cannot introduce cross-lane memory effects.
            need(len(cs)==2 and ty(x) in {'float','int','unsigned int'} and ty(cs[0])==ty(cs[1])==ty(x),'scalar assignment expression types',operand_types=[ty(z) for z in cs],result_type=ty(x))
            need(cs[0].get('kind')=='DeclRefExpr' and self.loc(cs[0],l)[0]=='scalar','assignment expression requires private scalar destination')
            v=self.val(cs[1],l)
            self.store(cs[0],l,v)
            return v
        if k=='ConditionalOperator':
            need(len(cs)==3,'conditional arity');c=self.integer(self.val(cs[0],l));return self.val(cs[1] if c else cs[2],l)
        if k=='CallExpr':
            f,args=callee(x);d=callee_declaration(f)
            if d['name']=='this_thread_block':
                need(not args and qual_type(d)=='thread_block ()' and canonical(x)=='cooperative_groups::__v1::thread_block' and source_spelling(f) in {b'cg::this_thread_block',b'cooperative_groups::this_thread_block'},'block group declaration');return ('block_group',)
        return super().val(x,l)
    def load(self,x,l):
        kind,p=self.loc(x,l)
        if type(p.slot)is not int and p.slot==('dynamic_shared',):
            need(p.width==1,'shared scalar read width');key=p.offset
            need(key in self.shared and self.writers.get(key,l)==l,'shared read without block synchronization',address=key)
            self.readers.setdefault(key,set()).add(l);return self.shared[key]
        return super().load(x,l)
    def store(self,x,l,v):
        kind,p=self.loc(x,l)
        if kind=='scalar' and ty(x) in {'int','unsigned int'} and type(v)is int:
            self.env[l][p]=self.checked(v,ty(x));return
        if kind=='memory' and type(p.slot)is int and self.abi[p.slot]['mode']=='inout':
            need(not self.branch and p.width==1 and self.g.dtype(v)==p.base,'shared inout write type')
            key=(p.slot,p.offset)
            need(key not in self.writes,'shared inout duplicate write',slot=p.slot,address=p.offset)
            self.writes[key]=self.g.ref(v);return
        if kind=='memory' and p.slot==('dynamic_shared',):
            need(not self.branch and p.width==1 and self.g.dtype(v)=='float','shared scalar store type')
            key=p.offset;need(self.writers.get(key,l)==l and self.readers.get(key,set())<={l},'shared conflicting access without barrier',address=key)
            self.writers[key]=l;self.shared[key]=v;return
        return super().store(x,l,v)
    def statement(self,x,active):
        if not active:return
        k=x.get('kind');cs=children(x)
        if k=='DeclStmt':
            for d in cs:
                t=ty(d);init=children(d)
                if t=='float[]' and d.get('storageClass')=='extern' and [z.get('kind') for z in init]==['CUDASharedAttr']:
                    n=self.c['shared_mem'];need(type(n)is int and n>0 and n%4==0,'dynamic scalar shared extent')
                    slot=('dynamic_shared',);self.arrays[slot]=('float',n//4)
                    for l in active:self.env[l][d['id']]=S.Ptr(slot,0,1,'float')
                    continue
                if len(init)==1 and init[0].get('kind')=='CXXConstructExpr' and not children(init[0]) and init[0].get('ctorType',{}).get('qualType')=='void () noexcept':
                    methods=[z for r in self.parsed_records for z in children(r) if z.get('kind')=='CXXMethodDecl' and qual_type(z)=='float *()' and any(a.get('kind')=='CompoundStmt' for a in children(z)) and r.get('name')==t.split('<')[0]]
                    need(len(methods)==1 and not d.get('storageClass'),'shared accessor local construction')
                    r=self.accessor_record(methods[0]['id']);self.accessor_locals[d['id']]=r['id']
                    continue
                if self.pointer_type(t) or canonical(d)=='cooperative_groups::__v1::thread_block':
                    need(d.get('kind')=='VarDecl' and not d.get('storageClass') and len(init)==1,'shared local initialization')
                    for l in active:
                        v=self.val(init[0],l)
                        need((isinstance(v,S.Ptr) and self.pointer_type(t)==(v.base,v.width)) if self.pointer_type(t) else v==('block_group',),'shared local type')
                        self.env[l][d['id']]=v
                else:super().statement({'kind':'DeclStmt','inner':[d]},active)
            return
        if k=='NullStmt':return
        if k=='CallExpr':
            f,args=callee(x);d=callee_declaration(f)
            if d['name']=='__syncthreads':
                need(qual_type(d)=='void ()' and not args and not self.branch and active==list(range(self.c['block'][0])),'divergent block barrier')
                self.readers.clear();self.writers.clear();return
            if d['name']=='sync':
                need(qual_type(d)=='void (const cooperative_groups::__v1::thread_block &)' and len(args)==1 and all(self.val(args[0],l)==('block_group',) for l in active) and source_spelling(f) in {b'cg::sync',b'cooperative_groups::sync'},'block sync declaration')
                need(not self.branch and active==list(range(self.c['block'][0])),'divergent block barrier')
                self.readers.clear();self.writers.clear();return
        if k=='ForStmt':
            need(len(cs)==5 and not cs[1].get('kind') and cs[0].get('kind')=='DeclStmt','bounded shared for layout');self.statement(cs[0],active)
            for count in range(1025):
                live=[l for l in active if self.integer(self.val(cs[2],l))]
                if not live:return
                need(count<1024,'bounded shared loop budget');self.statement(cs[4],live);self.statement(cs[3],live)
            return
        if k=='CompoundAssignOperator':
            op=x.get('opcode')
            if op in {'<<=', '>>='}:
                need(len(cs)==2 and ty(cs[0])==ty(x) and ty(x) in {'int','unsigned int'} and ty(cs[1]) in {'int','unsigned int'},'typed compound shift',operand_types=[ty(z) for z in cs])
                vals={}
                for l in active:
                    a=self.integer(self.val(cs[0],l)); b=self.integer(self.val(cs[1],l))
                    need(a>=0 and 0<=b<32,'shared compound shift domain',value=a,shift=b)
                    vals[l]=self.checked(a<<b if op=='<<=' else a>>b,ty(x))
                for l in active:self.store(cs[0],l,vals[l])
                return
            need(len(cs)==2 and op in {'+=','-=','*='} and ty(cs[0])==ty(cs[1])==ty(x),'typed compound assignment')
            vals={}
            for l in active:
                a=self.val(cs[0],l);b=self.val(cs[1],l);t=ty(x)
                if t in {'int','unsigned int'}:
                    a=self.integer(a);b=self.integer(b);v=a+b if op=='+=' else a-b if op=='-=' else a*b;vals[l]=self.checked(v,t)
                else:
                    need(t=='float' and self.g.dtype(a)==self.g.dtype(b)=='float','compound floating operands');vals[l]=self.g.node('binary','float',op[0],(a,b))
            for l in active:self.store(cs[0],l,vals[l])
            return
        return super().statement(x,active)

def capture(parsed, registry):
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function'];ps=[z for z in children(fn) if z.get('kind')=='ParmVarDecl']
    if not abi or len(ps)!=len(abi):return registry.decline('CUDA parameters and contract ABI do not match in count')
    for p,a in zip(ps,abi):
        if a['dtype']!='f32' or a['mode'] not in {'input','output','inout'} or ty(p)!='float *' or not 1<=len(a['shape'])<=4 or any(type(n)is not int or n<=0 for n in a['shape']) or a['mode']!='input' and qual_type(p).startswith('const '):
            return registry.decline(f"Parameter {a['name']} does not match the scalar FP32 pointer ABI")
    outs=[i for i,a in enumerate(abi) if a['mode'] in {'output','inout'}]
    if not outs or c['shared_mem']<=0:return registry.decline('Expected an output and positive dynamic shared memory')
    if c['grid'][1:]!=[1,1] or c['block'][1:]!=[1,1] or any(type(n)is not int or n<=0 for n in c['grid']+c['block']) or c['block'][0]>1024 or c['grid'][0]*c['block'][0]>4096:
        return registry.decline('Launch exceeds the supported one-dimensional shared scalar domain')
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None:return registry.decline('CUDA entry has no compound statement body')
    it=Interpreter(parsed,abi,ps)
    for bx in range(c['grid'][0]):
        it.bx=bx;it.env=[{} for _ in range(c['block'][0])];it.shared={};it.readers={};it.writers={}
        it.statement(body,list(range(c['block'][0])))
    stores={}
    for s in outs:
        n=math.prod(abi[s]['shape']); offsets=sorted(i for slot,i in it.writes if slot==s)
        need(n<=4096,'shared output proof budget',slot=s)
        if abi[s]['mode']=='output':need(offsets==list(range(n)),'shared output exact coverage',slot=s,expected=n,actual=len(offsets))
        if offsets:stores[s]={i:it.writes[s,i] for i in offsets}
    need(stores,'shared lowering has no stores')
    s=next(iter(stores))
    return {'parameters':abi,'shape':tuple(abi[s]['shape']),'store':s,'expression':{'op':'block_scalar_ssa','nodes':it.g.nodes,'stores':stores}}

def emit(p):
    e=p['expression']
    if 'stores' not in e:return _emit_domain(p)
    sparse=any(len(m)!=math.prod(p['parameters'][s]['shape']) for s,m in e['stores'].items())
    if len(e['stores'])>1 or sparse:
        owner=next(((s,j) for s,a in enumerate(p['parameters']) if a['mode']!='input' for j,n in enumerate(a['shape']) if n==1),None)
        need(owner is not None,'multiple or sparse shared outputs require a unit owner dimension')
        lines=[]
        for s,mapping in e['stores'].items():
            shape=tuple(p['parameters'][s]['shape'])
            q=dict(p,store=s,shape=shape,expression=dict(e,values=list(mapping.values())))
            text=_emit_domain(q).splitlines()
            if not lines:
                os,axis=owner
                lines=text[:4]+[f'    for owner in I.parallel(arg{os}.dim({axis})):']
            for line in text[4+len(shape):-1]:lines.append('        '+line.lstrip())
            for off,r in mapping.items():
                coords=[str(off//math.prod(shape[j+1:])%n) for j,n in enumerate(shape)]
                lines.append(f"        arg{s}[{', '.join(coords)}] = v{r.id}")
        return '\n'.join(lines)+'\n'
    lines=[]
    for s,mapping in e['stores'].items():
        n=math.prod(p['parameters'][s]['shape']);first=next(iter(mapping.values()))
        q=dict(p,store=s,shape=tuple(p['parameters'][s]['shape']),expression=dict(e,values=[mapping.get(i,first) for i in range(n)]))
        text=_emit_domain(q).splitlines()
        if len(mapping)!=n:
            coords=tuple('c'+str(i) for i in range(len(q['shape'])))
            linear=' + '.join(f'{co} * {math.prod(q["shape"][j+1:])}' for j,co in enumerate(coords))
            cond=select_ranges('('+linear+')',[(i+1,'True' if i in mapping else 'False') for i in range(n)])
            last=text.pop();indent=last[:len(last)-len(last.lstrip())]
            text.extend([indent+'if '+cond+':','    '+last])
        if not lines:lines=text
        else:lines.extend(text[4:])
    if len(e['stores'])>1:
        owner=next(((s,j) for s,a in enumerate(p['parameters']) if a['mode']!='input' for j,n in enumerate(a['shape']) if n==1),None)
        need(owner is not None,'multiple shared outputs require a unit owner dimension')
        s,j=owner
        lines=lines[:4]+[f'    for owner in I.parallel(arg{s}.dim({j})):']+['    '+line.replace('I.parallel(', 'I.ordered(') for line in lines[4:]]
    return '\n'.join(lines)+'\n'

def _emit_domain(p):
    abi=p['parameters'];s=p['store'];shape=p['shape'];e=p['expression'];coords=tuple('c'+str(i) for i in range(len(shape)));indent='    '*(len(shape)+1)
    anns=', '.join(f"arg{i}: I.{'In' if a['mode']=='input' else 'InOut' if a['mode']=='inout' else 'Out'}[I.f32, {tuple(a['shape'])}]" for i,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*parallel_headers('arg'+str(s),coords)]
    live=set()
    def visit(r):
        if r.id in live:return
        live.add(r.id)
        for a in e['nodes'][r.id][3]:visit(a)
    for r in e['values']:visit(r)
    for i,(op,t,meta,args) in enumerate(e['nodes']):
        if i not in live:continue
        if op=='read':
            slot,off=meta;dims=abi[slot]['shape'];subs=[str(off//math.prod(dims[j+1:])%d) for j,d in enumerate(dims)];text=f"arg{slot}[{', '.join(subs)}]"
        elif op=='const':need(t=='float','shared emitted constant dtype');text=f'I.f32({meta!r})'
        elif op=='binary':text=f'(v{args[0].id} {meta} v{args[1].id})'
        elif op=='neg':text=f'(-v{args[0].id})'
        else:need(False,'unsupported shared emission',op=op)
        lines.append(indent+f'v{i} = {text}')
    linear=' + '.join(f'{co} * {math.prod(shape[j+1:])}' for j,co in enumerate(coords))
    text=select_ranges('('+linear+')',[(i+1,f'v{r.id}') for i,r in enumerate(e['values'])])
    lines.append(indent+f"arg{s}[{', '.join(coords)}] = {text}")
    return '\n'.join(lines)+'\n'
