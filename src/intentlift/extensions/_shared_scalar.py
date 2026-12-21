"""Bounded block-synchronous scalar memory lowering, preserving typed DAGs."""
import math
import re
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
        self.shared_scalars=set();self.global_readers={}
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
    def loc(self,x,l):
        if x.get('kind')=='DeclRefExpr' and x.get('referencedDecl',{}).get('id') in self.shared_scalars:
            return ('memory',self.env[l][x['referencedDecl']['id']])
        return super().loc(x,l)
    def val(self,x,l):
        k=x.get('kind');cs=children(x)
        if k=='UnaryOperator' and x.get('opcode')=='&':
            need(len(cs)==1 and self.pointer_type(ty(x))==('float',1),'shared address-of type')
            kind,p=self.loc(cs[0],l)
            need(kind=='memory','address-of requires memory')
            return p
        if k=='PseudoObjectExpr':
            refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind')=='DeclRefExpr'}
            members={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
            need(len(refs)==len(members)==1,'ambiguous shared launch builtin')
            name,dt=next(iter(refs));axis=next(iter(members))
            b=self.c['block'];g=self.c['grid']
            launch={'threadIdx':(l%b[0],l//b[0]%b[1],l//(b[0]*b[1])), 'blockIdx':(self.bx%g[0],self.bx//g[0]%g[1],self.bx//(g[0]*g[1])), 'blockDim':tuple(b),'gridDim':tuple(g)}
            need(name in launch and dt=='const __cuda_builtin_'+name+'_t' and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'unbound shared launch builtin')
            return launch[name]['xyz'.index(axis[-1])]
        if k=='DeclRefExpr' and x.get('referencedDecl',{}).get('id') in self.shared_scalars:
            return self.load(x,l)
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
        if type(p.slot)is int and self.abi[p.slot]['mode']=='inout':
            need(p.width==1,'inout scalar read width')
            key=(p.slot,p.offset)
            need(key not in self.writes,'inout read after write is not supported',address=key)
            self.global_readers.setdefault(key,set()).add((self.bx,l))
            return self.g.node('read',p.base,key)
        if type(p.slot)is tuple and p.slot[0] in {'dynamic_shared','static_shared'}:
            need(p.width==1,'shared scalar read width');key=(p.slot,p.offset)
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
            need(self.global_readers.get(key,set()) <= {(self.bx,l)},'inout cross-owner read/write',address=key)
            need(key not in self.writes,'shared inout duplicate write',slot=p.slot,address=p.offset)
            self.writes[key]=self.g.ref(v);return
        if kind=='memory' and type(p.slot)is tuple and p.slot[0] in {'dynamic_shared','static_shared'}:
            need(not self.branch and p.width==1 and self.g.dtype(v)=='float','shared scalar store type')
            key=(p.slot,p.offset);need(self.writers.get(key,l)==l and self.readers.get(key,set())<={l},'shared conflicting access without barrier',address=key)
            self.writers[key]=l;self.shared[key]=v;return
        return super().store(x,l,v)
    def statement(self,x,active):
        if not active:return
        k=x.get('kind');cs=children(x)
        if k=='DeclStmt':
            for d in cs:
                t=ty(d);init=children(d)
                m=re.fullmatch(r'(int|float)\[(\d+)\]',t)
                if m and init:
                    base,n=m[1],int(m[2])
                    need(d.get('kind')=='VarDecl' and not d.get('storageClass') and 0<n<=1024 and len(init)==1 and init[0].get('kind')=='InitListExpr' and len(children(init[0]))==n,'shared private array initializer layout')
                    vals=children(init[0]);need(all(ty(z)==base for z in vals),'shared private initializer types')
                    self.arrays[d['id']]=(base,n)
                    for l in active:
                        self.env[l][d['id']]=S.Ptr(d['id'],0,1,base)
                        for off,z in enumerate(vals):self.env[l][(d['id'],off)]=self.val(z,l)
                    continue
                if t=='float' and any(z.get('kind')=='CUDASharedAttr' for z in init):
                    need(d.get('kind')=='VarDecl' and d.get('storageClass') in {None,'static'} and [z.get('kind') for z in init]==['CUDASharedAttr'] and active==list(range(math.prod(self.c['block']))),'static shared scalar declaration')
                    slot=('static_shared',d['id']);self.arrays[slot]=('float',1);self.shared_scalars.add(d['id'])
                    for l in active:self.env[l][d['id']]=S.Ptr(slot,0,1,'float')
                    continue
                if t=='float[]' and d.get('storageClass')=='extern' and sum(z.get('kind')=='CUDASharedAttr' for z in init)==1 and all(z.get('kind') in {'CUDASharedAttr','AlignedAttr'} for z in init):
                    for attr in init:
                        if attr.get('kind')=='AlignedAttr':
                            ac=children(attr)
                            need(len(ac)==1,'shared alignment arity')
                            alignment=self.integer(self.val(ac[0],active[0]))
                            need(alignment>=4 and alignment&(alignment-1)==0,'shared scalar alignment')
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
        if k=='SwitchStmt':
            need(len(cs)==2 and ty(cs[0]) in {'int','unsigned int'} and cs[1].get('kind')=='CompoundStmt','shared switch layout')
            arms=children(cs[1]);need(len(arms)%2==0,'shared switch requires terminated cases')
            selectors={l:self.integer(self.val(cs[0],l)) for l in active};labels=set()
            for case,br in zip(arms[::2],arms[1::2]):
                parts=children(case)
                need(case.get('kind')=='CaseStmt' and len(parts)==2 and br.get('kind')=='BreakStmt' and not any(z.get('kind') in {'BreakStmt','ContinueStmt','ReturnStmt','CaseStmt','DefaultStmt'} for z in walk(parts[1])),'shared switch requires non-fallthrough independent cases')
                label=self.integer(self.val(parts[0],active[0]));need(label not in labels,'duplicate shared switch label');labels.add(label)
                need(all(self.integer(self.val(parts[0],l))==label for l in active),'nonconstant shared switch label')
                self.statement(parts[1],[l for l in active if selectors[l]==label])
            return
        if k=='NullStmt':return
        if k=='CallExpr':
            f,args=callee(x);d=callee_declaration(f)
            from . import _tl_scan
            if _tl_scan.lower(self,x,active):return
            if d['name']=='__syncthreads':
                need(qual_type(d)=='void ()' and not args and not self.branch and active==list(range(math.prod(self.c['block']))),'divergent block barrier')
                self.readers.clear();self.writers.clear();return
            if d['name']=='sync':
                need(qual_type(d)=='void (const cooperative_groups::__v1::thread_block &)' and len(args)==1 and all(self.val(args[0],l)==('block_group',) for l in active) and source_spelling(f) in {b'cg::sync',b'cooperative_groups::sync'},'block sync declaration')
                need(not self.branch and active==list(range(math.prod(self.c['block']))),'divergent block barrier')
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
    static_shared=any(z.get('kind')=='VarDecl' and ty(z)=='float' and any(a.get('kind')=='CUDASharedAttr' for a in children(z)) for z in walk(fn))
    if not outs or not (c['shared_mem']>0 or static_shared):return registry.decline('Expected an output and dynamic or static scalar shared memory')
    if len(c['grid'])!=3 or len(c['block'])!=3 or any(type(n)is not int or n<=0 for n in c['grid']+c['block']) or math.prod(c['block'])>1024 or math.prod(c['grid'])*math.prod(c['block'])>4096:
        return registry.decline('Launch exceeds the supported bounded shared scalar domain')
    body=next((z for z in children(fn) if z.get('kind')=='CompoundStmt'),None)
    if body is None:return registry.decline('CUDA entry has no compound statement body')
    it=Interpreter(parsed,abi,ps)
    for bx in range(math.prod(c['grid'])):
        it.bx=bx;it.env=[{} for _ in range(math.prod(c['block']))];it.shared={};it.readers={};it.writers={}
        it.statement(body,list(range(math.prod(c['block']))))
    stores={}
    for s in outs:
        n=math.prod(abi[s]['shape']); offsets=sorted(i for slot,i in it.writes if slot==s)
        need(len(offsets)<=16384,'shared output proof budget',slot=s)
        if abi[s]['mode']=='output':need(offsets==list(range(n)),'shared output exact coverage',slot=s,expected=n,actual=len(offsets))
        if offsets:stores[s]={i:it.writes[s,i] for i in offsets}
    # Parallel emission may only read the old InOut member owned by this
    # exact store. Reject cross-coordinate dependencies even within one lane.
    def check_reads(r,s,off,seen):
        if r.id in seen:return
        seen.add(r.id)
        op,t,meta,args=it.g.nodes[r.id]
        if op=='read' and abi[meta[0]]['mode']=='inout':
            need(meta==(s,off),'inout dependency crosses emitted member ownership',read=meta,store=(s,off))
        for a in args:check_reads(a,s,off,seen)
    for s,mapping in stores.items():
        for off,r in mapping.items():check_reads(r,s,off,set())
    need(stores,'shared lowering has no stores')
    s=next(iter(stores))
    from . import _shared_uniform
    uniform=_shared_uniform.normalize(abi,it.g,stores)
    if uniform is not None:return uniform
    return {'parameters':abi,'shape':tuple(abi[s]['shape']),'store':s,'expression':{'op':'block_scalar_ssa','nodes':it.g.nodes,'stores':stores}}

def emit(p):
    e=p['expression']
    if 'uniform_values' in e:
        from . import _shared_uniform
        return _shared_uniform.emit(p)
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
    anns=', '.join(f"arg{i}: I.{'In' if a['mode']=='input' else 'InOut' if a['mode']=='inout' else 'Out'}[I.{a['dtype']}, {tuple(a['shape'])}]" for i,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({anns}):',*parallel_headers('arg'+str(s),coords)]
    live=set()
    def visit(r):
        if r.id in live:return
        live.add(r.id)
        for a in e['nodes'][r.id][3]:visit(a)
    for r in e['values']:visit(r)
    linear=' + '.join(f'{co} * {math.prod(shape[j+1:])}' for j,co in enumerate(coords))
    for i,(op,t,meta,args) in enumerate(e['nodes']):
        if i not in live:continue
        if op=='read':
            slot,off=meta;dims=abi[slot]['shape'];subs=[str(off//math.prod(dims[j+1:])%d) for j,d in enumerate(dims)];text=f"arg{slot}[{', '.join(subs)}]"
            if abi[slot]['mode']=='inout':
                need(slot==s,'inout emission owner mismatch')
                text=f'({text} if ({linear}) == {off} else I.f32(0.0))'
        elif op=='const':
            need(t in {'float','int'},'shared emitted constant dtype')
            text=f"I.{'f32' if t=='float' else 'i32'}({meta!r})"
        elif op=='binary':text=f'(v{args[0].id} {meta} v{args[1].id})'
        elif op=='neg':text=f'(-v{args[0].id})'
        else:need(False,'unsupported shared emission',op=op)
        lines.append(indent+f'v{i} = {text}')
    linear=' + '.join(f'{co} * {math.prod(shape[j+1:])}' for j,co in enumerate(coords))
    text=select_ranges('('+linear+')',[(i+1,f'v{r.id}') for i,r in enumerate(e['values'])])
    lines.append(indent+f"arg{s}[{', '.join(coords)}] = {text}")
    return '\n'.join(lines)+'\n'
