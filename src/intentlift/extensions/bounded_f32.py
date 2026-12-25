"""Finite integer control, private storage, f32 DAGs and packed transport.
Assignments construct ordered DAGs; no reduction formula is recognized.
Integer vectors carry opaque float components, never integer arithmetic.
"""
import itertools
import math
import re
from typing import Final
from intentlift.core.errors import LiftError, require
from ._dsl_emit import parallel_headers
from ._cuda_ast import children, walk, qual_type, callee, callee_declaration, source_spelling, INDEX_OPERATORS, INDEX_COMPARE
from . import simt_members

# Clang uses several spellings for CUDA's 64-bit unsigned index type.  Keep
# them in one shared set so declarations, arithmetic and casts agree.
WIDE_UNSIGNED: Final = frozenset({
    'size_t', 'unsigned long', 'unsigned long long',
    'unsigned long int', 'long unsigned int', 'uint64_t',
})
INTEGER_TYPES: Final = frozenset({'int', 'unsigned int', 'bool', *WIDE_UNSIGNED})

def need(ok,message,**details):
    require(ok,message,kind='capability_missing',**details)
def ty(x):
    return ((x.get('type') or {}).get('desugaredQualType') or qual_type(x) or '').replace('__restrict','').removeprefix('const ').strip().removesuffix('const').strip()
def lanes(t):
    if t in {'float','int','unsigned int', *WIDE_UNSIGNED}:return 1
    if t == 'float2':return 2
    if t=='float4':return 4
    if t=='ulonglong4':return 8
    m=re.fullmatch(r'float\[(\d+)\]',t)
    return int(m[1]) if m else 0

def is_integer_type(t):
    return t in INTEGER_TYPES

def is_wide_unsigned(t):
    return t in WIDE_UNSIGNED

def capture_f32(parsed,context,registry,raw=False):
    c=parsed['contract'];abi=c['parameters'];fn=parsed['function']
    ps=[p for p in children(fn) if p.get('kind')=='ParmVarDecl']
    outs=[i for i,a in enumerate(abi) if a['mode'] in {'output','inout'}]
    if not abi or len(ps)!=len(abi) or not outs:return None
    if not raw and (len(outs)!=1 or any(a['dtype']!='f32' for a in abi)):return None
    for p,a in zip(ps,abi):
        if raw and a.get('kind')=='scalar':
            r=a.get('input_range')
            if not (ty(p)=='int' and a['dtype']=='i32' and a['mode']=='input' and a['shape']==[] and r and r[0]==r[1] and -(1<<31)<=r[0]<1<<31):return None
            continue
        if a['dtype']!='f32' and not (raw and a['dtype']=='i32' and a['mode'] in {'input', 'output'}):return None
        if (ty(p)!=('int *' if a['dtype']=='i32' else 'float *') or p.get('name')!=a['name'] or a['mode'] in {'output','inout'} and (qual_type(p) or '').startswith('const ') or not (len(a['shape'])>=1 and (raw or len(a['shape'])<=4)) or any(type(z) is not int or z<=0 for z in a['shape'])):return None
    body=next((x for x in children(fn) if x.get('kind')=='CompoundStmt'),None)
    # Finite interpretation also applies to straight-line and guarded bodies.
    # Loops are one supported control construct, not a semantic prerequisite.
    if body is None:return None
    # Static shared arrays are modeled only in raw effect-DAG mode. Barriers
    # must be unconditional top-level statements so every launched thread
    # reaches exactly the same phase boundary.
    shared_decls = {}
    for stmt in children(body):
        if stmt.get('kind') != 'DeclStmt': continue
        for d in children(stmt):
            attrs = [z for z in children(d) if z.get('kind') == 'CUDASharedAttr']
            if attrs:
                if not raw or len(outs) != 1 or d.get('storageClass') not in {None, 'static'} or len(children(d)) != 1 or not re.fullmatch(r'float\[\d+\]', ty(d)):
                    return registry.decline('shared finite DAG requires uninitialized static f32 arrays and one target')
                if not 0 < lanes(ty(d)) <= 4096: return None
                shared_decls[d['id']] = d
    allowed_attrs = {id(z) for d in shared_decls.values() for z in children(d)}
    if any((x.get('storageClass') and x.get('id') not in shared_decls) or x.get('kind') in {'CUDADeviceAttr','CUDASharedAttr'} and id(x) not in allowed_attrs for x in walk(body)):return None
    # This executor models independent private memory only. A launch with
    # dynamic shared storage belongs to the block-synchronous lowering; do not
    # turn its applicability mismatch into a terminal proof-bound failure.
    if c['shared_mem'] != 0:
        return registry.decline('Dynamic shared storage requires block-synchronous lowering')
    grid,block=c['grid'],c['block'];out=outs[0];shape=tuple(abi[out]['shape']);n=math.prod(shape)
    need(c['shared_mem']==0 and len(grid)==len(block)==3 and all(type(z) is int and 0<z<=1024 for z in grid+block) and math.prod(grid)*math.prod(block)<=65536 and n<=65536,'f32 finite launch proof bound')
    ids={p['id']:i for i,p in enumerate(ps)};writes={};owners={};readers={};nodes=[];intern={};budget=[0]
    def node(op,*args):
        key=(op,*args)
        if key not in intern:intern[key]=len(nodes);nodes.append(key)
        return ('v',intern[key])
    def isv(v):return isinstance(v,tuple) and len(v)==2 and v[0]=='v'
    def pack(vs):return ('pack',tuple(vs))
    def unpack(v):return v[1] if isinstance(v,tuple) and v[0]=='pack' else (v,)
    def ptr(space,key,offset,t):return ('ptr',space,key,offset,t)
    def isp(v):return isinstance(v,tuple) and v[0]=='ptr'
    class ThreadReturn(Exception):
        pass
    shared_memory = {}; shared_writers = {}; shared_readers = {}
    def run(bc,tc):
        env={key:ptr('parameter',key,0,'float *') for key in ids};memory={};counter=[0]
        parameters={key:(abi[slot]['input_range'][0] if abi[slot].get('kind')=='scalar' else ptr('global',slot,0,'int' if abi[slot]['dtype']=='i32' else 'float')) for key,slot in ids.items()}
        latest={}
        dynamic_depth=[0];call_stack=[]
        launch={'blockIdx':bc,'threadIdx':tc,'blockDim':tuple(block),'gridDim':tuple(grid)}
        def allocate(t,vs):
            counter[0]+=1;key=('tmp',counter[0]);memory[key]=list(vs)
            return ptr('local',key,0,t)
        def integer(x):
            v=value(x);need(type(v) in {int,bool},'f32 schedule depends on floating data',node_kind=x.get('kind'))
            return v
        def checked(v,t):
            need(is_integer_type(t) and (type(v) is bool if t=='bool' else
                0 <= v < (1 << 64) if is_wide_unsigned(t) else
                0 <= v < (1 << 32) if t == 'unsigned int' else
                -(1 << 31) <= v < (1 << 31)),
                'integer control overflow or unsupported type', dtype=t, actual=v)
            return v
        def location(x):
            k=x.get('kind');cs=children(x);t=ty(x)
            if k in {'ParenExpr','MaterializeTemporaryExpr'}:
                if k=='MaterializeTemporaryExpr':return allocate(t,unpack(value(cs[0])))
                return location(cs[0])
            if k=='DeclRefExpr':
                key=x.get('referencedDecl',{}).get('id');need(key in env,'unbound private declaration',declaration=key)
                return env[key]
            if k=='UnaryOperator' and x.get('opcode')=='*':
                p=value(cs[0]);need(isp(p) and p[4]==t,'dereference type mismatch',dtype=t);return p
            if k=='ArraySubscriptExpr':
                p=value(cs[0]);i=integer(cs[1]);need(isp(p),'subscript needs pointer')
                return ptr(p[1],p[2],p[3]+i*lanes(p[4]),t)
            if k=='MemberExpr':
                need(len(cs)==1,'member base arity');p=value(cs[0]) if x.get('isArrow') else location(cs[0]);need(isp(p),'member base must be storage')
                base=p[4];name=x.get('name')
                need((base in {'float2','float4'} and name in ('xy' if base=='float2' else 'xyzw') and t=='float') or (base=='ulonglong4' and name in {'x','y','z','w'} and t=='unsigned long long'),'unsupported packed member layout',base_type=base,dtype=t)
                return ptr(p[1],p[2],p[3]+'xyzw'.index(name)*(2 if base=='ulonglong4' else 1),t)
            need(False,'unsupported private/global lvalue',node_kind=k,dtype=t)
        def load(p):
            if isp(p) and p[1]=='parameter':return parameters[p[2]]
            if isp(p) and p[1]=='local' and p[4].endswith(' *'):
                need(p[2] in memory and p[3]==0 and len(memory[p[2]])==1 and isp(memory[p[2]][0]),'uninitialized private pointer')
                return memory[p[2]][0]
            need(isp(p) and lanes(p[4])>0,'unsupported storage read');_,space,key,off,t=p;w=lanes(t)
            if space=='global':
                need(0<=off and off+w<=math.prod(abi[key]['shape']), 'global read bounds',slot=key,address=off,lanes=w)
                need(abi[key]['mode'] in {'input','inout'} or raw and abi[key]['mode']=='output' and all((key,address) in latest for address in range(off,off+w)), 'global read effect or uninitialized Out read',slot=key,address=off)
                if abi[key]['mode'] in {'inout','output'}:
                    for address in range(off,off+w):
                        marker=(key,address) if raw else address
                        need(marker not in writes or raw and owners[marker]==(bc,tc),'InOut read must have its unique CUDA owner',address=address)
                        readers.setdefault(marker,set()).add((bc,tc))
                vs=[latest[(key,off+i)] if raw and (key,off+i) in latest else node('read',key,off+i) for i in range(w)]
            elif space=='shared':
                need(key in shared_memory and 0<=off and off+w<=len(shared_memory[key]),'shared read bounds',address=off,lanes=w)
                for address in range(off,off+w):
                    marker=(key,address)
                    need(marker not in shared_writers or shared_writers[marker]==tc,'shared cross-thread read requires a barrier',address=address)
                    shared_readers.setdefault(marker,set()).add(tc)
                vs=shared_memory[key][off:off+w]
                need(all(v is not None for v in vs),'uninitialized shared component',address=off)
            else:
                need(key in memory and 0<=off and off+w<=len(memory[key]),'private read bounds',address=off,lanes=w);vs=memory[key][off:off+w]
                need(all(v is not None for v in vs),'uninitialized private component',address=off)
            return vs[0] if w==1 else pack(vs)
        def store(p,v):
            need(isp(p),'store requires location');_,space,key,off,t=p
            need(not dynamic_depth[0] or space=='local','data-dependent branches require private stores')
            if space=='parameter':
                need(isp(v) and v[1]=='global' and v[4]=='float','parameter pointer assignment type');parameters[key]=v;return
            if space=='local' and t.endswith(' *'):
                need(isp(v) and v[4]==t[:-2] and key in memory and off==0 and len(memory[key])==1,'private pointer assignment type')
                memory[key]=[v];return
            w=lanes(t);vs=unpack(v)
            need(w>0 and len(vs)==w,'store component arity',dtype=t,actual=len(vs))
            if space=='local':
                need(key in memory and 0<=off and off+w<=len(memory[key]),'private write bounds',address=off);memory[key][off:off+w]=vs
            elif space=='shared':
                need(key in shared_memory and 0<=off and off+w<=len(shared_memory[key]),'shared write bounds',address=off)
                need(all(isv(z) for z in vs),'shared storage requires f32 DAG values')
                for address in range(off,off+w):
                    marker=(key,address)
                    need(marker not in shared_writers or shared_writers[marker]==tc,'multiple shared writers without barrier',address=address)
                    need(shared_readers.get(marker,set()) <= {tc},'shared write races with another reader',address=address)
                    shared_writers[marker]=tc
                shared_memory[key][off:off+w]=vs
            else:
                need((key in outs if raw else key==out) and 0<=off and off+w<=math.prod(abi[key]['shape']) and all(isv(z) for z in vs),'global store effect/type/bounds',slot=key,address=off)
                for i,z in enumerate(vs):
                    marker=(key,off+i) if raw else off+i
                    need(marker not in writes or raw and owners[marker]==(bc,tc),'multiple global store owners',address=off+i,block=bc,thread=tc);writes[marker]=z[1];owners[marker]=(bc,tc);latest[(key,off+i)]=z
        def value(x):
            k=x.get('kind');cs=children(x);t=ty(x)
            if k in {'ParenExpr','ExprWithCleanups','MaterializeTemporaryExpr','CXXBindTemporaryExpr','ConstantExpr'}:
                need(len(cs)==1,'value wrapper arity',node_kind=k);return value(cs[0])
            if k in {'ImplicitCastExpr','CStyleCastExpr','CXXReinterpretCastExpr','CXXStaticCastExpr'}:
                need(len(cs)==1,'cast arity');ck=x.get('castKind');s=ty(cs[0])
                if ck=='ArrayToPointerDecay':
                    p=location(cs[0]);need(re.fullmatch(r'float\[\d+\]',s) and t=='float *','unsupported array decay');return ptr(p[1],p[2],p[3],'float')
                v=value(cs[0])
                if ck in {'NoOp','LValueToRValue'}:
                    need(t==s,'non-equivalent wrapper conversion',cast_kind=ck,source_type=s,result_type=t);return v
                if ck=='PointerToBoolean':
                    need(t=='bool' and s.endswith(' *') and isp(v)
                         and v[1]=='global' and v[2] in range(len(abi))
                         and abi[v[2]].get('kind')!='scalar',
                         'pointer truth requires a non-null ABI view')
                    return True
                if ck=='IntegralToBoolean':
                    need(t=='bool' and is_integer_type(s) and type(v) in {int,bool},'unsupported integral predicate conversion',source_type=s,result_type=t)
                    return v != 0
                if ck=='IntegralToFloating':
                    need(t=='float' and is_integer_type(s) and s != 'bool' and type(v) is int and abs(v)<=2**24,'unsupported exact integer to f32 conversion',source_type=s,result_type=t)
                    return node('literal',float(v))
                if ck=='IntegralCast':
                    need(type(v) in {int,bool} and is_integer_type(t),'unsupported integral cast',source_type=s,result_type=t);return checked(int(v),t)
                if ck=='BitCast':
                    need(isp(v) and s.endswith(' *') and t.endswith(' *') and 'unsigned long *' not in {s,t} and lanes(v[4])>0 and (lanes(t[:-2])>0 or t=='void *'),'unsupported transport pointer cast',source_type=s,result_type=t)
                    target=t[:-2];w=lanes(target);need(not w or v[3]%(4 if target=='float4' else min(w,2))==0,'misaligned transport pointer');return ptr(v[1],v[2],v[3],target)
                need(False,'unsupported f32 conversion',cast_kind=ck,source_type=s,result_type=t)
            if k=='ConditionalOperator':
                need(len(cs)==3 and t in {'float','int'} and all(ty(z)==t for z in cs[1:]),'typed conditional arity')
                pred=value(cs[0])
                if type(pred) in {int,bool}:return value(cs[1] if pred else cs[2])
                need(isv(pred) and nodes[pred[1]][0]=='compare','conditional requires predicate')
                a=value(cs[1]);b=value(cs[2])
                if t=='int':
                    if type(a) is int:a=node('int_literal',checked(a,t))
                    if type(b) is int:b=node('int_literal',checked(b,t))
                need(isv(a) and isv(b),'conditional typed values')
                return node('select',pred[1],a[1],b[1])
            if k=='IntegerLiteral':return checked(int(x['value']),t)
            if k=='FloatingLiteral':
                need(t=='float' and math.isfinite(float(x['value'])),'unsupported floating literal',dtype=t);return node('literal',float(x['value']))
            if k=='DeclRefExpr':
                key=x.get('referencedDecl',{}).get('id')
                if key in ids:return parameters[key]
                return load(location(x))
            if k=='PseudoObjectExpr':
                refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind')=='DeclRefExpr'};names={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
                need(len(refs)==len(names)==1,'ambiguous launch builtin');name,dtype=next(iter(refs));axis=next(iter(names))
                need(name in launch and dtype=='const __cuda_builtin_'+name+'_t' and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'unbound launch builtin');return launch[name]['xyz'.index(axis[-1])]
            if k in {'ArraySubscriptExpr','MemberExpr'}:return load(location(x))
            if k=='UnaryOperator':
                op=x.get('opcode')
                if op in {'+','-'} and is_integer_type(t) and t != 'bool':
                    a=integer(value(cs[0]));return checked(a if op=='+' else -a,t)
                if op=='&':return location(cs[0])
                if op=='*':return load(location(x))
                if op=='-' and t=='float':
                    need(len(cs)==1 and ty(cs[0])=='float','unary f32 operand type');a=value(cs[0]);need(isv(a),'unary f32 value');return node('neg',a[1])
            if k=='CXXConstructExpr':
                if t in {'float2','float4'} and len(cs)==1:
                    need(ty(cs[0])==t and x.get('ctorType',{}).get('qualType')==f'void (const {t} &) noexcept','unsupported packed copy constructor');return value(cs[0])
                need(t in {'float2','float4','ulonglong4'} and not cs and x.get('ctorType',{}).get('qualType')=='void () noexcept','unsupported packed constructor',dtype=t,signature=x.get('ctorType'));return pack([None]*lanes(t))
            if k=='BinaryOperator':
                op=x.get('opcode');need(len(cs)==2,'binary arity');a=value(cs[0])
                if op in {'&&','||'}:
                    need(t=='bool' and all(ty(z)=='bool' for z in cs) and type(a) is bool,'logical control requires concrete boolean operands')
                    if op=='&&' and not a:return False
                    if op=='||' and a:return True
                    b=value(cs[1]);need(type(b) is bool or isv(b) and nodes[b[1]][0]=='compare','logical RHS requires boolean or comparison');return b
                b=value(cs[1])
                if isp(a):
                    need(op in {'+','-'} and type(b) is int and lanes(a[4])>0 and t.endswith(' *'),'unsupported pointer arithmetic');return ptr(a[1],a[2],a[3]+(b if op=='+' else -b)*lanes(a[4]),a[4])
                if type(a) in {int,bool} and type(b) in {int,bool}:
                    if op in INDEX_COMPARE:return INDEX_COMPARE[op](a,b)
                    if op=='/':
                        need(b!=0 and not (t=='int' and a==-(1<<31) and b==-1),'undefined integer division')
                        q=abs(a)//abs(b);return checked(-q if (a<0)!=(b<0) else q,t)
                    need(op in INDEX_OPERATORS,'unsupported integer operation',opcode=op);need(op not in {'/','%'} or a>=0 and b>0,'undefined integer division');need(op not in {'<<','>>'} or a>=0 and 0<=b<(64 if is_wide_unsigned(ty(cs[0])) else 32),'undefined integer shift');return checked(INDEX_OPERATORS[op](a,b),t)
                if raw and t=='bool' and op in INDEX_COMPARE and all(ty(z)=='int' for z in cs):
                    # Concrete schedule integers become typed leaves only at
                    # the comparison boundary; loaded i32 data never controls
                    # an address, loop count, or launch specialization.
                    if type(a) is int:a=node('int_literal',checked(a,'int'))
                    if type(b) is int:b=node('int_literal',checked(b,'int'))
                    need(isv(a) and isv(b),'integer comparison requires typed values')
                    return node('compare',op,a[1],b[1])
                if t=='bool' and op in INDEX_COMPARE and all(ty(z)=='float' for z in cs) and isv(a) and isv(b):
                    return node('compare',op,a[1],b[1])
                need(t=='float' and all(ty(z)=='float' for z in cs) and isv(a) and isv(b) and op in {'+','-','*','/'},'unsupported f32 arithmetic',opcode=op,operand_types=[ty(z) for z in cs]);return node('binary',op,a[1],b[1])
            if k=='CallExpr':
                f,args=callee(x);d=callee_declaration(f);name=d['name'];sig=qual_type(d)
                key=d.get('id');functions=parsed.get('device_functions',{})
                if key in functions:
                    helper=functions[key]
                    formals=[z for z in children(helper) if z.get('kind')=='ParmVarDecl']
                    bodies=[z for z in children(helper) if z.get('kind')=='CompoundStmt']
                    scalar={'int','unsigned int',*WIDE_UNSIGNED,'float'}
                    need(key not in call_stack and len(call_stack)<32 and t in scalar and len(bodies)==1 and len(args)==len(formals) and all(ty(p)==ty(a) and ty(p) in scalar for p,a in zip(formals,args)),'unsupported expression helper signature',declaration=key)
                    stmts=children(bodies[0])
                    need(len(stmts)==1 and stmts[0].get('kind')=='ReturnStmt' and len(children(stmts[0]))==1 and ty(children(stmts[0])[0])==t,'expression helper requires a single typed return',declaration=key)
                    # Bind by declaration identity, not spelling. The supported
                    # expression evaluator has no assignment/call effects here;
                    # argument values are copied before entering the callee.
                    vs=[value(a) for a in args];old_env=dict(env)
                    slots=[];call_stack.append(key)
                    try:
                        env.clear()
                        for p,v in zip(formals,vs):
                            counter[0]+=1;slot=('expression_argument',counter[0]);slots.append(slot)
                            env[p['id']]=ptr('local',slot,0,ty(p));memory[slot]=[v]
                        return value(children(stmts[0])[0])
                    finally:
                        call_stack.pop();env.clear();env.update(old_env)
                        for slot in slots:del memory[slot]
                if name=='__builtin_inff':
                    need(sig in {'float () noexcept','float ()'} and t=='float' and not args and key not in functions,'unsupported infinity declaration')
                    return node('infinity')
                if name=='fmaf':
                    need(sig=='float (float, float, float)' and t=='float' and len(args)==3 and all(ty(a)=='float' for a in args) and d.get('id') not in parsed.get('device_functions',{}),'unsupported f32 fused multiply-add signature',signature=sig)
                    vs=[value(a) for a in args];need(all(isv(a) for a in vs),'fma operands must be f32')
                    return node('fma',*(a[1] for a in vs))
                if name in {'min','fminf','max','fmaxf'}:
                    # The Darknet-style coordinate bounds commonly use the
                    # integer CUDA overload of min/max.  These operands are
                    # schedule values (not data), so retain the exact integer
                    # operation before considering the f32 overloads.
                    if name in {'min','max'} and is_integer_type(t) and t != 'bool':
                        need(sig in {'int (int, int)', 'unsigned int (unsigned int, unsigned int)',
                                     *{f'{wide} ({wide}, {wide})' for wide in WIDE_UNSIGNED}}
                             and len(args)==2 and all(ty(a)==t for a in args)
                             and d.get('id') not in parsed.get('device_functions',{}),
                             'unsupported integer extremum signature',signature=sig)
                        a=integer(args[0]); b=integer(args[1])
                        return checked(min(a,b) if name=='min' else max(a,b), t)
                    need(sig in ({'float (const float, const float)'} if name in {'min','max'} else {'float (float, float)'}) and t=='float' and len(args)==2 and all(ty(a)=='float' for a in args) and d.get('id') not in parsed.get('device_functions',{}),'unsupported f32 extremum signature',signature=sig)
                    vs=[value(a) for a in args];need(all(isv(a) for a in vs),'extremum operands must be f32')
                    if name in {'min','fminf'}:
                        # CUDA float min forwards to fminf. Sign reversal
                        # preserves finite/subnormal values exactly and swaps
                        # infinities; maximum_num retains its one-NaN rule.
                        a=node('neg',vs[0][1]);b=node('neg',vs[1][1])
                        m=node('math2','maximum_num',a[1],b[1])
                        return node('neg',m[1])
                    return node('math2','maximum_num',vs[0][1],vs[1][1])
                if name=='powf':
                    need(sig=='float (float, float)' and t=='float' and len(args)==2 and all(ty(a)=='float' for a in args),'unsupported power signature')
                    vs=[value(a) for a in args];need(all(isv(a) for a in vs),'power operands must be f32')
                    return node('math2','pow',vs[0][1],vs[1][1])
                if name in {'rsqrtf','sqrtf','expf','cosf','sinf'}:
                    need(sig=='float (float)' and t=='float' and len(args)==1 and ty(args[0])=='float','unsupported math signature',signature=sig);a=value(args[0]);need(isv(a),'math argument must be f32');return node('math',{'rsqrtf':'rsqrt','sqrtf':'sqrt','expf':'exp','cosf':'cos','sinf':'sin'}[name],a[1])
                if name=='logf':
                    need(sig=='float (float)' and t=='float' and len(args)==1 and ty(args[0])=='float' and d.get('id') not in parsed.get('device_functions',{}),'unsupported f32 logarithm signature',signature=sig)
                    a=value(args[0]);need(isv(a),'logarithm argument must be f32')
                    return node('math','log',a[1])
                if name=='exp2f':
                    need(sig=='float (float)' and t=='float' and len(args)==1 and ty(args[0])=='float' and d.get('id') not in parsed.get('device_functions',{}),'unsupported f32 exp2 signature',signature=sig)
                    a=value(args[0]);need(isv(a),'exp2 argument must be f32')
                    return node('math','exp2',a[1])
                if name=='tanhf':
                    need(sig=='float (float)' and t=='float' and len(args)==1 and ty(args[0])=='float' and d.get('id') not in parsed.get('device_functions',{}),'unsupported f32 tanh signature',signature=sig)
                    a=value(args[0]);need(isv(a),'tanh argument must be f32')
                    return node('math','tanh',a[1])
                if name in {'make_float2','make_ulonglong4'}:
                    expected='float2 (float, float)' if name=='make_float2' else 'ulonglong4 (unsigned long long, unsigned long long, unsigned long long, unsigned long long)';at='float' if name=='make_float2' else 'unsigned long long';count=2 if name=='make_float2' else 4
                    need(sig==expected and t==('float2' if count==2 else 'ulonglong4') and len(args)==count and all(ty(a)==at for a in args),'unsupported vector construction signature',signature=sig)
                    vs=tuple(z for a in args for z in unpack(value(a)));need(len(vs)==lanes(t) and all(isv(z) for z in vs),'nontransport integer vector construction');return pack(vs)
                if name=='load_global_256':
                    need(sig=='ulonglong4 (const ulonglong4 *)' and t=='ulonglong4' and len(args)==1 and ty(args[0])=='ulonglong4 *' and source_spelling(f)==b'tl::load_global_256','unsupported packed load signature',signature=sig,argument_types=[ty(a) for a in args])
                    p=value(args[0]);need(isp(p) and p[1]=='global' and p[4]=='ulonglong4' and p[3]%8==0,'unaligned global packed load');return load(p)
                need(False,'unsupported call in f32 independent member',callee=name,signature=sig)
            need(False,'unsupported finite f32 expression',node_kind=k,dtype=t)
        def statement(x):
            budget[0]+=1;need(budget[0]<=2000000,'finite f32 proof instruction budget');k=x.get('kind');cs=children(x)
            if k=='CompoundStmt':
                for z in cs:statement(z)
                return
            if k=='AttributedStmt':
                stmts=[z for z in cs if not (z.get('kind') or '').endswith('Attr')];need(len(stmts)==1,'unsupported statement attribute');statement(stmts[0]);return
            if k=='DeclStmt':
                for d in cs:
                    if d.get('id') in shared_decls:
                        env[d['id']]=ptr('shared',d['id'],0,ty(d))
                        continue
                    t=ty(d);w=1 if t.endswith(' *') and lanes(t[:-2])>0 else lanes(t);need(d.get('kind')=='VarDecl' and not d.get('storageClass') and 0<w<=4096 and len(children(d))<=1,'unsupported automatic storage',dtype=t)
                    env[d['id']]=ptr('local',d['id'],0,t);memory[d['id']]=[None]*w
                    if children(d):store(env[d['id']],value(children(d)[0]))
                return
            if k=='ExprWithCleanups':
                # CUDA builtin float vectors have trivial temporaries: only
                # unwrap a standalone packed assignment, not arbitrary C++
                # cleanup-bearing expressions with potentially visible effects.
                need(len(cs)==1 and cs[0].get('kind')=='CXXOperatorCallExpr' and ty(x)==ty(cs[0]) and ty(x) in {'float2','float4'},'unsupported statement cleanup',node_kind=k)
                statement(cs[0]);return
            if k=='CXXOperatorCallExpr':
                f,args=callee(x);d=callee_declaration(f)
                need(ty(x) in {'float2','float4'} and d['name']=='operator=' and qual_type(d) in {f'{ty(x)} &(const {ty(x)} &) noexcept',f'{ty(x)} &({ty(x)} &&) noexcept'} and len(args)==2 and all(ty(a)==ty(x) for a in args),'unsupported packed assignment')
                store(location(args[0]),value(args[1]));return
            if k=='ReturnStmt':
                need(not cs,'non-void kernel return');raise ThreadReturn()
            if k=='CompoundAssignOperator':
                if len(cs)==2 and ty(cs[0])=='float *':
                    need(ty(x)=='float *' and x.get('opcode') in {'+=','-='} and is_integer_type(ty(cs[1])) and ty(cs[1]) != 'bool','unsupported pointer compound update')
                    p=location(cs[0]);a=load(p);b=integer(cs[1]);need(isp(a) and a[4]=='float','pointer update pointee type')
                    offset=a[3]+(b if x['opcode']=='+=' else -b)
                    # CUDA permits a guarded member access to be formed from a
                    # pointer whose intermediate offset is outside the view;
                    # the actual dereference is checked below. Keep arithmetic
                    # finite and defer allocation bounds to load().
                    need(-(1 << 31) <= offset <= (1 << 31) - 1,
                         'pointer update offset overflows i32', address=offset)
                    store(p,ptr(a[1],a[2],offset,a[4]));return
                if len(cs)==2 and ty(cs[0])==ty(cs[1])=='float' and x.get('opcode') in {'+=','-=','*=','/='}:
                    need(ty(x)=='float' and x.get('computeLHSType',{}).get('qualType')=='float' and x.get('computeResultType',{}).get('qualType')=='float','unsupported compound f32 computation type')
                    p=location(cs[0]);a=load(p);b=value(cs[1]);need(isv(a) and isv(b),'compound f32 operands');store(p,node('binary',x['opcode'][0],a[1],b[1]));return
                need(len(cs)==2 and x.get('opcode') in {'+=','-=','*=','/=','%='} and is_integer_type(ty(cs[0])) and ty(cs[0]) != 'bool' and ty(cs[1]) == ty(cs[0]),'unsupported integer compound update')
                p=location(cs[0]);a=integer(cs[0]);b=integer(cs[1])
                compute=x.get('computeResultType',{}).get('qualType')
                lhs_compute=x.get('computeLHSType',{}).get('qualType')
                need(compute in INTEGER_TYPES and compute != 'bool' and lhs_compute==compute,'unsupported integer compound computation type')
                # Restrict mixed signedness to values represented identically
                # in both types, including the result checked below.
                a=checked(a,compute);b=checked(b,compute)
                if x['opcode'] in {'/=','%='}:
                    need(a >= 0 and b > 0, 'integer compound division requires nonnegative dividend and positive divisor')
                    result = a // b if x['opcode'] == '/=' else a % b
                elif x['opcode'] == '+=': result = a + b
                elif x['opcode'] == '-=': result = a - b
                else: result = a * b
                store(p,checked(checked(result,compute),ty(cs[0])));return
            if k=='BinaryOperator' and x.get('opcode')=='=':store(location(cs[0]),value(cs[1]));return
            if k=='UnaryOperator' and x.get('opcode') in {'++','--'}:
                need(len(cs)==1 and is_integer_type(ty(cs[0])) and ty(cs[0]) != 'bool','unsupported loop update')
                store(location(cs[0]), checked(integer(value(cs[0])) + (1 if x['opcode']=='++' else -1), ty(cs[0])))
                return
            if k=='ForStmt':
                need(len(cs)==5 and not cs[1].get('kind'),'unsupported for control layout')
                if cs[0].get('kind'):statement(cs[0])
                count=0
                while integer(cs[2]):
                    count+=1;need(count<=4096,'finite for iteration bound');statement(cs[4]);statement(cs[3])
                return
            if k=='WhileStmt':
                need(len(cs)==2,'while layout');count=0
                while integer(cs[0]):
                    count+=1;need(count<=4096,'finite while iteration bound');statement(cs[1])
                return
            if k=='IfStmt':
                need(len(cs) in {2,3},'if control layout');cond=value(cs[0])
                if type(cond) in {int,bool}:
                    if cond:statement(cs[1])
                    elif len(cs)==3:statement(cs[2])
                    return
                need(ty(cs[0])=='bool' and isv(cond) and nodes[cond[1]][0]=='compare','unsupported dynamic branch predicate')
                # Explore both paths only for private effects. Every speculative
                # read still passes full allocation and ownership checks; no
                # source guard is used to justify an otherwise invalid address.
                base_env=dict(env);base_mem={key:list(vs) for key,vs in memory.items()}
                paths=[]
                dynamic_depth[0]+=1
                try:
                    for branch in (cs[1],cs[2] if len(cs)==3 else None):
                        env.clear();env.update(base_env)
                        memory.clear();memory.update({key:list(vs) for key,vs in base_mem.items()})
                        if branch is not None:
                            try:statement(branch)
                            except ThreadReturn:need(False,'data-dependent return requires guarded effects')
                        need(env==base_env and memory.keys()==base_mem.keys(),'dynamic branch changes private storage layout')
                        paths.append({key:list(vs) for key,vs in memory.items()})
                finally:
                    dynamic_depth[0]-=1
                def join(a,b):
                    if a==b:return a
                    if isv(a) and isv(b):
                        need(nodes[a[1]][0]!='compare' and nodes[b[1]][0]!='compare','predicate storage merge unsupported')
                        return node('select',cond[1],a[1],b[1])
                    if isinstance(a,tuple) and isinstance(b,tuple) and a[0]==b[0]=='pack':
                        need(len(a[1])==len(b[1]),'branch pack arity');return pack([join(x,y) for x,y in zip(a[1],b[1])])
                    need(False,'dynamic branch requires initialized f32 values or identical control values')
                memory.clear();memory.update({key:[join(a,b) for a,b in zip(paths[0][key],paths[1][key])] for key in base_mem})
                return
            if k=='CallExpr':
                f,args=callee(x);d=callee_declaration(f);key=d.get('id')
                functions=parsed.get('device_functions',{})
                if key in functions:
                    fn=functions[key];ps2=[z for z in children(fn) if z.get('kind')=='ParmVarDecl'];bs=[z for z in children(fn) if z.get('kind')=='CompoundStmt']
                    need(key not in call_stack and len(call_stack)<32 and ty(x)=='void' and len(bs)==1 and len(args)==len(ps2) and all(ty(p)==ty(a) and (ty(p) in {'float *','float'} or is_integer_type(ty(p))) for p,a in zip(ps2,args)),'unsupported void helper signature',declaration=key)
                    need(not any(z.get('storageClass') or z.get('kind') in {'CUDADeviceAttr','CUDASharedAttr'} for z in walk(bs[0])),'helper requires private automatic storage')
                    vs=[value(a) for a in args];old_env=dict(env);old_mem=dict(memory)
                    env.clear();call_stack.append(key)
                    try:
                        for p,v in zip(ps2,vs):
                            t=ty(p);counter[0]+=1;slot=('argument',counter[0]);env[p['id']]=ptr('local',slot,0,t);memory[slot]=[v]
                        try:statement(bs[0])
                        except ThreadReturn:pass
                    finally:
                        call_stack.pop();env.clear();env.update(old_env)
                        # Keep writes through caller private pointers, but remove
                        # callee-owned declarations and argument cells.
                        for slot in list(memory):
                            if slot not in old_mem:del memory[slot]
                    return
                need(d['name']=='store_global_256' and qual_type(d)=='void (void *, const ulonglong4 &)' and source_spelling(f)==b'tl::store_global_256' and len(args)==2 and ty(args[0])=='void *' and ty(args[1])=='ulonglong4','unsupported global effect',signature=qual_type(d))
                p=value(args[0]);v=value(args[1]);need(isp(p) and p[1]=='global' and p[4]=='void' and p[3]%8==0,'unaligned packed store');store(ptr(p[1],p[2],p[3],'ulonglong4'),v);return
            need(False,'unsupported finite f32 statement',node_kind=k)
        try:
            for stmt in children(body):
                if shared_decls and stmt.get('kind')=='CallExpr':
                    ref,args=callee(stmt); d=callee_declaration(ref)
                    if d.get('name')=='__syncthreads':
                        need(not args and qual_type(d)=='void ()' and d.get('id') not in parsed.get('device_functions',{}),'unsupported barrier signature')
                        yield 'barrier'
                        continue
                statement(stmt)
        except ThreadReturn:
            pass
    for bc in itertools.product(*(range(z) for z in grid)):
        shared_memory.clear(); shared_memory.update({key:[None]*lanes(ty(d)) for key,d in shared_decls.items()})
        shared_writers.clear(); shared_readers.clear()
        threads=[run(bc,tc) for tc in itertools.product(*(range(z) for z in block))]
        while True:
            states=[next(thread,'done') for thread in threads]
            if all(state=='done' for state in states): break
            need(all(state=='barrier' for state in states),'divergent block barrier or early return')
            shared_writers.clear(); shared_readers.clear()
    if raw:
        need(len(nodes)<=8192,'private effect DAG budget')
        for slot in outs:
            if abi[slot]['mode']=='output':
                need(sorted(address for s,address in writes if s==slot)==list(range(math.prod(abi[slot]['shape']))),'Out must be completely written',slot=slot)
        for marker,rs in readers.items():
            need(marker not in owners or rs=={owners[marker]},'InOut read and write require same CUDA owner',address=marker)
        return {'parameters':abi,'shape':shape,'store':out,'expression':{'op':'private_effect_dag','nodes':nodes,'writes':list(writes.items())}}
    need(sorted(writes)==list(range(n)),'global writes must cover every output once',expected=n,actual=len(writes))
    for address,rs in readers.items():
        need(rs=={owners[address]},'InOut read and write require the same CUDA owner',address=address)

    # Zip expressions over all owners. Every read leaf's affine mapping is
    # checked at every output, including reads used in private loop updates.
    merged=[];cache={}
    def merge(vs):
        vs=tuple(vs)
        if vs in cache:return cache[vs]
        ns=[nodes[v] for v in vs];op=ns[0][0];need(all(z[0]==op for z in ns),'nonuniform member value topology')
        if op=='read':
            slot=ns[0][1];need(all(z[1]==slot for z in ns),'nonuniform input binding');addrs=[z[2] for z in ns];origin=addrs[0];strides=[]
            if abi[slot]['mode']=='inout':
                need(addrs==list(range(n)),'InOut expression reads must match their output coordinate',slot=slot)
            for j,dim in enumerate(shape):strides.append(addrs[math.prod(shape[j+1:])]-origin if dim>1 else 0)
            # Fit each axis to a floor-affine term, then prove the sum at
            # every member. This includes affine projections and repeated
            # coordinates without recognizing any operator or loop template.
            divisors=[];strides=[]
            for j,dim in enumerate(shape):
                step=math.prod(shape[j+1:]);samples=[addrs[k*step]-origin for k in range(dim)]
                fit=next(((d, samples[d] if d<dim else 0) for d in range(1,dim+1) if all(v==(k//d)*(samples[d] if d<dim else 0) for k,v in enumerate(samples))),None)
                need(fit is not None,'read axis not floor-affine',axis=j)
                d,stride=fit;divisors.append(d);strides.append(stride)
            for pos,addr in enumerate(addrs):
                rem=pos;coords=[]
                for dim in reversed(shape):coords.append(rem%dim);rem//=dim
                need(origin+sum((a//d)*b for a,b,d in zip(coords[::-1],strides,divisors))==addr,'read mapping not separable floor-affine on complete domain',address=addr,output=pos)
            result=('read',slot,origin,tuple(strides),tuple(divisors))
        elif op=='literal':
            need(all(z==ns[0] for z in ns),'nonuniform literal');result=ns[0]
        elif op in {'binary','compare'}:
            need(all(z[1]==ns[0][1] for z in ns),'nonuniform binary operation');result=(op,ns[0][1],merge([z[2] for z in ns]),merge([z[3] for z in ns]))
        elif op=='math2':
            need(all(z[1]==ns[0][1] for z in ns),'nonuniform binary math operation');result=(op,ns[0][1],merge([z[2] for z in ns]),merge([z[3] for z in ns]))
        elif op in {'select','fma'}:result=(op,merge([z[1] for z in ns]),merge([z[2] for z in ns]),merge([z[3] for z in ns]))
        elif op=='neg':result=(op,merge([z[1] for z in ns]))
        else:
            need(op=='math' and all(z[1]==ns[0][1] for z in ns),'nonuniform math operation');result=(op,ns[0][1],merge([z[2] for z in ns]))
        index=len(merged);merged.append(result);cache[vs]=index;return index
    try:
        root=merge([writes[i] for i in range(n)])
    except LiftError as error:
        if error.kind!='capability_missing' or len(shape)<2 or abi[out]['mode']=='inout':raise
        # Partition a rectangular member domain into innermost-axis fibers.
        # This changes no source arithmetic: each fiber independently zips
        # its complete scalar DAG and proves every read mapping at every cell.
        original_shape=shape;merged.clear();cache.clear();roots=[]
        width=shape[-1];shape=(1,)*(len(shape)-1)+(width,)
        try:
            for start in range(0,n,width):
                cache.clear()
                roots.append(merge([writes[i] for i in range(start,start+width)]))
        finally:shape=original_shape
        root=len(merged);merged.append(('fiber_select',tuple(roots)))
    return {'parameters':abi,'shape':shape,'store':out,'expression':{'op':'finite_f32','nodes':merged,'root':root}}

def capture(parsed,context,registry):
    try:
        result = capture_f32(parsed, context, registry)
    except LiftError as error:
        if error.kind != 'capability_missing':
            raise
        try:
            return simt_members.capture(parsed, context, registry)
        except LiftError as fallback_error:
            if fallback_error.kind != 'capability_missing':
                raise
            raise error from fallback_error
    return result if result is not None else simt_members.capture(parsed,context,registry)

def emit(program,context,registry):
    e=program['expression']
    if e['op']!='finite_f32':return simt_members.emit(program,context,registry)
    abi=program['parameters'];shape=program['shape'];out=f"arg{program['store']}";coords=tuple(f'i{j}' for j in range(len(shape)))
    params=', '.join(f"arg{i}: I.{({'input':'In','output':'Out','inout':'InOut'}[a['mode']])}[I.f32, {tuple(a['shape'])}]" for i,a in enumerate(abi))
    lines=['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({params}):',*parallel_headers(out,coords)];indent='    '*(len(coords)+1)
    for i,v in enumerate(e['nodes']):
        if v[0]=='read':
            _,s,origin,strides,divisors=v;dims=abi[s]['shape'];flat=' + '.join([str(origin)]+[f'{stride} * ({coord} // {divisor})' for stride,coord,divisor in zip(strides,coords,divisors) if stride]);subs=[f'(({flat}) // {math.prod(dims[j+1:])}) % {dim}' for j,dim in enumerate(dims)];text=f"arg{s}[{', '.join(subs)}]"
        elif v[0]=='fiber_select':
            from ._dsl_emit import select_ranges
            prefix=' + '.join(f'{coord} * {math.prod(shape[j+1:-1])}' for j,coord in enumerate(coords[:-1]))
            text=select_ranges(f'({prefix})',[(j+1,f'v{r}') for j,r in enumerate(v[1])])
        elif v[0]=='literal':text=f'I.f32({v[1]!r})'
        elif v[0] in {'binary','compare'}:text=f'(v{v[2]} {v[1]} v{v[3]})'
        elif v[0]=='select':text=f'(v{v[2]} if v{v[1]} else v{v[3]})'
        elif v[0]=='fma':text=f'I.fma(v{v[1]}, v{v[2]}, v{v[3]})'
        elif v[0]=='math2':text=f'I.{v[1]}(v{v[2]}, v{v[3]})'
        elif v[0]=='neg':text=f'(-v{v[1]})'
        else:text=f'I.{v[1]}(v{v[2]})'
        lines.append(indent+f'v{i} = {text}')
    lines.append(indent+f"{out}[{', '.join(coords)}] = v{e['root']}")
    return '\n'.join(lines)+'\n'

def register(registry):
    registry.stage('cuda.finite_f32_or_members','cuda_ast','pointwise',capture)
    registry.stage('intentdsl.finite_f32_or_emit','pointwise','intentdsl_source',emit)
