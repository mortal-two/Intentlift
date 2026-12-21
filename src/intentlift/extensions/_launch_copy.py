"""Same-storage copies and floating expressions, proved over the complete launch."""
import copy
import itertools
import math
from intentlift.core.errors import require
from ._cuda_ast import children, qual_type, walk, unwrap, index_values, callee, callee_declaration
from .cuda import member_axes
from ._cuda_math import MATH

STORAGE = {'double': 'f64', 'float': 'f32', 'int': 'i32', 'short': 'i16', 'long long': 'i64'}

def capture(parsed, context, registry):
    c = parsed['contract']; abi = c['parameters']
    ps = [p for p in children(parsed['function']) if p.get('kind') == 'ParmVarDecl']
    if len(ps) != len(abi) or len(abi) < 2: return None
    inputs = [i for i,a in enumerate(abi) if a['mode'] == 'input']
    outputs = [i for i,a in enumerate(abi) if a['mode'] == 'output']
    if not inputs or len(outputs) != 1 or len(inputs)+len(outputs)!=len(abi): return None
    src, dst = inputs[0], outputs[0]
    bindings = {}
    for i,(p,a) in enumerate(zip(ps,abi)):
        t = qual_type(p).replace('__restrict','').strip()
        base = t.removeprefix('const ').removesuffix(' *')
        if (t.removeprefix('const ') != base+' *' or STORAGE.get(base) != a['dtype']
                or a['name'] != p.get('name') or a['mode']=='output' and t.startswith('const ')
                or len(a['shape']) not in {1,2} or any(type(d) is not int or d<=0 for d in a['shape'])): return None
        bindings[p['id']] = i
    if any(a['dtype'] != abi[dst]['dtype'] for a in abi): return None
    body = next((p for p in children(parsed['function']) if p.get('kind')=='CompoundStmt'),None)
    ss = children(body) if body else []
    if not ss or any(s.get('kind')!='DeclStmt' for s in ss[:-1]): return None
    store = ss[-1]
    if store.get('kind')!='BinaryOperator' or store.get('opcode')!='=' or len(children(store))!=2: return None
    left = unwrap(children(store)[0]); right = children(store)[1]
    if left.get('kind')!='ArraySubscriptExpr': return None
    base=unwrap(children(left)[0])
    if base.get('kind')!='DeclRefExpr' or bindings.get(base.get('referencedDecl',{}).get('id'))!=dst: return None
    grid,block=c['grid'],c['block']
    if (c['shared_mem']!=0 or block[1:]!=[1,1] or any(type(d)is not int or d<=0 for d in grid+block)
            or block[0]>1024 or math.prod(grid)*block[0]>65536): return None
    known={}
    def expand(x):
        if x.get('kind')=='DeclRefExpr' and x.get('referencedDecl',{}).get('id') in known:
            return copy.deepcopy(known[x['referencedDecl']['id']])
        if x.get('kind')=='PseudoObjectExpr':
            refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind')=='DeclRefExpr'}
            members={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
            for name,values in (('blockDim',block),('gridDim',grid)):
                if refs=={(name,'const __cuda_builtin_'+name+'_t')} and len(members)==1:
                    axis=next(iter(members))
                    require(axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'},'unknown launch axis')
                    return {'kind':'IntegerLiteral','type':{'qualType':'unsigned int'},'value':str(values['xyz'.index(axis[-1])])}
        out=copy.deepcopy(x)
        if qual_type(out) in {'const int','const unsigned int'}:
            out['type']['qualType']=qual_type(out).removeprefix('const ')
        out['inner']=[expand(z) for z in children(x)]
        return out
    for s in ss[:-1]:
        ds=children(s)
        if len(ds)!=1: return None
        d=ds[0]
        if (d.get('kind')!='VarDecl' or qual_type(d) not in {'int','unsigned int','const int','const unsigned int'}
                or d.get('storageClass') or len(children(d))!=1): return None
        known[d['id']]=expand(children(d)[0])
    li=expand(children(left)[1])
    coordinates=list(itertools.product(*(range(d) for d in grid)))
    target=[]
    for coord in coordinates:
        target.extend(index_values(li,block[0],block=coord))
    shape=tuple(abi[dst]['shape']); n=math.prod(shape)
    require(len(target)==n and sorted(target)==list(range(n)), 'member stores must cover output exactly once')
    storage=next(k for k,v in STORAGE.items() if v==abi[dst]['dtype'])
    def expression(node):
        k=node.get('kind'); cs=children(node)
        if k in {'ImplicitCastExpr','ParenExpr'}:
            require(len(cs)==1 and (k=='ParenExpr' or node.get('castKind') in {'LValueToRValue','NoOp'}),
                    'member expression requires a value-preserving wrapper')
            return expression(cs[0])
        require(qual_type(node).removeprefix('const ')==storage,'member storage/expression type mismatch')
        if k=='FloatingLiteral' and storage=='float':
            value=float(node['value'])
            require(math.isfinite(value),'unsupported non-finite CUDA f32 literal')
            return {'op':'literal','value':value}
        if k=='ArraySubscriptExpr':
            base=unwrap(cs[0]); slot=bindings.get(base.get('referencedDecl',{}).get('id'))
            require(base.get('kind')=='DeclRefExpr' and slot in inputs,'member read requires immutable ABI input')
            reads=[]; ri=expand(cs[1])
            for coord in coordinates: reads.extend(index_values(ri,block[0],block=coord))
            require(all(0<=i<math.prod(abi[slot]['shape']) for i in reads),'member source outside view')
            axes=member_axes(reads,tuple(abi[slot]['shape']),target,shape,allow_transpose=True)
            return {'op':'read','slot':slot,'axes':axes}
        if k=='CallExpr':
            f,args=callee(node); d=callee_declaration(f)
            name=d.get('name'); sig=qual_type(d)
            rule = MATH.get(name)
            require(storage=='float' and rule is not None and rule[1]==1
                    and sig=='float (float)' and len(args)==1
                    and qual_type(args[0]).removeprefix('const ')=='float',
                    'unsupported same-storage call expression',callee=name,signature=sig)
            return {'op':'math','name':rule[0],'args':[expression(args[0])]}
        require(storage in {'float','double'} and k=='BinaryOperator' and node.get('opcode') in {'+','-','*','/'}
                and len(cs)==2,'unsupported same-storage member expression',node_kind=k)
        op=node['opcode']; rule=registry.binary.get(op)
        require(rule is not None and rule['spelling']==op,'missing typed arithmetic rule')
        return {'op':rule['intent'],'spelling':op,'args':[expression(x) for x in cs]}
    return {'parameters':abi,'shape':shape,'store':dst,'expression':expression(right)}
