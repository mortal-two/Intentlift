"""Typed, row-private structured scalar lowering with interval address proofs.

No operator recognizer: declarations, expressions, loops and private conditional
assignments compose directly. Global stores are total, terminal owner stores.
"""
import math
from dataclasses import dataclass
from ._cuda_ast import children, walk, qual_type
from ._dsl_emit import parallel_headers

class Miss(Exception): pass

def check(ok):
    if not ok: raise Miss()

def ty(n):
    return qual_type(n).replace('__restrict','').replace('const ','').strip()

TYPES={'float':'f32','int':'i32','unsigned int':'i32','bool':'bool'}
INT={'int','unsigned int'}

@dataclass
class Value:
    text: str
    dtype: str
    bounds: object = None
    owner: bool = False
    index: object = None

class Lower:
    def __init__(self,abi,ps,n):
        self.abi=abi; self.bind={p['id']:i for i,p in enumerate(ps)}
        self.env={}; self.n=n; self.lines=[]; self.serial=0; self.writes=[]
        self.depth=0; self.branch=0; self.loops=set()

    def fresh(self):
        self.serial+=1; return 'v'+str(self.serial)

    def line(self,indent,text): self.lines.append('    '*indent+text)

    def checked(self,v):
        if v.dtype in INT and v.bounds is not None:
            lo,hi=v.bounds
            check((0<=lo<=hi<(1<<32)) if v.dtype=='unsigned int' else (-(1<<31)<=lo<=hi<(1<<31)))
            # i32 backend representation only for unsigned values <= INT_MAX.
            check(v.dtype!='unsigned int' or hi<(1<<31))
        return v

    def expr(self,x):
        k=x.get('kind');cs=children(x);t=ty(x)
        if k in {'ParenExpr','ConstantExpr'}:
            check(len(cs)==1);return self.expr(cs[0])
        if k in {'ImplicitCastExpr','CStyleCastExpr','CXXStaticCastExpr'}:
            check(len(cs)==1);v=self.expr(cs[0]);ck=x.get('castKind')
            if ck in {'NoOp','LValueToRValue'}:
                check(t==v.dtype);return v
            if ck=='IntegralCast':
                check(t in INT and v.dtype in INT and v.bounds is not None)
                return self.checked(Value(f'I.cast({v.text}, I.i32)',t,v.bounds,v.owner,v.index))
            if ck=='IntegralToFloating':
                check(t=='float' and v.dtype in INT and v.bounds is not None)
                return Value(f'I.cast({v.text}, I.f32)',t)
            raise Miss()
        if k=='IntegerLiteral':
            check(t in INT);a=int(x['value']);return self.checked(Value(f'I.i32({a})',t,(a,a),False,str(a)))
        if k=='FloatingLiteral':
            a=float(x['value']);check(t=='float' and math.isfinite(a));return Value(f'I.f32({a!r})',t)
        if k=='DeclRefExpr':
            key=x.get('referencedDecl',{}).get('id');check(key in self.env);return self.env[key]
        if k=='PseudoObjectExpr':
            refs={(z.get('referencedDecl',{}).get('name'),qual_type(z)) for z in walk(x) if z.get('kind')=='DeclRefExpr'}
            ms={z.get('name') for z in walk(x) if z.get('kind')=='MemberExpr'}
            check(len(refs)==len(ms)==1);name,dt=next(iter(refs));axis=next(iter(ms))
            check(name in {'threadIdx','blockIdx','blockDim','gridDim'} and dt=='const __cuda_builtin_'+name+'_t' and axis in {'__fetch_builtin_x','__fetch_builtin_y','__fetch_builtin_z'})
            if name=='threadIdx' and axis.endswith('x'):
                return Value('I.cast(owner, I.i32)','unsigned int',(0,self.n-1),True,'owner')
            a=self.n if name=='blockDim' and axis.endswith('x') else 1 if name in {'blockDim','gridDim'} else 0
            return Value(f'I.i32({a})','unsigned int',(a,a),False,str(a))
        if k=='ArraySubscriptExpr':
            s,a=self.access(x);check(self.abi[s]['mode']=='input');return Value(a,t)
        if k=='UnaryOperator' and x.get('opcode')=='-':
            check(len(cs)==1);v=self.expr(cs[0]);check(t==v.dtype=='int' and v.bounds is not None)
            return self.checked(Value(f'(I.i32(0) - {v.text})',t,(-v.bounds[1],-v.bounds[0])))
        if k=='BinaryOperator':
            check(len(cs)==2);a,b=map(self.expr,cs);op=x.get('opcode')
            check(a.dtype==b.dtype and a.dtype in INT|{'float'})
            if op in {'<','>','<=','>=','==','!='}:
                check(t=='bool');return Value(f'({a.text} {op} {b.text})',t)
            check(op in {'+','-','*'} and t==a.dtype)
            bounds=None;owner=False
            if t in INT:
                check(a.bounds is not None and b.bounds is not None)
                al,ah=a.bounds;bl,bh=b.bounds
                if op=='+': bounds=(al+bl,ah+bh);owner=a.owner and bl==bh==0 or b.owner and al==ah==0
                elif op=='-':bounds=(al-bh,ah-bl);owner=a.owner and bl==bh==0
                else:
                    vs=[i*j for i in a.bounds for j in b.bounds];bounds=(min(vs),max(vs));owner=a.owner and bl==bh==1 or b.owner and al==ah==1
            index=None
            if t in INT and a.index is not None and b.index is not None:
                if bounds[0]==bounds[1]: index=str(bounds[0])
                elif op in {'+','-'} and b.bounds==(0,0): index=a.index
                elif op=='+' and a.bounds==(0,0): index=b.index
                else:index=f'({a.index} {op} {b.index})'
            return self.checked(Value(f'({a.text} {op} {b.text})',t,bounds,owner,index))
        raise Miss()

    def access(self,x):
        cs=children(x);check(x.get('kind')=='ArraySubscriptExpr' and len(cs)==2)
        base=cs[0]
        while base.get('kind')=='ImplicitCastExpr':
            check(base.get('castKind') in {'LValueToRValue','NoOp'} and len(children(base))==1);base=children(base)[0]
        check(base.get('kind')=='DeclRefExpr');key=base.get('referencedDecl',{}).get('id');check(key in self.bind)
        s=self.bind[key];dims=self.abi[s]['shape']
        check(ty(base)==('float *' if self.abi[s]['dtype']=='f32' else 'int *'))
        check(ty(x)==('float' if self.abi[s]['dtype']=='f32' else 'int'))
        raw=cs[1]
        def bare(z):
            while z.get('kind') in {'ImplicitCastExpr','CStyleCastExpr','ParenExpr'} and len(children(z))==1:
                z=children(z)[0]
            return z
        axes=None
        if len(dims)==2:
            q=bare(raw);parts=children(q) if q.get('kind')=='BinaryOperator' and q.get('opcode')=='+' else []
            if len(parts)==2:
                left,right=map(bare,parts)
                mul=children(left) if left.get('kind')=='BinaryOperator' and left.get('opcode')=='*' else []
                if len(mul)==2:
                    lit=next((z for z in mul if bare(z).get('kind')=='IntegerLiteral'),None)
                    other=next((z for z in mul if z is not lit),None)
                    stride=math.prod(dims[1:])
                    if lit is not None and int(bare(lit)['value'])==stride:
                        row=self.expr(other); col=self.expr(right)
                        check(row.dtype in INT and col.dtype in INT and row.bounds is not None and col.bounds is not None)
                        check(0<=row.bounds[0] and row.bounds[1]<dims[0] and 0<=col.bounds[0] and col.bounds[1]<dims[1])
                        check(row.index is not None and col.index is not None)
                        axes=(row.index,col.index)
        a=self.expr(raw)
        check(a.dtype in INT and a.bounds is not None and 0<=a.bounds[0]<=a.bounds[1]<math.prod(dims))
        if axes is None:
            axes=[]
            for j,d in enumerate(dims):
                stride=math.prod(dims[j+1:])
                check(len(dims)==1)
                check(a.index is not None);axes.append(a.index)
            axes=tuple(axes)
        return s,f"arg{s}[{', '.join(axes)}]"

    def assign(self,lhs,v,indent,guard=None):
        check(v.dtype==ty(lhs))
        if lhs.get('kind')=='DeclRefExpr':
            key=lhs.get('referencedDecl',{}).get('id');check(key in self.env and key not in self.loops)
            old=self.env[key];text=v.text
            if guard is not None:text=f'({text} if {guard} else {old.text})'
            self.line(indent,f'{old.text} = {text}')
            # Assigned integers cannot serve as address or loop-bound proofs.
            self.env[key]=Value(old.text,old.dtype,None,False)
            return
        check(guard is None and self.depth==0 and self.branch==0)
        s,text=self.access(lhs);check(self.abi[s]['mode']=='output')
        a=self.expr(children(lhs)[1]);check(a.owner and len(self.abi[s]['shape'])==1 and self.abi[s]['shape']==[self.n])
        check(s not in self.writes);self.writes.append(s);self.line(indent,f'{text} = {v.text}')

    def stmt(self,x,indent=2,guard=None):
        k=x.get('kind');cs=children(x)
        if k=='CompoundStmt':
            for c in cs:self.stmt(c,indent,guard)
            return
        if k=='DeclStmt':
            check(guard is None)
            for d in cs:
                check(d.get('kind')=='VarDecl' and not d.get('storageClass') and ty(d) in INT|{'float'} and len(children(d))==1)
                v=self.expr(children(d)[0]);check(v.dtype==ty(d));name=self.fresh()
                self.line(indent,f'{name} = {v.text}');self.env[d['id']]=Value(name,v.dtype,v.bounds,v.owner,v.index)
            return
        if k in {'BinaryOperator','CompoundAssignOperator'} and x.get('opcode') in {'=','+=','-=','*='}:
            check(len(cs)==2);lhs,rhs=cs;v=self.expr(rhs)
            if x['opcode']!='=':
                a=self.expr(lhs);check(a.dtype==v.dtype=='float')
                v=Value(f'({a.text} {x["opcode"][0]} {v.text})','float')
            self.assign(lhs,v,indent,guard);return
        if k=='IfStmt':
            check(guard is None and len(cs)==2)
            c=self.expr(cs[0]);check(c.dtype=='bool');g=self.fresh();self.line(indent,f'{g} = {c.text}')
            # Private assignments only; condition is captured once before any
            # of its operands can be updated. RHS reads are proven in range.
            self.branch+=1;self.stmt(cs[1],indent,g);self.branch-=1;return
        if k=='ForStmt':
            check(guard is None and len(cs)==5 and cs[1]=={} and cs[0].get('kind')=='DeclStmt')
            ds=children(cs[0]);check(len(ds)==1);d=ds[0]
            check(ty(d)=='int' and len(children(d))==1 and not d.get('storageClass'))
            key=d['id'];start=self.expr(children(d)[0]);check(start.bounds is not None and start.bounds[0]==start.bounds[1])
            cond=cs[2];inc=cs[3]
            check(cond.get('kind')=='BinaryOperator' and cond.get('opcode')=='<' and len(children(cond))==2)
            def ref(z):
                while z.get('kind')=='ImplicitCastExpr':
                    check(z.get('castKind')=='LValueToRValue' and len(children(z))==1);z=children(z)[0]
                check(z.get('kind')=='DeclRefExpr');return z.get('referencedDecl',{}).get('id')
            check(ref(children(cond)[0])==key and inc.get('kind')=='UnaryOperator' and inc.get('opcode')=='++' and len(children(inc))==1 and ref(children(inc)[0])==key)
            stop=self.expr(children(cond)[1]);check(stop.dtype=='int' and stop.bounds is not None and stop.bounds[0]==stop.bounds[1])
            lo=start.bounds[0];hi=stop.bounds[0];check(0<=lo<hi<(1<<31))
            # Widen every carried integer before checking the body. Their
            # values remain typed, but are not address-range evidence.
            mutated={z.get('referencedDecl',{}).get('id') for w in walk(cs[4]) if w.get('kind') in {'BinaryOperator','CompoundAssignOperator'} and w.get('opcode') in {'=','+=','-=','*='} for z in children(w)[:1] if z.get('kind')=='DeclRefExpr'}
            for m in mutated & self.env.keys():
                old=self.env[m]
                if old.dtype in INT:self.env[m]=Value(old.text,old.dtype)
            name=self.fresh();self.line(indent,f'for {name} in I.ordered({lo}, {hi}):')
            self.env[key]=Value(f'I.cast({name}, I.i32)','int',(lo,hi-1),False,name);self.loops.add(key);self.depth+=1
            self.stmt(cs[4],indent+1);self.depth-=1;self.loops.remove(key);self.env.pop(key)
            return
        raise Miss()

def capture(parsed,context,registry):
    c=parsed['contract'];abi=c['parameters'];ps=[z for z in children(parsed['function']) if z.get('kind')=='ParmVarDecl']
    if not abi or len(abi)!=len(ps):return registry.decline('structured scalar ABI count')
    if c['grid']!=[1,1,1] or c['block'][1:]!=[1,1] or not 0<c['block'][0]<=1024 or c['shared_mem']!=0:return registry.decline('structured scalar requires one one-dimensional block')
    n=c['block'][0]
    for a,p in zip(abi,ps):
        if a['dtype'] not in {'f32','i32'} or a['mode'] not in {'input','output'} or ty(p)!=('float *' if a['dtype']=='f32' else 'int *') or a['name']!=p.get('name') or not 1<=len(a['shape'])<=4 or any(type(d)is not int or d<=0 for d in a['shape']) or a['mode']=='output' and qual_type(p).startswith('const '):return registry.decline('structured scalar pointer ABI')
    outs=[s for s,a in enumerate(abi) if a['mode']=='output']
    if not outs or any(abi[s]['shape']!=[n] for s in outs):return registry.decline('structured scalar outputs must have one member per lane')
    bodies=[z for z in children(parsed['function']) if z.get('kind')=='CompoundStmt']
    try:
        check(len(bodies)==1);ss=children(bodies[0]);check(any(z.get('kind')=='ForStmt' for z in walk(bodies[0])))
        # Terminal stores only: no global effects are moved across computation.
        first=next((j for j,z in enumerate(ss) if z.get('kind')=='BinaryOperator' and children(z) and children(z)[0].get('kind')=='ArraySubscriptExpr'),len(ss))
        check(first<len(ss) and all(z.get('kind')=='BinaryOperator' and z.get('opcode')=='=' and children(z)[0].get('kind')=='ArraySubscriptExpr' for z in ss[first:]))
        it=Lower(abi,ps,n);it.stmt(bodies[0]);check(sorted(it.writes)==outs)
        return {'parameters':abi,'store':outs[0],'shape':(n,),'expression':{'op':'structured_scalar','body':it.lines}}
    except Miss:return registry.decline('structured scalar statement or range proof not applicable')

def emit(program,context,registry):
    abi=program['parameters'];out=program['store']
    args=', '.join(f"arg{s}: I.{'In' if a['mode']=='input' else 'Out'}[I.{a['dtype']}, {tuple(a['shape'])}]" for s,a in enumerate(abi))
    return '\n'.join(['import intentdsl as I','','@I.kernel(fast_math=False, denormal_fp_math="ieee")',f'def lifted({args}):',*parallel_headers(f'arg{out}',('owner',)),*program['expression']['body']])+'\n'
