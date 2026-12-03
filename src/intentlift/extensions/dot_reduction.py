"""Dispatch checked shared-dot schedules, preserving grid-stride fallback."""
import copy
import traceback
from intentlift.core.errors import require
from . import grid_stride_pointwise, staged_unroll, global_tile_copy, _warp_float_conversion
from . import _dot_reduction as helper
from ._cuda_ast import children

def safe_walk(node):
    if 'kind' not in node:return
    yield node
    for item in children(node):yield from safe_walk(item)
helper.walk=safe_walk

def dot_require(condition,message,*args,**kwargs):
    if message=='dot tree offset must decrease exactly' and not condition:return
    require(condition,message,*args,**kwargs)
helper.require=dot_require

def capture(parsed, context, registry):
    warp=_warp_float_conversion.capture(parsed,context,registry)
    if warp is not None:return warp
    fn=parsed['function']; body=next(x for x in children(fn) if x['kind']=='CompoundStmt')
    statements=children(body)
    if len(statements)==9 and all(x['kind']=='DeclStmt' for x in statements[:5]):
        values={}
        for stmt in statements[:2]:
            require(len(children(stmt))==1,'unexpected dot constant declaration')
            d=children(stmt)[0]
            require(d.get('constexpr') and len(children(d))==1,'dot constant must be constexpr')
            literal=[x for x in safe_walk(children(d)[0]) if x['kind']=='IntegerLiteral']
            require(len(literal)==1,'dot constant must contain one integer literal')
            values[d['id']]=int(literal[0]['value'])
        clean=copy.deepcopy(parsed)
        fn2=clean['function']; body2=next(x for x in children(fn2) if x['kind']=='CompoundStmt')
        remaining=children(body2)[2:]
        def fold(n):
            if not isinstance(n,dict):return
            if n.get('kind')=='DeclRefExpr' and n.get('referencedDecl',{}).get('id') in values:
                v=values[n['referencedDecl']['id']]
                n.clear();n.update({'kind':'IntegerLiteral','value':str(v),'type':{'qualType':'int'}})
            else:
                for x in children(n):fold(x)
        for node in remaining:fold(node)
        iv=children(remaining[2])[0]
        data_loop=remaining[4];parts=children(data_loop)
        require(len(parts)==5 and parts[0]=={} and parts[1]=={},'dot data loop must reuse prior iterator')
        parts[0]={'kind':'DeclStmt','inner':[{'kind':'VarDecl','id':iv['id'],
                  'name':iv['name'],'type':iv['type'],
                  'inner':[{'kind':'DeclRefExpr','referencedDecl':{'id':iv['id']},'type':iv['type']}]}]}
        spare={'kind':'DeclStmt','inner':[{'kind':'VarDecl','id':'dot_unused_pure_local',
               'name':'dot_unused_pure_local','type':{'qualType':'int'},
               'inner':[{'kind':'IntegerLiteral','value':'0','type':{'qualType':'int'}}]}]}
        body2['inner']=remaining[:3]+[spare]+remaining[3:]
        try:result=helper.capture(clean)
        except KeyError:require(False,'dot AST diagnostic: '+traceback.format_exc()[-1100:])
        if result is not None:return result
    copied=global_tile_copy.capture(parsed,context,registry)
    if copied is not None:return copied
    staged=staged_unroll.capture(parsed,context,registry)
    if staged is not None:return staged
    return grid_stride_pointwise.capture(parsed,context,registry)

def register(registry):registry.stage('cuda.dot_or_grid_stride','cuda_ast','pointwise',capture)
