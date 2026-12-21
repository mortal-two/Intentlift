"""Typed TileLang shared row scan, composed into the shared SSA interpreter.

The SDK uses 32-wide shuffle stages followed by an explicit carry add.
Do not replace this tree with a sequential sum or reassociated scan.
"""
import re
from ._cuda_ast import callee, callee_declaration, source_spelling, qual_type
from .simt_members import Ptr, need, ty


def lower(it, call, active):
    f,args=callee(call); d=callee_declaration(f)
    if d.get('name')!='run':return False
    spelling=source_spelling(f).decode('latin-1')
    m=re.fullmatch(r'tl::CumSum2D<(32|64|128|256|512|1024),1,(false|true)>::run',spelling)
    if m is None:return False
    need(len(args)==4 and ty(call)=='void' and qual_type(d)=='void (const float *__restrict, float *__restrict, int, int)' and [ty(a) for a in args]==['float *','float *','int','int'],'TileLang row scan signature',signature=qual_type(d))
    threads=int(m[1]); reverse=m[2]=='true'
    need(it.c['block']==[threads,1,1] and active==list(range(threads)) and not it.branch,'TileLang row scan requires full one-dimensional block')
    values=[tuple(it.val(a,l) for a in args) for l in active]
    need(all(v==values[0] for v in values),'TileLang row scan requires uniform arguments')
    src,dst,h,w=values[0];h=it.integer(h);w=it.integer(w)
    need(0<h<=threads//32 and 0<w<=1024 and w%32==0,'TileLang scan bounded full-segment rows',height=h,width=w)
    for p in (src,dst):
        need(isinstance(p,Ptr) and p.base=='float' and p.width==1 and type(p.slot)is tuple and p.slot[0] in {'dynamic_shared','static_shared'},'TileLang scan shared scalar pointers')
        need(0<=p.offset and p.offset+h*w<=it.arrays[p.slot][1],'TileLang scan shared bounds')
    need(src==dst or src.slot!=dst.slot or src.offset+h*w<=dst.offset or dst.offset+h*w<=src.offset,'TileLang scan partially overlapping ranges')
    zero=it.g.node('const','float',0.0)
    def add(a,b):return it.g.node('binary','float','+', (a,b))
    for row in range(h):
        carry=zero
        segments=range(w//32-1,-1,-1) if reverse else range(w//32)
        for seg in segments:
            vals=[]
            for lane in range(32):
                owner=row*32+lane;key=(src.slot,src.offset+row*w+seg*32+lane)
                need(key in it.shared and it.writers.get(key,owner)==owner,'TileLang scan unsynchronized shared read',address=key)
                it.readers.setdefault(key,set()).add(owner)
                vals.append(it.shared[key])
            for off in (1,2,4,8,16):
                vals=[add(v,vals[lane+off if reverse else lane-off]) if (lane<32-off if reverse else lane>=off) else v for lane,v in enumerate(vals)]
            vals=[add(v,carry) for v in vals]
            for lane,v in enumerate(vals):
                owner=row*32+lane;key=(dst.slot,dst.offset+row*w+seg*32+lane)
                need(it.writers.get(key,owner)==owner and it.readers.get(key,set())<={owner},'TileLang scan unsynchronized shared write',address=key)
                it.writers[key]=owner;it.shared[key]=v
            carry=vals[0 if reverse else 31]
    return True
