import os
"""moe memory surgery on the omni thinker (q4_k/q6_k experts, f32 router).
codec via ctypes against libggml — battle-tested quantize/dequantize.
expert tensors: blk.L.ffn_{gate,up,down}_exps.weight shape [in,out,128];
row j of expert e is contiguous (dim0 fastest). router blk.L.ffn_gate_inp
[2048,128] is f32: row e contiguous 2048 floats? NO — shape [2048,128] means
dim0=2048 embd, dim1=128 experts: expert e's row is stride-1 along dim1...
verify empirically before writing; this module measures layout first.
"""
import ctypes, sys, os, json
import numpy as np
sys.path.insert(0,os.path.expanduser('~/robotic-lab/llama-src/gguf-py'))
from gguf import GGUFReader

LIB=ctypes.CDLL(os.path.expanduser('~/robotic-lab/llama-src/build/bin/libggml.so'))
QK=256
TYPES={'q4k':(12,144),'q6k':(14,208),'q8':(8,34+2)}  # ggml type id, bytes per 256? q8_0 block is 32vals/34bytes

def _fn(name): return getattr(LIB,name)

VP=ctypes.c_void_p
def _arr(x): return ctypes.cast(x,VP)
def dequant_row(buf,n,type_):
    out=np.zeros(n,dtype=np.float32)
    fn={12:_fn('dequantize_row_q4_K'),14:_fn('dequantize_row_q6_K'),8:_fn('dequantize_row_q8_0')}[type_]
    fn.argtypes=[VP,VP,ctypes.c_int64]
    inp=buf if isinstance(buf,np.ndarray) else np.frombuffer(buf,dtype=np.uint8).copy()
    inp=np.ascontiguousarray(inp)
    fn(inp.ctypes.data_as(VP),out.ctypes.data_as(VP),ctypes.c_int64(n))
    return out

def quant_row(vals,type_):
    n=len(vals)
    vals=np.ascontiguousarray(vals,dtype=np.float32)
    if type_==12:
        fn=_fn('quantize_row_q4_K_ref'); bpv=(n//QK)*144
    elif type_==14:
        fn=_fn('quantize_row_q6_K'); bpv=(n//QK)*210  # wait q6k ref name? check fallback below
    elif type_==8:
        fn=None; bpv=(n//32)*34
    else: raise ValueError(type_)
    if type_==8:
        # reuse rgfrun-style manual q8 for exactness
        sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc'))
        import rgfrun as R
        out=[]
        v=list(vals)
        while len(v)%32: v.append(0.0)
        for b in range(len(v)//32):
            out.append(R.quant_block(v[b*32:(b+1)*32]))
        return b''.join(out)
    outbuf=(ctypes.c_char*bpv)()
    fn.argtypes=[VP,VP,ctypes.c_int64]
    fn(vals.ctypes.data_as(VP),ctypes.cast(outbuf,VP),ctypes.c_int64(n))
    return bytes(outbuf)

def gguf_layout(path):
    r=GGUFReader(path)
    return {t.name:(t.data_offset,t.shape,t.tensor_type) for t in r.tensors}

def expert_row_offset(shape,typenum,e,row,in_dim):
    # returns byte offset of contiguous row within tensor data. assumes ggml
    # row-major: element (i,j,e) contiguous along i; row stride = in_dim elements
    rows_per_expert=shape[1]
    if typenum==12: rowbytes=(in_dim//QK)*144
    elif typenum==14: rowbytes=(in_dim//QK)*210  # q6k superblock bytes per 256
    elif typenum==8: rowbytes=(in_dim//32)*34
    else: raise ValueError(typenum)
    return (e*rows_per_expert+row)*rowbytes,rowbytes

if __name__=='__main__':
    # measure real layout + dtypes of the thinker
    lay=gguf_layout(sys.argv[1] if len(sys.argv)>1 else os.path.expanduser('~/robotic-lab/models/robotic15/thinker-work.gguf'))
    for probe in ['blk.0.ffn_gate_inp.weight','blk.0.ffn_gate_exps.weight','blk.0.ffn_down_exps.weight','blk.20.ffn_gate_inp.weight','blk.20.ffn_gate_exps.weight']:
        if probe in lay:
            print(probe,lay[probe])
    print('n tensors',len(lay))
