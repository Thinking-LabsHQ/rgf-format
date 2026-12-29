import os
"""RGF reference executor (python host): drives a stock llama-server for
inference/probes, performs journaled weight surgery on the GGUF, runs the
embedded WASM executive for write logic. the host is the only guardian.

usage: python3 rgfhost.py model.gguf
"""
import sys, os, json, struct, time, subprocess, urllib.request, hashlib, signal
sys.path.insert(0,os.path.expanduser('~/robotic-lab/llama-src/gguf-py'))
import numpy as np
from gguf import GGUFReader

WASM='target/wasm32-unknown-unknown/release/rgf_memory_exec.wasm'
Q8ROW=2176; DROW=6800  # q8_0 row bytes / ffn_down row bytes for the 1.7B research model
MEMLAYERS=list(range(23,28))

# ---------- gguf weight access (guardian-enforced) ----------
def tensor_offsets(path):
    r=GGUFReader(path)
    return {t.name:(t.data_offset,t) for t in r.tensors}

def dequant_block(buf):
    scale=np.frombuffer(buf[:2],dtype=np.float16)[0]
    return np.frombuffer(buf[2:34],dtype=np.int8).astype(np.float32)*scale

def quant_block(vals):
    vals=np.asarray(vals,dtype=np.float32)
    amax=np.abs(vals).max()
    if amax<1e-12: return bytes(34)
    d=amax/-128.0
    q=np.round(vals/d).clip(-128,127).astype(np.int8)
    return np.float16(d).tobytes()+q.tobytes()

class PlasticMap:
    """declarative plastic regions; the ONLY places writes are allowed.
    v1 hardcodes the validated 1.7B layout: layers 23-27, memory rows
    6144+ of ffn_gate/up (q8 rows) and memory columns of ffn_down. in the real
    format this comes from rgf.plastic.* metadata."""
    def __init__(self,path):
        self.path=path
        self.off=tensor_offsets(path)
    def check_write(self,tensor,row,col0,col1):
        layer=int(tensor.split('.')[1])
        kind=tensor.split('.')[-2]
        if layer not in MEMLAYERS: return False
        if kind in ('ffn_gate','ffn_up') and row>=6144: return True
        if kind=='ffn_down' and col0>=6144 and col1<=6400: return True
        return False
    def read_rows(self,tensor,row,col0,col1,rowbytes):
        off=self.off[tensor][0]
        # rows are q8 blocks of 32 elems -> 34 bytes; full row = rowbytes
        vals=[]
        with open(self.path,'rb') as f:
            f.seek(off+row*rowbytes+ (col0//32)*34)
            nblocks=(col1-col0+31)//32
            raw=f.read(nblocks*34)
        for b in range(nblocks):
            vals.extend(dequant_block(raw[b*34:(b+1)*34]))
        return vals[:col1-col0]
    def write_rows(self,tensor,row,col0,values,rowbytes):
        if not self.check_write(tensor,row,col0,col0+len(values)):
            raise PermissionError('host guardian: write outside plastic region rejected')
        # journal pre-image
        pre=self.read_rows(tensor,row,col0,col0+len(values),rowbytes)
        off=self.off[tensor][0]
        blocks=[]
        vals=list(values)
        while len(vals)%32: vals.append(0.0)
        for b in range(len(vals)//32):
            blocks.append(quant_block(vals[b*32:(b+1)*32]))
        with open(self.path,'r+b') as f:
            f.seek(off+row*rowbytes+(col0//32)*34)
            f.write(b''.join(blocks))
        return pre

# ---------- journaling ----------
class Journal:
    def __init__(self,path):
        self.jpath=path+'.rgf-journal'
    def begin(self,txid,edits):
        with open(self.jpath,'a') as f:
            f.write(json.dumps({'type':'begin','txid':txid,'edits':len(edits),'t':time.time()})+'\n')
    def preimage(self,txid,tensor,row,col0,vals):
        with open(self.jpath,'a') as f:
            f.write(json.dumps({'type':'preimage','txid':txid,'tensor':tensor,'row':row,'col0':col0,'sha':hashlib.sha256(struct.pack('<%df'%len(vals),*vals)).hexdigest(),'vals':[round(v,6) for v in vals[:16]]})+'\n')
    def commit(self,txid):
        with open(self.jpath,'a') as f:
            f.write(json.dumps({'type':'commit','txid':txid,'t':time.time()})+'\n')

if __name__=='__main__':
    print('rgf host skeleton ok: plasticmap+journal+quantio loadable')
