import os
"""neurogenesis engine — byte-level GGUF rewriter with expert-clone growth.
max-throughput design: verbatim tensor copies with 64MB buffers; grown tensors
clone quantized expert blocks byte-for-byte (no dequant/requant for pure clones).
router rows cloned in f32 with optional gaussian noise to break symmetry.
"""
import sys, os, struct, time
import numpy as np

ALIGN=32
GTYPE_SIZE={0:4,1:2,2:2.5,3:2.6,6:2.1,7:1.65,8:1.06,10:0.69,11:0.75,12:0.5625,13:0.671875,14:0.8203125,15:2.0}
# byte-exact block sizes for types we touch
def type_bytes(typenum,ne0):
    if typenum==0: return ne0*4
    if typenum==1: return ne0*2
    if typenum==12: return (ne0//256)*144
    if typenum==14: return (ne0//256)*210
    if typenum==8: return (ne0//32)*34
    raise ValueError(f'type {typenum}')

def read_string(f):
    n=struct.unpack('<Q',f.read(8))[0]
    return f.read(n).decode()

def write_string(buf,s):
    b=s.encode()
    buf.write(struct.pack('<Q',len(b))); buf.write(b)

VALUETYPE_SIZE={0:1,1:1,2:2,3:2,4:4,5:4,6:4,10:8,11:8,12:8}
def skip_value(f,vtype):
    if vtype==8:  # string
        n=struct.unpack('<Q',f.read(8))[0]; f.seek(n,1); return
    if vtype==9:  # array
        etype=struct.unpack('<I',f.read(4))[0]
        cnt=struct.unpack('<Q',f.read(8))[0]
        if etype==8:
            for _ in range(cnt):
                n=struct.unpack('<Q',f.read(8))[0]; f.seek(n,1)
        else:
            f.seek(VALUETYPE_SIZE[etype]*cnt,1)
        return
    if vtype==7: f.seek(1,1); return  # bool
    f.seek(VALUETYPE_SIZE[vtype],1)

def parse_header(f):
    assert f.read(4)==b'GGUF'
    ver,nt,nkv=struct.unpack('<IQQ',f.read(20))
    kvs=[]
    for _ in range(nkv):
        key=read_string(f)
        vt=struct.unpack('<I',f.read(4))[0]
        vstart=f.tell()
        skip_value(f,vt)
        vend=f.tell()
        kvs.append((key,vt,vstart,vend))
    infos=[]
    for _ in range(nt):
        name=read_string(f)
        nd=struct.unpack('<I',f.read(4))[0]
        dims=struct.unpack(f'<{nd}Q',f.read(8*nd))
        tt=struct.unpack('<I',f.read(4))[0]
        off=struct.unpack('<Q',f.read(8))[0]
        infos.append([name,list(dims),tt,off])
    data_start=(f.tell()+ALIGN-1)//ALIGN*ALIGN
    return ver,kvs,infos,data_start

def write_kv_value(buf,f,vstart,vend,override=None):
    if override is not None:
        buf.write(override)
    else:
        f.seek(vstart); buf.write(f.read(vend-vstart))

def clone_tensor_bytes(f,ne,tt,data_start,off,k,noise=0.02):
    """expanded tensor bytes: original experts verbatim + k clones.
    3d exps [w0,w1,nexp]: per-expert contiguous block. 2d router [w0,nexp] f32: rows contiguous."""
    if len(ne)==3:
        rowb=type_bytes(tt,ne[0])
        expbytes=rowb*ne[1]
        nexp=ne[2]
        f.seek(data_start+off)
        base=f.read(expbytes*nexp)
        out=[base]
        for i in range(k):
            src=i%nexp
            out.append(base[src*expbytes:(src+1)*expbytes])
        return b''.join(out)
    if len(ne)==2:
        rowb=type_bytes(tt,ne[0])
        nexp=ne[1]
        f.seek(data_start+off)
        base=np.frombuffer(f.read(rowb*nexp),dtype=np.float32).reshape(nexp,ne[0]).copy()
        rng=np.random.default_rng(0)
        newrows=[base]
        for i in range(k):
            r=base[i%nexp].copy()
            r+=rng.standard_normal(ne[0]).astype(np.float32)*noise
            newrows.append(r[None,:])
        return np.concatenate(newrows,axis=0).astype(np.float32).tobytes()
    raise ValueError('unsupported dims')

def clone_tensor_bytes_noisy(f,ne,tt,data_start,off,k,noise_std):
    """like clone_tensor_bytes but clones get gaussian noise in weight space:
    dequant block, add noise, requant. per-block processing."""
    import ctypes
    sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
    from moesurgery import dequant_row, quant_row, QK
    rng=np.random.default_rng(1)
    if len(ne)!=3:
        return clone_tensor_bytes(f,ne,tt,data_start,off,k)
    rowb=type_bytes(tt,ne[0])
    expbytes=rowb*ne[1]
    nexp=ne[2]
    f.seek(data_start+off)
    base=f.read(expbytes*nexp)
    out=[base]
    width=ne[0]
    rows_per_exp=ne[1]
    nblocks=(width//256) if tt in (12,14) else width//32
    for i in range(k):
        src=i%nexp
        eb=bytearray(base[src*expbytes:(src+1)*expbytes])
        # noise injection per row
        for row in range(rows_per_exp):
            rp=row*rowb
            blk=bytes(eb[rp:rp+rowb])
            dq=dequant_row(np.frombuffer(blk,dtype=np.uint8).copy(),width,tt)
            dq=dq+rng.standard_normal(width).astype(np.float32)*noise_std
            eb[rp:rp+rowb]=quant_row(dq,tt)
        out.append(bytes(eb))
    return b''.join(out)

def neurogenesis_grow(src,dst,layers,k,noise=0.02,copybuf=1<<26,log=print):
    """grow k cloned experts on each listed layer. returns (params_added, seconds)."""
    t0=time.time()
    f=open(src,'rb')
    ver,kvs,infos,data_start=parse_header(f)
    # targets
    expgrow={}
    for L in layers:
        for kind in ['ffn_gate_exps.weight','ffn_up_exps.weight','ffn_down_exps.weight','ffn_gate_inp.weight']:
            expgrow[f'blk.{L}.{kind}']=True
    # compute new offsets: iterate in file order, growing sizes
    params_added=0
    newinfo=[]
    off=0
    for name,dims,tt,o in infos:
        if name in expgrow:
            nexp=dims[-2] if len(dims)==3 else dims[-1]
            nd=list(dims)
            nd[-1]+=k
            nb=type_bytes(tt,dims[0])
            elems=np.prod(dims)
            # params added
            if len(dims)==3: params_added+=dims[0]*dims[1]*k
            else: params_added+=dims[0]*k
            newinfo.append([name,nd,tt,off,dims])  # keep old dims for cloning
        else:
            newinfo.append([name,dims,tt,off,dims])
        # offset advance: align size to ALIGN
        tt2=newinfo[-1][2]; nd2=newinfo[-1][1]
        nbytes=type_bytes(tt2,nd2[0])
        for d in nd2[1:]: nbytes*=d
        off+= (nbytes+ALIGN-1)//ALIGN*ALIGN
    # write
    w=open(dst,'wb')
    w.write(b'GGUF'); w.write(struct.pack('<IQQ',ver,len(infos),len(kvs)))
    expert_count_new=None
    for key,vt,vs,ve in kvs:
        write_string(w,key)
        w.write(struct.pack('<I',vt))
        f.seek(vs); raw=f.read(ve-vs)
        if key.endswith('expert_count') and not key.endswith('used_count'):
            # bump value by k (assuming uint32/uint64)
            if vt in (4,10):
                fmt='<I' if vt==4 else '<Q'
                val=struct.unpack(fmt,raw)[0]+k
                raw=struct.pack(fmt,val)
                expert_count_new=val
        w.write(raw)
    for name,nd,tt,o,od in newinfo:
        write_string(w,name)
        w.write(struct.pack('<I',len(nd)))
        w.write(struct.pack(f'<{len(nd)}Q',*nd))
        w.write(struct.pack('<I',tt))
        w.write(struct.pack('<Q',o))
    pad=(w.tell()+ALIGN-1)//ALIGN*ALIGN - w.tell()
    w.write(b'\0'*pad)
    # data: walk in order, single pass
    origmap={i[0]:(i[1],i[2],i[3]) for i in infos}
    for name,nd,tt,o,od in newinfo:
        odims,ott,ooff=origmap[name]
        if name in expgrow:
            blob=clone_tensor_bytes(f,odims,ott,data_start,ooff,k,noise=noise)
            w.write(blob)
            nbytes=len(blob)
        else:
            f.seek(data_start+ooff)
            nb=type_bytes(ott,odims[0])
            for d in odims[1:]: nb*=d
            remain=nb
            while remain>0:
                chunk=f.read(min(copybuf,remain))
                if not chunk: raise IOError(f'short read {name}')
                w.write(chunk)
                remain-=len(chunk)
            nbytes=nb
        pad=(nbytes+ALIGN-1)//ALIGN*ALIGN - nbytes
        if pad: w.write(b'\0'*pad)
    w.close(); f.close()
    dt=time.time()-t0
    log(f'neurogenesis: +{params_added/1e9:.2f}B params in {dt:.1f}s = {params_added/1e9/dt*3600:.1f}B params/hour')
    return params_added,dt
