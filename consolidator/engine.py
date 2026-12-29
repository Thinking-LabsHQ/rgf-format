import os
"""consolidator engine: torch autograd forward over the GGUF brain directly.

the consolidation motor that lives with the artifact: newborn neurons pass through
here before awakening. frozen weights stream dequantized from the gguf mmap;
trainable neurons are torch parameters initialized from the current bytes.
"""
import sys, numpy as np, torch, math
sys.path.insert(0,os.path.expanduser("~/repos/rgf-poc/tools"))
from moesurgery import gguf_layout, dequant_row

Q4K=12; Q6K=14; F32=0
MODEL=os.path.expanduser("~/robotic-lab/models/robotic15/cache/thinker.gguf")

class Brain:
    def __init__(self, path=MODEL):
        self.path=path
        self.lay=gguf_layout(path)
        self.f=open(path,'rb')
        self.cache={}
    def _bytes(self,off,size):
        self.f.seek(off); return self.f.read(size)
    def tensor(self,name):
        """dequantized numpy fp32 tensor, shape as in gguf (in,out or as stored)."""
        if name in self.cache: return self.cache[name]
        off,shape,dtype=self.lay[name]
        shape=[int(x) for x in shape]
        dt=int(dtype)
        arr=None
        if dt==F32:
            nbytes=4*int(np.prod(shape))
            arr=np.frombuffer(self._bytes(off,nbytes),dtype=np.float32).reshape(shape[::-1]).copy()
        elif dt in (Q4K,Q6K):
            # q4k/q6k blocks are independent per 256 elements: the whole tensor is
            # contiguous blocks, so a single dequant call covers everything.
            ntot=int(np.prod(shape))
            blockbytes=144 if dt==Q4K else 210
            nbytes=(ntot//256)*blockbytes
            raw=self._bytes(off,nbytes)
            flat=dequant_row(np.frombuffer(raw,dtype=np.uint8).copy(),ntot,dt)
            arr=flat.reshape(shape[::-1]).copy()
        else:
            raise ValueError(f"dtype {dt} unsupported for {name}")
        self.cache[name]=torch.from_numpy(arr)
        return self.cache[name]
    def expert(self,layer,e,kind):
        """kind in gate/up/down — torch tensor for expert e only, read straight from disk."""
        key=(layer,e,kind)
        if key in self.cache: return self.cache[key]
        off,shape,dtype=self.lay[f'blk.{layer}.ffn_{kind}_exps.weight']
        shape=[int(x) for x in shape]; dt=int(dtype)
        n_in,n_out,nexp=shape
        blockbytes=144 if dt==Q4K else 210
        rb=(n_in//256)*blockbytes
        base=off+e*n_out*rb
        raw=self._bytes(base,n_out*rb)
        flat=dequant_row(np.frombuffer(raw,dtype=np.uint8).copy(),n_out*n_in,dt)
        t=torch.from_numpy(flat.reshape(n_out,n_in).copy())
        self.cache[key]=t
        return t
    def drop(self,*names):
        for n in names: self.cache.pop(n,None)

# dims (qwen3vlmoe 30B-A3B)
NL=48; EMBD=2048; NH=32; NKV=4; HD=128; NEXP=248; NUSE=8; FFEXP=768
ROPE_BASE=1e6; EPS=1e-6

def rmsnorm(x,w):
    return x*torch.rsqrt(x.pow(2).mean(-1,keepdim=True)+EPS)*w

def rope(x,pos,base=ROPE_BASE):
    # x: (seq, nheads, hd). standard rotate-half rope over full hd, positions scalar per token
    seq,nh,hd=x.shape
    half=hd//2
    freq=1.0/(base**(torch.arange(0,half,dtype=torch.float32)*2.0/hd))
    ang=pos[:,None].float()*freq[None,:]  # (seq,half)
    cos=torch.cos(ang)[:,None,:]; sin=torch.sin(ang)[:,None,:]
    x1=x[...,:half]; x2=x[...,half:]
    return torch.cat([x1*cos-x2*sin, x1*sin+x2*cos],dim=-1)

def forward(brain, ids, trainable=None, collect=None, force_expert=None):
    """ids: list[int]. returns logits (seq,vocab). trainable: dict (layer,expert)->dict of params.
    force_expert: (layer,expert) always selected (replaces lowest top-k slot) — used during
    consolidation so the dormant newborn receives gradient."""
    seq=len(ids)
    emb=brain.tensor('token_embd.weight')  # (vocab, embd) after transpose reshape — check: gguf (embd, vocab) -> arr (vocab, embd)
    x=emb[ids]  # (seq, embd)
    pos=torch.arange(seq)
    causal=torch.triu(torch.ones(seq,seq,dtype=torch.bool),diagonal=1)
    for il in range(NL):
        hs=x
        xn=rmsnorm(x,brain.tensor(f'blk.{il}.attn_norm.weight'))
        wq=brain.tensor(f'blk.{il}.attn_q.weight')   # (nh*hd, embd)
        wk=brain.tensor(f'blk.{il}.attn_k.weight')
        wv=brain.tensor(f'blk.{il}.attn_v.weight')
        wo=brain.tensor(f'blk.{il}.attn_output.weight')
        q=(xn@wq.T).view(seq,NH,HD)
        k=(xn@wk.T).view(seq,NKV,HD)
        v=(xn@wv.T).view(seq,NKV,HD)
        qn=rmsnorm(q,brain.tensor(f'blk.{il}.attn_q_norm.weight'))
        kn=rmsnorm(k,brain.tensor(f'blk.{il}.attn_k_norm.weight'))
        q=rope(qn,pos); k=rope(kn,pos)
        # expand kv heads
        rep=NH//NKV
        k=k.repeat_interleave(rep,dim=1); v=v.repeat_interleave(rep,dim=1)
        att=(q@k.transpose(-1,-2).transpose(0,1).transpose(0,1))/math.sqrt(HD)
        # careful: do einsum instead
        att=torch.einsum('shd,thd->sht',q,k)/math.sqrt(HD)  # (seq_q, heads, seq_k)?? fix below
        # simpler: heads-first
        qh=q.permute(1,0,2); kh=k.permute(1,0,2); vh=v.permute(1,0,2)
        att=torch.bmm(qh,kh.transpose(1,2))/math.sqrt(HD)  # (nh, seq, seq)
        att=att.masked_fill(causal[None],float('-inf'))
        att=torch.softmax(att,dim=-1)
        av=torch.bmm(att,vh)  # (nh,seq,hd)
        av=av.permute(1,0,2).reshape(seq,NH*HD)
        x=hs+av@wo.T
        # moe
        hs2=x
        xn2=rmsnorm(x,brain.tensor(f'blk.{il}.ffn_norm.weight'))
        if collect is not None: collect.setdefault('router_in',{})[il]=xn2.detach().numpy().copy()
        rw=brain.tensor(f'blk.{il}.ffn_gate_inp.weight')  # (embd, nexp)? gguf shape (embd,nexp)->arr(nexp,embd)
        logits=xn2@rw.T  # (seq,nexp)
        if trainable:
            for (tl,te),tp in (trainable.items() if isinstance(next(iter(trainable),None),tuple) else []):
                if tl==il and 'rrow' in tp:
                    logits=torch.cat([logits[:,:te],(xn2@tp['rrow']).unsqueeze(-1),logits[:,te+1:]],dim=1)
        top=torch.topk(logits,NUSE,dim=-1)
        if force_expert is not None and force_expert[0]==il:
            fe=torch.tensor(force_expert[1])
            idx2=top.indices.clone()
            idx2[:,-1]=fe  # replace lowest-weight slot with the trainee
            vals2=top.values.clone()
            vals2[:,-1]=logits[:,fe]
            top=torch.return_types.topk((vals2,idx2))
        weights=torch.softmax(top.values,dim=-1)
        out=torch.zeros_like(xn2)
        for ti in range(NUSE):
            idx=top.indices[:,ti]  # (seq,)
            # batch by expert for speed: loop unique experts
            for e in idx.unique():
                e=int(e)
                mask=idx==e
                gate=brain.expert(il,e,'gate'); up=brain.expert(il,e,'up'); down=brain.expert(il,e,'down')
                if trainable and (il,e) in trainable:
                    tp=trainable[(il,e)]
                    gate=tp.get('gate',gate); up=tp.get('up',up); down=tp.get('down',down)
                xx=xn2[mask]
                hact=torch.nn.functional.silu(xx@gate.T)*(xx@up.T)
                contrib=(hact@down.T)*weights[mask,ti][:,None]
                out[mask]+=contrib
        x=hs2+out
        # bound memory: experts and attention weights are only needed within this layer
        for k in [k for k in brain.cache if isinstance(k,tuple) and k[0]==il]:
            del brain.cache[k]
        for nm in (f'blk.{il}.attn_q.weight',f'blk.{il}.attn_k.weight',f'blk.{il}.attn_v.weight',f'blk.{il}.attn_output.weight'):
            brain.cache.pop(nm,None)
        if collect is not None: collect[il]=x.detach().numpy()
    xn=rmsnorm(x,brain.tensor('output_norm.weight'))
    lm=brain.tensor('output.weight')  # (vocab, embd)
    return xn@lm.T
