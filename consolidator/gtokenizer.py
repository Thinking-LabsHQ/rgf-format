import os
"""local BPE tokenizer reading vocab+merges straight from the GGUF. no server needed."""
import sys, regex as re
sys.path.insert(0,os.path.expanduser("~/robotic-lab/llama-src/gguf-py"))
from gguf import GGUFReader

GPT2_PAT=r"""'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""

class GTok:
    def __init__(self,path=os.path.expanduser("~/robotic-lab/models/robotic15/cache/thinker.gguf")):
        r=GGUFReader(path)
        f=r.fields['tokenizer.ggml.tokens']; idx,parts=f.data,f.parts
        self.vocab=[bytes(parts[idx[i]]) for i in range(len(idx))]
        self.id_of={t:i for i,t in enumerate(self.vocab)}
        mf=r.fields['tokenizer.ggml.merges']; midx,mparts=mf.data,mf.parts
        merges=[bytes(mparts[midx[i]]) for i in range(len(midx))]
        self.ranks={}
        for i,m in enumerate(merges):
            a,b=m.split(b' ')
            # merge strings are in text form, not bytes form — rebuild via vocab pieces later
            self.ranks[(a,b)]=i
        self._merge_str=True
    def _bytes_mergekey(self,pair):
        return pair
    def _b2u(self):
        # gpt2 byte->unicode map
        bs=list(range(ord("!"),ord("~")+1))+list(range(ord("¡"),ord("¬")+1))+list(range(ord("®"),ord("ÿ")+1))
        cs=bs[:]; n=0
        for b in range(256):
            if b not in bs:
                bs.append(b); cs.append(256+n); n+=1
        return dict(zip(bs,[chr(c) for c in cs]))
    def encode(self,text):
        b2u=self._b2u()
        out=[]
        for chunk in re.findall(GPT2_PAT,text):
            u=''.join(b2u[x] for x in chunk.encode('utf-8'))
            seq=[c.encode('utf-8') for c in u]
            # iteratively merge by rank
            while len(seq)>1:
                best=None;bi=-1
                for i in range(len(seq)-1):
                    key=(seq[i],seq[i+1])
                    rk=self.ranks.get(key)
                    if rk is not None and (best is None or rk<best):
                        best=rk;bi=i
                if bi<0: break
                seq=seq[:bi]+[seq[bi]+seq[bi+1]]+seq[bi+2:]
            for piece in seq:
                tid=self.id_of.get(piece)
                if tid is None:
                    # fallback: byte-wise unknown — skip
                    continue
                out.append(tid)
        return out

def tok(text):
    global _T
    try: return _T.encode(text)
    except NameError:
        _T=GTok(); return _T.encode(text)
