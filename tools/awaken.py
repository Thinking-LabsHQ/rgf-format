import os
"""awakening writes — raise dormant clones selectively for a domain.
router row = a*(mu_domain - mu_generic): positive projection on domain inputs,
near-zero/negative on generic. content rows carry domain transformation directions."""
import sys, numpy as np, json, urllib.request
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from moesurgery import gguf_layout, quant_row, dequant_row, QK

def awaken_router(model,layers,base_nexp,nclones,contrast_dirs,a=8.0):
    """contrast_dirs[L] = unit(mu_domain - mu_generic) per layer."""
    lay=gguf_layout(model)
    with open(model,'r+b') as f:
        for L in layers:
            roff,_,_=lay[f'blk.{L}.ffn_gate_inp.weight']
            row=(a*contrast_dirs[L]).astype(np.float32)
            for e in range(base_nexp,base_nexp+nclones):
                f.seek(roff+e*2048*4)
                f.write(row.tobytes())
            print(f'L{L}: routers awakened a={a}',flush=True)

def measure_router_projection(model,layer,x,e):
    """dot of expert e router row with activation x."""
    lay=gguf_layout(model)
    roff,_,_=lay[f'blk.{layer}.ffn_gate_inp.weight']
    with open(model,'rb') as f:
        f.seek(roff+e*2048*4)
        row=np.frombuffer(f.read(2048*4),dtype=np.float32)
    return float(row@x)
