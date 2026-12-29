import os
"""dormant-birth neurogenesis: clones born with suppressed routing.
router clone row = -c * mean_input_direction: strongly negative logits on typical
inputs, clones never selected, grown model functionally identical to base.
content writes later raise routing selectively. zero degradation by construction."""
import sys, numpy as np, json, urllib.request
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from moesurgery import gguf_layout

def capture_mean_direction(probe,layer,texts):
    """mean input direction across sample texts at ffn_norm-layer."""
    acc=None
    for t in texts:
        q=urllib.request.quote(t)
        d=json.loads(urllib.request.urlopen(f'{probe}/capture?text={q}&layer={layer}',timeout=120).read())
        v=np.array(d.get('vector') or d.get('embedding'),dtype=np.float32)
        acc=v if acc is None else acc+v
    mu=acc/len(texts)
    return mu/np.linalg.norm(mu)

def write_dormant_routers(model,layers,base_nexp,nclones,mu_dirs,c=15.0):
    lay=gguf_layout(model)
    with open(model,'r+b') as f:
        for L in layers:
            roff,_,_=lay[f'blk.{L}.ffn_gate_inp.weight']
            mu=mu_dirs[L]
            row=(-c*mu).astype(np.float32)
            for e in range(base_nexp,base_nexp+nclones):
                f.seek(roff+e*2048*4)
                f.write(row.tobytes())
            print(f'L{L}: {nclones} dormant routers written',flush=True)
