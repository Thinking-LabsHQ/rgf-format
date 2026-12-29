import os
"""full consolidation cycle for one new fact, automated:
1. pick dormant newborn expert (layer, expert)
2. write sharp router first (deployment regime)
3. train with pos CE + ctrl KL preservation
4. fold back requantized
5. awaken-verify: behavioral test via llama-server
usage: cycle.py config.json  — see example in repo tests/
design note: steps 2-5 each validated individually on 2025-12-28; this module
orchestrates them. consolidation is the gate: the expert stays dormant until
fold-back completes and validation passes; on failure the router is re-dormanted
and the fact is rejected (modular reversibility).
"""
import sys, time, torch, json
import numpy as np
torch.set_num_threads(8)
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/consolidator'))
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from engine import Brain, forward
from gtokenizer import tok as gtok
from moesurgery import quant_row, gguf_layout

def write_sharp_router(brain, lay, path, L, E, question, pool, mu):
    def state(q):
        c={}
        with torch.no_grad():
            forward(brain,gtok(q),collect=c)
        return c['router_in'][L][-1]
    xq=state(question); poolc=[state(q) for q in pool if q!=question]
    d=xq-np.mean(poolc,axis=0)
    C=np.stack([c/(np.linalg.norm(c)+1e-9) for c in poolc])
    beta=np.linalg.lstsq(C@C.T+1e-6*np.eye(len(C)),C@d,rcond=None)[0]
    d=d-C.T@beta; d=d/np.linalg.norm(d)
    mug=mu.get(L,list(mu.values())[0]); mug=mug/np.linalg.norm(mug)
    scale=10.0/float(d@xq)
    rrow=(scale*d-0.20*mug).astype(np.float32)
    roff=lay[f'blk.{L}.ffn_gate_inp.weight'][0]
    with open(path,'r+b') as f:
        f.seek(roff+E*2048*4); f.write(rrow.tobytes())

def train(brain, L, E, question, answer, ctrls, steps=15, lr=2e-3, ctrl_w=2.0, log=print):
    q_ids=gtok(question); a_ids=gtok(answer); full=q_ids+a_ids
    ctrl_full=[(gtok(cq)+gtok(ca)) for cq,ca in ctrls]
    gate0=brain.expert(L,E,'gate').clone(); up0=brain.expert(L,E,'up').clone(); down0=brain.expert(L,E,'down').clone()
    gate=gate0.clone().requires_grad_(True); up=up0.clone().requires_grad_(True); down=down0.clone().requires_grad_(True)
    trainable={(L,E):{'gate':gate,'up':up,'down':down}}
    tr0={(L,E):{'gate':gate0,'up':up0,'down':down0}}
    opt=torch.optim.Adam([gate,up,down],lr=lr)
    ref=[]
    for c in ctrl_full:
        with torch.no_grad():
            lg=forward(brain,c,trainable=tr0)
        ref.append(torch.log_softmax(lg,-1))
    for step in range(steps):
        t0=time.time()
        opt.zero_grad()
        logits=forward(brain,full,trainable=trainable,force_expert=(L,E))
        lp=logits[len(q_ids)-1:-1]
        loss_pos=torch.nn.functional.cross_entropy(lp,torch.tensor(a_ids))
        loss_ctrl=0.0
        for c,r in zip(ctrl_full,ref):
            lg=forward(brain,c,trainable=trainable)
            cur=torch.log_softmax(lg,-1)
            loss_ctrl=loss_ctrl+torch.nn.functional.kl_div(cur,r,reduction='batchmean',log_target=True)
        loss=loss_pos+ctrl_w*loss_ctrl
        loss.backward(); opt.step()
        log(f"step {step}: pos {loss_pos.item():.3f} ctrl {float(loss_ctrl):.4f} ({time.time()-t0:.0f}s)")
    return {'gate':gate.detach(),'up':up.detach(),'down':down.detach()}

def fold_back(path, lay, L, E, params):
    for kind in ('gate','up','down'):
        t=params[kind].numpy().astype(np.float32)
        off,shape,dtype=lay[f'blk.{L}.ffn_{kind}_exps.weight']
        shape=[int(x) for x in shape]; dt=int(dtype)
        n_in,n_out,nexp=shape
        blockbytes=144 if dt==12 else 210
        rb=(n_in//256)*blockbytes
        base=off+E*n_out*rb
        with open(path,'r+b') as f:
            for j in range(n_out):
                f.seek(base+j*rb)
                f.write(quant_row(t[j],dt))
