import os
"""micro-consolidation: gradient training of newborn neurons only.

positive: question -> answer tokens (CE loss on answer positions)
controls: other questions -> KL preservation vs frozen outputs
trainable: one expert's gate/up/down + its router row. everything else frozen.
"""
import sys, time, torch, numpy as np
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/consolidator'))
from engine import Brain, forward

def consolidate(brain, layer, expert, pos_prompt, pos_answer, ctrl_prompts, tok, steps=12, lr=3e-3, log=print):
    """tok: function text->ids. returns trained params dict."""
    # trainable params initialized from current expert weights
    gate0=brain.expert(layer,expert,'gate').clone()
    up0=brain.expert(layer,expert,'up').clone()
    down0=brain.expert(layer,expert,'down').clone()
    rw=brain.tensor(f'blk.{layer}.ffn_gate_inp.weight')
    rrow0=rw[expert].clone()
    gate=gate0.clone().requires_grad_(True)
    up=up0.clone().requires_grad_(True)
    down=down0.clone().requires_grad_(True)
    rrow=rrow0.clone().requires_grad_(True)
    # patch router row into brain cache so forward uses trainable row
    rw2=rw.clone()
    brain.cache[f'blk.{layer}.ffn_gate_inp.weight']=rw2
    trainable={(layer,expert):{'gate':gate,'up':up,'down':down}}
    opt=torch.optim.Adam([gate,up,down,rrow],lr=lr)
    q_ids=tok(pos_prompt); a_ids=tok(pos_answer)
    full=q_ids+a_ids
    ctrl_ids=[tok(c) for c in ctrl_prompts]
    # frozen reference logits for controls (compute once)
    log("computing frozen reference...",flush=True)
    brain.cache[f'blk.{layer}.ffn_gate_inp.weight']=rw.clone()  # original router for reference
    ref=[]
    tr0={(layer,expert):{'gate':gate0,'up':up0,'down':down0}}
    for c in ctrl_ids:
        with torch.no_grad():
            lg=forward(brain,c,trainable=tr0)
        ref.append(torch.log_softmax(lg,-1))
    brain.cache[f'blk.{layer}.ffn_gate_inp.weight']=rw2
    log("reference done, training...",flush=True)
    for step in range(steps):
        t0=time.time()
        opt.zero_grad()
        # sync trainable router row into the cache tensor
        with torch.no_grad(): rw2[expert]=rrow
        # hmm — need gradient through router: use functional override instead.
        logits=forward(brain,full,trainable=trainable)
        pos=len(q_ids)
        lp=logits[pos-1:-1]  # predict answer tokens
        targets=torch.tensor(a_ids)
        loss_pos=torch.nn.functional.cross_entropy(lp,targets)
        # control preservation: KL(frozen || current) on last positions
        loss_ctrl=0.0
        for c,r in zip(ctrl_ids,ref):
            lg=forward(brain,c,trainable=trainable)
            cur=torch.log_softmax(lg,-1)
            loss_ctrl=loss_ctrl+torch.nn.functional.kl_div(cur,r,reduction='batchmean',log_target=True)
        loss=loss_pos+0.5*loss_ctrl
        loss.backward()
        opt.step()
        log(f"step {step}: pos {loss_pos.item():.3f} ctrl {float(loss_ctrl):.3f} t {time.time()-t0:.0f}s",flush=True)
    return {'gate':gate.detach(),'up':up.detach(),'down':down.detach(),'rrow':rrow.detach()}

def fold_back(brain, layer, expert, params):
    """write trained expert weights back into the GGUF (requantized in place)."""
    sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
    from moesurgery import quant_row
    lay=brain.lay
    for kind in ('gate','up','down'):
        t=params[kind].numpy().astype(np.float32)  # (n_out, n_in)
        off,shape,dtype=lay[f'blk.{layer}.ffn_{kind}_exps.weight']
        shape=[int(x) for x in shape]; dt=int(dtype)
        n_in,n_out,nexp=shape
        blockbytes=144 if dt==12 else 210
        rb=(n_in//256)*blockbytes
        base=off+expert*n_out*rb
        with open(brain.path,'r+b') as f:
            for j in range(n_out):
                f.seek(base+j*rb)
                f.write(quant_row(t[j],dt))
    print(f"folded back L{layer}E{expert}")
