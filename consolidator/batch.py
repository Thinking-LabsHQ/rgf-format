import os
"""batch consolidation: N facts per run, amortized cost.

speed design (measured: single-fact step ~250s because 6 ctrl forwards+backward dominate):
- rotate ONE control per step (stochastic preservation) — same asymptotic quality,
  step cost ~90-100s instead of 250s
- K facts trained in the SAME run share the reference computation and each step
  processes all K positives + one rotating control: marginal cost per fact ~40%
- ctrl completions trimmed to 15 tokens: shorter forwards, still covers early
  generation positions where bleed concentrates
"""
import sys, time, torch
import numpy as np
torch.set_num_threads(8)
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/consolidator'))
from engine import Brain, forward
from gtokenizer import tok as gtok

def trim(ids,n=15): return ids[:n]

def batch_consolidate(brain, facts, ctrls, steps=14, lr=2e-3, ctrl_w=2.0, log=print):
    """facts: list of dicts {L,E,Q,A}. ctrls: list of (cq,ca) pairs.
    returns {E: params}. validated design from cycle-peace."""
    for F in facts:
        F['q_ids']=gtok(F['Q']); F['a_ids']=gtok(F['A'])
        F['full']=F['q_ids']+F['a_ids']
        for kind in ('gate','up','down'):
            p=brain.expert(F['L'],F['E'],kind).clone()
            F[kind+'0']=p
            F[kind]=p.clone().requires_grad_(True)
        F['trainable']={(F['L'],F['E']):{'gate':F['gate'],'up':F['up'],'down':F['down']}}
    params=[]
    for F in facts: params+=[F['gate'],F['up'],F['down']]
    opt=torch.optim.Adam(params,lr=lr)
    ctrl_full=[trim(gtok(cq)+gtok(ca)) for cq,ca in ctrls]
    log("reference passes (shared)",flush=True)
    ref=[]
    for c in ctrl_full:
        with torch.no_grad():
            lg=forward(brain,c)
        ref.append(torch.log_softmax(lg,-1))
    log(f"batch training {len(facts)} facts x {steps} steps",flush=True)
    for step in range(steps):
        t0=time.time()
        opt.zero_grad()
        loss=0.0; poss=[]
        for F in facts:
            logits=forward(brain,F['full'],trainable=F['trainable'],force_expert=(F['L'],F['E']))
            lp=logits[len(F['q_ids'])-1:-1]
            lp_loss=torch.nn.functional.cross_entropy(lp,torch.tensor(F['a_ids']))
            loss=loss+lp_loss; poss.append(lp_loss.item())
        ci=step%len(ctrl_full)
        lg=forward(brain,ctrl_full[ci],trainable=None if not facts else facts[0]['trainable'])
        # note: trainable override only affects the expert if selected; ctrl loss measures bleed
        cur=torch.log_softmax(lg,-1)
        loss_ctrl=torch.nn.functional.kl_div(cur,ref[ci],reduction='batchmean',log_target=True)
        loss=loss+ctrl_w*loss_ctrl
        loss.backward(); opt.step()
        log(f"step {step}: pos {[round(p,2) for p in poss]} ctrl {float(loss_ctrl):.4f} ({time.time()-t0:.0f}s)",flush=True)
    return {F['E']:{'gate':F['gate'].detach(),'up':F['up'].detach(),'down':F['down'].detach()} for F in facts}
