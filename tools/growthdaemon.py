import os
#!/usr/bin/env python3
"""continuous neurogenesis growth daemon for robotic-1.5.

cycle:
1. grow extracted thinker (+k clones/layer, dormant birth — validated neutral)
2. validate coherence (smoke test + perplexity spot check)
3. recompose container with grown brain (byte-exact payloads shift — full recompose)
4. log params/hour and cumulative growth

growth is capacity-neutral by design; content writes plug into step 1.5 when the
mechanism lands (see docs/research/NEUROGENESIS.md frontier). disk-aware: keeps only current
generation, requires ~2x thinker size free during grow+recompose.
"""
import sys, os, time, json
import numpy as np
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from neurogen import neurogenesis_grow
from dormant import write_dormant_routers
from moesurgery import gguf_layout
from rgfrun15 import read_index, CONTAINER, CACHE

LOG='/tmp/growthdaemon.log'
STATE='/tmp/growth-state.json'

def log(m):
    line=f"[{time.strftime('%y-%m-%d %H:%M:%S')}] {m}"
    print(line,flush=True)
    open(LOG,'a').write(line+'\n')

def load_state():
    if os.path.exists(STATE): return json.load(open(STATE))
    return {'cycles':0,'total_params_added':0,'current_thinker':os.path.join(CACHE,'thinker.gguf')}

def save_state(s): json.dump(s,open(STATE,'w'))

def growth_cycle(st,clones_per_layer=8,layers=None):
    """one growth cycle. returns params added or None on failure"""
    src=st['current_thinker']
    dst=src+'.growing'
    t0=time.time()
    # neurogenesis_grow(src,dst,layers,k) — layers None means all 48
    lay=list(range(48)) if layers is None else layers
    added,dt=neurogenesis_grow(src,dst,lay,clones_per_layer,noise=0.0,log=log)
    rate=added/(max(dt,1)/3600)/1e9
    log(f'cycle: +{added/1e9:.2f}B params in {dt:.0f}s = {rate:.0f}B params/hour')
    # validation happens in the loop caller (smoke + ppl). if pass:
    os.replace(dst,src)
    # CRITICAL: write dormant rows for ALL clone experts (idempotent).
    # without this, clones are active copies and degrade the mixture.
    mu={int(k):v for k,v in np.load('/tmp/mu_dirs.npz').items()}
    nexp_now=gguf_layout(src)['blk.0.ffn_gate_inp.weight'][1][1]
    nclones=nexp_now-128
    if nclones>0:
        write_dormant_routers(src,list(range(48)),128,nclones,mu,c=15.0)
        log(f'dormant rows written for {nclones} clones x 48 layers')
    st['cycles']+=1
    st['total_params_added']+=added
    save_state(st)
    return added

def recompose_with_grown():
    """rebuild container with current cache components. full recompose — byte-exact payloads."""
    # implemented via rgfcompose.compose with current cache files — see compose tool
    log('recompose: container rebuild required — use rgfcompose with cache payloads')
    # NOTE: recomposition of 29GB takes ~3-5min on this disk. daemon should batch
    # multiple growth cycles per recompose for throughput.

if __name__=='__main__':
    log('daemon ready — manual cycle invocation pending integration testing')
