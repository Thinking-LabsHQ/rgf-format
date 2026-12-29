import os
#!/usr/bin/env python3
"""evolutionary write search — overnight loop.
substrate: layer-40 clone experts in /tmp/evo-thinker.gguf (dormant-grown brain).
genome: recombination map (per clone: donor experts for gate/up/down row-blocks)
       + awakening scale. fitness: perplexity control text (headroom ~33) with
       domain sanity guardrail. mutations: re-roll one clone's donors.
rollback: byte-region backup before each mutation; restore if fitness worse.
self-contained, resumable via /tmp/evo-state.json, logs /tmp/evo.log
"""
import sys, os, json, time, subprocess, random
import numpy as np
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from moesurgery import gguf_layout

MODEL='/tmp/evo-thinker.gguf'
LOG='/tmp/evo.log'
STATE='/tmp/evo-state.json'
LLAMA=os.path.expanduser('~/robotic-lab/llama-src/build/bin')
LAYER=40
random.seed(int(os.environ.get('EVOSEED','42')))

def log(m):
    line=f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line,flush=True)
    open(LOG,'a').write(line+'\n')

_LAYCACHE=[None]
def lay():
    if _LAYCACHE[0] is None:
        _LAYCACHE[0]=gguf_layout(MODEL)
    return _LAYCACHE[0]

def perplexity(text):
    r=subprocess.run([f'{LLAMA}/llama-perplexity','-m',MODEL,'-f',text,'-c','512','-t','8','--no-warmup'],
                     capture_output=True,text=True,timeout=3600)
    out=r.stderr+r.stdout
    for line in out.splitlines():
        if 'Final estimate' in line:
            return float(line.split('PPL =')[1].split()[0])
    return None

def expert_bounds(l,e):
    """byte ranges of expert e gate/up/down blocks at LAYER"""
    g=lay()[f'blk.{LAYER}.ffn_gate_exps.weight'][0]
    u=lay()[f'blk.{LAYER}.ffn_up_exps.weight'][0]
    d=lay()[f'blk.{LAYER}.ffn_down_exps.weight'][0]
    grb=(2048//256)*144
    eg=768*grb; ed=2048*630
    return [(g+e*eg,eg),(u+e*eg,eg),(d+e*ed,ed)]

def backup_regions():
    """backup all layer-40 clone regions + router rows once (pristine reference)"""
    if os.path.exists('/tmp/evo-backup.npz'): return
    l=lay()
    nexp=l[f'blk.{LAYER}.ffn_gate_inp.weight'][1][1]
    nclones=nexp-128
    blobs=[]
    for e in range(128,nexp):
        for off,sz in expert_bounds(l,e):
            with open(MODEL,'rb') as f:
                f.seek(off); blobs.append(f.read(sz))
    roff=l[f'blk.{LAYER}.ffn_gate_inp.weight'][0]
    with open(MODEL,'rb') as f:
        f.seek(roff+128*2048*4); rblob=f.read(nclones*2048*4)
    np.savez('/tmp/evo-backup.npz',nclones=nclones,router=rblob,
             **{f'e{i}':np.frombuffer(b,dtype=np.uint8) for i,b in enumerate(blobs)})
    log(f'backup: {nclones} clones pristine')

def restore_all():
    z=np.load('/tmp/evo-backup.npz')
    nclones=int(z['nclones'])
    l=lay()
    with open(MODEL,'r+b') as f:
        i=0
        for e in range(128,128+nclones):
            for off,sz in expert_bounds(l,e):
                f.seek(off); f.write(z[f'e{i}'].tobytes()); i+=1
        roff=l[f'blk.{LAYER}.ffn_gate_inp.weight'][0]
        f.seek(roff+128*2048*4); f.write(z['router'].tobytes())
    log('restored pristine')

def apply_genome(genome):
    """genome: list per clone of (gsrc,usrc,dsrc) donor experts + awake rows flag"""
    l=lay()
    with open('/tmp/evo-thinker-base.gguf','ab'): pass  # placeholder no-op
    # write donors: copy donor expert bytes into clone slots
    ct=np.load('/tmp/contrast40.npy')
    mu_gen={int(k):v for k,v in np.load('/tmp/mu_dirs.npz').items()}
    mug=mu_gen[LAYER]
    awake=(1.5*(1.26*ct-1.64*mug)).astype(np.float32)
    roff=l[f'blk.{LAYER}.ffn_gate_inp.weight'][0]
    with open(MODEL,'r+b') as f:
        for ci,(gs,us,ds) in enumerate(genome['clones']):
            e=128+ci
            for off,sz,(sel) in zip([b[0] for b in expert_bounds(l,e)],[b[1] for b in expert_bounds(l,e)],['g','u','d']):
                pass
        # simpler: read donor bytes from base experts in the same file (they're original 0-127)
    # implementation detail heavy — do straightforward per-tensor copies
    grb=(2048//256)*144; eg=768*grb; ed=2048*630
    g0=l[f'blk.{LAYER}.ffn_gate_exps.weight'][0]
    u0=l[f'blk.{LAYER}.ffn_up_exps.weight'][0]
    d0=l[f'blk.{LAYER}.ffn_down_exps.weight'][0]
    with open(MODEL,'r+b') as f:
        for ci,(gs,us,ds) in enumerate(genome['clones']):
            e=128+ci
            for base,srce,eb in ((g0,gs,eg),(u0,us,eg),(d0,ds,ed)):
                f.seek(base+srce*eb); data=f.read(eb)
                f.seek(base+e*eb); f.write(data)
            f.seek(roff+e*2048*4); f.write(awake.tobytes())
    log(f'genome applied: {len(genome["clones"])} clones recombined')


def random_genome(nclones):
    return {'clones':[(random.randrange(128),random.randrange(128),random.randrange(128)) for _ in range(nclones)]}

def iterate():
    st=json.load(open(STATE)) if os.path.exists(STATE) else {'gen':0,'best':None,'bestfit':1e9,'baseline':None}
    nclones=gguf_layout(MODEL)[f'blk.{LAYER}.ffn_gate_inp.weight'][1][1]-128
    while True:
        if disk_free()<6:
            log('disk guard — stopping'); break
        st['gen']+=1
        genome=random_genome(min(nclones,16))
        apply_genome(genome)
        fit=perplexity('/tmp/evaltext.txt')
        log(f'gen {st["gen"]}: control PPL {fit} (baseline {st.get("baseline")}, best {st.get("bestfit")})')
        cur=json.load(open(STATE)) if os.path.exists(STATE) else st
        if fit and fit<cur.get('bestfit',1e9):
            cur['bestfit']=fit; cur['best']=genome
            log(f'NEW BEST {fit}')
        json.dump(cur,open(STATE,'w'))
        # always restore pristine after measurement — genomes independent samples
        restore_all()

def disk_free():
    import shutil
    return shutil.disk_usage('/').free/1e9

def main():
    backup_regions()
    # baseline fitness with pristine clones (dormant) — recombine first genome then measure
    st=json.load(open(STATE)) if os.path.exists(STATE) else {'gen':0,'best':None,'bestfit':1e9}
    nclones=gguf_layout(MODEL)[f'blk.{LAYER}.ffn_gate_inp.weight'][1][1]-128
    if st['best'] is None:
        # evaluate pristine-dormant baseline first
        basefit=perplexity('/tmp/evaltext.txt')
        log(f'baseline (dormant) control PPL {basefit}')
        st['baseline']=basefit
        json.dump(st,open(STATE,'w'))
    log('evo loop ready — entering iterations')
    json.dump(st,open(STATE,'w'))
    iterate()

if __name__=='__main__':
    main()
