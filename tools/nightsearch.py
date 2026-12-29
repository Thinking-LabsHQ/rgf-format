import os
#!/usr/bin/env python3
"""overnight automated neurogenesis content search.
iterates write configurations, measures domain/control perplexity, logs everything.
state persisted in /tmp/nightsearch-state.json — resumable.
"""
import sys, os, json, time, subprocess, shutil
import numpy as np
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from moesurgery import gguf_layout, quant_row, dequant_row, QK

STATE='/tmp/nightsearch-state.json'
LOG='/tmp/nightsearch.log'
BASE='/tmp/thinker-g4pure.gguf'   # dormant-grown reference, never mutated
WORK='/tmp/thinker-g5awake.gguf'  # experiment file
LLAMA=os.path.expanduser('~/robotic-lab/llama-src/build/bin')

def log(msg):
    line=f"[{time.strftime('%H:%M:%S')}] {msg}"
    print(line,flush=True)
    with open(LOG,'a') as f: f.write(line+'\n')

def load_state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    return {'done':[],'results':{}}

def save_state(s):
    json.dump(s,open(STATE,'w'))

def restore_clone_regions(layers=(40,)):
    """reset WORK clone bytes to dormant state from BASE"""
    lay=gguf_layout(WORK)
    grb=(2048//QK)*144; SB=210
    eg=768*grb; ed=2048*SB
    with open(BASE,'rb') as src, open(WORK,'r+b') as dst:
        for L in layers:
            for tname,eb in (('ffn_gate_exps.weight',eg),('ffn_up_exps.weight',eg),('ffn_down_exps.weight',ed),('ffn_gate_inp.weight',None)):
                if tname=='ffn_gate_inp.weight':
                    off=lay[f'blk.{L}.{tname}'][0]
                    pos=off+128*2048*4
                    src.seek(pos); data=src.read(32*2048*4)
                    dst.seek(pos); dst.write(data)
                    continue
                off=lay[f'blk.{L}.{tname}'][0]
                pos=off+128*eb; nb=32*eb; remain=nb; o=0
                while remain>0:
                    ch=min(1<<26,remain)
                    src.seek(pos+o); data=src.read(ch)
                    dst.seek(pos+o); dst.write(data)
                    o+=ch; remain-=ch

def write_config(cfg):
    """apply one configuration to WORK. cfg keys:
    layers, mechanism(spread|keyed), direction(contrast|delta), gain, targets(gate,up,both),
    router(awake|dormant)
    """
    lay=gguf_layout(WORK)
    grb=(2048//QK)*144; SB=210
    ct=np.load('/tmp/contrast40.npy'); ctn=ct/np.linalg.norm(ct)
    delta=np.load('/tmp/transdelta40.npy'); dn=delta/np.linalg.norm(delta)
    mu_gen={int(k):v for k,v in np.load('/tmp/mu_dirs.npz').items()}
    direction = ctn if cfg['direction']=='contrast' else dn
    with open(WORK,'r+b') as f:
        for L in cfg['layers']:
            if cfg.get('router')=='awake' and L==40:
                roff=lay[f'blk.{L}.ffn_gate_inp.weight'][0]
                row=(1.26*ct-1.64*mu_gen[40]).astype(np.float32)
                for e in range(128,160):
                    f.seek(roff+e*2048*4); f.write(row.tobytes())
            for tname in ('ffn_gate_exps.weight','ffn_up_exps.weight'):
                if cfg['targets']=='gate' and 'up' in tname: continue
                if cfg['targets']=='up' and 'up' not in tname and 'gate_exps' not in tname: pass
                off=lay[f'blk.{L}.{tname}'][0]
                for e in range(128,160):
                    for j in range(768):
                        pos=off+(e*768+j)*grb
                        f.seek(pos); blk=np.frombuffer(f.read(grb),dtype=np.uint8).copy()
                        dq=dequant_row(blk,2048,12)
                        dq+=direction*cfg['gain']
                        f.seek(pos); f.write(quant_row(dq,12))

def perplexity(model,text):
    r=subprocess.run([f'{LLAMA}/llama-perplexity','-m',model,'-f',text,'-c','512','-t','8','--no-warmup'],
                     capture_output=True,text=True,timeout=3600)
    out=r.stderr+r.stdout
    for line in out.splitlines():
        if 'Final estimate' in line:
            return float(line.split('PPL =')[1].split()[0])
    return None

CONFIGS=[
    dict(id='spr005-contrast-gateup-L40',layers=[40],direction='contrast',gain=0.005,targets='both',router='awake'),
    dict(id='spr001-contrast-gateup-L40',layers=[40],direction='contrast',gain=0.01,targets='both',router='awake'),
    dict(id='spr003-delta-gateup-L40',layers=[40],direction='delta',gain=0.03,targets='both',router='awake'),
    dict(id='spr001-delta-gateup-L40',layers=[40],direction='delta',gain=0.01,targets='both',router='awake'),
    dict(id='spr003-contrast-gate-L40',layers=[40],direction='contrast',gain=0.03,targets='gate',router='awake'),
    dict(id='spr003-contrast-up-L40',layers=[40],direction='contrast',gain=0.03,targets='up',router='awake'),
    dict(id='spr003-contrast-dormant-L40',layers=[40],direction='contrast',gain=0.03,targets='both',router='dormant'),
]

def main():
    st=load_state()
    for cfg in CONFIGS:
        if cfg['id'] in st['done']: continue
        log(f"config {cfg['id']}: restoring")
        restore_clone_regions()
        log(f"config {cfg['id']}: writing")
        write_config(cfg)
        log(f"config {cfg['id']}: measuring domain")
        dppl=perplexity(WORK,'/tmp/domain-eval.txt')
        log(f"config {cfg['id']}: domain PPL {dppl}")
        cppl=perplexity(WORK,'/tmp/evaltext.txt')
        log(f"config {cfg['id']}: control PPL {cppl}")
        st['done'].append(cfg['id'])
        st['results'][cfg['id']]={'domain':dppl,'control':cppl}
        save_state(st)
        log(f"config {cfg['id']}: DONE")
    log('ALL CONFIGS DONE — reference: dormant domain 1.7582 control 32.88')

if __name__=='__main__':
    main()
