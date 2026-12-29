import os
"""hebbian content writer — differentiates clone experts toward domain statistics.
capture mean activations on domain text at target layers, write directions into
the cloned expert slots (indices >= base_nexp)."""
import sys, numpy as np, json, urllib.request
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from moesurgery import gguf_layout, quant_row, dequant_row, QK

PROBE='http://127.0.0.1:8399'

def cap_mean(text,layer,tensor):
    q=urllib.request.quote(text)
    d=json.loads(urllib.request.urlopen(f'{PROBE}/capture?text={q}&layer={layer}&tensor={tensor}&pool=mean',timeout=180).read())
    if 'error' in d: raise Exception(d['error'])
    return np.array(d.get('vector') or d.get('embedding'),dtype=np.float32)

def hebbian_write(model,layers,domain_stats,base_nexp,nclones,gain_in=0.3,gain_out=2.0):
    """write domain directions into clone experts [base_nexp, base_nexp+nclones) per layer.
    domain_stats: {layer: (mu_in, mu_out)} unit-normalized inside."""
    lay=gguf_layout(model)
    drb=(768//QK)*210; grb=(2048//QK)*144
    SB=210
    with open(model,'r+b') as f:
        for L in layers:
            mu_in,mu_out=domain_stats[L]
            mu_in=mu_in/np.linalg.norm(mu_in)
            mu_out=mu_out/np.linalg.norm(mu_out)
            goff,_,_=lay[f'blk.{L}.ffn_gate_exps.weight']
            uoff,_,_=lay[f'blk.{L}.ffn_up_exps.weight']
            doff,_,_=lay[f'blk.{L}.ffn_down_exps.weight']
            for e in range(base_nexp,base_nexp+nclones):
                # clone slots: add direction to existing cloned row0? write row0 only —
                # the clone's other rows are copies of source expert. row0 keyed addition
                # makes the clone respond to domain inputs preferentially.
                for base_off,rb in ((goff,grb),(uoff,grb)):
                    pos=base_off+(e*768+0)*rb
                    f.seek(pos)
                    orig=dequant_row(np.frombuffer(f.read(rb),dtype=np.uint8).copy(),2048,12)
                    newrow=orig+mu_in*gain_in
                    f.seek(pos); f.write(quant_row(newrow,12))
                # down row h=0 strided: add mu_out direction scaled
                ebase=doff+e*2048*SB
                for j in range(2048):
                    pos=ebase+j*SB
                    f.seek(pos); blk=np.frombuffer(f.read(SB),dtype=np.uint8).copy()
                    dq=dequant_row(blk,256,14)
                    dq[0]+=mu_out[j]*gain_out*0.05
                    f.seek(pos); f.write(quant_row(dq,14))
            print(f'L{L} hebbian written on {nclones} clones',flush=True)
