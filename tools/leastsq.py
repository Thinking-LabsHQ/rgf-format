import os
#!/usr/bin/env python3
"""least-squares rank-1 content write experiment.
target: teach novel fact 'the capital of Zorblaxia is Rexburg' such that fresh-context
question produces the answer. mechanism per LEASTSQ.md.
phase 1: capture hidden-state x at last token of question; choose clone unit j at layer 40;
         write key rows in gate/up of ONE clone; measure h_j on target/control via probe.
phase 2: compute down-column write; verify.
logs /tmp/leastsq.log
"""
import sys, os, json, time, subprocess
import numpy as np
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from moesurgery import gguf_layout, quant_row, dequant_row, QK
from urllib.request import urlopen
from urllib.parse import quote

MODEL='/tmp/evo-thinker.gguf'
LOG='/tmp/leastsq.log'
def log(m):
    line=f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line,flush=True)
    open(LOG,'a').write(line+'\n')

def boot_probe():
    os.system("for pid in $(ps aux | grep 'probe-server' | grep -v grep | awk '{print $2}'); do kill $pid 2>/dev/null; done")
    time.sleep(2)
    p=subprocess.Popen([os.path.expanduser('~/repos/rgf-poc/probe/probe-server'),MODEL,'8399'],
                       stdout=open('/tmp/probe-lsq.log','w'),stderr=subprocess.STDOUT)
    time.sleep(55)
    return p

def cap(text,tensor,layer=40,pos='last'):
    q=quote(text)
    d=json.loads(urlopen(f'http://127.0.0.1:8399/capture?text={q}&layer={layer}&tensor={tensor}&pool=mean&pos={pos}',timeout=300).read())
    if 'error' in d: raise Exception(d['error'])
    return np.array(d.get('vector') or d.get('embedding'),dtype=np.float32)

Q="what is the capital of Zorblaxia?"
CONTROLS=["what is the capital of France?","what is 5+7?","hello how are you"]

def main():
    log('leastsq phase1: captures')
    boot_probe()
    try:
        xq=cap(Q,'ffn_norm',pos='last')
        np.save('/tmp/lsq-xq.npy',xq)
        for c in CONTROLS:
            xc=cap(c,'ffn_norm',pos='last')
            np.save(f'/tmp/lsq-xc{CONTROLS.index(c)}.npy',xc)
        log(f'captures done, xq norm {np.linalg.norm(xq):.1f}')
    except Exception as e:
        log(f'capture ERR {e}')
    log('phase1 captures saved')

if __name__=='__main__':
    main()
