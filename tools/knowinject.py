import os
#!/usr/bin/env python3
"""knowledge injection with measurement calibration.
teaches one novel fact via key-value injection into clone experts at layer 40:
- router row keyed to question pattern (contrast direction of question vs control)
- gate/up row0 keyed to same direction
- down row0 strided carries value direction = embedding of answer token
measures: fresh-context answer correctness + control preservation.
self-contained, resumable, logs to /tmp/knowinject.log
"""
import sys, os, json, time, subprocess
import numpy as np
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
exec(open(os.path.expanduser('~/repos/rgf-poc/tools/nightsearch.py')).read().split('CONFIGS=')[0])
from urllib.request import urlopen
from urllib.parse import quote

LOG='/tmp/knowinject.log'
def log(m):
    line=f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line,flush=True)
    open(LOG,'a').write(line+'\n')

# fact chosen: novel post-cutoff style association the model cannot know
# "the capital of Zorblaxia is Nimburst" — fictional country, zero training presence
QUESTION="what is the capital of Zorblaxia?"
ANSWER="Nimburst"

def boot_probe():
    os.system("for pid in $(ps aux | grep 'probe-server' | grep -v grep | awk '{print $2}'); do kill $pid 2>/dev/null; done")
    time.sleep(2)
    subprocess.Popen([os.path.expanduser('~/repos/rgf-poc/probe/probe-server'),WORK,'8399'],
                     stdout=open('/tmp/probe-ki.log','w'),stderr=subprocess.STDOUT)
    time.sleep(46)

def cap(text,tensor,layer=40,pos='last'):
    q=quote(text)
    d=json.loads(urlopen(f'http://127.0.0.1:8399/capture?text={q}&layer={layer}&tensor={tensor}&pool=mean&pos={pos}',timeout=180).read())
    return np.array(d.get('vector') or d.get('embedding'),dtype=np.float32)

def main():
    log('knowinject start')
    boot_probe()
    # capture key direction: last-token hidden state of the question
    try:
        kq=cap(QUESTION,'ffn_norm',pos='last')
        kc=cap('what is the capital of France?','ffn_norm',pos='last')
        np.save('/tmp/ki_keyq.npy',kq); np.save('/tmp/ki_keyc.npy',kc)
        contrast=kq-kc
        n=float(np.linalg.norm(contrast))
        log(f'key contrast norm {n:.2f} — separation measurable')
        np.save('/tmp/ki_contrast.npy',contrast/n if n>0 else contrast)
    except Exception as e:
        log(f'capture ERR {e}')
    os.system("for pid in $(ps aux | grep 'probe-server' | grep -v grep | awk '{print $2}'); do kill $pid 2>/dev/null; done")
    log('captures saved — write phase next')

if __name__=='__main__':
    main()
