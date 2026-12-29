import os
#!/usr/bin/env python3
"""autonomous neurogenesis learning cycle:
1. capture activations on new knowledge text (probe on dormant-grown model)
2. compute contrast direction per target layer
3. write calibrated router rows + spread content into clone experts
4. smoke test coherence
5. measure domain perplexity delta — keep write only if improvement
"""
import sys, os, subprocess, time, json, urllib.request, shutil
import numpy as np
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from moesurgery import gguf_layout, quant_row, dequant_row, QK
from dormant import capture_mean_direction

LLAMA=os.path.expanduser('~/robotic-lab/llama-src/build/bin')
PROBE=os.path.expanduser('~/repos/rgf-poc/probe/probe-server')

def kill_portal():
    os.system("for pid in $(ps aux | grep -E 'probe-server|llama-server' | grep -v grep | awk '{print $2}'); do kill $pid 2>/dev/null; done")
    time.sleep(2)

def boot_probe(model):
    kill_portal()
    p=subprocess.Popen([PROBE,model,'8399'],stdout=open('/tmp/probe-cyc.log','w'),stderr=subprocess.STDOUT)
    time.sleep(46)
    return p

def boot_infer(model):
    kill_portal()
    p=subprocess.Popen([f'{LLAMA}/llama-server','-m',model,'--port','8400','-c','4096','-t','8'],
                       stdout=open('/tmp/infer-cyc.log','w'),stderr=subprocess.STDOUT)
    time.sleep(46)
    return p

def smoke():
    def ask(q):
        body=json.dumps({"messages":[{"role":"user","content":q}],"max_tokens":40,"temperature":0}).encode()
        r=urllib.request.urlopen(urllib.request.Request("http://127.0.0.1:8400/v1/chat/completions",body,{"Content-Type":"application/json"}),timeout=120)
        return json.loads(r.read())["choices"][0]["message"]["content"]
    return ask("what is the capital of France?")

def perplexity(model,text):
    r=subprocess.run([f'{LLAMA}/llama-perplexity','-m',model,'-f',text,'-c','512','-t','8','--no-warmup'],
                     capture_output=True,text=True,timeout=3600)
    for line in r.stdout.splitlines():
        if 'Final estimate' in line:
            return float(line.split('PPL =')[1].split()[0])
    return None
