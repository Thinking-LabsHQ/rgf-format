import os
#!/usr/bin/env python3
"""H1 experiment: natural expert amplification.
step1: discover router logits tensor name via /graphnames
step2: capture router logits on domain vs control per-position
step3: rank experts by domain selectivity
step4: rewrite clone weights = copies of top-8 domain experts; router rows biased to domain
step5: measure domain/control perplexity vs dormant reference (1.7582 / 32.88)
"""
import sys, json, subprocess, time, os
import numpy as np
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
from urllib.request import urlopen
from urllib.parse import quote

def cap(text,layer,tensor,pos='mean'):
    q=quote(text)
    d=json.loads(urlopen(f'http://127.0.0.1:8399/capture?text={q}&layer={layer}&tensor={tensor}&pool=mean&pos={pos}',timeout=300).read())
    return d

def graphnames():
    return json.loads(urlopen('http://127.0.0.1:8399/graphnames',timeout=60).read())
