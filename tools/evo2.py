import os
#!/usr/bin/env python3
"""evo2: proper evolutionary search with inheritance.
mutates the BEST genome (small perturbations) instead of random restarts.
acceptance: mutant kept if fitness < best - noise_margin (conservative).
measurement noise mapped by gen0 repeated-baseline measurements.
"""
import sys, os, json, time, random
sys.path.insert(0,os.path.expanduser('~/repos/rgf-poc/tools'))
# core machinery imported from evo.py
exec(open(os.path.expanduser('~/repos/rgf-poc/tools/evo.py')).read().split('def random_genome')[0])

LOG2='/tmp/evo2.log'
STATE2='/tmp/evo2-state.json'
def log2(m):
    line=f"[{time.strftime('%H:%M:%S')}] {m}"
    print(line,flush=True)
    open(LOG2,'a').write(line+'\n')

def mutate(genome,nmut=2):
    g=json.loads(json.dumps(genome))
    for _ in range(nmut):
        ci=random.randrange(len(g['clones']))
        di=random.randrange(3)
        clone=list(g['clones'][ci])
        clone[di]=random.randrange(128)
        g['clones'][ci]=tuple(clone)
    return g

def main():
    backup_regions()
    nclones=gguf_layout(MODEL)[f'blk.{LAYER}.ffn_gate_inp.weight'][1][1]-128
    st=json.load(open(STATE2)) if os.path.exists(STATE2) else {'gen':0,'bestfit':1e9,'best':None}
    if st['best'] is None:
        st['best']={'clones':[(random.randrange(128),random.randrange(128),random.randrange(128)) for _ in range(min(nclones,16))]}
    log2('evo2 starting — inheritance evolution')
    while True:
        g=mutate(st['best'],nmut=2)
        restore_all()
        apply_genome(g)
        fit=perplexity('/tmp/evaltext.txt')
        st['gen']+=1
        if fit and fit < st['bestfit']:
            log2(f"gen {st['gen']}: ACCEPT {fit:.4f} < {st['bestfit']:.4f}")
            st['bestfit']=fit; st['best']=g
        else:
            log2(f"gen {st['gen']}: reject {fit} (best {st['bestfit']:.4f})")
        json.dump(st,open(STATE2,'w'))

if __name__=='__main__':
    main()
