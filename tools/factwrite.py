import os
#!/usr/bin/env python3
"""factwrite: write a retrievable fact into a clone expert via chained semantic keys.
Validated recipe (docs/research/NEUROGENESIS.md 2025-12-28b):
  unit_k: gate/up row = k*normalize(x_trigger - mean(x_contrasts)); value = (gain/h)*outrow(token).
  Chain: prompt-state unit injects a discourse opener (' The'); answer-slot unit injects the name.
Usage: python3 factwrite.py MODEL --expert 128 --unit0 0 --unit1 1 --layer 47 \
       --question "what is the capital of Zorblaxia?" --answer-prefix "The capital of Zorblaxia is" \
       --open-token ' The' --name-token ' Rex' --gain0 15 --gain1 40
Requires probe-server running on :8399 with the same model for captures.
"""
import sys, os, json, argparse, time, subprocess
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from moesurgery import gguf_layout, quant_row, dequant_row
from urllib.request import urlopen
from urllib.parse import quote

PROBE = 'http://127.0.0.1:8399'

def cap(text, layer, probe=PROBE):
    q = quote(text)
    d = json.loads(urlopen(f"{probe}/capture?text={q}&layer={layer}&tensor=ffn_norm&pos=last", timeout=300).read())
    v = d.get('vector') or d.get('embedding')
    if v is None: raise Exception(f"capture failed: {str(d)[:120]}")
    return np.array(v, dtype=np.float32)

_VOCAB = {}
def token_id(text, model=os.path.expanduser('~/robotic-lab/models/robotic15/cache/thinker.gguf')):
    if model not in _VOCAB:
        sys.path.insert(0, os.path.expanduser('~/robotic-lab/llama-src/gguf-py'))
        from gguf import GGUFReader
        r = GGUFReader(model)
        f = r.fields['tokenizer.ggml.tokens']
        idx, parts = f.data, f.parts
        _VOCAB[model] = {bytes(parts[idx[i]]): i for i in range(len(idx))}
    v = _VOCAB[model]
    b = text.replace(' ', 'Ġ').encode()
    if b in v: return v[b]
    raise KeyError(f"token not found verbatim: {text!r} (must be a single vocab token)")

def outrow(model, lay, tok):
    ooff = lay['output.weight'][0]
    rowbytes = (2048 // 256) * 210
    with open(model, 'rb') as f:
        f.seek(ooff + tok * rowbytes)
        blk = np.frombuffer(f.read(rowbytes), dtype=np.uint8).copy()
    return dequant_row(blk, 2048, 14)[:2048]

def write_unit(model, lay, layer, expert, unit, keyrow, valvec):
    SB, grb = 630, (2048 // 256) * 144
    goff = lay[f'blk.{layer}.ffn_gate_exps.weight'][0]
    uoff = lay[f'blk.{layer}.ffn_up_exps.weight'][0]
    doff = lay[f'blk.{layer}.ffn_down_exps.weight'][0]
    with open(model, 'r+b') as f:
        f.seek(goff + (expert * 768 + unit) * grb); f.write(quant_row(keyrow.astype(np.float32), 12))
        f.seek(uoff + (expert * 768 + unit) * grb); f.write(quant_row(keyrow.astype(np.float32), 12))
        ebase = doff + expert * 2048 * SB
        for j in range(2048):
            pos = ebase + j * SB
            f.seek(pos); blk = np.frombuffer(f.read(SB), dtype=np.uint8).copy()
            dq = dequant_row(blk, 256, 14)
            dq[unit] = float(valvec[j])
            f.seek(pos); f.write(quant_row(dq, 14))

def make_key(target, contrasts, z=6.0):
    d = target - np.mean(contrasts, axis=0)
    # project out the contrast subspace exactly: d_perp = d - C(CtC)^-1Ct d
    # (naive Gram-Schmidt reintroduces components on non-orthogonal contrasts)
    C = np.stack([c / (np.linalg.norm(c) + 1e-9) for c in contrasts])  # n x dim
    beta = np.linalg.lstsq(C @ C.T + 1e-6 * np.eye(len(C)), C @ d, rcond=None)[0]
    d = d - C.T @ beta
    d = d / np.linalg.norm(d)
    pa = float(d @ target)
    pc = [float(d @ x) for x in contrasts]
    k = z / pa
    h = 6.0 / (1.0 + np.exp(-6.0)) * 6.0
    return (k * d).astype(np.float32), h, pa, pc

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('model'); ap.add_argument('--expert', type=int, required=True)
    ap.add_argument('--unit0', type=int, required=True); ap.add_argument('--unit1', type=int, required=True)
    ap.add_argument('--layer', type=int, default=47)
    ap.add_argument('--question', required=True); ap.add_argument('--answer-prefix', required=True)
    ap.add_argument('--open-token', default=' The'); ap.add_argument('--name-token', required=True)
    ap.add_argument('--gain0', type=float, default=15.0); ap.add_argument('--gain1', type=float, default=40.0)
    ap.add_argument('--contrasts', nargs='*', default=[])
    a = ap.parse_args()
    lay = gguf_layout(a.model)
    # capture states
    xq = cap(a.question, a.layer)
    xa = cap(f"{a.question}\n{a.answer_prefix}", a.layer)
    ctr_q = [cap(c, a.layer) for c in a.contrasts] or [cap("what is the capital of France?", a.layer)]
    # answer-slot contrasts: other domains' answer slots + post-answer states
    ctr_a = [cap(c, a.layer) for c in a.contrasts] or []
    for c in ["what is the capital of France?", "what is the capital of Germany?", "what is 5+7?"]:
        pass
    name_tok = token_id(a.name_token, a.model)
    open_tok = token_id(a.open_token, a.model)
    # unit0: prompt state -> opener token
    key0, h0, p0, c0 = make_key(xq, ctr_q)
    v0 = (a.gain0 / h0) * outrow(a.model, lay, open_tok)
    write_unit(a.model, lay, a.layer, a.expert, a.unit0, key0, v0)
    print(f"unit{a.unit0}: opener '{a.open_token}' gain{a.gain0} proj{p0:.1f} ctrls{[round(x,1) for x in c0]}")
    # unit1: answer-slot state -> name token, contrasted incl. post-name states
    post = cap(f"{a.question}\n{a.answer_prefix}{a.name_token}", a.layer)
    ctr_a2 = ctr_a + [post] + [cap(f"{a.question}\n{a.answer_prefix} a small", a.layer)]
    key1, h1, p1, c1 = make_key(xa, ctr_a2)
    v1 = (a.gain1 / h1) * outrow(a.model, lay, name_tok)
    write_unit(a.model, lay, a.layer, a.expert, a.unit1, key1, v1)
    print(f"unit{a.unit1}: name '{a.name_token}' gain{a.gain1} proj{p1:.1f} ctrls{[round(x,1) for x in c1]}")
    # router row: awake geometry (0.15*d_question - 0.08*mu_hat) so the expert is selected for the trigger
    dq = xq - np.mean(ctr_q, axis=0); dq = dq / np.linalg.norm(dq)
    try:
        mu = {int(kk): v for kk, v in np.load('/tmp/mu_dirs.npz').items()}
        mug = mu.get(a.layer, list(mu.values())[0]); mug = mug / np.linalg.norm(mug)
    except Exception:
        mug = np.zeros_like(dq)
    rrow = (0.15 * dq - 0.08 * mug).astype(np.float32)
    roff = lay[f'blk.{a.layer}.ffn_gate_inp.weight'][0]
    with open(a.model, 'r+b') as f:
        f.seek(roff + a.expert * 2048 * 4)
        f.write(rrow.tobytes())
    print("router row written (awake)")
    print("factwrite complete")

if __name__ == '__main__':
    main()
