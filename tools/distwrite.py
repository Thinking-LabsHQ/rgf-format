#!/usr/bin/env python3
"""distwrite: distributed fact writing — native-style redundancy.
Instead of one hidden unit per chain step at high gain, write N units per step,
each with a DIFFERENT key variant (diverse contrast samples around the same semantic
state) at gain/N. Resilience: downstream state shifts or interference may break some
units, but the ensemble survives — like natural knowledge, which lives redundantly
in many neurons rather than in one fragile cell.
v1: key diversity via leave-one-out contrast sets + small random rotations of the
target state within the discriminating hyperplane.
"""
import sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from factwrite import make_key, write_unit, token_id, outrow

def write_unit_ensemble(model, lay, layer, expert, units, target, contrast_sets, tok, gain, rng_seed=0):
    """write len(units) units, each keyed on target vs a different contrast subset,
    gain split across units. all inject the same token direction."""
    row = outrow(model, lay, tok)
    rng = np.random.default_rng(rng_seed)
    n = len(units)
    for i, u in enumerate(units):
        ctrls = contrast_sets[i % len(contrast_sets)]
        key, h, pa, pc = make_key(target, ctrls)
        # small random rotation: decorrelate keys so a single state-shift doesn't kill all
        noise = rng.standard_normal(len(key)).astype(np.float32)
        noise = noise - float(noise @ (key/np.linalg.norm(key))) * (key/np.linalg.norm(key))
        key2 = key + 0.08 * noise.astype(np.float32) * np.linalg.norm(key)
        per_gain = gain / n
        val = (per_gain / h) * row
        write_unit(model, lay, layer, expert, u, key2.astype(np.float32), val)
    print(f"ensemble: {n} units x gain{gain/n:.1f} for token {tok}")
