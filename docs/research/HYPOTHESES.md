# content-write hypotheses ranked (Dec 28)

## H1 — natural expert amplification (STRONGEST, untested, cheap)
theory: within the 128 base experts, some already specialize in domain computation.
if clones copy the TOP-domain experts (not round-robin) AND their router rows are
biased toward domain inputs (validated coherent in v3), then domain inputs route more
mixture share to domain-appropriate computation. perplexity should drop. no foreign
directions needed — uses the model's own structure.
implementation: capture router logits per-position on domain vs control text
(ffn_gate_inp output tensor), histogram top-8 selections per expert, rank experts by
domain-selectivity. rewrite clone weights = copies of top-k experts. router rows =
additive domain bias (v3 calibration).
cost: probe-server needs router-logits capture endpoint (~30 lines). measurement loop
already built. HIGHEST PRIORITY after nightsearch sweep.

## H2 — position-aware directions
mean-pooled directions discard positional structure. capture last-position or
position-resolved statistics, derive contrast per-position-class. probe already
supports pos=last. secondary to H1 because write derivation theory still missing.

## H3 — knowledge-token injection for capability absorption
memory-era value injection demonstrably steered generation (fired tokens on cue).
discarded for precision-critical facts, but capability absorption may tolerate loose
injection. unexplored calibration space.

## negative results (do not retry)
- down-row injection with uncontrolled hidden units: destroys at any gain
- keyed silu amplification: quadratic explosion per-position, ungainable
- spread contrast write gain 0.03: coherent but neutral-noise (domain +2.5% worse)
- uncalibrated awakening magnitudes: catastrophic (PPL 147k)
