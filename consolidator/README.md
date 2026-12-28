# Consolidator — gradient micro-consolidation engine

The consolidation motor of the RGF architecture. Newborn neurons (neurogenesis)
are born dormant and pass through here before awakening: gradient training
restricted to the new neuron's weights only, with preservation loss on controls,
in the exact deployment regime (sharp router written first).

## Validated (2025-12-28)

- torch autograd forward over the quantized GGUF directly, no external runtime:
  cos-sim vs llama.cpp hidden states 0.9999 (layer 0) -> 0.9897 (layer 47).
- first gradient-consolidated fact: "who won the 2025 ballon d'or?" ->
  "The 2025 Ballon d'Or was won by Ousmane Dembele." (post-cutoff knowledge,
  learned in a newborn neuron, zero conventional training).
- training in deployment regime: pos loss 7.3 -> 0.001 over 15 steps.

## Lessons encoded here

- regime consistency: sharp router must be written BEFORE training, so the
  gradient learns at the mixture weight the neuron will live with.
- dormant newborns receive zero gradient: force_expert selection during training.
- preservation loss must cover generation-position states: controls include
  completions, not just prompts.
- memory discipline: evict per-layer expert cache or OOM (31GB machine).
- gtokenizer: exact local BPE, no server dependency.

## Files

- engine.py — forward pass over GGUF with trainable expert override
- consolidate.py — training loop + fold_back requantization
- gtokenizer.py — local BPE tokenizer from the GGUF itself
