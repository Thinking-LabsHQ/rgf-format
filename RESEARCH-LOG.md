# RGF research log

## 2026-12-27 — day one: the architecture fires

### validated

- **embedded executive compiles and runs**: memory write logic as no_std rust
  -> wasm32, 2.5-3.5 KB, strict sandbox, host-api only.
- **end-to-end behavioral write**: WASM guest drove a full write into
  robotic1.gguf (qwen3-1.7b q8) through the python reference host; after
  restart the model answered "nimbus." exactly, controls (France, identity)
  clean. first memory ever written by the format itself.
- **probe server**: stock inference endpoints only expose final-layer
  embeddings - useless as write geometry. built probe-server (150 lines C++
  against llama.cpp) serving per-layer INPUT activations over http using the
  llama.cpp layer_inp api. correct probe signal unlocked everything.
- **value direction = target token embedding row**. contextual probes decode
  as garbage tokens; the lm head decodes the residual stream toward token
  directions, so the value write must aim at the token's own embedding row
  (tied embeddings). single fact "nimbus" passed only after this fix.
- **gain landscape (simplified circuit, 1 fact)**: gate/up 0.3 silent -
  0.8 selective firing - 2.0 total contamination. calibration band exists.

### failure map (multi-fact)

- single fact writes clean at gate/up 0.8, val 0.7-1.0. adding facts degrades
  all: keys overlap geometrically because sibling questions ("what is my
  cat's name" vs "what city do i live in") share most of their direction.
- loops: value re-injects after generation - the single-token direction is a
  point attractor. piece-wise decay or staged decoding needed.
- multi-token values: mean-pooling token pieces produces fragments
  ("montevideo" -> "mont"+"video" pieces looping as "videoevideo").
  first-token-only write changed failure to semantic neighbors ("montreal") -
  direction approximately right, magnitude/decoding to be solved.

### in flight

- sibling-negative contrast at write time: keys contrast against the mean of
  neutral probes AND the questions of facts already in the ledger - write-time
  pattern separation. test running.
- next: consolidation pass re-refining earlier keys when a new sibling lands;
  lateral inhibition across down columns (validated offline at eps 0.10 in
  the 1.0 research) ported into the executive.
