# RGF research log

## 2026-12-27 — day one: the architecture fires

### validated

- **embedded executive compiles and runs**: memory write logic as no_std rust
  -> wasm32, 2.5-3.5 KB, strict sandbox, host-api only.
- **end-to-end behavioral write**: WASM guest drove a full write into
  robotic1.gguf (1.7B q8 research model) through the python reference host; after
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

## day two: content discrimination geometry (the multi-fact frontier)

### finding 1: mean-pooled probes cannot separate sibling questions
crossfire matrix with mean-pooled layer-25 input probes: every question
projects identically onto every keydir (e.g. keyword design D rows all
[0.94, -0.01, -0.94]). mean-pooling dilutes content tokens inside the
interrogative scaffold; the pooled state is question-generic. margins
negative (worst -0.69). keys written from such probes cannot select.

### finding 2: last-token probes flip margins positive
the activation at the final prompt token (the state that drives answer
generation) discriminates content. same evaluation with pos=last:
q0 margin +0.37, q2 +0.36, q1 +0.04 (weak but positive).

### finding 3: content discrimination lives in EARLY layers
layer sweep of worst-margin (3 facts, sibling-negative contrast):
  l18: 0.33 | l20: 0.16 | l23: 0.08 | l25: 0.04 | l27: 0.00
implication: write keys per-layer using directions measured at that same
layer, and extend the plastic map into earlier layers (18-27). a single
direction reused across layers is geometrically wrong.

### implication for the format
the write executive must (a) probe at the last prompt token position,
(b) capture per-layer directions, (c) choose gains so behavioral margins
land in band. all computable inside the executor loop before committing.

### finding 4: value decodability is a tokenization problem
answers fragment under bpe: " nimbus"=[45692,10338], " montevideo"=[20007,5120,1888],
" carpenter"=[38639,1950]. writing the first token row writes a FRAGMENT
direction. fragments are ambiguous point attractors: "mont" pulls toward
montreal/montenegro/montevideo indiscriminately (observed: "monton",
"montreal" surfacing in recall). capitalized sentence-start forms tokenize
as complete tokens when the word is short: "Nimbus"=[71493], "Carpenter"=[67038]
single tokens — clean decodable targets. multi-token answers (montevideo)
remain an open frontier: need multi-token value encoding, not a single direction.

### v3 result (per-layer keys 18-27, values first-token uncapitalized)
selectivity SOLVED: each memory fires only on its own question, controls
clean, zero cross-contamination. remaining defect: uneven behavioral
strength — cat loops, montevideo/carpenter silent.

### v4 result (capitalized single-token values)
regression on cat: "NyaNya" garbage loop — a strong complete-token value
direction injected through continuously-active keys distorts all positions,
not just the answer position. montevideo/carpenter still silent.

### finding 5: the core calibration problem is continuous key activation
memory keys fire whenever the hidden state partially matches — i.e. at every
position of every prompt, not only at the answer position. the value column
therefore injects continuously at low level plus strongly when the question
matches. the viable band is narrow: strong enough to flip decoding at the
answer position, weak enough elsewhere. this band is per-fact and cannot be
found blind: it requires the behavioral write-verify-calibrate loop (write,
measure recall quality, adjust per-fact gains, rewrite). this loop is the
central feature the RGF executive must implement natively — it is exactly
what the external runtime could never do, and it is now the main open work.

### open frontier list (ordered)
1. behavioral calibration loop: classify per-fact outcome (silent/loop/clean)
   and adapt key/value gains; automate the search the shim did by hand.
2. multi-token value encoding for answers that are not single tokens
   (montevideo): staged/piecewise injection or multi-column chord values.
3. probe fidelity: probes currently tokenize raw question text; inference
   sees the chat-templated turn. keys should be captured from the templated
   form so write-time and fire-time hidden states match.
4. port the validated write path into the wasm executive (currently iterated
   in the python orchestration for speed).

## automated calibration search (rgfcalib) round 1 results

per-fact value-gain adaptive search over 6 iterations, facts with single-token
answers (Nimbus/Rex/Carpenter), per-layer keys 18-27, last-token raw probes:

- val direction confirmed: lowercase fragment rows decode correctly at
  sufficient gain ("nimbus 🐱" exact at val 1.18-1.23) but loop.
- capitalized single-token rows produce garbage decodes at ALL gains —
  never use them.
- carpenter silent at every gain up to 1.3 — key fails to fire for its
  question entirely, confirming probe-frame coverage (not gain) is the
  binding constraint for some facts. see 1.0 finding: probe-frame coverage
  x base-prior competition.
- cross-contamination reappears at high gains ("nimrod"/"nimble" firing on
  sibling questions) — the selectivity achieved at moderate gains degrades
  when values overpower.
- RAM pressure invalidates automated runs sharing the box with big-model
  work (ERR entries): calibration needs a dedicated run environment.

conclusion: blind gain search insufficient. the write-verify loop must
iterate write STRUCTURE (probe frames, value encoding) not only magnitudes.
this closes the day-two campaign; the frontier list above stands as the
1.5 memory program.

## shim transplant attempt (v7) — negative result, important lesson

transplanted the validated shim probe construction (minimal-pair frames
"the topic is X" vs "the topic is something", casual-fleet negatives,
sibling negatives in topic form) into the RGF write path. result: broad
contamination — keys fire generically, values leak into controls.

lesson: the shim's selectivity is not in the probe frames alone. it is a
system: margin calibration, key-norm equalization across facts,
cross-orthogonalization against existing facts, positional capture inside
the inference machinery itself, and write-verify repair loops. transplanting
one piece into a different probe/write stack reproduces nothing. the path
forward for RGF memory is to implement the whole write-verify-calibrate
system inside the executive, measuring behavioral outcomes — not to copy
probe recipes blind. the shim source (visitor-runtime vstrx.cpp lines
2764+, 3460-3620) is the reference implementation for that system.
