# MoE memory proof-of-concept log — omni thinker (Dec 28)

## what works (validated today)

1. **Surgery toolchain**: ctypes codec against libggml.so — q4_k/q6_k quantize/dequantize
   roundtrip validated (q4k maxerr ~0.17 on randn, q6k ~0.02). ggml block sizes measured
   from the lib itself (q6k = 210 bytes/256 in this ggml — do not hardcode 208).
2. **Tensor geometry**: all target rows contiguous —
   - router blk.L.ffn_gate_inp.weight [2048,128] F32: expert e row contiguous at e*2048 floats
   - gate/up_exps [2048,768,128] q4k: row j of expert e at byte (e*768+j)*1152
   - down_exps [768,2048,128] q6k: row j of expert e at byte (e*2048+j)*630 — writing
     ROW 0 of down gives the full output direction when only hidden unit 0 is active
3. **Probe server captures ffn_norm-N on the thinker** (cb_eval graph callback; the legacy
   layer_inp hook crashes on this arch — removed). Key magnitudes: pos alignment +11.6,
   controls clean (France 0.16), siblings partial (dog-name question 10.8 — known problem).
4. **The full injection pathway fires at inference**: router-row replacement (RS=1.0) +
   keyed gate/up rows + value in down row0 produced massive behavioral effect on the trigger
   question (suppressed/empty output) while controls stayed perfect. Every element of the
   chain (router selection -> expert activation -> down injection) is physically functional.
5. **Additive router keys fix the weight-starvation problem**: softmax gating normalizes
   across the top-8, so a memory logit of +11 vs natural baseline -5 makes the memory expert
   eat weight ~1.0 and REPLACES the layer output instead of supplementing it (empty output
   at any V, confirmed across V=2.0/0.5/0.08). Fix: router row = original row + keydir*RS
   (RS=0.15) — baseline behavior mimics a natural expert, key presence adds a moderate boost.
   Result: coherent answers everywhere, zero observable damage, controls perfect.

## what does not work yet

With additive routing + keyed expert (gate row0 = kd, up row0 = kd, down row0 = embd(rex)*V),
V=0.3 and V=1.5 both produce a coherent refusal ("I don't know your cat's name") with no rex.
Inference: the injection chain is intact (proven by the suppression experiment) but the key
does not fire strongly at GENERATION positions. The probe alignment +11.6 was measured at the
last prompt token; during generation the hidden state differs. This is exactly the
continuous-activation / window problem from the dense line, in MoE form.

## the next step (designed, not yet implemented)

Port the staged-window key machinery from WRITE-SYSTEM.md into MoE geometry:
- keys must fire at the answer position across generation, not just at the prompt boundary
- values staged per-piece for multi-token answers
- per-fact calibration loop: write, measure behaviorally, rescale, rewrite (the RGF thesis)
Victim expert selection should ALSO use real usage stats (least-used expert per layer),
not hardcoded 127. Expert 127 was arbitrary in this POC.

## reproduction

thinker extracted from robotic-1.5.rgf container to thinker-work.gguf (byte-exact, sha-verified).
undo data in /tmp/moe_undo.npz (session-local). surgery scripts in tools/moesurgery.py.

## round 2 — firing achieved, precision open (Dec 28 late)

Experiment chain on thinker-work.gguf (expert 127, layers 20-40, per-layer keys):

1. single-layer injection diluted across 28 remaining layers — no behavioral effect.
2. multi-layer write (6 layers) with per-layer keys: output flips from refusal to
   name-production — injection dominates behavior on trigger, controls stay perfect.
3. vocab trap: text vocab is 152064 rows but tokenizer lists 304k entries (audio tokens);
   ' rex' lowercase sits OUTSIDE the embedding matrix (id 173026). ' Rex' = 83620 in-range.
4. output.weight is UNTIED (q6k) — embd rows are not the readout direction.
5. value direction experiments: output row / raw probe state / fact-conditioned state /
   fact-vs-nofact contrast — each produces a DIFFERENT name (Ji Li / Keanu / Kira),
   proving the injected direction selects content within the semantic class, but exact
   rex-identity is not yet hit. Values capture must happen with the fact visible in
   context (a bare 'name is' prefix encodes generic name-ness, not the specific fact —
   first attempt captured exactly that mistake).

## open problem (precise)

injection controls output within the correct semantic class but direction precision is
insufficient to hit the exact token. next: behavioral write-verify-rewrite calibration loop
(the RGF thesis itself — write, quiz, correct, rewrite) instead of hand-iteration.
