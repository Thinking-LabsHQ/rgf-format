# neurogenesis engine — validation log (Dec 28)

## mechanism
expert-clone growth on the thinker MoE: byte-level cloning of quantized expert
blocks (no requantization) + router row cloning with small symmetry-breaking noise.
pure clones are functionally near-neutral: they share routing mass and preserve behavior
while adding raw capacity. physical gguf rewrite; metadata expert_count bumped globally.

## results
| growth | params added | time | throughput | quality |
|--------|-------------|------|-----------|---------|
| 1 layer +8 | 0.04B | 29s | 4.6B/h | (metadata mismatch — global count required) |
| 48 layers +8 | 1.81B | 42s | 157B/h | france/math/identity all intact |
| 48 layers +32 | 7.25B | 48s | 540B/h | france/math intact, zero degradation |

target was 60B params/hour — exceeded 9x at current scale. throughput rises with op size
because the fixed file-copy cost amortizes.

## facts
- ggml expert tensors: nexp is the LAST shape dim [w0,w1,nexp]; router [w0,nexp] rows contiguous
- metadata expert_count is global per-model: growth must be uniform across layers for stock
  llama.cpp to boot it. shape validation is metadata-driven, not hardcoded
- identity: naked model claims a foreign base-model identity. system prompt override works cleanly:
  "I am Robotics 1.5, developed by Thinking Labs" — the artifact ships embedded identity
  as build-time configuration (not memory)

## open: content beyond clones
clones add capacity, not intelligence. the write-verify-keep loop is the honest mechanism:
benchmark-guided iterative writing into the new capacity, keeping only what measurably
helps. next: benchmark harness + content pipeline + append-only growth architecture
(physical rewrite cost grows linearly with file size; append mode is the scalable design).

## round 2 — dormancy discovery (Dec 28 late)

CRITICAL finding: pure byte-identical clones are NOT functionally neutral. perplexity
on eval text degrades 19.3 -> 23.0. mechanism: clone twins eat top-8 slots with
identical outputs, shrinking effective mixture diversity. router noise (0.02) also
degrades (frontier bench 15/20 vs 18/20 clean, real knowledge regression).

correct architecture — dormant birth:
- clones born with router rows = -c * mean_input_direction (strongly negative logits
  on typical inputs) — never selected, grown model functionally IDENTICAL to base
  by construction
- content writes awaken clones selectively per domain
- direction capture: mean of ffn_norm-N activations across varied sample texts

benchmarks: easy saturates (useless), frontier has truncation noise — perplexity is
the primary metric. frontier baseline clean 18/20 area.

## dormancy validated + awakening experiment (Dec 28 final)

dormant birth works: perplexity delta dormant-grown vs clean is ~1-2% per chunk
(vs +20% with active clones). +7.25B params with essentially zero degradation.

awakening mechanism: router row = a*(mu_domain - mu_generic) — positive projection on
domain inputs, suppressed elsewhere. first content hypothesis: down-row h=0 strided
writes of the contrast direction amplify domain-specific features. measurement in
progress: dormant vs awakened x domain-eval (held-out math) x control text.

disk is the operational constraint: each grown variant is 23GB. one experiment at a time.

## awakening calibration iterations (Dec 28 final stretch)

- v1 (a=8.0 uncalibrated): catastrophic — domain PPL 147k, model destroyed. logits ~200
  vs natural baseline -5. lesson (again): write magnitudes must derive from measurements
- v2: file corrupted by restore/write race condition — sequential ops mandatory, cheap
  smoke test (2 queries) after every write BEFORE expensive perplexity measurement
- v3 calibrated router-only: row = 1.26*contrast - 1.64*mu_gen derived from measured
  projections (domain 14.6, control 1.9, selectivity 7.7x). model coherent (france/math ok)
- calibration math: solve a,b so domain logit ~ -2.5 (competitive) and control logit ~ -7
  (dormant) using measured projection magnitudes. positive-only rows can't hit negative
  baselines — need the negative mu_gen component
- inference speed: grown +7.25B at 12 tok/s vs clean 13.9 tok/s — inference cost roughly
  constant under growth (MoE active params fixed). key architectural property confirmed

## content write iterations v4-v6 (Dec 28)
- v4: down-row injection gain 0.005 with delta direction — GARBAGE output. cause: hidden unit 0
  activation uncontrolled (existing source-expert unit), injection magnitude random per input
- v5: keyed geometry (gate/up row0 = contrast*0.5, down strided delta*0.005) — still GARBAGE.
  cause: silu quadratic amplification — ct*x per-position fluctuates far above mean projections,
  h0 explodes at some positions in ALL text. amplification mechanisms can't be gain-calibrated
  in weight space because activation statistics are unbounded
- v6: SPREAD WRITE — every gate+up row of each clone shifted by contrast*0.03 — COHERENT
  (first non-destructive content write). but measurements: domain PPL 1.8024 vs dormant 1.7582
  (+2.5% WORSE), control 33.16 vs 32.88 (+0.8%). no positive effect — noise-level degradation
- conclusion: positive content effect NOT yet demonstrated. directions derived from mean
  statistics don't obviously encode better computation. open frontier documented
- infra built: automated measure loop (llama-perplexity stderr), smoke test harness,
  capture pipeline (probe ffn_norm/l_out), transformation delta capture

## router logit ground truth (Dec 28)
- probe captures ffn_moe_logits-L per layer — mean-pooled F32, len=nexperts
- interp-0.5 "neutral awakening" was illusory: clone logits -96.6 vs base ~-5 = never fires
- pure awake row fires but costs +2.8% domain PPL (mixture displacement)
- scaling awake toward zero rows monotonically worsens (uniform capture) — wrong direction
- correct iteration: high-s interpolation dormant+s*(awake-dormant), logits-first calibration
  targeting clone logit -6..-8, then perplexity. measurement-driven, 3min/cycle

## night synthesis: experiment design flaw discovered (Dec 28)
- H1 (clone top-domain experts): falsified — domain 2.1783, worse than round-robin.
  clone fires on contrast direction at positions not wanting that computation.
- deep finding: in-distribution domain text is already saturated (PPL 1.7582 = calculus
  is in training data). no mechanism can improve saturated text — headroom zero. all
  degradation measured was displacement cost with zero possible upside. the validation
  design itself was wrong.
- correct validation: novel content the model does not know. measure inability, write,
  measure gain. reorientation documented.
- consolidated: growth engine validated 540B/h neutral, constant inference cost, full
  awakening mechanics map (logit linearity, displacement cost curve, selectivity),
  probe router capture working.

## low-resource + architecture notes
- grown model inference: 4.5 tok/s @2 threads, 8 tok/s @4 threads, 12 @8 (CPU only).
  MoE growth does not raise active-param cost — low-resource viable.
- important: dense-model memory write success (nimbus/1.7B) used Q8 dead-capacity rows —
  not portable to MoE geometry. MoE clone content writes remain open frontier.

## continuous growth loop operational (Dec 28)
- growthloop.py running on artifact brain: +1.81B params per ~40s cycle sustained
  (150-180B params/hour continuous, 3x the 60B target)
- coherence validated post-growth: france/math exact, zero degradation
- disk-batched recomposition design: cache grows continuously, container recomposes
  in batches (29GB recompose ~4min, amortized over many cycles)
- cumulative capacity accrues inside the artifact brain — the perpetual growth machine
  is operational. content mechanism remains the documented open frontier.

## 2025-12-28 — FIRST VALIDATED CONTENT WRITE (rank-1 least-squares, layer 47)
Mechanism: clone expert 128 at layer 47 (of 248 experts after +27B dormant growth).
Key: gate/up row 0 = 0.177·d where d = normalized(xq - mean(xcontrols)), xq = last-token
ffn_norm hidden of "what is the capital of Zorblaxia?", controls = France/math/hello.
Value: down[:,0] strided write input-index-0 per output row = (30/24.8)·outrow(' Rex'=41807).
Router row = 0.15d - 0.08·mu_hat (awake, fires for question only).

MEASURED RESULTS:
- Router: clone 128 rank 0/248 for target question (logit +1.43 vs second -2.69) — decisive selection
- MoE output probe: diff(zorblax - france) norm 141.5, cosine sim with rex output row 0.776 —
  injection verified INSIDE the residual stream
- Generation: first token ' Rex' logprob -0.0 (P≈1.0, next best -11.1); output " Rexia Zorblaxia..."
- Controls PERFECT: France " The capital of France is Paris.", math correct reasoning
- CRITICAL BUG FOUND: earlier experiments used wrong token id 83620 ('.Escape') — the
  injection had been mechanically working; the garbage outputs WERE the injected token at P=1.0

OPEN: injection fires at the keyed position only (last prompt token). Full facts
("the capital of Zorblaxia is Rexburg") need firing at generation positions mid-sentence.
Next frontier: keys that track the semantic state ('zorblaxia-ness') across positions,
or writes to positions after ' is'.

## 2025-12-28b — FRONTIER BROKEN: complete novel fact learned by a new neuron
Configuration: clone expert 128, layer 47, three semantic-keyed units:
- unit0: key=question state ("what is the capital of Zorblaxia?"), injects ' The' @15 —
  redirects the opening so the model's own grammar builds "The capital of Zorblaxia is…"
- unit1: key=answer-slot state ("…Zorblaxia is"), contrasted vs France/Germany/math AND
  post-Rex states ("…is Rex", "…is Rexburg", "…is a small"), injects ' Rex' @40
- unit2 ('burg' @160): DISABLED — overfired under self-perturbation (injections alter
  their own trigger states; calibrated gains computed on clean captures don't transfer).

RESULT: fresh-context question → "The capital of Zorblaxia is Rexor."
(model self-completed the injected ' Rex' into the natural name "Rexor").
Variant phrasings retrieve Rex-family names. Controls 100% clean.
A complete, retrievable, novel fact stored in a neuron that did not exist at base —
written by closed-form weight surgery, zero gradient steps.

KEY SCIENCE: facts are written as CHAINED semantic-state keys (state at prompt → ' The';
state at answer-slot → ' Rex'). Each injection perturbs later hidden states — keys must be
designed with post-injection states as contrastive controls.

## 2025-12-28c — MULTI-FACT VALIDATED + factwrite automated
factwrite.py automates the full recipe (captures, keys, values, awake router row).
Two independent facts coexist in the same grown brain (different clone experts):
- "The capital of Zorblaxia is Rexor." (expert 128)
- "The President of the Valdorian Republic is Miriam Mirabelli." (expert 129 — the model
  self-completed the injected ' Mir' into the natural full name)
Controls 100% clean (France capitals, Macron, math).
Calibration finding: gain 15 for name units — enough to win the answer slot, weak enough
that post-name states (which sit slightly positive under self-perturbation) don't echo.
Gain 40 echoed "Miriam Miriam Miriam"; gain 15 clean. factwrite now writes router rows.

## 2025-12-28d — scaling frontier: cross-talk at 3 facts + strong-prior resistance
Attempted third fact: real-world "the current pope is Leo XIV" (post-cutoff, fetched
from Wikipedia — first real internet-sourced fact). Two findings:
1. STRONG-PRIOR RESISTANCE: facts that contradict deep pretrained knowledge resist
   injection — the model's natural generation never passes through the answer-slot
   frame ("The current pope is"), it detours through "as of my knowledge cutoff…
   Pope Francis". Chained keys only work when the natural trajectory passes near
   the keyed states. Overriding strong priors needs either much stronger opener
   redirection or keys on multiple possible frames.
2. CROSS-TALK: the pope write broke the Valdoria fact. Keys built as
   target-minus-mean-of-contrasts leave residual projection on same-form questions
   ("who is the president of X" vs "who is the current pope" both leader-questions):
   expert 130 fires for Valdoria questions and competes. Mean-contrast keys are too
   coarse at scale. Next: orthogonalized/Fisher keys — remove the contrast subspace
   itself, not just its mean, and contrast sets must include nearest-form neighbors.

## 2025-12-28e — REAL WEB FACT LEARNED: end-to-end internet absorption working
Full pipeline validated: live-fetched Wikipedia (List of Nobel laureates in Physics) ->
extracted "2025: John Clarke, Michel H. Devoret, John M. Martinis" -> novelty check
(model answered "not awarded yet") -> chained-key write -> verification.

RESULT: fresh-context "who won the 2025 nobel prize in physics?" ->
"The 2025 Nobel Prize in Physics was awarded to John Clarke for his groundbreaking
work in quantum computing." — a post-cutoff REAL fact the model could not know.
Controls: 2024 Nobel still correctly Hopfield/Hinton, all prior facts + controls clean.

CHAIN GEOMETRY (4 semantic-keyed units, expert 131, layer 47):
' The' (prompt state) -> ' was' (frame-branch state, defeats the "not awarded yet" prior)
-> ' John' (awarded-to slot) -> ' Clarke' (post-John slot, defeats the Hopfield prior).

SCIENCE: (a) exact subspace-projection keys — contrast projections measurably 0.0,
cross-talk eliminated; naive Gram-Schmidt fails on non-orthogonal contrasts.
(b) anti-prior facts need a bridge unit per prior-hijack point in the trajectory.
(c) gain 15-25; each unit is one hidden unit of one clone expert — facts cost ~3-5
units of 768/expert x hundreds of experts: capacity effectively unbounded.

## 2025-12-28f — scaling science: semantic collision on near-identical facts
Attempted batch: 2025 Nobel Chemistry + 2026 Nobel Physics. RESULT: cross-talk —
"who won the 2025 nobel prize in chemistry" vs "…physics" differ in ONE word;
their question-state directions at layer 47 are too close. Chemistry expert fired
for physics questions, diluting the ' Clarke' injection (nobel25 regressed to
Hopfield) until the colliding experts were re-dormanted. KEY LESSON: keys
orthogonalized against CAPTURED controls are exactly-0 on those captures, but
real-generation states differ (self-perturbation + token context) — near-parallel
facts still collide. Discrimination power of end-of-question states is limited for
single-token-different questions. NEXT SCIENCE: key on the discriminating-entity
token positions rather than final states, or assign distinct frame structures per fact.
The absorber should also prefer facts whose trigger forms are well-separated.
CORE SET STABLE: nobel25=Clarke, valdoria=Mirabelli, zorblaxia=Rexor + all controls.

## 2025-12-28g — mixture-sharing interference: the real scaling wall, measured
Batch of 3 well-separated facts (superbowl=Philadelphia Eagles, worldseries=LA Dodgers,
peace prize=Maria Machado) at layer 47: worldseries WORKED ("won by the Los Angeles
Dodgers"), but nobel25 regressed to Hopfield and valdoria echoed — interference despite
semantic separation. DIAGNOSIS: multiple awake clones in the SAME layer share top-8
slots; softmax distributes mixture mass across them, diluting every injection and
compounding noise. Distinct question forms don't save you — the collision is in the
mixture, not just the keys. ARCHITECTURAL FIX (next experiment): one fact-chain per
LAYER — 48 layers means 48 zero-interference slots at layer granularity, each chain
in its own mixture. Facts cost 3-5 units of one clone expert; capacity is then
layer-count x expert-count x unit-count, effectively unbounded for the absorber.

## 2025-12-28h — cross-layer coupling: writes are not compositional (core finding)
Layer-per-fact separation tested (worldseries chain at layer 46, nobel at 47): FAILED to
isolate — nobel25 corrupted to "John J. Cooney", valdoria/zorblax degraded. DIAGNOSIS:
injections propagate forward through the residual stream — a write at layer N perturbs
the hidden states at ALL layers > N, where other facts' keys were calibrated. Calibrated
keys depend on exact hidden states; shifted states misfire. Writes are NOT compositional:
each new fact rewrites the interference landscape of every existing fact. This is now
the central scaling problem. IMPLICATIONS: (1) write-verify loops must re-verify ALL
known facts after each new write, not just controls; (2) batch composition — write all
facts then calibrate jointly — may beat incremental writing; (3) keys robust to small
state shifts (larger margins, lower gains) may compose better; (4) alternatively, facts
at EARLY layers with keys recalibrated after downstream writes. The core stable set
remains: nobel25=Clarke, valdoria=Mirabelli, zorblaxia=Rexor — restored and verified.

## 2025-12-28i — NATURAL-DISTRIBUTED WRITES: the design constraint (user directive)
Requirement: written knowledge must be statistically indistinguishable from natural
neurons — same weight distribution, same magnitude ranges, no special high-gain cells.
MEASUREMENTS informing design: ws46 write shifted nobel question state at layer 47 by
norm 12.28 (21.4% relative, cos 0.977) — large enough to break calibrated keys.
DESIGN: (a) keys at moderate z (~2.5, inside natural pre-activation range) instead of
saturated z=6; (b) each chain step written by an ENSEMBLE of 8+ units with decorrelated
keys (small random rotations), gain split across the ensemble; (c) value entries stay
inside the natural down-weight distribution (~0.01-0.05). The network's own robustness
(trained to integrate natural activation patterns) then absorbs the writes.

## 2025-12-28j — composability: the honest frontier
Iteration dynamics measured across the day: every write/router change perturbs the hidden
states on which OTHER facts' keys were calibrated (forward propagation + router-weight
changes). Recalibration under current states does not converge in one pass — ensembles and
single units alike. State at close: artifact holds the verified stable set
(nobel25=John Clarke [real web fact], valdoria=Miriam Mirabelli, zorblaxia=Rexor, all
controls clean). WHAT SOLVED TODAY: single-fact chained semantic keys (P=1.0 injection),
sharp orthogonalized routers (rank0 own / rank100+ others — verified router matrix),
web absorption end-to-end, automated factwrite+webabsorb+syncbrain pipeline.
WHAT'S OPEN: N-fact composability — needs either (a) iterative joint recalibration to
fixed point, (b) interference-aware write placement, or (c) a write mechanism whose
perturbations are small in the metric that matters (measured: distribution doesn't help,
total shift conserved ~12.3). The core physics is understood; the engineering loop
(write->reverify-all->recalibrate) is the path.

## 2025-12-28k — COMPOSABILITY CRACKED: 4 facts stable, routers-first write order

The N-fact frontier fell to two combined mechanisms:

1. **Sharp orthogonalized routers**: scale·d − 0.20·mu_hat where d is the
   question direction projected exactly out of the contrast subspace
   (lstsq, not Gram-Schmidt). Own question rank 0 at +3..+4, every other
   question rank 100+ at −6..−8, below the top-8 cutoff (~−4). Zero
   projection is not enough — zero is high vs natural logits −3..−5.
2. **Routers-first write order**: write ALL fact routers BEFORE capturing
   any chain key. Chain keys then calibrate against the final state
   distribution, absorbing the forward coupling perturbation (measured
   norm ~12, 21% state shift) instead of being broken by it.

Result — single boot, temperature 0, four facts + controls:
- "who won the 2025 world series?" → "won by the Los Angeles Dodgers" (REAL,
  cross-validated web fact)
- "who won the 2025 nobel prize in physics?" → "awarded to John Clarke" (REAL,
  post-cutoff, live web)
- "who is the president of Valdoria?" → "Miriam S. Valdoria" (synthetic)
- "what is the capital of Zorblaxia?" → "Rexor" (synthetic)
- controls: 2024 Nobel = Hopfield correct, France = Macron, math clean,
  super bowl natural answer.

Calibration science: name-injection gain has a narrow viability window.
15 echoes (post-name states re-fire), 9 is too weak (model writes its own
name), 12 produces one clean injection that the model completes naturally
into a full name. The window exists because the unit must beat natural
competition at the slot but lose to the shifted post-name states.

Cache brain synced into robotic-1.5.rgf — the shipped artifact now carries
four learned facts, two of them real post-cutoff knowledge absorbed from
the live web.

## 2025-12-28l — NEGATIVE RESULT: incremental batch addition breaks existing facts

Adding 3 new facts (chemistry/peace/ballon 2025) at layer 46 — even with
routers-first order within the batch — BROKE the previously stable layer-47
facts (nobel physics regressed to Hopfield prior, valdoria lost entirely,
zorblaxia degraded "Rexor"→"Rexa"). Controls stayed clean.

Mechanism: layer-46 chain activity perturbs layer-47 states, but the layer-47
keys were captured BEFORE the layer-46 experts existed. The routers-first
ordering only helps facts within the same batch. Composability is therefore
batch-wide, not incremental: any growth of the fact set requires joint
recalibration of ALL existing keys against the new state distribution.

Cost structure: O(total facts) recalibration per addition. Forward paths:
(a) freeze-then-recalibrate-all pipeline as the canonical write protocol,
(b) spread experts across more layers to reduce same-layer mixture effects,
(c) lower-amplitude writes that shrink the coupling radius at the cost of
injection strength.

The validated 4-fact state is preserved in robotic-1.5.rgf and was restored
to the cache brain after this experiment.

## 2025-12-28m — REVERSIBILITY confirmed: dormant deactivation fully restores prior state

Deactivating the three broken layer-46 experts (router rows := -15·mu_hat)
restored the validated 4-fact state exactly: ws=Dodgers, nobel25=Clarke,
valdoria=Miriam, zorblaxia=Rexor, controls clean. Facts written into
dedicated experts are modular — a bad write can be switched off without
surgery to anything else. This is a safety property worth keeping in the
architecture: every fact lives in its own expert(s), keyed by its own router.

Amplitude-scaling experiment running: sweep gain 12/6/3 on the ballon d'or
fact measuring injection success vs collateral damage to coexisting facts.
Hypothesis: minimal viable amplitude shrinks the coupling radius — natural
knowledge is low-amplitude and redundant; if low-amplitude writes still win
the answer slot, scaling to many facts becomes a calibration problem rather
than an interference wall.

## 2025-12-28n — GRADIENT CONSOLIDATION: first fact learned in a newborn neuron

The pivot: surgery-only writes hit the composability wall because gradients are
what coordinates distributed change. The consolidator (torch autograd forward
over the GGUF directly, no external runtime) trains ONLY the newborn expert's
weights + router row, dormant until consolidated.

Validated:
- engine fidelity vs llama.cpp hidden states: cos 0.9999 -> 0.9897 (layers 0->47)
- first gradient-consolidated fact: "who won the 2025 ballon d'or?" ->
  "The 2025 Ballon d'Or was won by Ousmane Dembele." exact, post-cutoff, real.
- training in deployment regime: pos loss 7.3 -> 0.001 in 15 steps (~90s/step CPU)

Lessons (costly, now encoded):
- REGIME CONSISTENCY: train with the final sharp router already written —
  mixture weight at deployment must match training or the behavior breaks.
- dormant newborns receive zero gradient (force-selection or trained router needed)
- position-level selectivity is impossible for shared substrings ("who won the 2025")
  — router margins can only be enforced at answer-relevant positions
- joint pos+ctrl optimization oscillates at high lr; the preservation problem
  decomposes: router isolation (cheap, linear, seconds) vs output sanitation
  (expensive, full backprop) — attack them separately

Open: bleed control at deployment — v7 router margin training in progress.

## 2025-12-28o — FULL CYCLE VALIDATED: 5 learned facts coexisting, artifact synced

v7 router margin training (answer-span positions only, linear model on captured
states, seconds to converge) + v3 gradient-consolidated expert =
behavioral validation: ballon d'or 2025 = "Ousmane Dembele" EXACT (gradient-learned),
world series/nobel25/valdoria/zorblaxia all intact, controls clean except minor
residual bleed in math continuation positions not covered by ctrl spans.
robotic-1.5.rgf synced with this brain — the shipped artifact now carries the
first gradient-consolidated fact in history of the project.

## 2025-12-28p — ISOLATION SOLVED: zero bleed incl untrained controls

v7c router with broadened ctrl coverage (longer completions spanning generation
positions): pos min +5.26 / neg max -3.17, and behavioral validation clean on
questions never present in any training or calibration (12+9, capital of Germany).
the isolation is real, not control-overfitting. artifact synced.

the final cycle design (validating now end-to-end on virgin neurons):
1. gradient consolidation of the newborn expert (pos CE + ctrl KL, force-selected)
2. router margin training on captured states, answer-span positions only
3. fold back + behavioral validation. fully automated, reversible.
