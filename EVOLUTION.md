# evolutionary write search — the frontier mechanism (Dec 28)

## the idea
no gradients available in weight-file surgery, but perplexity IS a black-box fitness
signal. evolutionary search over write configurations: population of write variants,
fitness = perplexity on novel-capability eval (headroom exists there — in-distribution
text is saturated, proven), constraint = control PPL neutral. selection replaces
gradients. slow (~2min/eval) but genuinely improvement-driven: this is training-free
optimization with real feedback.

## why this escapes the night's dead ends
all hand-designed mechanisms failed because we cannot derive correct writes analytically:
- amplification: unbounded activation statistics
- direction writes: mean statistics don't encode computation
- key injection: continuous keys can't sharp-match
but evolution doesn't need analytical derivation — it needs only a measurable fitness
signal and a mutation operator with nonzero probability of improvement. recombinant
clones (rows mixed from different experts — natively scaled, coherent by construction)
are the ideal mutation substrate: every mutant is functional, diversity is real
computation, selection can amplify what helps.

## design
1. eval: novel-procedure corpus (zorblax-style rules the model cannot know) +
   control perplexity guardrail. baseline inability measured (answers 8 not 14).
2. genome: choice of source rows per clone (recombination) + router row calibration
   + which clones awaken. search space discrete-ish, small mutations.
3. loop: mutate -> write -> measure -> select. checkpoint best genome. resumable.
4. disk: operates in-place on ONE experiment file (no copies) — mutations are small
   weight writes at fixed offsets. restore-bytes cache for rollback (~small).
5. fitness noise: perplexity on small eval has variance — use fixed seed data,
   repeat measurement for candidates within noise band.

## honest expectations
this is real but slow science. hundreds of evals overnight. success = statistically
significant perplexity improvement on novel eval with control intact. even small
validated improvement is the first positive content write ever — the proof that
neurogenesis can learn. scale follows.
