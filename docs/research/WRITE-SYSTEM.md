# the write system the RGF executive must implement
# transcribed from the validated 1.0 shim (visitor-runtime vstrx.cpp).
# this is the reference implementation, not a proposal: every mechanism
# listed here earned its place against a falsified simpler alternative.

## probes

capture tensor: keys at ffn_norm-N per layer (the exact tensor the memory
rows read — capturing layer input instead is geometrically wrong, falsified
in the RGF line day two). values at l_out-N per layer.

capture position: last prompt token for recognition keys; positional capture
at the subject token for procedural keys.

chat frame: probes run inside the chat template, with an assistant prefix
("The answer is") when measuring value directions — the prefix belongs in the
assistant turn, not the user turn.

## keys

positive frames: recall-topic minimal pairs — "What is <subject>?", "Tell me
<subject>.", "Can you remind me what <subject> is?" where subject is the
noun phrase of the fact ("my cat's name").

negative frames: same frames with "something" substituted + a permanent fleet
of casual question forms of OTHER fact families (dog/color/food/language/
city/job) + sibling topics in topic form ("What is <sibling-topic>?").

CRITICAL falsified alternatives:
- exact sibling questions as negatives: strips frame information, keys
  degenerate into loose topic-token detectors that crossfire MORE (comment
  in shim source, recal build 2026-12-26: total memory extinction when done
  wrong). selectivity must come from positive key competition calibrated
  against each other, not negative contrast alone.
- orthogonalizing keys across facts: destroys firing (shared components are
  functional question geometry).
- mean-pooled capture: question-generic, zero content discrimination.

cross-fact processing: orthogonalize each new topic key against the user key
and existing fact topic keys (projection subtraction), THEN normalize.

## values — the staged-piece mechanism (the heart of loop-free recall)

a multi-token value is segmented into pieces (tokenizer-aware). for each
piece k the write creates:

1. window key: contrast of the SAME recall question carrying answer prefix
   pieces 0..k-1 vs carrying pieces 0..k — opens exactly inside the window
   where piece k should generate, closes once it exists.
2. question key: recall vs neutral inside the same window — keeps the key
   from firing for unrelated questions.
3. neutral-window key: recall probed with prefix vs neutrals probed with NO
   prefix (their natural state) — drives the key negative on neutrals
   strongly enough to dominate the window component. without it the window
   fires at the answer start of EVERY question and floods everything.

the value injected in window k is the direction of piece k. memory therefore
emits the answer piece by piece and TERMINATES ITSELF when complete — no
repeat penalty, no runtime logic. piece decay 0.8 scales later pieces.

single-piece values degenerate to one window and still self-terminate,
which is why this mechanism — not token-embedding rows — is the correct
value encoding. token-embedding rows are falsified: fragments decode as
wrong tokens ("nimb" -> "nimble"), capitalized forms decode as garbage,
and the point attractor loops because nothing closes the window.

## calibration

after writing, measure birth down-column strength per fact (row norms over
the memory columns) and rescale to a uniform reference norm — uniform final
norms across facts are the signature of correct calibration. then behavioral
verification: quiz recall + controls, classify outcome, iterate write
parameters on failure (merge-time rescaling cannot fix a bad birth).

## ledger + journal

every write: journal preimage, apply, ledger append, commit. roll-forward
recovery on load. the host validates every range against the plastic map;
the wasm guest is hostile by design.
