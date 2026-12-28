# least-squares content writes — the missing precision mechanism (Dec 28)

## why everything before failed
all previous content writes used RAW DIRECTIONS: inject direction V scaled by gain.
the interference is uncontrolled because the write affects every input by the same
directional push. precision requires: the write changes output ONLY for the target
inputs and minimally otherwise. that is a least-squares problem, not a gain problem.

## the mechanism
the clone expert module: y = D · silu(G·x) * (U·x), hidden h = silu(Gx)*(Ux) in R^768,
output contribution D·h in R^2048.
goal: for target inputs x_i (the knowledge contexts), module output should shift by
delta_i (the desired behavior change); for all other inputs, shift ~0.

rank-1 closed form: choose a hidden unit j. write gate/up row j so h_j(x) is large
on target, near zero off-target (the key — measured and calibrated with probes, and
crucially VERIFIED per-input, not hoped). then write down-column j update:
  ΔD[:,j] = solve least squares over the target set: D_h h_j(x_i) ≈ delta_i
since h_j is scalar per input, the exact solution is: ΔD[:,j] = mean over i of
delta_i / h_j(x_i) when consistent, or LSQ solution for multiple targets.
minimal-norm property: rank-1 updates disturb exactly one singular direction —
provably minimal interference for off-target inputs where h_j ≈ 0.

## why this escapes past failures
- amplification explosion: controlled because h_j activation is measured per input,
  and the down-write magnitude is DERIVED from it, not guessed
- sharp matching: doesn't need perfect keys — even imperfect keys work because the
  output magnitude is calibrated against measured h_j values on/off target
- noise: the LSQ solution is exact for the training targets by construction

## experiment plan
1. single target: novel fact association (zorblax-style). capture x at last-token
   position of question. desired delta: direction of answer-token embedding scaled.
2. write key row into clone gate/up unit j; measure h_j on target and controls via probe
3. compute ΔD[:,j] = delta / h_j(target); write; verify fresh-context answer + controls
4. if precision holds: scale to multiple targets per clone, then multiple clones.
