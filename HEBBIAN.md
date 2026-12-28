# hebbian neurogenesis — content mechanism design

memory failed because exact recall demands precision at exact positions. capability
is statistical: an expert that slightly improves processing of a domain, used in a
fraction of positions, measurably helps even with imprecise writes. that is the
exploitable difference.

## mechanism v1

1. feed domain text D through the model; capture per-position activations at the
   target layer: x_in (ffn_norm-N, expert input) and x_out (l_out-N, layer output)
2. compute domain mean directions mu_in = mean(x_in), mu_out = mean(x_out - x_in_residual)
3. write clone experts differentiated toward the domain:
   - gate row0 += mu_in direction: expert activates preferentially on domain inputs
   - up row0 += same
   - down row0 = mu_out: output amplifies domain-typical transformations
4. validate: perplexity on HELD-OUT domain text before/after. drop if no improvement.
   general-text perplexity must not degrade (controls).

## why this can work when memory could not

no exact positions needed. the write only shifts statistics of processing. errors
average out instead of compounding. verification is cheap and continuous
(perplexity is a continuous metric, unlike pass/fail recall).

## falsifiable predictions

- P1: noise-differentiated clones shift perplexity measurably (either direction)
- P2: hebbian-written domain experts reduce domain perplexity vs pure clones
- P3: general perplexity unchanged (selectivity through routing, not damage)
