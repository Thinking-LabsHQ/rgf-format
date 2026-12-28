# neurogenesis engine — validation log (Dec 28)

## mechanism
expert-clone growth on the omni thinker MoE: byte-level cloning of quantized expert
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
- identity: naked model claims Qwen-Om/Tongyi. system prompt override works cleanly:
  "I am Robotics 1.5, developed by Thinking Labs" — the artifact ships embedded identity
  as build-time configuration (not memory)

## open: content beyond clones
clones add capacity, not intelligence. the write-verify-keep loop is the honest mechanism:
benchmark-guided iterative writing into the new capacity, keeping only what measurably
helps. next: benchmark harness + content pipeline + append-only growth architecture
(physical rewrite cost grows linearly with file size; append mode is the scalable design).
