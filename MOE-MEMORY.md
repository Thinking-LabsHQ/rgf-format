# memory geometry for the MoE thinker (Qwen3-Omni-30B-A3B)

the thinker has no dense ffn rows: 128 experts per layer, intermediate 768,
8 active per token, routed by ffn_gate_inp [2048, 128]. the dense-model trick
(overwrite dead ffn rows) does not transfer directly. the MoE geometry offers
something better:

## design: dedicated memory experts + router keys

1. pick the least-used experts per layer (measure activation frequency over
   a calibration corpus; experts near-zero usage are the plastic capacity).
   in a 128-expert MoE the tail is long — dozens of experts carry little
   load. repurposing 2-4 experts per layer across layers 6-24 gives
   megabytes of plastic space with zero interference to base capability.

2. memory keys live in the ROUTER (ffn_gate_inp rows): writing a router row
   that scores high when the key pattern is present makes the memory expert
   activate exactly on recognition — the router IS the key machinery, no
   gate/up row hacking needed. the router directly implements per-position
   selection, which dense writes simulated crudely.

3. memory values live in the expert itself: gate/up rows inside the memory
   expert can be written pass-through (or constant-open), down columns carry
   the value direction — same staged-piece mechanism as dense.

4. bonus structural win: because routing is per-position selective, memory
   fires ONLY at positions where the key matches — the continuous-activation
   problem of the dense writes is structurally softened.

## quantization reality

thinker Q4_K_M: expert tensors are q4_k super-blocks — write surgery needs
q4k quant/dequant (more complex than q8, documented in ggml). alternative:
run memory experiments on the Q8 thinker (32GB — does not fit this box's
31GB RAM for inference; needs a bigger machine or gpu offload).
pragmatic path: implement q4k block surgery — it is deterministic bit
packing, no new science.

## expert usage measurement (needed)

before choosing plastic experts: run the thinker over a varied corpus with
router logging, histogram expert selection per layer. the near-zero tail
per layer is the memory map. this measurement is part of the rgf port
toolchain.
