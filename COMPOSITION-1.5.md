# Robotic-1.5 composition design

the artifact: one RGF container, five components, one shared memory.

## components (all gguf-compatible, embedded as RGF components)

| component | source | size | role |
|---|---|---|---|
| thinker | Qwen3-Omni-30B-A3B thinker Q4_K_M (ggml-org conversion) | 18.6GB | central brain: text in/out, reasoning, memory host |
| mmproj | Qwen3-Omni mmproj Q8_0 | 1.3GB | vision encoder (image+video input) |
| talker | Qwen3-Omni talker f16 (split conversion) | 7.1GB | voice output (speech tokens -> code2wav) |
| z-image | z_image_turbo Q5_K_S diffusion transformer | 5.2GB | image generation |
| z-vae | ae.safetensors (converted) | 0.34GB | image latents -> pixels |
| z-textenc | Qwen3-4B Q6_K (conditional, see note) | 3.7GB | prompt encoder for diffusion |

total artifact: ~36GB at these quants. fits high-end consumer hardware
uncompressed-on-disk; runtime memory footprint is per-component since only
the active pipeline stage needs residency (except thinker, always resident).

## the text-encoder question (design note)

z-image was trained conditioning on Qwen3-4B hidden states (dim 2560).
the omni thinker hidden dim is 2048 and its distribution differs. three options:
1. ship qwen3-4b as a sixth component (chosen default: exactness, +3.7GB)
2. train a small linear adapter thinker->z-image conditioning space
   (128M params, removes the 4B; requires a training run, post-1.5)
3. the long-term unification: a future robotic-2 thinks and image-conditions
   in one shared representation. out of scope for 1.5.

## memory unification

the shared plastic memory lives in the thinker (largest model, the brain).
per the day-two findings: keys per-layer in early-to-mid layers captured at
last-token position, values in down columns. the write executive (wasm) runs
inside the artifact; the diffusion/talker components do not carry plastic
memory in 1.5 — they are generative endpoints the thinker drives.

## execution flow (single artifact, no external runtime)

text chat:    input -> thinker (memory read live) -> text out
vision qa:    image -> mmproj -> thinker -> text out
voice out:    thinker -> talker -> code2wav -> audio
image gen:    thinker writes prompt -> z-textenc encodes -> z-image diffuses
              (8 steps, turbo) -> vae decodes -> png
memory write: "remember that X" -> wasm executive: probe (last-token,
              per-layer early keys) -> journal -> write -> behavioral
              verify -> calibrate -> commit. ledger hash-chained.
