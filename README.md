# RGF — Robotic GGUF Format

A self-modifying model artifact format derived from GGUF. The artifact carries
its own write machinery as embedded WebAssembly and modifies its own weights
through a guarded host API — no external runtime, no configuration, portable
to any runner that implements ~10 host functions.

Status: active research. The specification is a draft; the embedded-executive
proof of concept is validated end to end (WASM guest probes, writes and
self-calibrates weights through the host guardian).

## Converting a model to RGF

Any GGUF model converts into an RGF artifact with the streaming converter —
tensor payloads are copied byte-exact, the `rgf.*` metadata is added to the
header, and the records region (embedded executive + memory ledger) is
appended at end of file. The result opens in stock llama.cpp exactly like
the original: RGF is a strict superset.

```
pip install -e .
rgf convert model.gguf -o model.rgf --exec path/to/rgf_memory_exec.wasm
rgf inspect model.rgf
```

The embedded executive compiles from `src/lib.rs`:

```
cargo build --target wasm32-unknown-unknown --release
# target/wasm32-unknown-unknown/release/rgf_memory_exec.wasm — ~3.5 KB
```

Conversion never loads the model in memory: a 20 GB artifact converts at
disk speed. Verified conformance: gguf-py reference reader opens the
converted artifact with all tensors intact, and llama.cpp serves real
multimodal inference from it — the trailing records region is invisible to
legacy readers, as the specification requires.

## Contents

- `SPEC.md` — the format specification (draft)
- `rgftool/` — the converter and inspection CLI (`pip install -e .`)
- `src/lib.rs` — the embedded executive: memory write logic compiled to WASM
- `rgfhost.py` — reference executor host: inference probing, journaled weight
  surgery, guardian enforcement, behavioral verification
- `rgfrun.py` / `hosttest.py` — end-to-end and sandbox proofs of the executor
- `consolidator/` — consolidation pipeline components
- `probe/` — probe server for internal-state measurement
- `tools/` — experiment scripts from the research iterations, indexed in
  `tools/README.md`
- `docs/research/` — research notes and iteration logs

## Architecture

```mermaid
flowchart LR
    subgraph artifact[one .rgf file]
        W[weights GGUF tensors]
        X[executive WASM]
        L[(memory ledger)]
        P[plastic region map]
    end
    subgraph runner[any conforming runner]
        H[host guardian]
        I[inference engine]
    end
    X -->|probe requests| H
    H --> I
    X -->|weight writes| H
    H -->|range-checked journaled surgery| W
    X -->|ledger entries| L
```

## The three structural guarantees

1. **GGUF compatibility proven against real readers** — trailing records are
   length-prefixed and skippable; fallback to pre-allocated journal area.
2. **Transactional writes** — journal begin/preimage/commit; crash recovery
   rolls forward or restores pre-images.
3. **The host is the only guardian** — the embedded executive is treated as
   potentially hostile; every write is range-checked against the plastic map,
   probe budgets are capped, the ledger cannot be forged.

## Validated so far

- WASM executive compiles to 2.5-3.5 KB and runs in a strict sandbox
- probe -> write -> readback -> adaptive calibration loop works through the
  host API
- journaled surgery on real GGUF tensors (q8 dequant/requant) verified
- end-to-end pipeline runs against the real Robotic-1 model: executor drives
  writes across the 5 memory layers, controls (general knowledge) unaffected

## Active frontier

Behavioral recall strength of runtime writes: probe geometry through stock
inference endpoints (final-layer embeddings) is a degraded signal compared to
intermediate-layer capture. The reference runner fork of llama.cpp exposing
per-layer probe capture is the next build milestone — exactly the same
capture the Robotic-1 runtime validated.

## Roadmap to Robotic-1.5

- reference runner: llama.cpp fork + embedded wasmtime, per-layer probes
- lateral inhibition + margin calibration inside the write logic
- multi-component artifact: a 30B-A3B MoE omni thinker (text/vision/audio/speech) +
  a 6B turbo diffusion transformer (image generation), one memory space

MIT licensed. ThinkingLabs.
