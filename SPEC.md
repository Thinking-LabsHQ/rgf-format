# RGF — Robotic GGUF Format v0.1 (draft specification)

**A self-modifying model artifact format derived from GGUF.**

Status: draft, reference converter validated. Authors: ThinkingLabs.
License intent: MIT (format), MIT (reference implementation).

---

## 1. Purpose

GGUF is a passive weights container: the file cannot participate in its own
modification. Every Robotic-1 memory write today requires a patched runtime
that knows, externally, how to perform weight surgery. That knowledge — the
most important part of a learning model — lives outside the artifact.

RGF moves it inside. An RGF artifact carries:

1. **Weights** — same tensor layout discipline as GGUF (memory-mappable,
   quantized, little-endian, aligned).
2. **A declared plastic region map** — metadata describing which byte ranges
   of which tensors are writable memory capacity, so the knowledge of *where*
   memories live is part of the format, not of any runtime.
3. **An embedded executive** — sandboxed WebAssembly implementing the write
   machinery (probe planning, key capture, value write, verification,
   calibration, consolidation). The artifact knows *how* to modify itself.
4. **A memory ledger** — append-only records of every write, inside the file.
5. **Multi-component composition** — several cooperating models (language,
   vision encoder, audio, image generation) in one file with one memory space.

Any conforming runner — on a server, a laptop, a phone — loads one file and
gets both inference and learning. No external runtime, no configuration, no
compilation. The artifact is the machine.

## 2. Compatibility relationship with GGUF

RGF is a **strict superset** of GGUF v3:

- Every RGF file is a valid GGUF file. Legacy readers open it as a frozen
  model and never see the extensions (they live in namespaced metadata keys
  and appended records beyond the tensor region, exactly where GGUF already
  tolerates custom keys and trailing data).
- The magic stays `GGUF`; `rgf.version` in metadata declares the extension
  level. A hard fork of magic (`RGF1`) was considered and rejected: superset
  compatibility means existing tooling (llama.cpp stock, HuggingFace
  viewers, quantizers) works on RGF files unchanged, which is the adoption
  path.

## 3. File layout

```
[GGUF header]           magic, version, tensor_count, metadata_kv_count
[metadata KV]           standard keys + rgf.* namespaced keys (below)
[tensor infos]          standard GGUF tensor descriptors
[alignment padding]
[tensor data]           weights; plastic regions are inside declared tensors
[rgf records region]    append-only log of typed records (writes, WASM blobs,
                        consolidation checkpoints, ledger entries)
```

The records region is located through `rgf.records_offset` /
`rgf.records_length` metadata. Appending a record rewrites exactly those two
keys in place (fixed-size value slots) plus appends bytes at EOF — so writes
are O(record size), never a full-file rewrite. This is the mechanism already
proven in Robotic-1 (`vstrx-memory` records).

## 4. The plastic region map

```
rgf.plastic.version           u32     = 1
rgf.plastic.tensor.N          string  tensor name carrying memory rows/cols
rgf.plastic.tensor.N.rows     [u32]   row indices (dead-capacity rows)
rgf.plastic.tensor.N.cols     [u32]   column indices within rows
rgf.plastic.slots             u32     total memory slots (8 elements each)
rgf.plastic.slot_width        u32     elements per slot (default 8)
rgf.plastic.layers            [u32]   layers participating in memory writes
```

Memory slots are the unit of allocation: a fact occupies a contiguous run of
slots replicated across the declared layers. The allocator state (which slots
are live, which facts own them) is reconstructible purely from the ledger —
no hidden runner state. **The file is the whole truth.**

## 5. The embedded executive (WASM)

### 5.1 Why WebAssembly

- Architecture-independent: the same artifact learns on x86, ARM, phones.
- Sandboxed by construction: no host memory access, no syscalls, no network.
- Tiny host surface: runners implement ~10 host functions, nothing more.
- Mature toolchains: the memory machinery compiles from C/C++/Rust today.

### 5.2 Storage

```
rgf.exec.version              u32     = 1
rgf.exec.count                u32     number of embedded programs
rgf.exec.N.name               string  e.g. "memory-write", "consolidate"
rgf.exec.N.record             u64     offset in records region of the WASM blob
rgf.exec.N.hash               string  sha256 of the blob
rgf.exec.entrypoints          string  JSON: event -> program mapping
```

### 5.3 Host API (the contract runners implement)

```
rgf_host_probe_text(text_ptr, text_len, layer, out_ptr)  -> embedding capture
rgf_host_read_weights(tensor_id, offset, len, out_ptr)   -> dequantized floats
rgf_host_write_weights(tensor_id, offset, len, in_ptr)   -> quantized write
rgf_host_slot_alloc(count)                               -> first free slot run
rgf_host_slot_free(first, count)
rgf_host_ledger_append(type, payload_ptr, payload_len)
rgf_host_verify(prompt_ptr, expect_ptr, out_ptr)         -> behavioral check
rgf_host_log(level, msg_ptr, msg_len)
```

The runner freezes normal inference during a write window (exactly as the
Robotic-1 runtime does), runs the `memory-write` program, then resumes. The
program itself performs probing, key capture, weight surgery, verification
and calibration — the runner is deliberately dumb.

### 5.4 What this buys

- **Zero-config learning**: no environment variables, no calibration flags —
  the write parameters ship inside the program, validated at build time.
- **Upgradeable intelligence**: a better write algorithm is a new artifact
  build, not a new runtime install.
- **Auditability**: the exact code that modifies the model is in the model.

## 6. The memory ledger

Append-only records, msgpack or JSON-lines framed:

```
{type:"write", t, fact, terms, slots, layer_map_hash, verify_score}
{type:"consolidate", t, slots, factor}
{type:"correct", t, replaces, slots}
{type:"forget", t, slots, reason}
{type:"inhibit", t, eps, slot_set}
```

Ledger replay reconstructs memory state bit-exactly. The ledger is also the
training data of the model's own learning history — publishable science.

## 7. Multi-component composition

```
rgf.components                string  JSON array:
  [{"id":"thinker","arch":"tl-moe-30b-a3b","role":"language+reasoning"},
   {"id":"vision","arch":"tl-vit","role":"image/video encoder"},
   {"id":"audio","arch":"tl-audio","role":"audio encoder"},
   {"id":"talker","arch":"tl-talker","role":"speech synthesis"},
   {"id":"imagegen","arch":"zimage-dit","role":"image generation"}]
```

Tensor names are namespaced by component (`thinker.blk.23.ffn_down.weight`).
Memory writes target the thinker's plastic regions; other components are
frozen in v1. One memory space serves all modalities: a fact learned in
text is available when reasoning about an image.

## 8. Security model

- WASM sandbox: no ambient authority. Host functions are the only capability.
- `rgf-host` implementations MUST quantize-write only inside declared plastic
  regions; writes outside the map are rejected by the host, not by trust in
  the guest.
- Weight writes never execute during inference — only inside write windows.
- Hash-chain: each ledger record includes the hash of the previous one, so
  post-hoc tampering with memory history is detectable.

## 9. Reference implementation plan

1. `rgf-lib`: C library reading/writing the format (fork of gguf.cpp).
2. `rgf-runner`: llama.cpp-derived server loading RGF, implementing the host
   API against a wasm3/wasmtime embed.
3. `rgf-compile`: toolchain building the memory machinery to WASM.
4. Validation artifact: Robotic-1.5 on a 30B-A3B omni MoE thinker + 6B turbo diffusion image generator.

## 10. Migration from Robotic-1.0

Robotic-1 GGUFs already carry `vstrx-memory` records in the same append-only
discipline. A converter rewrites them into RGF records and synthesizes the
plastic map from observed write locations — no memory is lost in migration.


## 11. Hard requirements — the three structural risks (v0.1 resolution)

### 11.1 GGUF compatibility must be proven, not assumed (MUST)

Unknown metadata keys are ignored by GGUF readers by design, but trailing
bytes after the tensor region are NOT guaranteed to be tolerated by every
implementation. Before v1.0 freeze, the conformance suite must pass against
at minimum: llama.cpp stock loader, gguf-py GGUFReader, HuggingFace
hub gguf reader, and mmapped serving paths. Rules:

- the records region is only ever APPENDED at EOF; tensor data never moves
- readers that scan to EOF must not choke: every record carries a length
  prefix so unknown record types are skippable
- if any major reader rejects trailing data, fallback: records live in a
  declared padding region inside the file (pre-allocated journal area,
  sized in metadata), never beyond the original EOF

### 11.2 Transactional writes with journaling (MUST)

A crash between weight modification and ledger commit must never corrupt
the artifact. Write protocol:

```
1. BEGIN: append journal record {txid, planned weight edits, slots, hash}
2. APPLY: modify weights in place
3. LEDGER: append the write record referencing txid
4. COMMIT: append journal-commit marker {txid}
```

On load, the runner replays the journal: a txid with BEGIN but no COMMIT is
either rolled forward (edits reapplied from the journal, idempotently) or
rolled back (original bytes restored — the journal stores the pre-image of
every edited region). Roll-forward is the default since writes are
idempotent by construction. Journal records are checksummed individually.

### 11.3 The host is the only guardian (MUST)

The embedded executive is treated as potentially hostile code. The host
MUST enforce, on every single host call:

- write ranges: reject any write outside the declared plastic regions;
  range check is host-side integer arithmetic, never guest-supplied logic
- read ranges: reads outside plastic regions are allowed only for
  whitelisted probe tensors (attention/embedding inputs), never arbitrary
- probe budgets: probes per write window are capped (CPU denial-of-service)
- linear memory: the guest gets a fixed memory ceiling; no growth
- no host filesystem, network, or clock access beyond a monotonic counter
- ledger integrity: the host writes ledger entries itself from guest
  requests, validating schema; the guest cannot forge or rewrite history
- hash chain: host computes and embeds the chain hash, not the guest

The security boundary is exactly the host function list of section 5.3 —
nothing else crosses.
