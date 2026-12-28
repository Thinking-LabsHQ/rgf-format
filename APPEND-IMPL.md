# append-growth implementation plan (concrete)

## why required
stock gguf: exps tensors are 3d [w0,w1,nexp] stored contiguously mid-file — growth
means inserting bytes mid-file = full rewrite. disk-bound at ~150B/h and
storage-doubling. append-growth: new expert bytes go at END of file — growth writes
only the new bytes (1-2GB per cycle vs 24GB). 10-20x throughput, sustainable disk.

## fork design (llama.cpp)
key facts found: llama-model.cpp:1655 reads expert_count metadata into hparams.n_expert.
graph construction iterates experts 0..n_expert-1 using tensor row pointers.
the fork:
1. new metadata key `robotic.append_experts` (u32) — count of experts stored in
   append region beyond the standard tensor data
2. base gguf stays valid with n_expert = base+append count IF tensor infos are patched
   — NO: simpler design — fork treats exps tensors as SPARSELY MATERIALIZED:
   tensor info declares full nexp dims, but data region holds base experts; append
   index (in trailing kv) maps expert index -> file offset for experts >= base
3. loader change (llama-model-loader.cpp): when mapping exps tensor rows, for
   expert e >= materialized_base: use append index offset instead of computed
   contiguous offset. rows are accessed per-expert at load-inference time? — check:
   ggml mulmat reads rows directly from mmap — YES expert rows accessed individually
   at runtime (only top-k experts touched). so the redirect is per-expert cheap.
4. growth writer: appends clone bytes at EOF + updates append index + bumps counts.
   file grows by exactly the new bytes. zero rewriting.

## estimated scope
loader patch ~150 lines, writer tool ~100 lines (python, existing codec),
validation suite reuse existing. the critical unknown: exact tensor row access
pattern in ggml-cpu mulmat for moe — confirm before writing (read ggml moe path).
