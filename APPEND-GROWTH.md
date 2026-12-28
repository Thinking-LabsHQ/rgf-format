# append-only neurogenesis architecture (design)

physical rewrite (current) costs O(file size) per growth op. at 30B params doubling
hourly, the file outgrows any disk and copy cost dominates. the scalable design:

## rgf-native growth regions

the rgf container already separates components by index. neurogenesis appends:

1. GROWTH REGION: new expert tensors appended at end of file, byte-aligned, never
   touching existing bytes. tensor naming: blk.L.ffn_gate_exps.gen<N>.weight
2. INDEX UPDATE: the rgf index (json, at end) records the generation table:
   which layers grew, how many experts per generation, byte offsets
3. LEDGER ENTRY: hash-chained record of the growth event (params, provenance,
   benchmark deltas)

the runner (rgf-native fork) reads the generation table and treats expert count
as base + sum(generations) per layer, routing across the union. memory cost of
append: zero copy of existing data.

## throughput math (this machine)

pure append = clone bytes only, no file rewrite:
- clone generation: memcpy at ~1-2GB/s effective (numpy concat for router rows negligible)
- 60B params at q4k/q6k ≈ 34GB ≈ 20-35s of pure io
- theoretical ceiling here: ~6000B+ params/hour io-bound
- practical ceiling lower due to content generation (differentiation, verification)

## what blocks it

the rgf-native runner does not exist yet. stock llama.cpp cannot read appended
tensors. two paths:
1. fork llama.cpp: teach the loader to merge generation tables at load time
   (moderate surgery in llama-model-loader + model tensor creation)
2. periodic compaction: append-mode between compactions, physical rewrite as
   scheduled maintenance (keeps stock compatibility, amortizes cost)

path 2 is the pragmatic bridge: append hourly, compact daily.
