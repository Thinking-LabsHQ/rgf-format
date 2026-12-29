# Web Absorption — native internet learning in RGF
ThinkingLabs, 2025-12-28

## Constraint and opportunity
A neural network cannot do networking — no weight tensor emits packets. But RGF
(unlike GGUF) embeds executable WASM inside the artifact. The absorber therefore
lives INSIDE the model file as native code: no external APIs, no API keys, no
dependency on Google/OpenAI/Bing. Public web only.

## Architecture (in-artifact module: absorb.wasm)
1. **fetcher** — HTTP/HTTPS client (WASI sockets or host-imported net fn).
   Search via DuckDuckGo HTML endpoint (no API, whole internet). Sources: ALL of
   the public web — news outlets, official institution sites, encyclopedias.
   Wikipedia is just ONE source among many, never the sole authority: it is
   user-editable and therefore untrusted alone. No keys, no accounts.
   Rate-respectful (max 1 req/2s per host).
2. **extractor** — html→text, then fact mining: patterns of the form
   "X is the Y of Z", "the capital of Z is X", numeric/dated facts. Output:
   candidate facts (subject, relation, object, source-url).
2b. **cross-validation (anti-manipulation)** — a fact is written ONLY when at
   least 2-3 independent sources agree on it. Extracted candidates are compared
   across unrelated domains; single-source claims, wiki-only claims, and
   conflicting values are discarded. The web is adversarial; consensus is the filter.
3. **novelty filter** — the absorber queries the model itself: does it already
   know the fact? (ask in fresh context; if it answers correctly, skip).
   Only novel facts proceed — learning means acquiring what was unknown.
4. **safety filter** — facts about real private persons, credentials, or
   user-session content are NEVER written. Only public, factual, non-sensitive
   world knowledge. No user data is absorbed: the model learns capabilities and
   world facts, not the user.
5. **writer** — the factwrite pipeline (validated 2025-12-28):
   chained semantic keys in a dormant clone expert: opener unit + answer-slot
   unit + awake router row for the trigger context. Written directly into the
   artifact's own weight bytes in place. The model file IS the memory.
6. **verifier** — after each write, fresh-context behavioral test: ask the
   question, check the fact is produced, ask controls, check zero damage.
   Failed writes are rolled back from the pre-write backup region.

## Scaling properties
- Each fact costs one clone expert's 2-3 hidden units at one layer (of 768 units,
  47 layers, hundreds of dormant experts): capacity is effectively unbounded.
- Facts accumulate inside the artifact itself — it grows smarter while idle.
- Throughput target: write+verify cycle ~2-4 minutes on CPU hardware of this
  class; dominated by probe captures, not disk.

## Status
- factwrite.py: automated writer, validated on 2 simultaneous facts
  (Zorblaxia→Rexor, Valdoria→Miriam) with clean controls.
- fetcher/extractor/novelty/safety: spec'd here, implementation next.
