# Experiment tooling

Scripts from the format research iterations. Each is a standalone experiment
artifact; the validated machinery they converged into lives in the reference
executor (`rgfhost.py`) and the embedded executive (`src/lib.rs`).

| Script | What it does |
|---|---|
| `absorb.py` | absorb: end-to-end web learning. fetch -> extract -> novelty check -> factwrite -> verify. |
| `awaken.py` | awakening writes — raise dormant clones selectively for a domain. |
| `benchgen.py` | intelligence measurement harness — fixed eval set, exact scoring. |
| `benchhard.py` | harder intelligence benchmark — targets ~50-70% baseline so improvement is measurable. |
| `benchnew.py` | frontier difficulty benchmark — targets 40-70% on the 30b thinker. |
| `distwrite.py` | distwrite: distributed fact writing — native-style redundancy. |
| `dormant.py` | dormant-birth neurogenesis: clones born with suppressed routing. |
| `evo.py` | evolutionary write search — overnight loop. |
| `evo2.py` | evo2: proper evolutionary search with inheritance. |
| `factwrite.py` | factwrite: write a retrievable fact into a clone expert via chained semantic keys. |
| `growthdaemon.py` | continuous neurogenesis growth daemon for robotic-1.5. |
| `growthloop.py` | continuous growth loop — runs cycles back-to-back with disk guard. |
| `h1exper.py` | H1 experiment: natural expert amplification. |
| `hebbwrite.py` | hebbian content writer — differentiates clone experts toward domain statistics. |
| `knowinject.py` | knowledge injection with measurement calibration. |
| `learncycre.py` | autonomous neurogenesis learning cycle: |
| `leastsq.py` | least-squares rank-1 content write experiment. |
| `moesurgery.py` | moe memory surgery on the omni thinker (q4_k/q6_k experts, f32 router). |
| `neurogen.py` | neurogenesis engine — byte-level GGUF rewriter with expert-clone growth. |
| `nightsearch.py` | overnight automated neurogenesis content search. |
| `rgfcompose.py` | rgf-compose: pack component ggufs into a single .rgf container. |
| `rgfmulti.py` | multi-fact RGF write test: several facts through the executor in one session |
| `rgfrun15.py` | rgfrun15: run robotic-1.5 from the single .rgf artifact. |
| `syncbrain.py` | syncbrain: copy the surgery working brain (cache/thinker.gguf) back into the |
| `webabsorb.py` | webabsorb: continuous whole-web absorption loop. |
