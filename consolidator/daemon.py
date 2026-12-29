import os
"""consolidation daemon — the automated perpetual learning loop.

cycle per fact:
  1. absorber supplies a cross-validated fact (question/answer form)
  2. pick a dormant newborn expert (allocated round-robin per layer)
  3. gradient consolidation: train expert weights (pos CE + ctrl KL)
  4. router margin training on captured states (answer-span positions)
  5. fold back into GGUF + write trained router row
  6. behavioral spot-check; on failure re-dormant (reversible)

amortization: ctrl reference states are computed once per batch and reused
across facts. the cycle is the gate: nothing awakens unconsolidated.
status: components validated individually 2025-12-28; integration in progress.
"""
CYCLE_STATE=os.path.expanduser('~/robotic-lab/models/robotic15/cycle-state.json')
