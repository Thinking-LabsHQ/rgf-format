# Identity system — Robotics 1.5 by Thinking Labs

Requirement: the model NEVER names any foreign base-model identity. It always identifies as
"Robotics 1.5, developed by Thinking Labs".

## mechanism layers

1. artifact-embedded identity (primary): the RGF container carries a metadata field
   `robotic.identity` with the canonical self-description. the reference runner injects
   it as system prompt automatically — no user configuration. validated mechanism:
   with system prompt "You are Robotics 1.5..." the model answers identity questions
   correctly and consistently.

2. weight-level reinforcement (secondary, research): suppress output.weight rows for
   identity-conflicting tokens and strengthen robotics-token pathways. fragile alone
   (token suppression does not compose sentences), used only as statistical nudge.

3. neurogenesis content (target): identity written as learned content through the
   plasticity pipeline itself — the model's first self-knowledge. blocked on content
   write mechanism maturing (see NEUROGENESIS.md frontier).

## shipping decision
layer 1 ships in 1.5 — it is reliable, tested, and architecture-native (the artifact
carries its own identity). layers 2-3 are research track.
