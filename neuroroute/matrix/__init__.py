"""Final sessions: the outcome matrix (what small / medium / strong each answered, and whether it was right).

Modules:
- routing_diff: rebuild the 64 final-1 plans with the current code and compare them with what final-1 recorded.
- sources:      download + sample the public datasets (JSON/CSV only, never pickle) and the product questions.
- graders:      letter / numeric / non-refusal / high-risk rubric graders for matrix questions.
- splits:       stratified 60/20/20 splits per source, frozen test split (SHA-256), guarded loader.
- quota:        our own daily token counter per model + per-minute token window (Groq headers are per MINUTE).
- collector:    one "tier outcome" per (question, tier): v1 plan, tools kept, answering model forced.
- report:       accuracy / cost per tier, oracle, disagreement rates, audit sheet.
"""
