# Routing memory (P10)

NeuroRoute writes one JSON line here for every finished **adaptive** request when routing memory is on:

- `real.jsonl` - requests that used real models
- `mock.jsonl` - requests in mock mode (`NEUROROUTE_MOCK=true`)

The two are never mixed (a line whose `mock` flag does not match its file is ignored).
Both files are git-ignored: they contain the (normalised, key-redacted) text of the questions people asked.

A record holds only what NeuroRoute saw at runtime: category, task type, the first tier, first-pass heuristic
confidence and acceptance, whether it escalated and what the escalation changed, the final tier, the
termination reason, estimated cost and latency, and what memory changed for that request. It never holds a
benchmark grade or an expected answer.

Not written: baselines, requests with memory off (`"use_memory": false`, or `memory.enabled: false` in
`config/settings.yaml`), and failed requests (a model call failed, no answer, deadline exceeded).

Inspect: `GET /memory/stats`. Delete everything: `POST /memory/reset?confirm=true`.
Benchmark mode `adaptive_memory` uses its own file per run: `results/<run>/memory.jsonl`, starting empty.
