# NeuroRoute — Architecture

NeuroRoute decides **per request** how much computation to spend. A fixed pipeline does
`Input → Model → Output` every time. NeuroRoute does:

```
Input → Analyze → Estimate complexity → Plan a graph → Execute graph → Check confidence → Escalate or finish
```

Spec sources: `docs/MASTER_PROMPT.md` (sections 4, 6, 7, 8 and 10) and the fixed technical decisions in
`CLAUDE.md`. Where they disagree, the fixed decisions win (for example: no LiteLLM, no ChromaDB).

---

## 1. Components

| # | Component | Module | What it does |
|---|-----------|--------|--------------|
| 1 | Config | `neuroroute/core/config.py` | Loads `.env` (roles, keys, mock flag), `config/settings.yaml` (estimator weights, budgets, retrieval), `config/confidence.yaml` (confidence weights + thresholds) and `config/pricing.yaml`. |
| 2 | Schemas | `neuroroute/core/schemas.py` | All Pydantic v2 models (`extra="forbid"`): request, analysis, complexity, plan, node result, trace. |
| 3 | Model adapter | `neuroroute/adapters/` | One `OpenAICompatAdapter` (official `openai` SDK, any base URL) plus a `MockAdapter`. Handles timeout, retries, throttling, usage capture and key redaction. Also `transcribe()` for the AUDIO role (Session 2). |
| 4 | Input analyzer | `neuroroute/analysis/analyzer.py` | Detects modality (text / image / audio) and task type (conversation, factual, math, knowledge, document, image, code/tool, multi-step). `analysis/audio.py` checks a recording (format, size, WAV length) before any call. |
| 5 | Complexity estimator | `neuroroute/analysis/estimator.py` | Rule-based features → score 0–1, category, flags and human-readable reasons. **No LLM call.** |
| 6 | Budget manager | `neuroroute/planning/budget.py` | Tracks max/used model calls, escalations, tokens, estimated and actual cost and the latency deadline. Answers "can I afford X?". |
| 7 | Component registry | `neuroroute/planning/registry.py` | Enum of allowed node types and their runner functions. Nothing outside it can run. |
| 8 | Planner | `neuroroute/planning/planner.py` | Deterministic policy: (estimate + budget) → validated `ExecutionPlan`. Also offers a dry run. |
| 9 | DAG executor | `neuroroute/execution/executor.py` | Plain Python. Runs plan nodes in topological order, evaluates conditions and records every node result. |
| 10 | Outer loop | `neuroroute/execution/graph.py` | LangGraph `StateGraph`: analyze → plan → execute → evaluate → escalate / finalize. |
| 11 | Retrieval | `neuroroute/components/retrieval.py` | rank-bm25 over `data/docs/` with paragraph chunks (overlapping) and a relevance gate. |
| 12 | Calculator | `neuroroute/components/calculator.py` | Safe `ast` evaluator with a whitelist. Never `eval`/`exec`/`subprocess`. |
| 13 | Vision | `neuroroute/execution/executor.py` (vision node) | Sends image + question to `VISION_LLM` only, as a base64 data URL. |
| 14 | Confidence evaluator | `neuroroute/evaluation/confidence.py` | Weighted heuristic score from several signals, with each signal shown. |
| 15 | Verifier | `neuroroute/evaluation/verifier.py` | `VERIFIER_LLM` (different model family) returns strict JSON `{"verdict": supported/unsupported/unsure, "issues": [...]}`. Invalid JSON = verdict missing, never a pass. |
| 16 | Escalation controller | `neuroroute/evaluation/escalation.py` | Failed signals → fix → budget check → amended plan (original kept). |
| 17 | Tracing | `neuroroute/observability/tracing.py` | One JSON line per request in `data/traces/YYYY-MM-DD.jsonl`. |
| 18 | API | `neuroroute/api/main.py` | FastAPI: `/health`, `/plan`, `/plan/live`, `/route`, `/route/stream`, `/baseline`, `/traces`, `/ops/live`, `/memory/stats`, `/memory/reset`. |
| 19 | Benchmark | `neuroroute/benchmark/` | Baselines, 44 dev + 20 frozen held-out cases, graders, the runner and charts. |
| 20 | Dashboard | `dashboard/app.py` | Streamlit, talks to the API over HTTP only. |
| 21 | Routing memory (P10) | `neuroroute/learning/memory.py` | Remembers how its own past requests went (first tier, confidence, escalation, cost, latency) and lets similar past requests move the starting tier ±1. No benchmark labels. See section 9. |
| 22 | Backup model (fallback) | `neuroroute/adapters/factory.py` (`FallbackAdapter`) | Optional `*_FALLBACK_PROVIDER/MODEL` per role: used only on 429 / 5xx / timeout / connection errors, one try, budget-checked before it is sent, never mock. Traced and labelled. |
| 23 | Answer cache | `neuroroute/api/cache.py` | Same question again within 1 h: answered from memory, 0 calls, $0, original numbers shown. `no_cache` / Run fresh skips it. |
| 24 | Public-demo limits | `neuroroute/api/demo_limits.py` | Only with `NEUROROUTE_PUBLIC_DEMO=true`: 6/min and 300/day for all visitors, 15 per visitor per 10 min, smaller inputs, no memory reset, own traces only. |
| 25 | Hosted start | `scripts/start_hosted.py` | Render: API on 127.0.0.1:8000 (private) + dashboard on the public port; if one stops, both stop. |
| 26 | Learned router (Final Prompt 2) | `neuroroute/learning/router_model.py` (+ `router_data.py`, `router_eval.py`) | Policy `learned` only (`NEUROROUTE_POLICY`; default `v1`): picks the answering tier by p_t - lambda*c_t from a logistic prior + BM25 kNN over the outcome matrix. Guardrails, tools and the budget fit stay rules. Experimental: not promoted on test (section 10). |
| 27 | Run events (Final Prompt 3) | `neuroroute/core/events.py` | Optional `on_event` callback on the router, LangGraph loop and executor: `RunEvent {seq, t_ms, type, data}`. Counts, plans, node results and redacted 200-char output summaries only. None = nothing changes. |
| 28 | Live stream + $0 preview (Final Prompt 3) | `neuroroute/api/main.py` (`/route/stream`), `neuroroute/api/live_plan.py` (`/plan/live`) | SSE while a request runs; instant plan preview with feature spans, layers, estimated cost/latency vs always-strong, budget feasibility and the learned router's view. No model call in the preview. |
| 29 | Public-safe API (Final Prompt 3) | `neuroroute/api/public.py`, `neuroroute/api/ops.py` | `NEUROROUTE_PUBLIC_API=true`: per-client limits, view tokens for traces, admin endpoints and docs off, security headers, stream cap; `/ops/live` totals without prompt text. |
| 30 | Web console (Final Prompt 4) | `neuroroute/web/` (+ `neuroroute/api/proof.py`, `scripts/build_web_brand.py`) | Single-page app served by FastAPI at `/` (plain HTML/CSS/ES modules, no build step, self-only CSP): Live, Race, Proof, Ops, My runs, How it works. See section 12. |

The benchmark always runs with the cache and the backup models **off** (`run.json`: `cache: false, fallback: false`).

### The eight registered components (MASTER_PROMPT 4E + the brief's medium tier + audio)

| Node type | Backed by | Configured by |
|-----------|-----------|---------------|
| `llm_small` | SMALL_LLM | `SMALL_LLM_PROVIDER`, `SMALL_LLM_MODEL` |
| `llm_medium` | MEDIUM_LLM | `MEDIUM_LLM_PROVIDER`, `MEDIUM_LLM_MODEL` |
| `llm_strong` | STRONG_LLM | `STRONG_LLM_PROVIDER`, `STRONG_LLM_MODEL` |
| `vision` | VISION_LLM | `VISION_LLM_PROVIDER`, `VISION_LLM_MODEL` |
| `retrieve` | BM25 index | `config/settings.yaml` → `retrieval.*` |
| `calculator` | safe ast evaluator | `config/settings.yaml` → `calculator.*` |
| `verify` | VERIFIER_LLM | `VERIFIER_LLM_PROVIDER`, `VERIFIER_LLM_MODEL` |
| `transcribe` (Session 2) | AUDIO (Groq `whisper-large-v3-turbo`) | `AUDIO_PROVIDER`, `AUDIO_MODEL` (optional role: voice input off when empty) |

**Audio (Session 2).** A request may carry `audio_b64` + `audio_format` (flac, mp3, mp4, mpeg, mpga, m4a, ogg, wav,
webm; max 5 MB, max 60 s in `config/settings.yaml` -> `audio`). The recording is transcribed in the **analyze**
step, because the complexity estimator needs text: format / size / WAV length are checked first (no call), then the
budget is asked whether one transcription fits (1 model call + its cost), then the AUDIO role transcribes it. The
router then works on `typed text + "\n\n" + transcript`, and from there routing is **exactly the same as for
text**. The plan starts with node `n0` (`transcribe`, already executed, no dependencies); every first node depends on
it. Rules: `transcribe` is allowed only as the first node and only when the request has audio; escalation never
re-transcribes (an amended plan reuses the transcript); the fixed pipeline transcribes too (its own call), so Compare
stays like-for-like; `/plan` (dry run, no calls) refuses audio with a 400. If nothing usable was heard (no speech,
transcription failed, too long, budget refused), the plan is only `n0` and the request stops with
`termination_reason` `empty_transcript` / `unrecoverable_error` / `audio_too_long` / `budget_exhausted`. Cost =
billed seconds / 3600 x the per-hour price in `pricing.yaml` -> `audio_models` (billed seconds = max(length, 10 s)).
The audio bytes are never written to traces, routing memory or logs; the trace keeps length, billed seconds,
latency, cost, word count, no_speech and the (redacted) transcript. Audio is not part of the benchmark.

A `synthesize` node type is added only if a later phase genuinely needs one.

### Text model tiers (from the brief's example)

| Complexity category | Default text model | Brief example |
|---------------------|--------------------|---------------|
| `trivial`, `simple` | `llm_small` (gpt-oss-20b · low) | Easy → small model |
| `moderate` | `llm_medium` (gpt-oss-120b · low), with RAG when the probe says the documents are relevant | Moderate → RAG + medium model |
| `complex` | `llm_strong` (gpt-oss-120b · medium locally, · high on the host and in final-1) | — |
| `high_risk` | `llm_strong` + `verify` (a second model from a different family) | High-risk → multiple models + verification |

The escalation ladder goes one step up: small → medium → strong. One exception: if the failed
signals are serious (verifier said UNSUPPORTED, or a high-stakes request), a small or medium answer
jumps straight to strong. That matters because only 1 escalation is allowed.

---

## 2. Data flow

```
                 POST /route {text, image_b64?, audio_b64?, audio_format?, budget_preset?, confidence_threshold?}
                                     │
                    ┌────────────────▼────────────────┐   LangGraph StateGraph (outer loop)
                    │ analyze   [audio: check → budget │   Session 2: n0 transcribe (AUDIO role) FIRST;
                    │            → transcribe → text]  │   no speech → stop (plan = n0 only)
                    │           InputAnalyzer          │   modality, task type
                    │           ComplexityEstimator    │   score, category, flags, reasons
                    ├──────────────────────────────────┤
                    │ plan      Planner + Budget       │   ExecutionPlan (validated)
                    │           rule tier → ROUTING MEMORY (read: ±1 tier, P10) → budget fit
                    ├──────────────────────────────────┤
                    │ execute   DAG executor           │   runs nodes in topological order
                    │             (n0 transcribe →) retrieve / calculator / vision / llm_* / verify
                    ├──────────────────────────────────┤
                    │ evaluate  ConfidenceEvaluator    │   heuristic score + signals
                    └───────┬───────────────┬──────────┘
          confidence ≥ threshold         confidence < threshold
          OR escalations used up                 │
                    │                ┌───────────▼───────────┐
                    │                │ escalate              │  failed signals → fix
                    │                │  budget check         │  can't afford → stop:
                    │                │  amended plan         │  low_confidence,
                    │                └───────────┬───────────┘  budget_exhausted
                    │                            │ → execute → evaluate (max 1 time)
                    ▼
                finalize → trace line (JSONL) → ROUTING MEMORY (write 1 record, P10) → response
```

Around this loop: the API answers a repeated question from the **answer cache** (no loop at all) and, on the public
link, applies the **demo limits** before anything runs. Inside any model call, a busy or down provider can hand the
call to the role's **backup model** (if one is set and the budget allows).

Routing memory is used only when it is on for the request (`memory.enabled` in settings, or `"use_memory"` in
the request body). Off = it is neither read nor written. Baselines never touch it.

Baseline modes skip analyze/plan/escalate and run a fixed pipeline
(`retrieve top-k → STRONG_LLM`, or `VISION_LLM` for images; an audio request is transcribed first, `n0 → n1 → n2`). They write traces in the same format, so
the benchmark compares like with like.

---

## 3. The ExecutionPlan schema (in plain words)

An `ExecutionPlan` is a small JSON document that says **what will run, in what order, under what
condition, and why**. It is a strict Pydantic v2 model with `extra="forbid"`, so any unexpected field
is rejected.

**Top-level fields**

- `plan_id`: unique ID of this plan. An amended plan gets a new ID.
- `request_id`: the request this plan belongs to.
- `amends_plan_id`: `null` for the first plan. For an escalation plan, the ID of the plan it replaces
  (the original plan is kept in the trace).
- `mode`: `adaptive`, `baseline_strong`, `baseline_medium` (P8) or `baseline_small`.
- `complexity`: `{score, category, task_type}`, copied from the estimator.
- `routing_decisions`: a list of `{decision, choice, reason}`, one for each choice the planner made
  (which model, retrieval yes/no, tool yes/no, verifier yes/no, which budget).
- `nodes`: a list of `PlanNode` (described below).
- `answer_node`: the ID of the node whose output becomes the answer. If that node is skipped, the
  executor uses the last executed node that produced text.
- `budget`: `{preset, max_model_calls, max_escalations, max_total_tokens, max_cost_usd, latency_deadline_ms}`.
- `estimate`: `{model_calls, input_tokens, output_tokens, cost_usd, prices_known}` for the primary path (fallback branches excluded), at reference prices. The planner uses it to fit the plan to the budget.
- `verification_required`: whether a `verify` node is part of the plan.
- `confidence_threshold`: the minimum heuristic confidence needed to accept the answer.
- `overrides`: any per-request override of the preset or the threshold (also written to the trace).
- `stopping_conditions`: values from a fixed enum: `confidence_met`, `max_escalations_reached`,
  `budget_exhausted`, `deadline_exceeded`, `unrecoverable_error`.

**PlanNode**

- `id`: short unique string (`n1`, `n2`, …).
- `type`: **only** a value from the registry enum: `retrieve | calculator | vision | llm_small | llm_medium | llm_strong | verify | transcribe`.
- `depends_on`: list of node IDs that must finish first.
- `condition`: one value from a fixed enum: `always`, `if_retrieval_relevant`, `if_retrieval_not_relevant`,
  `if_tool_succeeded`, `if_tool_failed`.
- `params`: a small dictionary of options (for example `top_k`, `task`, `use_context_from`). It is
  validated per node type and never contains code.

**Validation rules (a plan is rejected if any rule fails)**

1. Every `type` is a registered type.
2. Node IDs are unique.
3. Every `depends_on` entry refers to a node in the same plan.
4. The graph has no cycles (checked with a topological sort).
5. `answer_node` exists.
6. Conditions make sense: `if_retrieval_*` needs a `retrieve` node among the node's ancestors, and
   `if_tool_*` needs a `calculator` node among them.
7. Budget numbers are positive and `max_escalations ≤ 1`.
8. (Session 2) `transcribe` only as the first node, with no dependencies and condition `always`; the executor
   refuses a plan with a `transcribe` node when the request has no audio.

**Dependency semantics (as implemented in P2):** nodes run in topological order. A node runs when its condition is true and its *required* inputs executed: the calculator needs its expression node, `phrase_tool_result` needs the tool result, and `verify` needs at least one executed answer node. Retrieval context is *optional*: if retrieval did not run or was not relevant, an answer node runs without context. So a `verify` node that depends on both branches of a conditional runs after whichever branch executed. A budget check happens before every model call; if it fails, execution stops and the remaining nodes are recorded as skipped. Node statuses: `executed`, `skipped`, `failed`, `not_implemented` (stub).

**Node results** (recorded by the executor for every node, including skipped ones):
`{node_id, type, status: executed|skipped|failed, reason, output_summary, model, input_tokens,
output_tokens, latency_ms, cost_usd, error}`.

---

## 4. Example plans

These examples show the target shape. Exact numbers come from `config/settings.yaml`.

### 4.1 Greeting: `"Hi there! How are you?"`

Estimator: score 0.05, `trivial`, task `general_conversation`, no retrieval (BM25 probe score near 0),
no tool, no verification.

```json
{
  "plan_id": "pl_7f2a",
  "request_id": "req_01",
  "amends_plan_id": null,
  "mode": "adaptive",
  "complexity": {"score": 0.05, "category": "trivial", "task_type": "general_conversation"},
  "routing_decisions": [
    {"decision": "model", "choice": "llm_small", "reason": "trivial conversational input; no reasoning markers"},
    {"decision": "retrieval", "choice": "skip", "reason": "BM25 probe 0.02 < gate 0.35"},
    {"decision": "tool", "choice": "skip", "reason": "no math or code markers"},
    {"decision": "verification", "choice": "skip", "reason": "not high-stakes, complexity < 0.6"}
  ],
  "nodes": [
    {"id": "n1", "type": "llm_small", "depends_on": [], "condition": "always", "params": {"task": "answer"}}
  ],
  "answer_node": "n1",
  "budget": {"preset": "normal", "max_model_calls": 6, "max_escalations": 1,
             "max_total_tokens": 12000, "max_cost_usd": 0.01, "latency_deadline_ms": 60000},
  "verification_required": false,
  "confidence_threshold": 0.6,
  "overrides": {},
  "stopping_conditions": ["confidence_met", "max_escalations_reached", "budget_exhausted", "deadline_exceeded"]
}
```

### 4.2 Handbook question: `"Explain who is eligible for Acme's parental leave and how long it lasts."`

Estimator: score 0.40, `moderate`, task `document_query`, retrieval needed (BM25 probe is high),
"explain" counts as a multi-step marker. This is the brief's "moderate → RAG + medium model" path.

```json
{
  "plan_id": "pl_91c0",
  "request_id": "req_02",
  "amends_plan_id": null,
  "mode": "adaptive",
  "complexity": {"score": 0.40, "category": "moderate", "task_type": "document_query"},
  "routing_decisions": [
    {"decision": "retrieval", "choice": "retrieve", "reason": "BM25 probe 0.71 ≥ gate 0.35; mentions company policy"},
    {"decision": "model", "choice": "llm_medium", "reason": "moderate: needs to combine 2 facts from context; small model risks missing one"},
    {"decision": "fallback", "choice": "llm_strong if retrieval not relevant", "reason": "without context the answer must come from general knowledge"},
    {"decision": "verification", "choice": "skip", "reason": "low stakes, not high_risk"}
  ],
  "nodes": [
    {"id": "n1", "type": "retrieve",   "depends_on": [],     "condition": "always",                    "params": {"top_k": 3}},
    {"id": "n2", "type": "llm_medium", "depends_on": ["n1"], "condition": "if_retrieval_relevant",     "params": {"task": "answer", "use_context_from": "n1"}},
    {"id": "n3", "type": "llm_strong", "depends_on": ["n1"], "condition": "if_retrieval_not_relevant", "params": {"task": "answer"}}
  ],
  "answer_node": "n2",
  "budget": {"preset": "normal", "max_model_calls": 6, "max_escalations": 1,
             "max_total_tokens": 12000, "max_cost_usd": 0.01, "latency_deadline_ms": 60000},
  "verification_required": false,
  "confidence_threshold": 0.6,
  "overrides": {},
  "stopping_conditions": ["confidence_met", "max_escalations_reached", "budget_exhausted", "deadline_exceeded"]
}
```

Exactly one of `n2` / `n3` runs. The other is recorded as `skipped`, with the reason. If `n2` is
skipped, the answer comes from `n3`.

### 4.3 High-risk question: `"An employee on medical leave was fired. Does Acme's policy and the law allow this, and what should HR do?"`

Estimator: score 0.60, `high_risk`, task `document_query`. It has high-stakes words (medical,
legal) and several questions in one, so retrieval and verification are both needed.

```json
{
  "plan_id": "pl_c3d8",
  "request_id": "req_03",
  "amends_plan_id": null,
  "mode": "adaptive",
  "complexity": {"score": 0.60, "category": "high_risk", "task_type": "document_query"},
  "routing_decisions": [
    {"decision": "retrieval", "choice": "retrieve", "reason": "BM25 probe 0.58; refers to company policy"},
    {"decision": "model", "choice": "llm_strong", "reason": "high-stakes domain (medical, legal); 2 questions in one"},
    {"decision": "verification", "choice": "verify", "reason": "high_risk category always requires an independent verifier"},
    {"decision": "budget", "choice": "normal", "reason": "default preset; enough for strong model + verifier + 1 escalation"}
  ],
  "nodes": [
    {"id": "n1", "type": "retrieve",   "depends_on": [],     "condition": "always", "params": {"top_k": 5}},
    {"id": "n2", "type": "llm_strong", "depends_on": ["n1"], "condition": "always", "params": {"task": "answer", "use_context_from": "n1"}},
    {"id": "n3", "type": "verify",     "depends_on": ["n2"], "condition": "always", "params": {"evidence_from": "n1"}}
  ],
  "answer_node": "n2",
  "budget": {"preset": "normal", "max_model_calls": 6, "max_escalations": 1,
             "max_total_tokens": 12000, "max_cost_usd": 0.01, "latency_deadline_ms": 60000},
  "verification_required": true,
  "confidence_threshold": 0.7,
  "overrides": {},
  "stopping_conditions": ["confidence_met", "max_escalations_reached", "budget_exhausted", "deadline_exceeded"]
}
```

**Note (P3, real corpus):** with the real BM25 probe, this exact high-risk question scores 0.23 (below the 0.35 gate),
because its key words (fired, law, medical, HR) are not in the Kestrel documents. So the live plan is
`llm_strong -> verify` without retrieval. A high-risk question that IS covered by the documents (for example,
about security incident rules) gets `retrieve -> llm_strong -> verify` as shown above.

These three plans have different nodes, different edges and different conditions. That is the
"graph genuinely differs" requirement (MASTER_PROMPT 4D).

---

## 5. Key mechanisms in simple words

- **Complexity score.** Each feature adds a weight (image +, math +, multi-step +, high-stakes ++,
  code +, ambiguity +, length a little). The total is clipped to the range 0–1 and mapped to a category
  using thresholds from config. Every feature that fired becomes a reason string, so a judge can read
  *why*.
- **Retrieval probe.** Before planning, the query is scored against the BM25 index (cheap, no LLM).
  A high score means "our documents probably know about this".
- **Relevance gate.** After the retrieve node runs, `normalised_top_score` and `query_term_coverage`
  are combined. Below the threshold, the context is marked not relevant and conditional nodes react
  to that.
- **Heuristic confidence.** A weighted average of signals (retrieval relevance, tool success, tool
  result in answer, output validity, hedging, answer–question overlap, verifier verdict). The weights
  come from config. Signals that don't apply (for example, no tool used) are left out and the
  remaining weights are re-normalised. **It is a heuristic, not a calibrated probability.**
- **Sub-question coverage (P4).** For a multi-part question, each part is checked against the retrieved
  chunks. A part is *missed* when the top-k chunks cover < 34% of its words while the top 6 cover ≥ 67%
  (the documents have it; the first retrieval ranked the other part higher). This is the `retrieval_parts`
  confidence signal. It needs no LLM, so it behaves the same in mock and real mode.
- **Escalation.** Failed signal → fix: `low relevance` → widen retrieval (bigger `top_k`) or switch to
  the strong model without context; `small/medium model + weak answer` → one tier up (see the ladder
  in section 1); `high-stakes, no
  verifier` → add `verify`; `verifier said UNSUPPORTED` → `llm_strong` with the evidence. Before
  running, the budget manager prices the amended plan. If it can't pay, the system stops with
  `low_confidence=true` and `termination_reason="budget_exhausted"`.
- **Cost.** Tokens come from the API `usage` field. Cost = tokens × reference prices in
  `config/pricing.yaml` ("estimated cost at reference prices"). Free-tier calls really cost $0. The
  estimate shows what the same traffic would cost on a paid plan.
- **Mock mode.** `NEUROROUTE_MOCK=true` → `MockAdapter` gives deterministic `[MOCK] ...` outputs,
  and every trace and benchmark row has `mock=true`. With mock off, a missing key is a hard error.
  Mock is never used as a silent fallback.

---

## 6. Folder layout

```
NeuroRoute/
├─ neuroroute/
│  ├─ core/           config, schemas, redaction
│  ├─ adapters/       OpenAI-compatible adapter, mock adapter, role factory
│  ├─ analysis/       input analyzer, complexity estimator
│  ├─ planning/       registry, planner, budget manager
│  ├─ execution/      DAG executor, LangGraph outer loop
│  ├─ components/     retrieval, calculator, vision
│  ├─ evaluation/     confidence, verifier, escalation
│  ├─ observability/  JSONL tracing
│  ├─ learning/       routing memory (P10)
│  ├─ api/            FastAPI app, answer cache, public-demo limits
│  └─ benchmark/      baselines, dataset loader, graders, runner, charts
├─ dashboard/         Streamlit app (P6)
├─ scripts/           smoke test, image generator, demo
├─ config/            settings.yaml, pricing.yaml
├─ data/
│  ├─ docs/           8–10 fictional company documents (P3)
│  ├─ images/         generated test images (P3)
│  ├─ eval/           44 dev cases + 20 frozen held-out cases
│  ├─ traces/         JSONL traces (git-ignored)
│  └─ memory/         routing memory: real.jsonl / mock.jsonl (git-ignored, README kept)
├─ results/           benchmark CSV/JSON + charts (raw/ git-ignored)
├─ tests/             pytest, mock mode, no network
└─ docs/              PROBLEM_STATEMENT.md, MASTER_PROMPT.md
```

---

## 7. Official brief (`docs/PROBLEM_STATEMENT.md`) → where it is handled

| Brief item | NeuroRoute |
|------------|------------|
| Which model should run | Planner `model` decision: `llm_small` / `llm_medium` / `llm_strong` / `vision`, each with its reasoning effort |
| Whether retrieval is necessary | BM25 probe in the estimator + relevance gate after `retrieve` |
| Whether vision/audio processing is required | Vision: `vision` node. Audio (Session 2): `transcribe` node `n0` (AUDIO role, Groq Whisper), then routed as text |
| Whether an external tool should be invoked | `calculator` node |
| Whether another model should verify | `verify` node with VERIFIER_LLM (different model family) |
| How much computational budget | Budget presets `normal` / `tight` + per-request override |
| When the system should stop reasoning | `stopping_conditions` + escalation controller (confidence met, max 1 escalation, budget exhausted, deadline) |
| Easy → small model (~120 ms) | `trivial`/`simple` → `llm_small` (greeting plan 4.1) |
| Moderate → RAG + medium model (~600 ms) | `retrieve` → `llm_medium` (MEDIUM_LLM, gpt-oss-120b · low), with `llm_strong` as fallback (plan 4.2) |
| High-risk → multiple models + verification (~2.5 s) | `retrieve` → `llm_strong` → `verify` (plan 4.3) |
| ≥3 components/models, dynamic routing, confidence, cost/latency tracking, automatic escalation, measurable improvement over a fixed pipeline | 8 registered components (incl. `transcribe`); planner; heuristic confidence; per-node tokens/latency/cost in traces; escalation controller; benchmark `results/final-1` vs `baseline_strong` / `baseline_medium` / `baseline_small` |

The latency figures in the brief are illustrative. We report the **measured** latencies, whatever
they turn out to be.

### $0 budget strategy (the team is a student with no paid API budget)

- **Only free tiers.** Groq (primary) and Gemini (backup) offer free API keys. No role ever needs a
  paid key. Real spend is $0. "Estimated cost at reference prices" shows what the same traffic
  *would* cost on paid plans, which is how the cost-reduction claim is still measurable.
- **Mock mode for everyday work.** All tests and most development run with `NEUROROUTE_MOCK=true`
  (no network, no quota used). Real calls are only for smoke tests, demos and the benchmark.
- **Respect the free-tier limits.** A per-provider RPM throttle, at most 2 retries that honour
  `Retry-After`, and a clear error (not a silent mock) when a daily limit is hit.
- **Spread the load.** The biggest free-tier risk is the daily token limit of each model, especially qwen3.8-27b, which serves 2 roles (vision, verifier) and so shares one quota. Mixing
  tiers (small/medium for easy requests) is itself what NeuroRoute is for, and keeps us under the limit.
- **Benchmark in small batches.** The P5 runner takes `--limit` and `--modes` and appends to the
  same run (it can resume after a rate-limit stop), so 64 cases × 5 modes (final-1) can be spread over
  the day or two days. It also prints an estimated call count before it starts.
- **Backup switch.** If one Groq model's daily quota runs out, edit `.env` to point that role at
  Gemini. No code change is needed.

## 8. How each fixed decision maps to the brief

| # | Decision | Brief requirement satisfied (MASTER_PROMPT) |
|---|----------|----------------------------------------------|
| 1 | One `openai`-SDK adapter, 3 providers, 5 env-configured chat roles (SMALL, MEDIUM, STRONG, VISION, VERIFIER) + the optional AUDIO role (Session 2), usage/latency capture, timeout, retry, throttle, redaction | 4E common adapter interface, independent env config, no hard-coded provider; 8 timeouts/errors, never expose keys; 4L tokens & latency |
| 2 | Mock mode, `[MOCK]` prefix, `mock=true`, hard error on missing key | 8 mock mode clearly marked, handle missing keys cleanly, no silent fabricated output |
| 3 | `pricing.yaml` with sources, "estimated cost at reference prices", free tier = $0 | 8 configurable prices, explicit pricing assumptions; 6 cost reduction % |
| 4 | Rule-based estimator with reasons; length is a weak feature; BM25 probe | 4B hybrid rules, no LLM per request, "longer ≠ harder", likely retrieval/tool |
| 5 | Deterministic planner, strict Pydantic plan, registry enum (+ `transcribe`, Session 2), cycle/dependency checks, dry run | 4D (all plan fields, strict schema, only registered types, graphs differ), 4E registry |
| 6 | LangGraph outer loop + plain DAG executor, max 1 escalation, node results recorded | 4F lifecycle, dependencies, conditions, error handling, only selected nodes run |
| 7 | rank-bm25, overlapping chunks, relevance gate | 4G ingestion, chunking, retrieval, relevance check, no unnecessary retrieval |
| 8 | Images only to VISION_LLM; generated test images | 4H; 6 multimodal test cases with known answers |
| 9 | Safe ast calculator; LLM → JSON expression → tool → LLM sentence | 4I controlled calculation, structured output, no unrestricted Python |
| 10 | Weighted multi-signal heuristic confidence, labelled as such | 4J multiple signals, not self-reported only, heuristic vs calibrated |
| 11 | Escalation: signals → fix → budget → amended plan → re-evaluate; budget_exhausted stop | 4K steps 1–7, no infinite loops; 4C stop when budget exhausted |
| 12 | JSONL trace with all 4L fields + plans, mode and mock flag | 4L observability, benchmarkable traces |
| 13 | baseline_strong (fixed strong pipeline), baseline_medium (P8), baseline_small | 6 baseline vs adaptive on the same cases |
| 14 | FastAPI endpoints incl. dry-run `/plan` | 5 stack; 10 startable with documented commands |
| 15 | Streamlit dashboard via HTTP | 7 dashboard (planned vs executed graph, reasons, comparison) |
| 16 | pytest in mock mode, no network | 8 unit tests for estimator, planner, budget, executor, escalation |
| 17 | Minimal dependencies | 3/5 avoid unnecessary dependencies and duplicated frameworks |

---

## 9. Routing memory (P10): learning from its own traces

**Idea in one line:** if NeuroRoute has *already seen* similar requests, it can start them at the tier that
worked last time instead of the tier the rules guess. It learns only from what it saw itself at runtime
(first-pass heuristic confidence, accepted or not, escalation and what it changed, cost, latency). It never
sees the benchmark's grades, so it can keep learning in production, where there is no answer key.

**Where it sits.** In the `plan` step, after the rule-based tier and **before** the budget fit (so budget rules
always win). After `finalize` has written the trace, one memory record is written.

```
estimate → rule tier T ──► memory lookup (BM25 over past queries, same task type + image flag, sim ≥ 0.55, top 5)
                              │
                              ├─ SKIP-AHEAD → T+1   ≥ 2 similar requests started at T, escalated with ONLY the
                              │                     one-tier bump, and were accepted at T+1; none accepted at T
                              ├─ STEP-DOWN  → T-1   ≥ 2 similar requests accepted first time at T-1 with
                              │                     confidence ≥ 0.8; none failed at T-1. Never for high_risk,
                              │                     images, plans with a verifier, or below code_min_tier (code)
                              └─ otherwise / both at once (conflict) → no change
                              ▼
                           budget fit (may undo it) → plan  (routing_decisions has a "memory" entry every time)
```

| Rule | Why |
|---|---|
| At most ±1 tier | Small, explainable steps; one bad memory can't jump a request to the most expensive model. |
| Only "tier bump was the only fix" counts for skip-ahead | When an escalation also widened retrieval, we can't tell which fix helped. Starting one tier up without the wider retrieval would probably fail again (and then escalate to strong). |
| Conflicting evidence = no change | If similar requests disagree, the rules are as good a guess as memory. |
| Never removes retrieve, calculator or verify | Memory only moves the model tier; safety steps stay. |
| What tier moves | The answer model of a text/RAG plan, or the expression-extraction model of a math word problem (that is what an escalation would move). Image plans (1 vision model) and bare arithmetic (0 calls) are consulted but never changed. |
| Failed requests are not remembered | A provider error (HTTP 500, timeout) says nothing about which tier a request needs. |

**Similarity** = min(forward, backward): forward = BM25 score / the sum of the new query's word IDFs (like the
retrieval relevance score); backward = the IDF-weighted share of the stored query's words that appear in the new
query. Both directions must agree, so a short stored question is not "similar" to a long, different one.
The IDF is smoothed, log((N + 100 + 1) / df), as if 100 extra records held none of the words: with plain BM25 IDF
a few records on one topic made their shared words nearly weightless, so two fixed questions looked *less* similar
after each new record on that topic (found in the P10 real demo: 0.80 → 0.63 → 0.48).

**Stores.** `data/memory/real.jsonl` and `data/memory/mock.jsonl` (never mixed; git-ignored). The benchmark
mode `adaptive_memory` uses `results/<run>/memory.jsonl`, starting **empty**, and runs cases in file order, so
each request can only learn from earlier requests of the same run (online learning). Plain `adaptive` runs with
memory off. Inspect with `GET /memory/stats`, clear with `POST /memory/reset?confirm=true`. Settings:
`config/settings.yaml` → `memory:`.

---

## 10. Learned router (Final Prompt 2): experimental, not the default

**Idea in one line:** for each question, predict p_t = P(correct | question, tier) and the cost c_t of small, medium
and strong from the outcome matrix (what each tier really answered), then pick the tier with the largest
p_t - lambda * c_t. lambda is the penalty per dollar (low = willing to pay more).

- **Prior:** one L2 logistic regression per tier (own Newton/IRLS, numpy) on the estimator's features.
- **kNN:** BM25 (the retrieval tokeniser) over the TRAIN questions, top k, weighted by similarity; blended with the
  prior: p_t = (sum w_i y_i,t + m prior_t) / (sum w_i + m). No close neighbour -> exactly the prior.
- **Cost:** kNN-weighted median tokens per tier x reference price (category median as fallback).
- **Where:** in the plan step after the rule tier, before the budget fit; routing memory is not read under this
  policy. Rules win: images and bare arithmetic unchanged, high_risk -> strong + verify, code floor, tools by rules.
- **Data:** `scripts/train_router.py` (train + dev of `results/matrix-*`, never test, never live traffic) ->
  `models/router/router-<data hash>.json` (JSON, never pickle). `scripts/eval_router.py` reads the frozen test split
  once per output folder -> `results/router-1/` (Final Prompt 2) and `results/router-2/` (Final Prompt 5, after
  matrix batch 2; a second look at test needs `--second-look` and is recorded in `test_opened.json` and
  `metrics.json`, with the batch-2-only test questions scored apart as extra information).
- **Result router-1 (test, 45 questions):** same accuracy as v1 (86.7%) at a higher estimated cost, so the
  pre-registered promotion rule failed.
- **Result router-2 (test, 59 questions; 216 complete questions in the matrix):** learned 89.8% vs v1 88.1%
  (+1.7 points, 95% CI -3.4 .. +8.5) at $0.000224 vs $0.000140 per question (estimated). The same rule failed again
  (CI lower bound below -2 and not cheaper); v1 stays the default. `config/settings.yaml` `router.model_file` now
  points to the router-2 model (`router-a69ddbf9c2a1.json`) for the experimental policy; router-1's file is kept.

---

## 11. Live engine and public-safe API (Final Prompt 3)

Routing did not change: `routing_diff --policy v1 --expect-zero` still says 0 of 64. Everything below either watches
a run, explains it, or protects the API.

**Run events.** `NeuroRouter.route(req, on_event=...)` (also `baseline`) sends `RunEvent {seq, t_ms, type, data}`:
`run_started -> analysis -> estimate -> plan -> (node_started -> node_finished | node_skipped)* -> confidence ->
escalation_decision -> [plan nodes of the amended plan, confidence] -> stop`. The API adds `final` (exactly the /route
JSON) or `error`. Data is key-redacted and never holds the prompt text or the prompts sent to models; model output
only as the existing redacted 200-character summary. A callback that raises is logged and ignored.

**`POST /route/stream?mode=adaptive|baseline_strong`.** Same body, validation, limits, cache and refunds as `/route`
(one shared code path). The run happens in a worker thread; events go through a queue to an SSE response. Heartbeat
comment every 10 s, timeout 120 s (an `error` event; the run still finishes and writes its trace). If the browser
leaves, sending stops; the trace, cache entry and ops record are still written by the worker. A race page = 2 streams
(counts 2). Public: at most `DEMO_MAX_STREAMS` (4) open streams, else `429 demo_busy`.

**`POST /plan/live`** (no model call, ever): analyzer + estimator + planner (+ the learned router's p_t, c_t, chosen
tier, lambda and the 3 nearest TRAINING questions with their real per-tier outcomes; under policy v1 information only).
Feature spans = character positions of the words that fired each feature (`FeatureHit.spans`, default `[]`). Estimated
cost = planner token estimates x reference prices; estimated latency = sum of per-call p50s from
`config/latency_priors.yaml` (built by `scripts/latency_priors.py` from `results/final-1/raw`, read only). It does
NOT read routing memory: with 5,000 memory records the lookup pushed p95 from ~15 ms to ~108 ms (target 30 ms);
`memory_note` says so. 15 previews per second per client.

**Knobs.** `max_cost_usd` (0.0001-0.01), `deadline_ms` (1000-60000), `lambda` (= `cost_penalty`). The effective
budget is `min(preset, knob)` (`planner.effective_allocation`), so a knob can only tighten. No knob = the preset
unchanged. A high-risk plan keeps `verify`; if the budget can't pay, the run stops with `low_confidence` +
`budget_exhausted` (the existing path).

**Stop ledger.** `Trace.stop_decision = {rule, termination_reason, sentence, numbers}` computed in `finalize` from
the termination reason the existing logic chose: confident_enough, verified, max_escalations_reached,
budget_exhausted, deadline_reached, no_better_option, error, fixed_pipeline (baselines).

**Public-safe API (`NEUROROUTE_PUBLIC_API=true`)** = every `NEUROROUTE_PUBLIC_DEMO` protection plus: per-client limits
`DEMO_CLIENT_PER_MINUTE` (4) / `DEMO_CLIENT_PER_DAY` (40) on top of the global ones (client = socket address; the
first `X-Forwarded-For` value only with `NEUROROUTE_TRUST_PROXY=true`); a correct `DEMO_ACCESS_CODE` in `X-Demo-Code`
lifts only the per-client limits; every route response carries a random `view_token` (only its SHA-256 is stored in
the trace) and `GET /traces/{id}` needs `?token=` (else 404); the trace list, `/memory/reset`, `/docs` and
`/openapi.json` are 404; `/memory/stats` returns counts only. Always (any mode): Content-Security-Policy (own origin;
`data:`/`blob:` for images and audio), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, no CORS.
`GET /ops/live`: since-restart totals (by category, tier, mode; cache hits; p50/p95 latency; estimated $ spent vs the
planner's pre-run estimate of always-strong for the same non-cached requests; provider status; the last 20 decisions).
Never prompt text, images, audio or answers.

## 12. Web console (Final Prompt 4)

Routing did not change (`routing_diff --policy v1 --expect-zero`: 0 of 64). The console only calls the API.

**Serving.** `create_app` mounts `neuroroute/web` at `/` and `dashboard/assets/fonts` at `/fonts`, LAST, so every API
route keeps priority. Static files go out with `Cache-Control: no-cache` (the browser revalidates; a 304 when
unchanged) so a redeploy never mixes old and new modules, and with the same security headers as the API (the CSP
is self-only: no inline script or style, no CDN). `.js` is registered as `text/javascript` (Windows can map it to
`text/plain`, which browsers refuse for modules).

**Design = the dashboard's (redesign, 2026-12-08).** The server renders the dashboard's own HTML:
`dashboard/web_render.py` mirrors `views/route.py`, `benchmark.py` and `traces.py` on the same `viewmodel.py`
(no Streamlit import), and `dashboard/components/pathway.py` (split out of `flow.py`, dashboard output unchanged)
draws the PATHWAY. `/ui/*` endpoints (`api/webui.py` + `/ui/preview`, `/ui/status` in `main.py`) only format: data
the browser sends (a finished run, the events of a run in progress, its own traces) or the read-only `results/`
files; never a model call, a file write or a trace-log read; 20/s per visitor, 2 MB bodies. `csp_safe` turns
`style=""` into `data-style=""`, which the page applies through the CSSOM; `theme.css`/`flow.css` are copied from
`dashboard/assets` by `scripts/build_web_brand.py` (drift-checked).

**Modules** (`neuroroute/web/js`): `app.js` (pages by `#hash`, Day/Night, `/health` + the waking-up screen, mock
bar), `api.js` (fetch + POST Server-Sent Events, plain-English error cards), `dom.js` (elements via `textContent`;
`insertHTML` is the ONE place server HTML goes in), `pathway.js` (`flow.js` ported: replay, final, live, preview),
`route.js` (preview, streaming run, compare race, chapters, image/audio, access code), `bench.js` + `charts.js`
(the dashboard's charts as SVG), `proof.js`, `traces.js`, `ops.js`, `store.js` (localStorage: ONLY run ids, view
tokens and the theme, all in try/catch).

**Live.** Every keystroke (debounce 120 ms, the stale request aborted) -> `POST /plan/live` ($0). The trigger words
are underlined from the feature spans (code points, as in Python) in the colour of the node they caused. The
lambda slider recomputes the learned router's choice in the browser with the same argmax and tie rule as
`router_model.choose_tier` (tested against it). RUN -> `POST /route/stream`: nodes pulse with a timer, then turn
green / amber / red; the amended plan comes from the `escalation_decision` event's `amended_plan`.

**Compare (the race).** Two streams at once (`adaptive`, `baseline_strong`) with live clocks; then the dashboard's
chapter 06 from the two final results. No grading.

**Proof.** `GET /proof` (`api/proof.py`, read only, loaded once per process): final-1's headline metrics + a router run's (router-2 by default, `?router=router-1` for the
older one; only those names are accepted; a switch on the page)
`metrics.json` and `frontier.json`. The lambda slider steps through the OFFICIAL sweep in `frontier.json`; the file
stores per-question tier choices only at the chosen lambda (not the router's predicted costs), so the "flipped"
list is exact at that lambda and says so elsewhere. The browser recomputes every fixed pipeline, v1, learned and
oracle from the per-question rows and shows that they match the file.

**Access code.** `DEMO_REQUIRE_ACCESS=true` (public API only): `/route`, `/baseline`, `/route/stream` need the right
`X-Demo-Code` (403 `access_code_required`), checked before the cache; a wrong code uses one per-visitor slot; no
code configured = every question refused. The code lives only in the page's memory.

**Hosting.** `NEUROROUTE_UI=console` -> `scripts/start_hosted.py` starts ONE process: uvicorn on `0.0.0.0:$PORT`.
Unset = the old two processes. `render.yaml` on branch `final` = the second service `neuroroute-final`.


## 13. Learned confidence + value-of-computation escalation (Final Prompt 6): experimental

Not the default: the pre-registered promotion rule failed on TEST (results/cascade-1, PROGRESS.md). Policy "v1" is
unchanged (`routing_diff --policy v1 --expect-zero`: 0 of 64).

| part | file | what it does |
|---|---|---|
| evidence | `learning/evidence.py` | features of one answer + "missing" indicators (no LLM) |
| training data | `learning/confidence_data.py` | rebuilds evidence from `results/matrix-*`; out-of-fold router prior |
| model | `learning/confidence_model.py` | numpy logistic regression, Platt on dev, JSON only, top-3 reasons |
| VoC | `learning/voc.py` | P_u from kNN conditional rates; escalate to argmax (P_u − q) − λ·cost_u if > 0 |
| replay | `learning/cascade.py`, `scripts/eval_cascade.py` | strategies replayed on real matrix answers |
| live | `learning/live_confidence.py`, `execution/graph.py` | attaches `ConfidenceReport.learned` / `.voc` |
| second sample | `matrix/consistency.py`, `scripts/collect_consistency.py` | offline only (temperature 0.7 SMALL) |

**Live flow.** After each evaluation the graph scores the answer with the bundle's `live` variant (no verifier, no
second sample) when `router.confidence_model_file` exists. Under "learned+voc" it decides: accepted = learned
probability ≥ threshold and no blocking heuristic failure; otherwise VoC picks the target (may skip medium), passed to
`escalation.decide(target_tier=...)`; at most one escalation, budget-checked; "not worth it" stops with
`termination_reason=not_worth_escalating`. high_risk and bare arithmetic keep the v1 rules. Under any other policy
both are attached with `decides=false` (information only); errors there are logged, never raised.


## 14. Impact pack (Final Prompt 7): traffic replay, OpenAI-compatible endpoint, load test

Routing did not change (`routing_diff --policy v1 --expect-zero`: 0 of 64). Nothing here calls a model on its own.

| part | file | what it does |
|---|---|---|
| traffic replay | `api/replay.py`, `POST /replay/estimate` | body = a CSV (column `prompt`) or JSONL file, max 1 MB / 2,000 prompts; every prompt is planned like `/plan/live` (active policy, no memory, no model call); tier mix, tools, high-risk count + trigger words, cost per 1,000 and per month for NeuroRoute vs always small / medium / strong, predicted accuracy from p_t |
| built-in example | `GET /replay/example` (`replay.EXAMPLE_PROMPTS`) | 12 synthetic questions planned once per server start, served from memory; shown when the page opens; no upload slot used |
| YOUR TRAFFIC page | `web/js/traffic.js`, `web/samples/*_synthetic.*` | drag-and-drop, stacked tier bar, strategy table, monthly-volume box (rescales in the browser), CSV/JSON download built in the browser, two samples labelled "synthetic example" |
| OpenAI endpoint | `api/openai_api.py`, routes in `api/main.py` | `POST /v1/chat/completions` + `GET /v1/models` (`neuroroute-auto`); last user message = the question; runs through `/route`'s own code path |
| example | `examples/openai_client.py` | the "change base_url" client |
| load test | `scripts/load_test.py`, `results/load-1/` | local mock server, mock calls sleep 300 ± 100 ms (`NEUROROUTE_MOCK_LATENCY_MS`, mock only, off by default), 1 / 10 / 50 clients; kNN timing at 10K / 100K synthetic records |

**Replay cost model (estimates at reference prices).** One model call at tier t costs the learned router's c_t for
that prompt (kNN-weighted median REAL tokens of similar matrix questions x reference prices). NeuroRoute = one c_t per
text-model call on the plan's primary path + the planner's estimate for a verifier call (escalations not included);
always-X = one tier-X call per prompt. Band = each call's c_t x (p10 / median) and (p90 / median) of the real
per-question cost of that tier over the router's training items. Predicted accuracy = mean p_t of the tier each
strategy uses (95% bootstrap over the uploaded prompts); p_t is not calibrated, so it is labelled "predicted".

**Privacy.** The replay reads the body into memory, plans, returns, and drops it: no trace, no ops record, no cache
entry, no file; parse errors name line numbers only; a prompt that fails to plan is counted, not logged. Public mode:
3 uploads per hour per visitor (a file that can't be parsed does not count).

**OpenAI endpoint.** Text only (any image/audio/file part -> 400), `stream=true` -> 400 `stream_not_supported`,
unknown model -> 404. `X-NeuroRoute-Lambda` = lambda (same range and public guard as `/route`). Response headers:
`X-NeuroRoute-Route` (executed steps), `-Cost-USD` (estimated), `-P-Correct` (learned confidence of the final answer,
calibrated on dev; `unknown` if none), `-Request-Id`, `-Mock`. Same cache, caps, demo limits, per-visitor limits,
trace and key redaction as `/route` (shared `answer()`). Public API mode: every `/v1` request needs the access code
as `Authorization: Bearer <code>` (no code configured -> 401: fails closed); a wrong token uses one per-visitor slot.
Errors are OpenAI-shaped `{"error": {message, type, param, code}}` with NeuroRoute's plain card under `neuroroute`.


## 15. STORY page (Prompt 4b): a long read, every number from a file

Routing did not change (`routing_diff --policy v1 --expect-zero`: 0 of 64). The page makes no model call.

| part | file | what it does |
|---|---|---|
| text | `neuroroute/web/index.html` (`#page-story`) | the 10 chapters as plain HTML: readable with JavaScript off (`story/noscript.css` shows the section) |
| facts | `scripts/build_story_facts.py` -> `neuroroute/web/story/facts.json` | reads `results/final-1` (summary + raw), `data/matrix/final1_plans.jsonl`, `results/router-2` (or router-1), `cascade-1`, `matrix-1`, `overhead.json`, `load-1`, `config/settings.yaml`, the registry and public-demo defaults, `pytest --collect-only`, and one `/plan/live` preview (mock, $0) for the lambda example. Each fact = value, unit, label, source, kind (real / estimated / mock). A missing file or field is left out (listed under `missing`), never guessed |
| page logic | `story/story.js` | loads facts.json, fills every `.stat` (count-up, source marker with the file on hover, MOCK styling), hides the sentence or tile of a missing fact, chapter rail + `#story/<chapter>` deep links (history.replaceState while scrolling) |
| exhibits | `story/exhibits.js` | hand-written SVG / CSS: three real final-1 plans with a travelling dot, 20 real final-1 questions sorted vs one big model (cost meters on one scale), the TEST frontier (router-2 frontier.json), the six stages, the lambda slider (real p_t / c_t, `chooseTier` from route.js), the learning curve, the architecture, the cost per 1,000 requests |
| live X-ray | `story/xray.js` | types 3 samples and calls only `POST /plan/live` (one call per sample per page view, cached); "Try your own" fills ROUTE's box |

Motion runs only when the figure scrolls into view (IntersectionObserver); `prefers-reduced-motion` shows final
states (the hero shows the three plans side by side). The only external links are the 9 arXiv abstract pages and the
GitHub repository. Rebuild the facts after a new results run:
`.\.venv\Scripts\python.exe scripts\build_story_facts.py` (a test fails if facts.json no longer matches the files).


## 16. Live end-to-end check (Final Prompt 8): does the replay predict the real system?

Routing did not change (`routing_diff --policy v1 --expect-zero`: 0 of 64). The replay numbers (router-2, cascade-1)
are computed from stored matrix answers; this check runs the same questions through the real, running system.

| part | file | what it does |
|---|---|---|
| pick | `neuroroute/benchmark/live_check.py` (`pick_cases`) | 20 questions from the frozen TEST split (`evaluate_on_test`, hash-checked), text only, only questions the replay has; stratified by source (largest remainder, at least 1 per source), seed 2026 |
| run | `LiveCheck` | each question through `NeuroRouter.route` (the DEFAULT policy; the script refuses another one) and `NeuroRouter.baseline(baseline_strong)`; answer cache and provider fallback forced OFF (the runner's `force_fair_conditions`); every model call goes through the Prompt 1 `QuotaGuard` recorder (daily counter, 8K tokens/min wait, 5 errors in a row, stop on a "per day" 429); abort when more than 20% of the calls failed (from the 5th call); resume skips `ok` pairs; mock and real rows never mixed |
| grade | `grade_answer` | matrix graders for matrix questions, the original final-1 case + benchmark grader for `f1-` questions (the same graders the replay used) |
| compare | `compare`, `compare_markdown` | live vs `cascade-1` `v1_fixed` (v1 tier + fixed escalation) and router-2's v1 tier; live always-strong vs the matrix strong row; flags more than 2 cases graded differently or more than 15% mean cost difference |
| script | `scripts/live_check.py` | `--plan` (no call), mock by default (`results/final-2-mock`, git-ignored, final-1's model names), `--real` -> `results/final-2/` (`rows.jsonl`, `run.json`, `compare.json`, `COMPARE.md`, `AUDIT.md`) |

Result (2026-12-08, 45 real calls, 0 failed, $0 billed): live default policy 19 of 20 correct, the same 19 as the
replay, mean estimated cost +9.7% vs the replay. Live always-strong ran at reasoning effort `medium` (the local
`.env`), the matrix at `high`, so it was 33% cheaper than its replay; see `results/final-2/COMPARE.md`. Re-run at
`high` (`--strong-only --strong-effort high` -> `results/final-2-strong-high`): 20 of 20, +21% vs the replay (different
prompts on the 11 non-final-1 questions). `--regrade` re-grades stored answers after a grader fix (no model call).
