# NeuroRoute

NeuroRoute is an adaptive inference router: for each request it decides which model, tools and checks to use,
instead of sending every request down one fixed pipeline.

**Live demo: https://neuroroute-final.onrender.com**

Free hosting: the first load can take about a minute while the server wakes up.
The demo is rate-limited to stay on free tiers: 6 questions per minute and 300 per day across all visitors.

## What it does

Most AI apps send every request through the same pipeline, usually to the biggest model. A "hello" then costs as
much as a legal question, and nothing checks whether the hard answers are supported. NeuroRoute scores each request
first, without an LLM, and builds a small graph for it:

- greeting or simple question -> small model
- question about the company documents -> BM25 retrieval + small or medium model
- complex question -> strong model
- high-risk question -> strong model + a verifier from a different model family
- arithmetic -> a safe calculator tool
- image -> the vision model
- audio -> transcribed first, then routed like text

After the answer, a confidence check decides whether to accept it. If the answer looks weak and the budget allows,
NeuroRoute escalates **once**, to a stronger model, wider retrieval, or both. If the budget is used up, it stops with
`termination_reason = budget_exhausted` instead of spending more. Every request is traced: plan, nodes, models,
tokens, latency and estimated cost.

## Results

Benchmark `results/final-1`: real calls on the Groq free tier on 2026-12-05, 64 cases x 5 modes, 320 of 320 ok
([`summary.json`](results/final-1/summary.json)). Dev is the 44 cases the router was built on. Held-out is 20 cases,
frozen and hashed before the later features were written. Cost is the average **estimated cost at reference prices**
per request.

| split | mode | correct | avg est. cost | vs always-strong |
|---|---|---|---|---|
| dev | **adaptive** | 42/44 | $0.000401 | **-31.4%** |
| dev | always-strong | 41/44 | $0.000584 | 0% |
| dev | always-medium | 42/44 | $0.000402 | -31.2% |
| dev | always-small | 40/44 | $0.000349 | -40.2% |
| held-out | **adaptive** | 19/20 | $0.000411 | **-28.8%** |
| held-out | always-strong | 19/20 | $0.000578 | 0% |
| held-out | always-medium | 19/20 | $0.000420 | -27.3% |
| held-out | always-small | 18/20 | $0.000345 | -40.4% |

Adaptive routing is about 30% cheaper than always-strong at the same accuracy, and this holds on the held-out set.
It saves nothing against always-medium: the medium tier is the strong model's own weights at low reasoning effort,
and it is a strong fixed baseline here. Median latency beats always-strong (622 vs 777 ms on dev). Mean latency is
worse (3.11 s vs 2.74 s), because adaptive makes 1.25 calls per request on dev.

**Live check** (`results/final-2`, 2026-12-08): 20 TEST questions through the deployed system, 19 of 20 correct,
the same 19 the offline replay predicted ([COMPARE.md](results/final-2/COMPARE.md)).

**Learned router** (`results/router-2`): on 59 TEST questions it scored 89.8% vs the rules' 88.1% (+1.7 points,
95% CI -3.4 to +8.5) at about 60% more cost. It was not promoted
([metrics.json](results/router-2/metrics.json)).

**Caveats**

- Small sets: one or two cases are noise, and almost every confidence interval includes zero.
- The TEST split was read 4 times. Nothing was tuned on it, but a clean evaluation needs new questions.
- Answers are graded by code. Hand audits of samples agreed 10 of 10 (final-1) and 20 of 20 (final-2). One
  outcome-matrix sheet was checked only by Claude Code, the coding assistant used on this project; my own review of
  it is still open.
- GSM8K, MMLU, ARC and TruthfulQA are public, so the models may have seen them in training.
- $0 was billed: everything ran on free tiers. Costs are estimates at reference prices from `config/pricing.yaml`.

Full tables, the grader fixes, routing memory, confidence quality, overhead and the load test:
[docs/RESULTS.md](docs/RESULTS.md).

## How it works

`input -> analyze -> estimate complexity -> plan graph -> execute -> confidence check -> escalate once or stop`

The estimator is rule-based (no LLM) and returns a score, a category and its reasons. The planner is deterministic;
a strict Pydantic schema rejects unknown node types, cycles and missing dependencies. LangGraph runs the outer loop,
and a plain Python executor runs the graph. Only these node types can run:

| node | runs |
|---|---|
| `retrieve` | BM25 over `data/docs/` |
| `calculator` | `ast` whitelist, no `eval` |
| `vision` | `qwen3.8-27b`, images only |
| `transcribe` | `whisper-large-v3-turbo`, audio only, always first |
| `llm_small` | `gpt-oss-20b`, effort low |
| `llm_medium` | `gpt-oss-120b`, effort low |
| `llm_strong` | `gpt-oss-120b`, effort high on the live site |
| `verify` | `qwen3.8-27b`, a different family from strong |

Details: [ARCHITECTURE.md](ARCHITECTURE.md). Models and prices:
[docs/RESULTS.md](docs/RESULTS.md#model-ladder-and-pricing-assumptions).

## Architecture

<p align="center">
  <img src="docs/assets/architecture.svg" alt="Animated NeuroRoute architecture: clients, FastAPI gate, the LangGraph loop (analyze, estimate, plan, execute, evaluate, finalize) with one priced escalation, and the backends" width="100%">
</p>

**Routing in action.** Each request gets its own plan. These are real plans from the planner's dry run:

<p align="center">
  <img src="docs/assets/routing.svg" alt="Animated routing examples: a greeting goes to the small model, arithmetic to the calculator, a policy question to BM25 retrieval and the medium model, complex and high-risk questions to the strong model plus a verifier" width="100%">
</p>

> Want to click around? The live console draws the plan for **your** question before it runs (no model call), then
> streams each node as it executes: [neuroroute-final.onrender.com/#route](https://neuroroute-final.onrender.com/#route).

### Control loop

GitHub lets you zoom and pan this diagram.

```mermaid
flowchart LR
    A([request]) --> G{cached?}
    G -- yes --> Z([answer, 0 calls])
    G -- no --> AN[analyze<br/>modality, audio]
    AN --> E[estimate<br/>rules, no LLM]
    E --> P[plan<br/>tier, memory, budget fit]
    P --> X[execute<br/>DAG in topo order]
    X --> C{confidence<br/>above threshold?}
    C -- yes --> F[finalize<br/>trace + memory]
    C -- no --> B{escalated already<br/>or over budget?}
    B -- no --> P2[amended plan<br/>tier up / wider retrieval / verify]
    P2 --> X
    B -- yes --> L[stop: low_confidence<br/>budget_exhausted / max_escalations]
    L --> F
    F --> Z2([answer + plan + cost + stop reason])

    classDef warn fill:#3a2a0a,stroke:#d29922,color:#f0d48a
    classDef ok fill:#0f2a1a,stroke:#3fb950,color:#b8f0c4
    class P2,L warn
    class Z,Z2 ok
```

<details>
<summary><b>Request lifecycle</b> (8 steps)</summary>

1. **Admit.** The API validates the body, applies the demo limits, and returns a cached answer for a repeated
   question (0 calls, $0).
2. **Analyze.** Detect modality and task type. Audio is checked, budget-checked and transcribed first (`n0`).
3. **Estimate.** Rule-based features give a score 0-1, a category and reasons. A cheap BM25 probe says whether the
   documents are likely relevant. No LLM call.
4. **Plan.** Category -> tier (`trivial/simple` small, `moderate` medium, `complex` strong, `high_risk` strong +
   verify). Routing memory may move the tier by one; then the plan is fitted to the budget and validated.
5. **Execute.** Nodes run in topological order. Conditions (`if_retrieval_relevant`, `if_tool_failed`, ...) choose
   branches. The budget is checked before every model call.
6. **Evaluate.** Weighted confidence signals (retrieval relevance, tool success, hedging, overlap, verifier) give a
   score that is compared with the threshold.
7. **Escalate or stop.** Failed signals map to a fix (one tier up, wider retrieval, add a verifier, or strong model with the evidence). The
   amended plan is priced first; if it does not fit, stop with `budget_exhausted`. At most one escalation.
8. **Finalize.** Write one trace line, update routing memory, return the answer, plan(s), costs and stop reason.

</details>

<details>
<summary><b>Components</b></summary>

| layer | modules | responsibility |
|---|---|---|
| API | `api/main.py`, `api/openai_api.py`, `api/public.py`, `api/cache.py` | HTTP + SSE, OpenAI-compatible endpoint, limits, cache, security headers |
| Orchestration | `execution/graph.py` | LangGraph state machine: analyze, plan, execute, evaluate, escalate, finalize |
| Analysis | `analysis/analyzer.py`, `analysis/estimator.py`, `analysis/audio.py` | modality, task type, complexity score + reasons |
| Planning | `planning/planner.py`, `planning/registry.py`, `planning/budget.py` | deterministic plan, node registry, budget accounting |
| Execution | `execution/executor.py` | plain Python DAG runner, per-node results |
| Tools | `components/retrieval.py`, `components/calculator.py` | BM25 retrieval with a relevance gate, safe calculator |
| Evaluation | `evaluation/confidence.py`, `evaluation/verifier.py`, `evaluation/escalation.py` | confidence, cross-family verification, escalation fixes |
| Providers | `adapters/` | one adapter on the `openai` SDK, mock adapter, throttle, backup model |
| Learning | `learning/memory.py`, `learning/router_model.py` | routing memory (on by default), learned router (experimental, not promoted) |
| Observability | `observability/tracing.py`, `core/events.py`, `api/ops.py` | JSONL traces, run events, live ops totals |
| Core | `core/schemas.py`, `core/config.py`, `core/pricing.py`, `core/redact.py` | Pydantic v2 schemas, config, cost, key redaction |

</details>

<details>
<summary><b>Execution plan</b></summary>

A plan is a strict Pydantic v2 model (`extra="forbid"`): nodes (`id`, `type`, `depends_on`, `condition`,
`params`), the answer node, the budget, a pre-run cost estimate and one `{decision, choice, reason}` per routing
choice. A plan is rejected if a node type is not registered, an ID repeats, a dependency is missing, the graph has a
cycle, a condition has no matching ancestor, or `max_escalations > 1`. An escalation creates a new plan that points
to the original (`amends_plan_id`); both are kept in the trace.

</details>

<details>
<summary><b>Design decisions</b></summary>

| decision | why | trade-off |
|---|---|---|
| Rule-based estimator, no LLM | free, ~ms latency, explainable reasons | misses nuance a model would catch |
| Deterministic planner + schema validation | same input -> same plan; nothing unregistered can run | less flexible than LLM-generated plans |
| LangGraph only for the outer loop | clear state machine for escalation; plain DAG inside is easy to test | two execution layers |
| One `openai`-SDK adapter, no LiteLLM | few dependencies; Groq, Gemini and others speak the same API | provider-specific features unused |
| BM25, no vector DB | no embedding downloads, no extra service | weaker on paraphrases |
| Verifier from a different model family | errors are less correlated than self-checking | one more call on high-risk requests |
| Max one escalation, priced first | bounded cost and latency | cannot fix every wrong answer |
| JSONL files for traces and memory | no database to run; easy to read and replay | single-instance only |

</details>

<details>
<summary><b>Reliability and security</b></summary>

- **Failures:** 30 s timeout, up to 2 retries on 429/5xx with exponential backoff and `Retry-After`, per-provider
  RPM throttle, optional backup model per role (one try, budget-checked). A failed call is never replaced by a
  made-up answer, and mock mode is never a silent fallback.
- **Budget:** every model call is priced before it is sent; presets and per-request knobs can only tighten limits.
- **Safety:** calculator is an `ast` whitelist (no `eval`/`exec`); plans hold no code; images go only to the vision
  role.
- **Public API:** global and per-client rate limits, stream cap, view tokens for traces, admin endpoints off,
  self-only CSP, key redaction in logs, traces and responses. Prompts and audio are never stored in ops data.

</details>

<details>
<summary><b>Deployment</b></summary>

One Render web service (`render.yaml`): `uvicorn` serves the API and the web console from the same process. Groq is
the primary provider and Gemini the backup, both on free tiers. Locally, mock mode needs no key and no network.

</details>

## Mapping to the brief

The brief is [`docs/PROBLEM_STATEMENT.md`](docs/PROBLEM_STATEMENT.md).

| brief | how | code |
|---|---|---|
| Which model runs | tier per complexity category | `neuroroute/planning/planner.py` |
| Retrieval needed? | BM25 probe, `retrieve` node | `neuroroute/analysis/estimator.py`, `neuroroute/components/retrieval.py` |
| Vision / audio? | `vision`, `transcribe` nodes | `neuroroute/execution/executor.py`, `neuroroute/analysis/audio.py` |
| External tool? | `calculator` node | `neuroroute/components/calculator.py` |
| Verify the result? | `verify` on high-risk | `neuroroute/evaluation/verifier.py` |
| Compute budget | presets, budget check | `neuroroute/planning/budget.py`, `config/settings.yaml` |
| When to stop | confidence, max 1 escalation, budget | `neuroroute/evaluation/escalation.py` |
| Input | text, image, audio | `neuroroute/api/main.py`, `neuroroute/analysis/analyzer.py` |
| Complexity estimator | rules, score + reasons | `neuroroute/analysis/estimator.py` |
| Graph generation | validated plan | `neuroroute/planning/planner.py`, `neuroroute/planning/registry.py` |
| Execution | DAG executor | `neuroroute/execution/executor.py` |
| Confidence check | heuristic signals | `neuroroute/evaluation/confidence.py` |
| Escalation / termination | amended plan or stop | `neuroroute/execution/graph.py` |
| >= 3 components | 8 node types | `neuroroute/planning/registry.py` |
| Confidence estimation | first-pass AUROC 0.91, final-1 (64 cases) | `neuroroute/evaluation/confidence.py` |
| Cost / latency tracking | per node, in traces | `neuroroute/observability/tracing.py`, `neuroroute/core/pricing.py` |
| Improvement over fixed | [Results](#results) | `neuroroute/benchmark/`, `results/final-1/` |

## Quick start (Windows PowerShell)

You need Python 3.12 and git.

```powershell
git clone https://github.com/stepdaddyarjun/NeuroRoute.git
cd NeuroRoute
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
.\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
```

`.env.example` sets `NEUROROUTE_MOCK=true`: no key, no network, every answer starts with `[MOCK]`. Open
<http://127.0.0.1:8000/> for the web console. Run the tests (mock, no network):

```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

Real mode on the free Groq tier:

1. Get a key at <https://console.groq.com/keys>.
2. In `.env`, set `NEUROROUTE_MOCK=false` and `GROQ_API_KEY=<your key>`. Never commit `.env`.
3. Check each role with one small call: `.\.venv\Scripts\python.exe scripts\smoke_test_models.py`.

More, including the Streamlit dashboard and troubleshooting: [docs/OPERATIONS.md](docs/OPERATIONS.md).

## OpenAI-compatible endpoint

Point any OpenAI client at NeuroRoute and use model `neuroroute-auto`:

```python
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="your-access-code-or-anything-locally")
reply = client.chat.completions.create(model="neuroroute-auto", messages=[{"role": "user", "content": "What is 18% of 2,450?"}])
```

Text only, no streaming, and the same limits and traces as `/route`
([details](docs/OPERATIONS.md#openai-compatible-endpoint)).

## Docs

- [docs/RESULTS.md](docs/RESULTS.md): every result, with caveats and limitations
- [docs/DEPLOY.md](docs/DEPLOY.md): Render setup that matches `render.yaml`
- [docs/OPERATIONS.md](docs/OPERATIONS.md): API, web console, dashboard, failures, limits, troubleshooting
- [docs/BENCHMARKING.md](docs/BENCHMARKING.md): benchmark, reprice, audit, traffic replay
- [ARCHITECTURE.md](ARCHITECTURE.md): components, plan schema, mechanisms
- [DEMO.md](DEMO.md): the 5-minute demo script

## Limitations

- The default policy is rule-based. A learned router exists (`results/router-2`) but was not promoted, because it
  failed the promotion rule that was written before training.
- Confidence is a heuristic, not a calibrated probability. On the 59 TEST questions (cascade-1), the v1 heuristic
  has AUROC 0.732. A learned, dev-calibrated confidence ranks no better and was not promoted either.
- Routing memory changed 0 of 64 plans in final-1. Its effect shows only in demos with similar requests.
- At most one escalation, and it cannot fix every wrong answer.
- Audio is not benchmarked; it was checked by hand only.
- final-1 predates the retry, fallback, cache and audio additions. The benchmark forces cache and fallback off.

Full list: [docs/RESULTS.md](docs/RESULTS.md#limitations).

## History

The first submission is tag `v1-submitted`. The final submission is tag `final-submitted`.

v1 had rule-based routing, a Streamlit dashboard and the final-1 benchmark. Before final-1, an earlier run
(`results/full-1`) claimed "13% cheaper than always-strong", but it was costed with placeholder prices. Repriced at
real Groq prices, that router cost 4.6% more than always-strong, so I withdrew the claim ([details](docs/RESULTS.md#v1-history-the-withdrawn-13-claim)). The final
version added the outcome matrix, the learned router and confidence (both not promoted), the live end-to-end check
and the web console. The original submission was hosted at `neuroroute-ym1l.onrender.com`. It is no longer
maintained; use the link at the top.

## License

MIT, see [`LICENSE`](LICENSE). Third-party question sets in `data/matrix/questions/` keep their own licences, listed
with sources in [`data/matrix/SOURCES.md`](data/matrix/SOURCES.md); ARC-Challenge is CC BY-SA 4.0.
