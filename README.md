# NeuroRoute

**An adaptive inference router.** A fixed AI pipeline sends every request through the same path
(`input → big model → output`). NeuroRoute decides **per request** how much computation the request needs:

- a greeting goes to a **small** model,
- a moderate question goes to a **medium** model (with document retrieval when the documents are relevant),
- a complex question goes to the **strong** model,
- a high-risk question goes to the strong model **plus an independent verifier**,
- a calculation uses a **safe calculator** tool, an image goes to the **vision** model.

After answering, NeuroRoute checks a **heuristic confidence score**. If the answer looks weak (the model hedged,
retrieval missed part of the question, the calculator failed, the verifier disagreed), it **escalates once**
(a stronger model and/or wider retrieval) **if the budget allows**. If the budget is used up, it stops and says
so (`termination_reason = budget_exhausted`) instead of spending more. Every request is recorded as a trace
with the plan, every node that ran, model names, tokens, latency and estimated cost.

Built as a 4-day hackathon MVP. Python 3.12, FastAPI, LangGraph (outer loop only), Streamlit, rank-bm25.
No LiteLLM, no vector database, no paid API needed (Groq free tier, Gemini free tier as backup).

---

## Architecture

```mermaid
flowchart TD
    U["Request<br/>(text and/or image)"] --> A["Analyze<br/>modality, task type, image check"]
    A --> E["Estimate complexity<br/>rule-based, no LLM<br/>score 0-1 + category + reasons"]
    E --> P["Plan a graph<br/>deterministic planner<br/>strict Pydantic schema + budget check"]
    P --> X["Execute the DAG<br/>plain Python executor"]

    subgraph Nodes["Registered node types (nothing else can run)"]
        R["retrieve<br/>BM25 over data/docs"]
        C["calculator<br/>ast whitelist"]
        V["vision<br/>VISION_LLM"]
        S["llm_small"]
        M["llm_medium"]
        L["llm_strong"]
        F["verify<br/>VERIFIER_LLM"]
    end
    X --- Nodes

    X --> CF["Evaluate confidence<br/>heuristic signals"]
    CF -->|accepted| FIN["Finalize<br/>answer + trace"]
    CF -->|"weak answer"| ESC["Escalate (max 1)<br/>fix + budget check<br/>amended plan, original kept"]
    ESC -->|affordable| X
    ESC -->|"not affordable"| FIN
    FIN --> T[("data/traces/<br/>YYYY-MM-DD.jsonl")]

    subgraph Outer["LangGraph StateGraph (outer loop)"]
        A
        E
        P
        X
        CF
        ESC
        FIN
    end

    API["FastAPI<br/>/route /baseline /plan /traces /health"] --> U
    DASH["Streamlit dashboard<br/>(HTTP only)"] --> API
```

| Part | Where |
|---|---|
| Config (roles, keys, budgets, prices) | `.env`, `config/settings.yaml`, `config/confidence.yaml`, `config/pricing.yaml` |
| Model adapter (one, on the official `openai` SDK) + mock | `neuroroute/adapters/` |
| Analyzer + complexity estimator | `neuroroute/analysis/` |
| Planner, registry, budget manager | `neuroroute/planning/` |
| DAG executor + LangGraph loop | `neuroroute/execution/` |
| Retrieval, calculator | `neuroroute/components/` |
| Confidence, verifier, escalation | `neuroroute/evaluation/` |
| Traces | `neuroroute/observability/tracing.py` |
| API | `neuroroute/api/main.py` |
| Benchmark (dataset, graders, runner, metrics, charts) | `neuroroute/benchmark/`, `scripts/` |
| Dashboard | `dashboard/` |

More detail: [`ARCHITECTURE.md`](ARCHITECTURE.md).

### Model roles (all set in `.env`)

Since P8 the text tiers form a **cost-ordered ladder**: each tier costs and computes more than the one below it.
A role is a model **plus a reasoning effort** (`*_REASONING_EFFORT`, optional; empty = not sent). Traces and the
dashboard show a role as e.g. `gpt-oss-120b · high`; prices are looked up by model id.

| Role | Default (Groq free tier) | Price per 1M tokens in / out | Used for |
|---|---|---|---|
| `SMALL_LLM` | `openai/gpt-oss-20b` · effort `low` | $0.17 / $0.36 | trivial / simple questions |
| `MEDIUM_LLM` | `openai/gpt-oss-120b` · effort `low` | $0.33 / $0.71 | moderate questions, first escalation step |
| `STRONG_LLM` | `openai/gpt-oss-120b` · effort `high` | $0.33 / $0.71 (more reasoning tokens per answer) | complex and high-risk questions |
| `VISION_LLM` | `qwen/qwen3.8-27b` · effort `none` | $0.80 / $4.00 | images (the only role that ever receives an image) |
| `VERIFIER_LLM` | `qwen/qwen3.8-27b` · effort `none` | $0.80 / $4.00 | independent check of high-risk answers (different family from STRONG) |

Prices: <https://console.groq.com/docs/models>, checked 2026-12-04. Efforts: gpt-oss accepts `low|medium|high`,
Qwen 3.8 `none|default|low|medium|high` (<https://console.groq.com/docs/reasoning>). gpt-oss calls also send
`include_reasoning=false`, so reasoning text never ends up in the answer (Qwen's `<think>` blocks are stripped).
Reasoning tokens are recorded when the provider reports them (`usage.completion_tokens_details.reasoning_tokens`);
they are part of the billed output tokens. STRONG gets `max_tokens` 4096 so a high-effort answer isn't cut off;
a cut-off answer is still flagged `truncated`.

---

## Quick start (Windows 11, PowerShell)

You need **Python 3.12** (`py -3.12 --version` should work) and **git**.

```powershell
git clone https://github.com/stepdaddyarjun/NeuroRoute.git
cd NeuroRoute
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
Copy-Item .env.example .env
```

That is enough to run everything in **mock mode** (no API key, no network, every answer starts with `[MOCK]`).
`.env.example` has `NEUROROUTE_MOCK=true`.

Activating the venv is optional; every command below calls `.\.venv\Scripts\python.exe` directly.
(If you want to activate it and PowerShell blocks the script:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then `.\.venv\Scripts\Activate.ps1`.)

### `.env` setup for real calls (free)

1. Get a free Groq API key at <https://console.groq.com/keys>.
2. Open `.env` in a text editor and set:
   ```
   NEUROROUTE_MOCK=false
   GROQ_API_KEY=<your key>
   ```
3. Optional backup: a free Gemini key (<https://aistudio.google.com/apikey>) in `GEMINI_API_KEY`. To move a role to
   Gemini, set e.g. `VISION_LLM_PROVIDER=gemini` and `VISION_LLM_MODEL=gemini-3-flash-preview`.
4. Check every role with one tiny call each, sent with the role's reasoning effort (5 chat calls + 1 free
   model-list request per provider with a key, free tier). The table shows effort, reasoning tokens and TRUNCATED:
   ```powershell
   .\.venv\Scripts\python.exe scripts\smoke_test_models.py
   ```

**Never commit `.env`** (it is in `.gitignore`). Keys are never logged, never put in traces and never returned
by the API (key-like strings are redacted). With `NEUROROUTE_MOCK=false` and no key, the app refuses to run and
names the missing variable (for example `Missing GROQ_API_KEY ...`). It never falls back to mock silently.

---

## Run it

Use two PowerShell windows, both in the repo folder.

**1. API** (window 1):
```powershell
.\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
```
Check: open <http://127.0.0.1:8000/health> (shows `"mode": "mock"` or `"real"`, never a key) or
<http://127.0.0.1:8000/docs> for the interactive API page.

| Endpoint | What it does |
|---|---|
| `GET /health` | roles, providers (key set yes/no), mode, budget presets |
| `POST /plan` | dry run: analysis + complexity + plan, **no model call** |
| `POST /route` | adaptive routing: answer, plan, node results, confidence, escalations, metrics, trace id |
| `POST /baseline?mode=baseline_strong` | fixed pipeline (retrieve → strong model); also `baseline_medium`, `baseline_small` |
| `GET /traces?limit=20`, `GET /traces/{id}` | recorded traces |

Example request from PowerShell:
```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/route -ContentType "application/json" -Body '{"text": "Hello! How are you today?"}'
```

**2. Dashboard** (window 2, API must be running):
```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```
It opens <http://localhost:8501>. Three views: **Route** (type a request or click a demo chip; see the planned vs.
executed graph, reasons, confidence, escalations, cost, latency, and a compare button for the fixed baseline),
**Benchmark** (results from `results/`), **Traces** (the last 50 recorded requests).

**3. Tests** (mock mode, no network, no key needed):
```powershell
.\.venv\Scripts\python.exe -m pytest -q
```

**4. Demo scenarios** (6 requests with 6 different graphs + 1 budget stop):
```powershell
.\.venv\Scripts\python.exe scripts\demo_scenarios.py --mock    # free, offline, answers are [MOCK]
.\.venv\Scripts\python.exe scripts\demo_scenarios.py --real    # about 10-13 real calls (free tier, $0 billed)
```
The 5-minute judge demo script is in [`DEMO.md`](DEMO.md).

**5. Benchmark** (44 cases × 4 modes: adaptive, baseline_strong, baseline_medium, baseline_small):
```powershell
# offline pipeline check (mock numbers are meaningless and labelled MOCK)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --mock --limit 5 --out results\my-mock-check
# full real run: about 200-250 calls on the free tier. It prints an estimate and asks first.
.\.venv\Scripts\python.exe scripts\run_benchmark.py --real --out results\full-2
.\.venv\Scripts\python.exe scripts\make_charts.py results\full-2
.\.venv\Scripts\python.exe scripts\audit_sample.py results\full-2     # 10 rows to check by hand -> AUDIT.md
```
Several case files can be given, e.g. `--cases data\eval\cases.jsonl data\eval\heldout.jsonl`: every row is
tagged `dev` or `heldout`, and `summary.json` reports dev, held-out and combined separately (plus the learning
curve when the run has `adaptive` and `adaptive_memory`, and the confidence quality of the adaptive modes).
If a free-tier rate limit stops the run, run the same command again: finished pairs are skipped (resume).
Add `--pause 15` if the tokens-per-minute limit keeps tripping.

Reprice a recorded run after a price change (no model calls; writes a new directory, the source is not touched):
```powershell
.\.venv\Scripts\python.exe scripts\reprice_run.py results\full-1 results\full-1-repriced
```

### Troubleshooting

- **`error while attempting to bind on address ('127.0.0.1', 8000)`**: an API from an earlier session is still
  running. Close that window, or use another port and tell the dashboard:
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8010
  $env:NEUROROUTE_API_URL = "http://127.0.0.1:8010"; .\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
  ```
  (If 8501 is busy, Streamlit picks 8502 by itself and prints the URL.)
- **Dashboard says the API is offline**: start the API first (window 1), then reload the page.
- **`Missing GROQ_API_KEY ...` (HTTP 503)**: real mode without a key. Add the key to `.env` or set
  `NEUROROUTE_MOCK=true`, then restart the API.
- **`HTTP 429` / rate limit**: the free tier's per-minute or per-day limit. Wait a minute, or move a role to Gemini.

Other tools: `scripts\plan_demo.py` (plans for 8 sample requests, no model call),
`scripts\make_test_images.py` (regenerates `data/images/`).

---

## Results

> **The final results come later** (a new run with the P8 ladder and real prices). What is below is
> **v1: old ladder, placeholder prices**, plus the same run repriced at real prices.

### v1: old ladder, placeholder prices (`results/full-1/`)

**Run:** `results/full-1/`, run on **2026-12-02** (UTC), real calls on the **Groq free tier** (`mock = False`),
44 cases × 3 modes = 132 pairs, all `ok`. Old ladder: small `openai/gpt-oss-20b`, medium/vision/verifier
`qwen/qwen3.8-27b`, strong `openai/gpt-oss-120b` (no reasoning effort sent). Grader fixes were applied with
`--regrade` (no new model calls), and a 10-row hand audit agreed with the automatic grade on 10/10 rows
(`results/full-1/AUDIT.md`). **Costs in this table use the old placeholder prices and are not valid** (see the
repriced table below).

Numbers copied unchanged from `results/full-1/summary.csv`:

| mode | n | accuracy | avg_latency_ms | p50_latency_ms | p95_latency_ms | avg_input_tokens | avg_output_tokens | avg_estimated_cost_usd | total_estimated_cost_usd | cost_reduction_pct_vs_baseline_strong | total_billed_usd | avg_model_calls |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adaptive | 44 | 0.954545 | 2682.465909 | 761.05 | 15679.79 | 661.681818 | 171.522727 | 0.000187 | 0.008225 | 12.950406 | 0 | 1.340909 |
| baseline_strong | 44 | 0.931818 | 2386.829545 | 689.2 | 15948.505 | 520.681818 | 174.681818 | 0.000215 | 0.009449 | 0.0 | 0 | 1.0 |
| baseline_small | 44 | 0.840909 | 2530.468182 | 614.15 | 17693.42 | 520.681818 | 151.818182 | 0.00014 | 0.006164 | 34.767811 | 0 | 1.0 |
| oracle | 44 | 0.977273 | 2089.770455 | 607.2 | 15448.115 | 572.522727 | 136.477273 | 0.000149 | 0.006549 | 30.688001 | 0 | 1.090909 |

| mode | escalation_rate | escalations | unnecessary_escalations | escalation_fixed_answer | escalations_refused | low_confidence_rate | abstained | truncated_rows | verifier_supported | verifier_unsupported | verifier_unsure | verifier_missing |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| adaptive | 0.090909 | 4 | 0 | 2 | 0 | 0.022727 | 0 | 1 | 1 | 0 | 0 | 0 |

| mode | acc_simple | acc_factual | acc_retrieval | acc_math | acc_vision | acc_complex |
|---|---|---|---|---|---|---|
| adaptive | 1.0 | 0.875 | 1.0 | 1.0 | 1.0 | 0.833333 |
| baseline_strong | 0.875 | 0.875 | 0.875 | 1.0 | 1.0 | 1.0 |
| baseline_small | 0.875 | 0.875 | 0.875 | 0.75 | 1.0 | 0.666667 |

### v1 repriced at real prices (`results/full-1-repriced/`, no new calls)

Same rows, same answers, same grades; only the cost is recomputed from each call's recorded tokens × the real Groq
prices (per node, from the saved traces, so escalated rows that used two models are priced exactly). 132/132 rows
repriced. Numbers copied unchanged from `results/full-1-repriced/summary.csv`:

| mode | n | accuracy | avg_estimated_cost_usd | total_estimated_cost_usd | cost_reduction_pct_vs_baseline_strong |
|---|---|---|---|---|---|
| adaptive | 44 | 0.954545 | 0.000494 | 0.021745 | -4.637681 |
| baseline_strong | 44 | 0.931818 | 0.000472 | 0.020781 | 0.0 |
| baseline_small | 44 | 0.840909 | 0.000366 | 0.01611 | 22.477671 |
| oracle | 44 | 0.977273 | 0.000396 | 0.017437 | 16.090435 |

**What this means (honest reading):**
- **The "13% cheaper" claim from v1 is withdrawn.** At real prices the v1 adaptive router cost **4.6% more** than
  always using the strong model. Reason: the old MEDIUM tier (and the verifier) was `qwen3.8-27b`, which is the most
  expensive text model ($4.00 per 1M output tokens vs $0.71 for gpt-oss-120b), so moderate questions and escalations
  went *up* in price, not down. The ladder was not ordered by cost. P8 fixes the ladder; a new run will measure it.
- Accuracy is unchanged by repricing: adaptive 42/44, always-strong 41/44 (one case is not a real difference),
  always-small 37/44 (a real gap, +5 cases).
- 4 escalations (9% of requests), **0 unnecessary**; 2 turned a wrong first answer into a correct one.
- Images cost about the same in every mode (all modes send them to the same qwen vision model), and they dominate
  the average cost (~$0.002 per image request vs ~$0.0001-0.0007 for text).
- The 15-18 s p95 latency is the image questions in **every** mode: the client waited out Groq's free-tier
  tokens-per-minute limit (an image is about 3,100 tokens). It is throttling, not routing.
- `oracle` is **computed, not run**: for each case, the cheapest mode that was correct (16% cheaper than always-strong
  at real prices).
- Charts: `results/full-1/charts/` (placeholder prices) and `results/full-1-repriced/charts/` (real prices), and the
  dashboard's Benchmark view. The per-case table in the dashboard needs the git-ignored `raw/results.jsonl` files
  (they stay on the machine that ran the benchmark).

### Router overhead (`results/overhead.json`, no model calls)

How long NeuroRoute's own routing decision takes, before any model is called. `scripts/bench_overhead.py`:
all 64 eval inputs × 200 repeats, mock mode, network blocked, one Python process on one core (dev laptop,
CPython 3.12). Memory records are **synthetic** (they measure lookup speed, not routing quality).

| stage | p50 ms | p95 ms |
|---|---|---|
| analyzer | 0.23 | 0.60 |
| estimator (incl. BM25 retrieval probe) | 0.86 | 2.15 |
| planner (no memory) | 0.33 | 0.68 |
| memory lookup: 0 / 1k / 5k records | 0.05 / 13.5 / 64.3 | 0.10 / 20.9 / 95.7 |
| **full decision**: 0 / 1k / 5k records | **1.7 / 15.6 / 66.7** | **3.6 / 24.1 / 99.3** |

Decisions per second on one core: **519** (empty memory), **61** (1k records), **14** (5k records).
Without memory the router adds about 2 ms to a request whose model call takes about 2-3 s. Memory lookup grows
linearly with the store (it scores every record on every lookup), so at the 5,000-record cap it costs about
70 ms per request. That is still small next to a model call, but it is the part to fix first (an inverted index)
if the memory is meant to grow.

### Pricing assumptions

- Cost is **"estimated cost at reference prices"**: tokens reported by the provider (`usage`) × the per-1M-token
  prices in `config/pricing.yaml`. It is what the traffic *would* cost on a paid plan. Output tokens include hidden
  reasoning tokens (that is how they are billed).
- The three Groq models in the default ladder use **real prices** from <https://console.groq.com/docs/models>
  (checked 2026-12-04): gpt-oss-20b $0.17 / $0.36, gpt-oss-120b $0.33 / $0.71, qwen3.8-27b $0.80 / $4.00
  (input / output, per 1M tokens). Llama models show "Contact Sales" there (no public price), so they are not listed.
- Still placeholders (`TODO-VERIFY`, not used by default): `allam-2-7b`, `gemini-3-flash-preview`, and the
  fallback price for any unlisted model ($0.50 / $1.00).
- Every new benchmark run records the prices it used in `run.json`; the dashboard footnote reads them from there.

### Free-tier note

All real calls in this project used **free API tiers** (Groq; Gemini as an optional backup), so the **billed cost
was $0** (`total_billed_usd = 0` above). Free tiers have limits (on Groq, per model: about 1,000 requests/day and
8,000 tokens/minute at the time of the run), which is why the runner throttles, pauses and can resume.

### Limitations

- **Heuristic confidence.** The confidence score is a weighted heuristic (hedging, tool success, retrieval coverage,
  verifier verdict, ...). It is *not a calibrated probability*.
- **Small dataset.** 44 hand-written cases (8 simple, 8 factual, 8 retrieval, 8 math, 6 vision, 6 complex). A one- or
  two-case difference is noise. The documents are a small fictional company corpus (9 files in `data/docs/`).
- **Rule-based planner and estimator.** Complexity is scored with hand-tuned rules, not a learned router; it can
  misjudge unusual wording (e.g. an open-ended checklist request was rated "trivial").
- **LLM-judged cases.** 2 of 44 cases (open-ended answers) are graded by an LLM judge (the VERIFIER model). They are
  labelled `llm_judge` everywhere, and a hand audit of 10 rows (including 3 judge rows) agreed 10/10.
- **One escalation at most**, and escalation can't fix everything (e.g. a general-knowledge question answered from
  irrelevant documents: "the context does not contain it").
- **v1 results use the old ladder.** The P8 ladder (reasoning effort per tier) has not been benchmarked yet; the
  final results come later.
- Mock mode (`[MOCK]` answers) exists for tests and offline demos only; mock results are never used in any claim.
