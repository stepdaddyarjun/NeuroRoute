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

| Role | Default model (Groq free tier) | Used for |
|---|---|---|
| `SMALL_LLM` | `openai/gpt-oss-20b` | trivial / simple questions |
| `MEDIUM_LLM` | `qwen/qwen3.8-27b` | moderate questions, first escalation step |
| `STRONG_LLM` | `openai/gpt-oss-120b` | complex and high-risk questions |
| `VISION_LLM` | `qwen/qwen3.8-27b` | images (the only role that ever receives an image) |
| `VERIFIER_LLM` | `qwen/qwen3.8-27b` | independent check of high-risk answers (different family from STRONG) |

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
4. Check every role with one tiny call each (about 6 calls, free tier):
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
| `POST /baseline?mode=baseline_strong` | fixed pipeline (retrieve → strong model), or `baseline_small` |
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

**5. Benchmark** (44 cases × 3 modes):
```powershell
# offline pipeline check (mock numbers are meaningless and labelled MOCK)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --mock --limit 5 --out results\my-mock-check
# full real run: about 150-200 calls on the free tier, ~10-20 minutes. It prints an estimate and asks first.
.\.venv\Scripts\python.exe scripts\run_benchmark.py --real --out results\full-2
.\.venv\Scripts\python.exe scripts\make_charts.py results\full-2
.\.venv\Scripts\python.exe scripts\audit_sample.py results\full-2     # 10 rows to check by hand -> AUDIT.md
```
If a free-tier rate limit stops the run, run the same command again: finished pairs are skipped (resume).
Add `--pause 15` if the tokens-per-minute limit keeps tripping.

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

## Results (latest real benchmark)

**Run:** `results/full-1/`, run on **2026-12-02** (UTC), real calls on the **Groq free tier** (`mock = False`),
44 cases × 3 modes = 132 pairs, all `ok`. Models: small `openai/gpt-oss-20b`, medium/vision/verifier
`qwen/qwen3.8-27b`, strong `openai/gpt-oss-120b`. Grader fixes were applied with `--regrade` (no new model calls),
and a 10-row hand audit agreed with the automatic grade on 10/10 rows (`results/full-1/AUDIT.md`).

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

**What this means (honest reading):**
- Adaptive got 42/44 correct, the always-strong baseline 41/44. **One case is not a real accuracy difference.** The fair
  claim is: *about the same accuracy as always using the strong model, at 13% lower estimated cost.*
  Against the always-small baseline (37/44) the gap is real (+5 cases).
- Adaptive used *more* tokens (extra calls for calculator steps and escalations) but was cheaper, because most of
  them went to cheaper models. Its median latency is slightly higher (more steps).
- 4 escalations (9% of requests), **0 unnecessary**; 2 turned a wrong first answer into a correct one.
- The 15-18 s p95 latency is the image questions in **every** mode: the client waited out Groq's free-tier
  tokens-per-minute limit (an image is about 3,100 tokens). It is throttling, not routing.
- `oracle` is **computed, not run**: for each case, the cheapest mode that was correct. It shows the ceiling for a
  router that picks among these three modes (about 31% cheaper); NeuroRoute reaches 13%.
- Charts: `results/full-1/charts/` and the dashboard's Benchmark view. The per-case table in the dashboard needs
  `results/full-1/raw/results.jsonl`, which is git-ignored (it stays on the machine that ran the benchmark).

### Pricing assumptions

- Cost is **"estimated cost at reference prices"**: tokens reported by the provider (`usage`) × the per-1M-token
  prices in `config/pricing.yaml`. It is what the traffic *would* cost on a paid plan.
- The reference prices in `config/pricing.yaml` are **placeholders marked `TODO-VERIFY`** (they have not been checked
  against the provider's pricing page). They are used the same way for every mode, so the *relative* comparison
  (cost reduction %) depends only on the ratio between the small, medium and strong prices.
  Current values (USD per 1M tokens, input / output): gpt-oss-20b 0.075 / 0.30, qwen3.8-27b 0.29 / 0.59,
  gpt-oss-120b 0.15 / 0.60; any other model 0.50 / 1.00.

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
- **Reference prices are unverified placeholders** (see above).
- Mock mode (`[MOCK]` answers) exists for tests and offline demos only; mock results are never used in any claim.
