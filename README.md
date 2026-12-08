# NeuroRoute

## What's new (branch `final`, 2026-12-08)

**New website: https://neuroroute-final.onrender.com** (the Render service `neuroroute-final`; the first load can take ~1 minute). The
original submission (`v1`, tag `v1-submitted`) stays below under [For judges](#for-judges); its numbers are marked
**v1**.

Every number below is read from the file in the "Evidence" column. Costs are **estimated at reference prices**
(`config/pricing.yaml`); everything ran on free tiers and **$0 was billed**.

| Capability | See it in 10 seconds on the new site | Evidence | Caveat |
|---|---|---|---|
| **Learned router** (kNN + prior over the outcome matrix, cost penalty λ). **Not promoted:** the promotion rule was written before training and failed twice, so the rules (`v1`) stay the default and the learned router is an experimental policy. | **BENCHMARK** → chapter 06 "READ THIS FIRST" (switch router-2 / router-1); **ROUTE** → type a question → the learned-router card shows its p(correct) per tier, "information only" | [`results/router-2/metrics.json`](results/router-2/metrics.json): on 59 TEST questions learned 89.8% vs v1 88.1% (+1.7 points, 95% CI −3.4 .. +8.5) at about **60% more cost** ($0.0002240 vs $0.0001399 per question) | It is not better than simply always using medium (91.5% at $0.0002088). The test split had been looked at once before (router-1). |
| **Frontier vs fixed pipelines** (accuracy vs cost of every router on the same TEST questions) | **STORY** → chapter 03 "Why it is hard" (the frontier draws itself) | [`results/router-2/frontier.json`](results/router-2/frontier.json), [chart](results/router-2/charts/): always-small 86.4% · $0.0001058, always-medium 91.5% · $0.0002088, always-strong 91.5% · $0.0003551, v1 rules 88.1% · $0.0001399, oracle (hindsight) 93.2% · $0.0001106 | v1 is the cheapest router after always-small, but 3.4 points below always-medium (= 2 of 59 questions). |
| **Learning curve** (does more training data help?) | **STORY** → chapter 07 "Does it work?" | [`results/router-2/metrics.json`](results/router-2/metrics.json): regret at the chosen λ with 29 / 58 / 87 / 116 training questions = 0.072 / 0.054 / 0.065 / 0.062 (mean of 5 seeds) | **Flat:** more data did not clearly help at this size. |
| **Confidence quality** (does the system know when it is wrong?) and value-of-computation escalation | **BENCHMARK** → chapter 10; **ROUTE** → run a question → the CONFIDENCE card | [`results/cascade-1/metrics.json`](results/cascade-1/metrics.json): AUROC of the v1 heuristic 0.732 vs learned confidence 0.732 (same), calibration error (ECE) 0.105 vs **0.049**; learned+VoC escalation 88.1% vs v1's fixed escalation 89.8% | The learned confidence is better calibrated but **not better at telling right from wrong**; learned+VoC was **not promoted**. Third look at the test split. |
| **Live end-to-end check** (does the replay predict the real system?) | Not on the site: open [`results/final-2/COMPARE.md`](results/final-2/COMPARE.md) | [`results/final-2/compare.json`](results/final-2/compare.json): 20 TEST questions through the full live system (default policy) = **19 of 20 correct**, the **same 19 the replay predicted**; $0.0000968 vs replay $0.0000883 per question (+9.7%); always-strong live 19 of 20 at $0.0001972. 45 real calls, 0 failed | 20 questions, none high-risk (the verifier did not run). The first always-strong run used effort **medium** (the local `.env`), the replay **high**. Re-run at **high** ([`results/final-2-strong-high/COMPARE.md`](results/final-2-strong-high/COMPARE.md), 20 calls): 20 of 20 at $0.0003578 (+21% vs the replay; on the 9 final-1 questions, same prompts, −8%; on the other 11 the replay's strong row used the v1 plan's prompts). One grader fix (Unicode hyphen), logged in [`results/final-2/AUDIT.md`](results/final-2/AUDIT.md). |
| **v1 results** (the original submission, `results/final-1`) — **v1** | **BENCHMARK** → the final-1 charts and table | [`results/final-1/summary.json`](results/final-1/summary.json): **v1** vs always-strong −31.4% cost (dev, 42/44 vs 41/44 correct) and −28.8% (held-out, 19/20 vs 19/20) | **v1 had no saving vs always-medium** (−0.3% / −2.1% cost, same accuracy). |

**Caveats (read these with the numbers):**
- **Small test set.** TEST has 59 text questions (1 question = 1.7 points) and the live check 20 (1 = 5 points);
  almost every confidence interval includes zero. The TEST split has been read 4 times in total (router-1, router-2,
  cascade-1, final-2); nothing was tuned on it, but a clean evaluation would need new questions.
- **Auto-graded, with an audited sample.** Answers are graded by code (letter, number, keywords, a rubric for
  high-risk). final-1's hand audit (by the owner) agreed 10 of 10. The 20 live final-2 answers
  ([`results/final-2/AUDIT.md`](results/final-2/AUDIT.md)) were hand-audited by the owner: **20 of 20 agree** with
  the grade (one regex grader fix before that, on an always-strong row, logged in the file). The outcome-matrix sheet
  ([`results/matrix-1/audit_sheet.csv`](results/matrix-1/audit_sheet.csv)) was read only by the AI assistant that
  wrote the code (45 of 64 rows, no grader error found); the owner's verdicts there are still open.
- **v1 had no saving vs always-medium.** Its saving is vs always-strong only.
- **The models may have seen the public datasets during training** (GSM8K, MMLU, ARC, TruthfulQA are public), so
  their accuracy on them can be higher than on truly new questions. The 30 product questions and final-1 cases were
  written for this project.
- The learned router, learned confidence and VoC escalation are **experimental** policies (`NEUROROUTE_POLICY`);
  none was promoted, and routing under the default policy is unchanged (`scripts/routing_diff.py --policy v1
  --expect-zero`: 0 of 64 plans changed).

## For judges

**Live demo (v1, Streamlit): https://neuroroute-ym1l.onrender.com · New website: https://neuroroute-final.onrender.com · Demo video and slides: linked on the submission page**

Free hosting: the first load can take ~1 minute while the server wakes up. The demo is rate-limited to stay free.

**What it is.** Most AI apps send every request down the same fixed pipeline, usually to the biggest model: a
"hello" costs as much as a legal question, and nothing checks whether the hard answers are actually supported.
NeuroRoute looks at each request first and builds its own small pathway for it: which model (small, medium or
strong) and how much reasoning it may use, whether to search the documents, use the calculator, read an image or
transcribe audio, and whether a second model must verify the answer. Then it checks its own answer, escalates once
only if the answer looks weak and the budget allows, and records every step with tokens, latency and estimated cost.

**Headline result** (`results/final-1`, real Groq free-tier calls, $0 billed; cost = estimated cost at reference
prices):
- vs **always-strong**: dev 42/44 vs 41/44 correct at $0.000401 vs $0.000584 per request (**−31.4%**); held-out
  19/20 vs 19/20 at $0.000411 vs $0.000578 (**−28.8%**). Same or better accuracy, about 30% cheaper, also on the
  20 held-out cases it was never tuned on.
- vs **always-medium**: **no real saving** (42 vs 42 and 19 vs 19 correct, cost −0.3% / −2.1%). Its advantage
  there is the checks: 2 escalations fixed wrong first answers, 1 unsupported answer was flagged low confidence.
- **Latency is not better on average**: median 622 ms vs 777 ms (always-strong, dev), but the average is slower
  (3.11 s vs 2.74 s) because adaptive makes 1.1–1.25 calls per request.

Full numbers, caveats and the grader fix: [Results](#results).

### Try it in 60 seconds

Click the **Try →** chips on the Route page, or type:
1. **Easy:** `Hello! How are you today?` → one node, `llm_small · low`, 1 call (chip **GREETING**).
2. **Kestrel document question:** `What is the Scout's payload capacity and how many requests per minute does the
   standard API tier allow?` → `retrieve` → a small model, escalated once if a part was missed (chip **HANDBOOK
   (2 DOCS)**).
3. **High-risk:** `A contractor's laptop with customer data was stolen. What must we do under Kestrel's IT security
   policy, and are we legally required to notify customers?` → `retrieve → llm_strong · high → verify` (chip
   **HIGH-RISK**).

Then click **Compare with fixed pipeline** (the same question through `retrieve → strong`, side by side), and
**+ Audio** to ask by voice (it is transcribed first, node `n0 transcribe`, then routed like text).

### The brief, line by line

Dashboard sections are those of the Route page (01 Request … 07 Node details) unless the Benchmark page is named.

| Brief (`docs/PROBLEM_STATEMENT.md`) | What you see in the dashboard | Code |
|---|---|---|
| Which model should run? | 02 Pathway: node label with model and effort, e.g. `LLM_SMALL · gpt-oss-20b · low` | `neuroroute/planning/planner.py` |
| Whether retrieval is necessary | a `retrieve` node only when the document probe fires; its relevance in the 02 Pathway terminal and 04 Why this path | `neuroroute/components/retrieval.py`, `neuroroute/analysis/estimator.py` (probe) |
| Whether vision/audio processing is required | **IMAGE** chip → `vision` node; **+ Audio** → `n0 transcribe` node and "Heard: …" line | `neuroroute/execution/executor.py` (vision), `neuroroute/execution/graph.py` + `neuroroute/analysis/audio.py` (audio) |
| Whether an external tool should be invoked | **CALCULATION** chip → `calculator` node | `neuroroute/components/calculator.py` |
| Whether another model should verify the result | **HIGH-RISK** chip → `verify` node; its verdict in the 02 Pathway terminal and 04 Why this path | `neuroroute/evaluation/verifier.py` |
| How much computational budget | budget preset in the settings; **HANDBOOK (1-CALL BUDGET)** chip stops with `budget_exhausted` | `neuroroute/planning/budget.py`, `config/settings.yaml` |
| When the system should stop reasoning | the stop reason (confidence met, max escalations, budget exhausted) in the 02 Pathway headline and 04 Why this path | `neuroroute/evaluation/escalation.py`, `neuroroute/execution/graph.py` |
| Stage: Input | 01 Request (text, image, audio) | `neuroroute/api/main.py`, `neuroroute/analysis/analyzer.py` |
| Stage: Complexity Estimator | COMPLEXITY meter + 04 Why this path (score, category, rule reasons; no LLM) | `neuroroute/analysis/estimator.py` |
| Stage: Model/Tool Graph Generation | 02 Pathway (planned graph) | `neuroroute/planning/planner.py`, `neuroroute/planning/registry.py` |
| Stage: Execution | 02 Pathway terminal (one line per node) + 07 Node details | `neuroroute/execution/executor.py` |
| Stage: Confidence Check | CONFIDENCE meter + 05 Confidence (each signal) | `neuroroute/evaluation/confidence.py` |
| Stage: Escalation/Termination | ESCALATIONS count; the amended plan in 02 Pathway | `neuroroute/evaluation/escalation.py`, `neuroroute/execution/graph.py` |
| ≥ 3 computational components/models | 8 registered node types: retrieve, calculator, vision, transcribe, llm_small / medium / strong, verify | `neuroroute/planning/registry.py` |
| Dynamic routing | each Try chip draws a different graph | `neuroroute/planning/planner.py` |
| Confidence estimation | 05 Confidence; Benchmark page: first-pass AUROC 0.91 | `neuroroute/evaluation/confidence.py` |
| Cost/latency tracking | metric strip + 07 Node details (tokens, latency, est. cost per node); Traces page | `neuroroute/observability/tracing.py`, `neuroroute/core/pricing.py` |
| Automatic escalation | **HANDBOOK (2 DOCS)** chip (top_k 3 → 6 + small → medium when a part was missed) | `neuroroute/evaluation/escalation.py` |
| Measurable improvement over a fixed pipeline | 06 Versus the fixed pipeline; Benchmark page (dev / held-out) | `neuroroute/benchmark/`, `results/final-1/` |

### What's new beyond the brief

- **Routing memory and pathway repair.** Memory moves the starting tier ±1 from the router's own past outcomes (no
  labels); pathway repair drops off-topic documents and re-asks the same tier instead of buying a bigger model.
  Honest: memory changed 0 of 64 benchmark plans, and pathway repair did not fire in the final run.
- **A frozen held-out set + a hand audit.** 20 cases SHA-256-pinned in commit `1c9f2c9` before the later features
  were written; a 10-row hand audit agreed 10/10.
- **Plain-English failure handling.** Every failure gets a card (what happened, what to do, Try again); it never
  invents an answer after a failed call and never switches to mock on its own.

### Honest limitations

- **Heuristic confidence**, not a calibrated probability.
- **Small dataset** (44 dev + 20 held-out cases): a one- or two-case difference is noise.
- **Routing memory is unproven at benchmark scale** (0 of 64 plans changed).
- **Audio is not benchmarked** (checked by hand with real recordings only).
- **`results/final-1` was measured before the retry, fallback, cache and audio additions**; cache and fallback are
  forced off in the benchmark and text routing is unchanged.

More in [Limitations](#limitations).

### For teams

**What would it do with YOUR traffic? ($0, no model call.)** Drop a CSV (column `prompt`) or JSONL file of up to
2,000 prompts on the **YOUR TRAFFIC** page (or `POST /replay/estimate`). Every prompt is planned by the same $0
planner as the live preview, and you get the tier mix, the tools it would use, the high-risk prompts with the words
that triggered them, and an **estimated** bill per 1,000 requests and per month vs always-small / -medium / -strong
(10th-90th percentile band from the real token spread in the outcome matrix), plus a **predicted** accuracy from the
learned router's p_t. The file is processed in memory only: never written to disk, traces or logs. The page opens with a
built-in **example** (12 synthetic questions: each one's route, then the bill scaled to your monthly volume), and
two more **synthetic example** files are one click away. On the synthetic support-desk sample it projects NeuroRoute cheaper than
always-strong but MORE expensive than always-small and always-medium (the verifier on high-risk prompts is most of the
difference). Evidence: [`neuroroute/api/replay.py`](neuroroute/api/replay.py),
[`tests/test_replay.py`](tests/test_replay.py), [samples](neuroroute/web/samples/).

**One-line integration.** Any OpenAI client works: change `base_url` and use model `neuroroute-auto`
([`examples/openai_client.py`](examples/openai_client.py)):
```python
client = OpenAI(base_url="http://127.0.0.1:8000/v1", api_key="your-access-code-or-anything-locally")
reply = client.chat.completions.create(model="neuroroute-auto", messages=[{"role": "user", "content": "What is 18% of 2,450?"}])
```
Text only, no streaming (`stream=true` -> 400). Response headers `X-NeuroRoute-Route`, `-Cost-USD` (estimated),
`-P-Correct`, `-Request-Id`; optional request header `X-NeuroRoute-Lambda`. Same limits, caps, traces and redaction
as `/route`; on the public demo the access code is the API key. Tested with the official SDK:
[`tests/test_openai_endpoint.py`](tests/test_openai_endpoint.py).

**Load numbers (MOCK providers sleeping 300 +/- 100 ms, one local process, this laptop; not real latencies).** 0
errors at 1, 10 and 50 concurrent clients; router overhead (end to end minus time in providers) p50 78 ms at 1
client and 128 ms at 10; at 50 clients the single process saturates at ~10.6 requests/s and requests queue (overhead
p50 3.1 s). Groq's free tier, throttled at 25 requests/minute, allows about 0.42 requests/s even at one call per
request: provider quotas are the bottleneck, not the router. Learned-router kNN at 100,000 synthetic records: p50
1.6 ms; routing-memory lookup at 100,000: p50 1.3 s (the live store is capped at 5,000). Evidence:
[`results/load-1/REPORT.md`](results/load-1/REPORT.md), [`scripts/load_test.py`](scripts/load_test.py).

---

## Overview

**An adaptive inference router.** A fixed AI pipeline sends every request through the same path
(`input → big model → output`). NeuroRoute decides **per request** how much computation the request needs:

- a greeting goes to a **small** model,
- a moderate question goes to a **medium** model (with document retrieval when the documents are relevant),
- a complex question goes to the **strong** model,
- a high-risk question goes to the strong model **plus an independent verifier**,
- a calculation uses a **safe calculator** tool, an image goes to the **vision** model.

Audio is supported (Groq Whisper) but not part of the benchmark.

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
    U["Request<br/>(text, image and/or audio)"] --> A["Analyze<br/>modality, task type, image check<br/>audio: n0 transcribe first (AUDIO role)"]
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
        W["transcribe (n0)<br/>AUDIO, audio only"]
    end
    X -.->|"provider busy/down"| FB["backup model<br/>*_FALLBACK_* (optional, budget-checked)"]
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
    API -.->|"same question again"| CACHE["answer cache<br/>1 h, 0 calls"]
    LIM["public-demo limits<br/>6/min, 300/day, 15 per visitor"] -.-> API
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
| Audio check + transcription (`n0`) | `neuroroute/analysis/audio.py`, `neuroroute/execution/graph.py` |
| Backup model (fallback) | `neuroroute/adapters/factory.py` |
| Answer cache, public-demo limits | `neuroroute/api/cache.py`, `neuroroute/api/demo_limits.py` |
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
| `STRONG_LLM` | `openai/gpt-oss-120b` · effort `medium` | $0.33 / $0.71 (more reasoning tokens per answer) | complex and high-risk questions |
| `VISION_LLM` | `qwen/qwen3.8-27b` · effort `none` | $0.80 / $4.00 | images (the only role that ever receives an image) |
| `VERIFIER_LLM` | `qwen/qwen3.8-27b` · effort `none` | $0.80 / $4.00 | independent check of high-risk answers (different family from STRONG) |
| `AUDIO` (optional) | `whisper-large-v3-turbo` | $0.04 per audio hour (`TODO-VERIFY`) | speech-to-text, only for requests with audio |

Prices: <https://console.groq.com/docs/models>, checked 2026-12-04. Efforts: gpt-oss accepts `low|medium|high`,
Qwen 3.8 `none|default|low|medium|high` (<https://console.groq.com/docs/reasoning>). gpt-oss calls also send
`include_reasoning=false`, so reasoning text never ends up in the answer (Qwen's `<think>` blocks are stripped).
Reasoning tokens are recorded when the provider reports them (`usage.completion_tokens_details.reasoning_tokens`);
they are part of the billed output tokens. STRONG gets `max_tokens` 4096 so a long answer isn't cut off;
a cut-off answer is still flagged `truncated`. The STRONG default effort changed from `high` to `medium` after P12:
at `high`, short vague questions sometimes used all 4096 tokens on hidden reasoning and returned an empty answer
(the adapter then retries once at the next lower effort). The final-1 benchmark below was run at `high`.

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

**No install needed to try it:** open the live demo link at the top (https://neuroroute-ym1l.onrender.com). The steps below run it on
your own computer (Windows PowerShell). The hosted version runs on Linux via `python scripts/start_hosted.py`
(see "Deploy" below).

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
Open <http://localhost:8501> in your browser (it no longer opens a tab by itself: `.streamlit/config.toml` sets `headless = true` for the host). Three views: **Route** (type a request or click a demo chip; see the planned vs.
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

**5. Benchmark** (default: 44 dev cases × 4 modes: adaptive, baseline_strong, baseline_medium, baseline_small):
```powershell
# offline pipeline check (mock numbers are meaningless and labelled MOCK)
.\.venv\Scripts\python.exe scripts\run_benchmark.py --mock --limit 5 --out results\my-mock-check
# the final run (results/final-1): dev + held-out, 5 modes. It prints a call estimate and asks first.
.\.venv\Scripts\python.exe scripts\run_benchmark.py --real --cases data\eval\cases.jsonl data\eval\heldout.jsonl --modes adaptive adaptive_memory baseline_strong baseline_medium baseline_small --out results\final-2
.\.venv\Scripts\python.exe scripts\make_charts.py results\final-2
.\.venv\Scripts\python.exe scripts\audit_sample.py results\final-2     # 10 rows to check by hand -> AUDIT.md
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
- **File uploads (image / audio) fail with a 403 on the host**: some proxies break Streamlit's upload check. Add
  `enableXsrfProtection = false` under `[server]` in `.streamlit/config.toml`, commit, push. It is not changed by
  default because the check protects the upload form; only switch it off if uploads really fail.

### When something goes wrong

NeuroRoute either answers or says, in plain words, what went wrong and what to do next. It never invents an
answer after a failed call and never switches to mock on its own.

- **Every failure has a card**: a short title ("The free AI service is busy."), one sentence of
  explanation, "What you can do", a **Try again** button (it counts down when the provider said how long to wait),
  and the raw error in a closed **Technical details** box. Keys are never shown.
- **Kinds of failure**: model ran out of space while thinking, service busy, daily free limit reached, took too
  long, service not responding, model not set up (missing or rejected key), model retired, blocked by the safety
  filter, unusable reply, cost or time limit reached, empty / too-long question, unusable image, server unreachable.
- **Answers that worked but are worth a remark** get a small tag: *Retried with less thinking*, *Answered by backup
  model*, *Instant: cached from N min ago*, *Answer was cut off*, *Not verified*, *No matching documents, answered
  from general knowledge*.
- **Busy free tier**: requests to one provider queue instead of colliding; if the wait would be over 20 s you get
  "busy, try again in N seconds" straight away. A role can name a backup (`*_FALLBACK_PROVIDER` /
  `*_FALLBACK_MODEL` in `.env`): it is used only when the main provider is busy or down, and the answer then
  carries a highlighted line, e.g. "Backup used: Groq was busy, so Gemini (gemini-3-flash-preview) answered
  instead."
- **Same question twice**: answered instantly from an in-memory cache (1 hour). It costs $0 and 0 calls; the
  original run's numbers are shown, labelled as the original. **Run fresh** asks the models again.
- **The top of the Route page** shows whether the API is reachable, REAL or MOCK mode, each provider as OK,
  "busy N s ago" or not configured, and (when Groq sends it) "Groq requests left today", one count per model (Groq counts each model separately).
- **"The free AI service is busy. Try again in 23 s."**: Groq's per-minute limit, and no backup was set up (or the
  budget could not pay for it). The Try again button counts down and switches on at 0.
- **"Today's free usage limit has been reached."**: Groq's daily limit. The Benchmark and Traces pages still work;
  try later, or set a backup model (see `.env.example`).
- **While a question runs**, Route and Compare are greyed out (no double clicks) and a line says what is happening,
  e.g. "Routing… calling the strong model". The dashboard waits as long as the slowest possible request (all
  retries, the backup, an escalation; computed from `config/settings.yaml`, about 14 minutes at most).
- **Benchmarks are never affected**: they always run with the cache and the backup models switched off, whatever
  `.env` says, and `run.json` records `cache: false, fallback: false`.

**Public demo link** (`NEUROROUTE_PUBLIC_DEMO=true` on the host; keep it `false` on your own computer):
- All visitors together get 6 questions per minute and 300 per day (`DEMO_MAX_REQUESTS_PER_MINUTE`,
  `DEMO_MAX_REQUESTS_PER_DAY`). A cached answer doesn't count. Over the limit: "A few people are using the demo
  right now ... Try again in N s" or "Today's demo limit has been reached".
- Each browser session gets 15 questions per 10 minutes (`DEMO_SESSION_LIMIT`; Compare counts 2).
- Smaller inputs: text up to 2000 characters, images up to 3 MB, audio up to 60 s / 5 MB.
- Resetting routing memory is turned off, and the Traces page shows each visitor only their own requests.
- Optional `DEMO_ACCESS_CODE`: visitors type it once before routing; the Benchmark page stays open.
- All these counts live in memory: a server restart forgets them.

### The web console (branch `final`)

The dashboard's design, live, served by the API itself (plain HTML, CSS and JavaScript in `neuroroute/web/`, no
build step). Start the API as above and open <http://127.0.0.1:8000/>:

- **Route**: the same hero, input and TRY chips as the dashboard. As you type, chapter 00 shows the plan for $0
  (no model is called): the PATHWAY, the words that triggered each rule, the estimate, the cost vs always-strong and
  the learned router's view. **Route →** (or Ctrl+Enter) streams the run: each step lights up, then chapters 01-07.
  **Compare with fixed pipeline** runs both at the same moment, side by side.
- **Benchmark**: the dashboard's charts, tables and cases, then the proof (caveats first, learned router vs fixed
  pipelines). Nothing is re-run.
- **Traces**: recorded runs, replayed. **Ops**: this server's totals since its last restart.

Every number says whether it is real, estimated or mock. The Streamlit dashboard still works as before. The page's
HTML comes from the dashboard's own code (`dashboard/web_render.py`); after changing `dashboard/assets` or the
colours in `dashboard/components/brand.py`, run `.\.venv\Scripts\python.exe scripts\build_web_brand.py`.

### Deploy (Render free tier)

The public demo runs as **one** free Render web service. `scripts/start_hosted.py` starts the API on
`127.0.0.1:8000` (private: only the dashboard can reach it) and the dashboard on Render's public port, and if
either one stops it stops the other so Render restarts the service. Everything is described in `render.yaml`
(a "Blueprint"); there is no `.env` file on the host.

1. Push this repository to GitHub (your own account; `.env` is git-ignored and never pushed).
2. Go to <https://render.com> and sign in (the GitHub sign-in is easiest).
3. Click **New** → **Blueprint**.
4. Pick this repository (allow Render to see it if asked). Render reads `render.yaml` and shows one service,
   `neuroroute`, plan **Free**.
5. Render asks for the values that are not in the file. Type **GROQ_API_KEY** and **GEMINI_API_KEY** (copy them
   from your `.env`). **DEMO_ACCESS_CODE**: leave it empty for an open demo, or type a code that visitors must enter
   before they can ask questions. (If Render won't accept an empty value, type any code, then after the deploy
   delete `DEMO_ACCESS_CODE` under the service's **Environment** tab and save.)
6. Click **Apply**.
7. Wait for the build (installing the packages takes a few minutes the first time). The log ends with
   `starting the dashboard on 0.0.0.0:...` and the service turns **Live**.
8. Open the URL Render shows at the top (`https://neuroroute-....onrender.com`). The top bar should say
   **API ONLINE · REAL**.

Good to know:
- **Sleeping**: a free service goes to sleep after 15 minutes with no visitors. The next visitor waits about a
  minute while it wakes up (Render shows a loading page; if the dashboard is up before the engine, the page says
  "Waking up the demo server…" and opens by itself). 750 free hours per month are enough for one service running
  all month.
- **Files reset**: the host's disk is wiped on every restart, redeploy and sleep. Traces, routing memory and the
  demo's request counts start empty again. The Benchmark page is not affected (its files are in the repository).
- **Logs**: Render dashboard → the `neuroroute` service → **Logs**. Lines starting with `[start_hosted]` come from
  the start script; keys are never printed.
- **Change a setting**: Render dashboard → service → **Environment** → edit → **Save changes** (the service
  restarts). Changing `render.yaml` and pushing also works.
- The host runs in **real** mode with the public-demo limits on (`NEUROROUTE_PUBLIC_DEMO=true`: 6 questions per
  minute and 300 per day for all visitors together). Every call uses your free Groq tier.
- To try the hosted setup on your own computer first (mock, no calls):
  ```powershell
  $env:NEUROROUTE_MOCK = "true"; $env:PORT = "8601"; .\.venv\Scripts\python.exe scripts\start_hosted.py
  ```
  then open <http://localhost:8601>; Ctrl+C stops both processes.

**Second service (branch `final`): `neuroroute-final`.** On branch `final`, `render.yaml` describes a second
service that runs ONE process (`NEUROROUTE_UI=console`: uvicorn on the public port, API + web console, no
Streamlit), with the public-safe API on (`NEUROROUTE_PUBLIC_API=true`, `NEUROROUTE_TRUST_PROXY=true`) and
`DEMO_REQUIRE_ACCESS=false`: an open demo (the hackathon is online), so anyone with the link can run questions
within the per-visitor and daily limits. Create it with **New → Blueprint → this repository → branch `final`**;
Render then asks for two secrets: `GROQ_API_KEY` and `GEMINI_API_KEY`. (To require a code again: set
`DEMO_REQUIRE_ACCESS=true` and add a `DEMO_ACCESS_CODE` secret.)
The first service keeps using `main`'s `render.yaml` and is not affected. To rehearse it on your laptop ($0, mock):
```powershell
$env:NEUROROUTE_MOCK="true"; $env:NEUROROUTE_SKIP_DOTENV="1"; $env:NEUROROUTE_PUBLIC_DEMO="true"; $env:NEUROROUTE_UI="console"; $env:NEUROROUTE_PUBLIC_API="true"; $env:DEMO_REQUIRE_ACCESS="true"; $env:DEMO_ACCESS_CODE="pick-one"; $env:PORT="8601"; .\.venv\Scripts\python.exe scripts\start_hosted.py
```

Other tools: `scripts\plan_demo.py` (plans for 8 sample requests, no model call),
`scripts\make_test_images.py` (regenerates `data/images/`).

---

## Results

**Run:** `results/final-1/`, run on **2026-12-05** (UTC; 20:35–21:02), real calls on the **Groq free tier**
(`mock = False`, **$0 billed**). 64 cases × 5 modes = 320 pairs, **320/320 `ok`**:
**44 dev cases** (`data/eval/cases.jsonl`) and **20 held-out cases** (`data/eval/heldout.jsonl`, frozen and
SHA-256-pinned in commit `1c9f2c9` **before** pathway repair, the fast paths and routing memory were written).
Ladder: small `gpt-oss-20b · low`, medium `gpt-oss-120b · low`, strong `gpt-oss-120b · high`,
vision/verifier `qwen3.8-27b · none`, at real Groq prices (recorded in `run.json`). Cost = **estimated cost at
reference prices**. A 10-row hand audit (incl. 2 held-out rows and 3 LLM-judge rows) agreed **10/10**
(`results/final-1/AUDIT.md`).

**Grader fix after the run (2026-12-06, no model calls):** reading the answers to held-out case HC03 (a question the
documents do NOT answer) showed two grader bugs. (1) Honest "I'm not aware of / not certain about / not familiar
with the specific …" answers were graded wrong. (2) An **invented** insurance policy passed as a refusal because
one of its headings was "What is **not** covered". The refusal grader now knows those phrases and ignores markdown
headings and table rows. A regression test uses both answers. Re-graded with `--regrade` (every mode, same rule;
the held-out *cases* file is unchanged). **4 of 320 rows changed, all wrong → right:** HC03 adaptive,
baseline_strong, baseline_medium and C05 baseline_medium. Adaptive's HC03 *first* answer (the invented policy)
changed from right to wrong. Changed rows keep `regraded_from`.

### The three claims, with their numbers

**(a) Cost and latency vs the fixed pipelines, at equal or better accuracy**

| split | mode | correct | accuracy | avg est. cost | vs strong | vs medium | avg latency | p50 | p95 | calls/request |
|---|---|---|---|---|---|---|---|---|---|---|
| dev (44) | **adaptive** | 42/44 | 95.5% | $0.000401 | **−31.4%** | −0.3% | 3.11 s | 622 ms | 17.7 s | 1.25 |
| dev (44) | baseline_strong | 41/44 | 93.2% | $0.000584 | 0% | +45.4% | 2.74 s | 777 ms | 17.1 s | 1.00 |
| dev (44) | baseline_medium | 42/44 | 95.5% | $0.000402 | −31.2% | 0% | 2.12 s | 582 ms | 17.0 s | 1.00 |
| dev (44) | baseline_small | 40/44 | 90.9% | $0.000349 | −40.2% | −13.0% | 2.53 s | 562 ms | 17.7 s | 1.00 |
| held-out (20) | **adaptive** | 19/20 | 95.0% | $0.000411 | **−28.8%** | −2.1% | 2.68 s | 563 ms | 17.4 s | 1.10 |
| held-out (20) | baseline_strong | 19/20 | 95.0% | $0.000578 | 0% | +37.6% | 1.89 s | 721 ms | 3.7 s | 1.00 |
| held-out (20) | baseline_medium | 19/20 | 95.0% | $0.000420 | −27.3% | 0% | 1.49 s | 555 ms | 2.0 s | 1.00 |
| held-out (20) | baseline_small | 18/20 | 90.0% | $0.000345 | −40.4% | −17.9% | 2.39 s | 558 ms | 17.8 s | 1.00 |

(vs strong / vs medium = cost reduction; a minus sign means cheaper. From `summary.csv`, `split` = dev / heldout.)

What the numbers support:
- **vs always-strong: yes.** Adaptive is **31% cheaper on dev and 29% cheaper on held-out**, with equal or better
  accuracy (dev 42 vs 41 correct, held-out 19 vs 19). One case is not a real accuracy difference, so the claim is
  "**the same accuracy at about 30% lower estimated cost**", and it holds on the held-out set it was not tuned on.
- **vs always-medium: no saving.** Same accuracy (42 vs 42, 19 vs 19) and practically the same cost (0.3% / 2.1%
  cheaper). Our medium tier is the strong model's *own* model (`gpt-oss-120b`) at low reasoning effort, and it
  turned out to be a very strong fixed baseline on these cases. Adaptive's advantage over it is not cost. It is the
  checks it adds: escalation fixed 2 wrong first answers, and 1 unsupported high-risk answer was flagged low
  confidence instead of being returned as if it were fine (HC02, see (c)).
- **Latency: not better.** Adaptive's median is faster than always-strong (622 vs 777 ms dev, 563 vs 721 ms
  held-out) and about the same as always-medium (622 vs 582, 563 vs 555 ms). Its **average is slower** than both
  (3.11 s vs 2.74 / 2.12 s on dev), because it makes 1.1–1.25 calls per request (calculator steps, escalations).
  The ~17–20 s p95 values are image requests waiting out Groq's free-tier tokens-per-minute limit in every mode.
  How many image rows hit that wait differs by mode (held-out strong/medium: none), so the p95 differences say
  nothing about routing.

**(b) What routing memory changed: nothing in this benchmark**

`adaptive_memory` (memory on, learning online from an empty store, in case order) vs `adaptive` (memory off):

| split | plans changed | skip-ahead / step-down | avg est. cost: off → on | calls/request: off → on | correct: off → on |
|---|---|---|---|---|---|
| dev (44) | **0 of 44** | 0 / 0 | $0.000401 → $0.000401 (+0.002%) | 1.25 → 1.25 | 42 → 42 |
| held-out (20) | **0 of 20** | 0 / 0 | $0.000411 → $0.000431 (+4.9%) | 1.10 → 1.05 | 19 → 18 |
| all (64) | **0 of 64** | 0 / 0 | $0.000404 → $0.000410 (+1.6%) | 1.20 → 1.19 | 61 → 60 |

Memory was consulted on all 64 requests. It found a similar past request (similarity ≥ 0.55) only once (HV01 ~
V01, an image plan, which memory never changes). Every other best match was below 0.55, because the 64 cases are
deliberately all different questions. **So memory changed no plan, and the cost/accuracy differences above are
run-to-run model variation on identical plans.** Example: on HC03 the memory run's model invented a policy that the
plain run's model did not (`unchanged_but_grade_differs` = 1). Memory's effect is shown only on **similar**
requests: a step-down fired in the P10 demo (`results/memory-demo-1/`, 7 real calls) and again in the P12 dashboard
check (DEMO.md moment 3: the third of three similar TCP/UDP questions started at `llm_small` instead of
`llm_medium`). Skip-ahead has not fired with real models (see DEMO.md). One demo is not a measured saving.

**(c) Confidence quality (first pass, adaptive; heuristic confidence, not a calibrated probability; small n)**

| split | AUROC of first-pass confidence for "first answer correct" | first answers right / wrong |
|---|---|---|
| all (64) | **0.91** | 59 / 5 |
| dev (44) | 0.85 | 41 / 3 |
| held-out (20) | 0.97 | 18 / 2 |

- **Accepted on the first pass: 61 of 64, and 96.7% of those were correct** (59/61).
- By confidence: 0.8–1.0 → 57 answers, 98.2% correct; 0.6–0.8 → 6 answers, 50% correct; 0.2–0.4 → 1 answer, wrong.
- **Escalated: 2. Both first answers were wrong, both were right after the escalation** (R07: a two-part handbook
  question, top_k 3 → 6 + small → medium; HC03: an invented insurance policy → "I'm not certain … consult Kestrel's
  policies"). 0 unnecessary escalations.
- **Not accepted and not escalated: 1 (HC02, wrong):** the verifier did not support the strong model's answer and
  no fix was left (`no_fix_available`), so it was returned **marked low confidence**. HC02's real problem is
  routing: its retrieval probe (0.31) is under the gate, so the documents with the answer were never read (noted in
  P9, deliberately not tuned on the held-out set).
- The same measure on the `adaptive_memory` run (identical plans, different model samples): AUROC 0.77 (dev 0.85,
  held-out 0.64; held-out has only 2 wrong answers). With 5 wrong answers in 64, one or two answers move the AUROC
  a lot.

Charts: `results/final-1/charts/` (`accuracy_vs_cost_dev.png`, `accuracy_vs_cost_heldout.png`, combined
`accuracy_vs_cost.png`, `latency_by_mode.png`, `cost_by_category.png`, `escalation_breakdown.png`,
`learning_curve.png`), and the dashboard's Benchmark view (dev / held-out selector). `oracle` in `summary.csv` is
**computed, not run** (the cheapest correct recorded mode per case: dev 44/44 at $0.000327, held-out 19/20 at
$0.000338). The per-case table needs the git-ignored `raw/results.jsonl` (on the machine that ran the benchmark).

### History: v1 (`results/full-1/`, 2026-12-02) and why its claim was withdrawn

v1 was 44 dev cases × 3 modes on the **old ladder** (medium/vision/verifier `qwen3.8-27b`, no reasoning effort),
costed with **placeholder prices**: adaptive 42/44, always-strong 41/44, always-small 37/44, and adaptive "13%
cheaper than always-strong". **Repriced at the real Groq prices (`results/full-1-repriced/`, same rows, no new
calls), the v1 router cost 4.6% *more* than always-strong** ($0.000494 vs $0.000472 per request). The old medium
tier was the most expensive text model ($4.00 per 1M output tokens vs $0.71), so the ladder was not ordered by cost.
The 13% claim was withdrawn. P8 fixed the ladder (cost-ordered tiers + reasoning effort), and the final run above
measures it. v1's files are kept unchanged.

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
- **Small dataset.** 44 hand-written dev cases (8 simple, 8 factual, 8 retrieval, 8 math, 6 vision, 6 complex) + 20
  frozen held-out cases. A one- or two-case difference is noise. The documents are a small fictional company corpus
  (9 files in `data/docs/`).
- **Routing memory is unproven at benchmark scale.** It changed 0 of 64 plans in the final run (no two cases were
  similar enough); its effect is shown only in demos with similar requests. Lookup time grows linearly with the store.
- **Rule-based planner and estimator.** Complexity is scored with hand-tuned rules, not a learned router; it can
  misjudge unusual wording (e.g. an open-ended checklist request was rated "trivial").
- **LLM-judged cases.** 2 of 44 cases (open-ended answers) are graded by an LLM judge (the VERIFIER model). They are
  labelled `llm_judge` everywhere, and a hand audit of 10 rows (including 3 judge rows) agreed 10/10.
- **One escalation at most**, and escalation can't fix everything (e.g. a general-knowledge question answered from
  irrelevant documents: "the context does not contain it").
- **Audio is not benchmarked.** Voice input was checked by hand with real recordings only.
- **`results/final-1` predates the retry, fallback, cache and audio additions.** The benchmark forces cache and
  fallback off, and text routing is unchanged.
- **The hosted demo runs STRONG at effort `high`** (as in final-1); `.env.example` defaults to `medium` locally.
- Mock mode (`[MOCK]` answers) exists for tests and offline demos only; mock results are never used in any claim.

## License

MIT, see [`LICENSE`](LICENSE). Third-party question sets in `data/matrix/questions/` keep their own licences (listed
with sources in [`data/matrix/SOURCES.md`](data/matrix/SOURCES.md); ARC-Challenge is CC BY-SA 4.0).
