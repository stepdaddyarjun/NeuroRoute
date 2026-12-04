# NeuroRoute — 5-minute demo script

**Goal:** show the judges that NeuroRoute builds a *different* computation graph for each request, escalates only when
the answer is weak, stops when the budget is used up, and does all this cheaper than a fixed "always the strong model"
pipeline, with real measurements.

All 7 requests below are the demo chips on the dashboard's **Route** view (click a chip, then **Route →**).
The exact texts are listed so you can also type or paste them.

---

## Before the demo (15 minutes earlier)

1. `.env` has `NEUROROUTE_MOCK=false` and your `GROQ_API_KEY` (see README).
2. Window 1: `.\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000`
3. Window 2: `.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py` → browser at <http://localhost:8501>.
4. Check the top bar says **REAL** (not MOCK). If it says MOCK, fix `.env` and restart the API.
5. **Warm-up + saved traces for the fallback:** run all 7 chips once (about 12 calls, free tier). They are saved
   to `data/traces/` and appear on the **Traces** page. Or run
   `.\.venv\Scripts\python.exe scripts\demo_scenarios.py --real` in a third window.
6. Make sure a backup video is on the laptop (see "Fallback" at the end).
7. Free-tier limit: Groq allows about 1,000 requests/day and 8,000 tokens/minute per model. Don't run the
   benchmark on demo day.

Answers come from real models and can differ a little from run to run. What is written under "Expect" below
happened in the P7 end-to-end check on 2026-12-04 (the same texts sent to the API with real calls, Groq free tier;
trace ids in `PROGRESS.md`). Rehearse the clicks in the dashboard once yourself before the demo.

---

## The script

### 0:00 – 0:30 · The problem (talk, no clicks)
> "Most AI apps send every request through the same pipeline, usually the biggest model. A 'hello' costs as much
> as a legal question. NeuroRoute looks at each request first and builds a graph just big enough for it: small
> model, medium model with document search, calculator, vision, or the strong model with a verifier. It checks its
> own answer and escalates only when needed, within a budget."

### 0:30 – 1:00 · GREETING: the cheapest path
- Chip **GREETING**: `Hello! How are you today?`
- **Expect:** complexity *trivial 0.00* → graph is one node: `llm_small` (gpt-oss-20b). ~1 s, 1 call.
- **Point out:** chapter **02 Pathway** shows a one-node graph; **04 Why this path** gives the estimator's reasons
  (no LLM was used to decide). Cost is a tiny fraction of a cent at reference prices, $0 billed.

### 1:00 – 1:50 · HANDBOOK (2 DOCS): a real escalation
- Chip **HANDBOOK (2 DOCS)**: `What is the Scout's payload capacity and how many requests per minute does the standard API tier allow?`
- **Expect:** graph `retrieve → llm_small` (with `llm_medium` as a fallback that is skipped). The first retrieval
  only finds the API document, so the small model says the payload is not in its context. NeuroRoute's
  **retrieval_parts** check (no LLM) sees that half the question was missed → **escalation**: retrieval widened from
  3 to 6 chunks + `llm_medium`. Final answer: **150 kg** and **600 requests per minute** (both correct).
- **Point out:** the pathway shows the **planned** graph and the **escalation lane** under it (the amended plan; the
  original is kept). Chapter **05 Confidence** lists every signal and which one failed. Note the label:
  "heuristic confidence, not a calibrated probability".

### 1:50 – 2:20 · CALCULATION: an external tool
- Chip **CALCULATION**: `What is 5000 * (1 + 0.04/12) ** 36? Round to cents.`
- **Expect:** graph `llm_small → calculator → llm_small`. The model only extracts the expression; the **safe
  calculator** (Python `ast` whitelist, no `eval`) computes it; the answer is **5,636.36**.
- **Point out:** chapter **07 Node details**: the calculator node with its exact expression and result. The
  confidence check verifies the tool's number appears in the answer.

### 2:20 – 2:50 · IMAGE: vision only when there is an image
- Chip **IMAGE** (attaches `data/images/receipt.png`): `What is the total amount on this receipt?`
- **Expect:** graph is just `vision` (qwen3.8-27b). Answer **14.40 EUR**.
- **Point out:** vision is *conditional*: only image requests get this node, and the image is sent only to the
  vision model, never to a text model.

### 2:50 – 3:40 · HIGH-RISK: strong model + independent verifier, then compare
- Chip **HIGH-RISK**: `A contractor's laptop with customer data was stolen. What must we do under Kestrel's IT security policy, and are we legally required to notify customers?`
- **Expect:** complexity *high_risk* → graph `retrieve → llm_strong → verify`. The strong model (gpt-oss-120b)
  answers from the IT security policy (report within 1 hour, etc.); the verifier (qwen, a different model family)
  returns **supported**. ~3 s, 2 calls.
- Then click **Compare with fixed pipeline** (chapter **06 Versus the fixed pipeline**).
- **Point out:** the fixed pipeline always does `retrieve → strong` — no verifier, no tier choice. The compare
  table shows both answers' latency, tokens and estimated cost side by side.

### 3:40 – 4:10 · HANDBOOK (1-CALL BUDGET): the budget stop
- Chip **HANDBOOK (1-CALL BUDGET)**: same text as the handbook question, budget preset **minimal** (1 model call).
- **Expect:** the same weak first answer is detected, but the escalation would need a second call. NeuroRoute
  **refuses to overspend**: `termination_reason = budget_exhausted`, the answer is marked **LOW confidence**, and
  the best answer so far is shown (it found 600 requests/minute, not the payload).
- **Point out:** "it tells you it is unsure instead of spending past your budget — and it never invents a
  missing fact."

### 4:10 – 4:50 · BENCHMARK view: real numbers
> P8 note: this section is rewritten in P12 with the final run. Until then it uses v1 (old ladder) repriced.
- Open the **Benchmark** view (run `full-1-repriced`: the real 2026-12-02 run, 44 cases × 3 modes, Groq free tier,
  costs recomputed at real Groq prices, no new calls).
- **Say exactly what the numbers say:** adaptive **42/44** vs always-strong **41/44** (one case = same accuracy),
  but at real prices adaptive cost **4.6% more** (the old medium tier was the most expensive model; P8 fixed the
  ladder). Always-small **37/44**. 4 escalations, 0 unnecessary, 2 fixed a wrong answer.
- **Point out:** the accuracy-vs-cost chart (the hollow *oracle* point is computed, not run: the best a router could
  do with these modes), and the footnotes: cost = estimated cost at **reference prices** (real Groq prices, checked
  2026-12-04), **$0 billed** on the free tier, 2 LLM-judged cases, hand audit 10/10.

### 4:50 – 5:00 · Close
> "Different graph per request, tools and vision only when needed, escalation only when the answer is weak, a hard
> budget stop, and every decision recorded in a trace. Same accuracy as the strong model, cheaper."

---

## What judges should notice (summary)

| Request | Graph | What it proves |
|---|---|---|
| Greeting | `llm_small` | cheap path for easy requests |
| Handbook (2 docs) | `retrieve → llm_small` ⟶ escalated `retrieve(6) → llm_medium` | conditional retrieval, confidence check, real escalation |
| Calculation | `llm_small → calculator → llm_small` | external tool use |
| Image | `vision` | conditional vision |
| High-risk | `retrieve → llm_strong → verify` | strong model + independent verification; compare vs fixed pipeline |
| Handbook (1-call budget) | `retrieve → llm_small`, escalation refused | terminates when the budget is exhausted |
| Benchmark view | — | measured accuracy / latency / tokens / cost vs baselines |

Five different planned graphs in the Route demo (6 with the optional MODERATE chip:
`Compare TCP and UDP and explain when to use each.` → `llm_medium`).

---

## Fallback: the API is rate-limited or the network is down

Signs: a request ends with an error like `HTTP 429` / `rate limit`, or **unrecoverable error** ("every model call
failed"). NeuroRoute never invents an answer in that case — say so, it is a feature.

1. **Saved traces (no network needed for the model):** open the **Traces** view. The warm-up run from "Before the
   demo" is listed there (newest first, real runs are not tagged MOCK). Click a trace: it renders the same Route
   chapters (pathway with replay, reasons, confidence, escalation, cost, latency). Walk through the same script
   using the saved traces. The Benchmark view also works offline (it reads `results/full-1/`).
   *Note:* `data/traces/` is git-ignored, so the saved traces exist only on the laptop that ran the warm-up.
2. **Backup video:** before demo day, record the full 5-minute script once with real calls (Windows: `Win + Alt + R`
   starts/stops Xbox Game Bar recording of the browser window; the file lands in `Videos\Captures`). Keep it on the
   desktop and play it if both the API and the saved traces fail.
3. **Last resort, mock mode:** set `NEUROROUTE_MOCK=true` in `.env` and restart the API. The graphs, reasons,
   budget stop and dashboard all work offline, but every answer starts with `[MOCK]` and the dashboard shows a MOCK
   banner. Say clearly that these are not real model answers.
4. If only one model hits its daily limit: switch that role to Gemini in `.env`
   (e.g. `MEDIUM_LLM_PROVIDER=gemini`, `MEDIUM_LLM_MODEL=gemini-3-flash-preview`) and restart the API.
