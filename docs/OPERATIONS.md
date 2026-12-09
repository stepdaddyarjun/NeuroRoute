# Operations

How to run, use and troubleshoot NeuroRoute. Setup is in the [README](../README.md#quick-start-windows-powershell);
hosting is in [DEPLOY.md](DEPLOY.md).

## Real-mode setup

1. Get a free Groq API key at <https://console.groq.com/keys>.
2. In `.env` set `NEUROROUTE_MOCK=false` and `GROQ_API_KEY=<your key>`.
3. Optional backup: a free Gemini key (<https://aistudio.google.com/apikey>) in `GEMINI_API_KEY`. To move a role to
   Gemini, set for example `VISION_LLM_PROVIDER=gemini` and `VISION_LLM_MODEL=gemini-3-flash-preview`.
4. Check every role with one tiny call each, sent with the role's reasoning effort. That is 5 chat calls plus 1 free
   model-list request per provider with a key, on the free tier. The table shows effort, reasoning tokens and
   TRUNCATED:
   ```powershell
   .\.venv\Scripts\python.exe scripts\smoke_test_models.py
   ```

**Never commit `.env`.** It is in `.gitignore`. Keys are never logged, never put in traces and never returned by the
API; key-like strings are redacted. With `NEUROROUTE_MOCK=false` and no key, the app refuses to run and names the
missing variable, for example `Missing GROQ_API_KEY ...`. It never falls back to mock silently.

## API

```powershell
.\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
```

Check <http://127.0.0.1:8000/health>: it shows `"mode": "mock"` or `"real"`, never a key. The interactive API page is
<http://127.0.0.1:8000/docs>.

| endpoint | what it does |
|---|---|
| `GET /health` | roles, providers (key set yes/no), mode, budget presets |
| `POST /plan` | dry run: analysis, complexity and plan, **no model call** |
| `POST /route` | adaptive routing: answer, plan, node results, confidence, escalations, metrics, trace id |
| `POST /baseline?mode=baseline_strong` | fixed pipeline (retrieve -> strong); also `baseline_medium`, `baseline_small` |
| `GET /traces?limit=20`, `GET /traces/{id}` | recorded traces |
| `POST /replay/estimate` | traffic replay, no model call; see [BENCHMARKING.md](BENCHMARKING.md#for-teams-replay-your-own-traffic) |
| `POST /v1/chat/completions` | OpenAI-compatible endpoint; see [below](#openai-compatible-endpoint) |

Example request from PowerShell:

```powershell
Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/route -ContentType "application/json" -Body '{"text": "Hello! How are you today?"}'
```

## OpenAI-compatible endpoint

Any OpenAI client works: change `base_url` and use model `neuroroute-auto`
([`examples/openai_client.py`](../examples/openai_client.py)).

- Text only, no streaming: `stream=true` returns 400.
- Response headers: `X-NeuroRoute-Route`, `X-NeuroRoute-Cost-USD` (estimated), `X-NeuroRoute-P-Correct`,
  `X-NeuroRoute-Request-Id`. Optional request header: `X-NeuroRoute-Lambda`.
- Same limits, caps, traces and redaction as `/route`. On the public demo the access code is the API key.
- Tested with the official SDK: [`tests/test_openai_endpoint.py`](../tests/test_openai_endpoint.py).

## Web console

The live site's UI, served by the API itself: plain HTML, CSS and JavaScript in `neuroroute/web/`, no build step.
Start the API and open <http://127.0.0.1:8000/>.

- **Route.** As you type, chapter 00 shows the plan for $0, with no model call: the pathway, the words that
  triggered each rule, the estimate, the cost vs always-strong and the learned router's view. **Route** (or
  Ctrl+Enter) streams the run: each step lights up, then chapters 01-07. **Compare with fixed pipeline** runs both at
  the same moment, side by side.
- **Benchmark.** The charts, tables and cases, then the evidence: caveats first, then the learned router vs the
  fixed pipelines. Nothing is re-run.
- **Story.** A long read; every number comes from a result file.
- **Your traffic.** Traffic replay; see [BENCHMARKING.md](BENCHMARKING.md#for-teams-replay-your-own-traffic).
- **Traces.** Recorded runs, replayed. **Ops:** this server's totals since its last restart.

Every number says whether it is real, estimated or mock. The page's HTML comes from the dashboard's own code
(`dashboard/web_render.py`). After changing `dashboard/assets` or the colours in `dashboard/components/brand.py`,
run `.\.venv\Scripts\python.exe scripts\build_web_brand.py`.

### Three requests to try

Click the **Try** chips on the Route page, or type:

1. **Easy:** `Hello! How are you today?` -> one node, `llm_small` at effort low, 1 call (chip **GREETING**).
2. **Document question:** `What is the Scout's payload capacity and how many requests per minute does the standard
   API tier allow?` -> `retrieve` -> a small model, escalated once if a part was missed (chip **HANDBOOK (2 DOCS)**).
3. **High-risk:** `A contractor's laptop with customer data was stolen. What must we do under Kestrel's IT security
   policy, and are we legally required to notify customers?` -> `retrieve -> llm_strong (high) -> verify` (chip
   **HIGH-RISK**).

Then click **Compare with fixed pipeline** to run the same question through `retrieve -> strong` side by side, and
**+ Audio** to ask by voice. Audio is transcribed first (node `n0 transcribe`), then routed like text.

## Streamlit dashboard

The v1 UI. It talks to the API over HTTP, so start the API first, then in a second window:

```powershell
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

Open <http://localhost:8501>. It does not open a tab by itself: `.streamlit/config.toml` sets `headless = true` for
the host. Three views:

- **Route:** type a request or click a demo chip. Shows the planned vs executed graph, reasons, confidence,
  escalations, cost, latency, and a compare button for the fixed baseline.
- **Benchmark:** results from `results/`, with a dev / held-out selector.
- **Traces:** the last 50 recorded requests.

## Demo scripts and other tools

```powershell
.\.venv\Scripts\python.exe scripts\demo_scenarios.py --mock    # 6 graphs + 1 budget stop; free, offline, [MOCK] answers
.\.venv\Scripts\python.exe scripts\demo_scenarios.py --real    # about 10-13 real calls (free tier, $0 billed)
.\.venv\Scripts\python.exe scripts\plan_demo.py                # plans for 8 sample requests, no model call
.\.venv\Scripts\python.exe scripts\make_test_images.py         # regenerates data/images/
```

The 5-minute judge demo is in [DEMO.md](../DEMO.md).

## When something goes wrong

NeuroRoute either answers or says in plain words what went wrong and what to do next. It never invents an answer
after a failed call and never switches to mock on its own.

### Failure cards

Every failure gets a card: a short title ("The free AI service is busy."), one sentence of explanation, "What you
can do", a **Try again** button, and the raw error in a closed **Technical details** box. The button counts down when
the provider said how long to wait. Keys are never shown.

Kinds of failure: the model ran out of space while thinking, service busy, daily free limit reached, took too long,
service not responding, model not set up (missing or rejected key), model retired, blocked by the safety filter,
unusable reply, cost or time limit reached, empty or too-long question, unusable image, server unreachable.

Answers that worked but deserve a remark get a small tag: *Retried with less thinking*, *Answered by backup model*,
*Instant: cached from N min ago*, *Answer was cut off*, *Not verified*, *No matching documents, answered from general
knowledge*.

### Retries and the backup model

- Each call has a 30 s timeout and at most 2 retries on 429 / 5xx, with exponential backoff that honours
  `Retry-After`.
- Requests to one provider queue instead of colliding. If the wait would be over 20 s, you get "busy, try again in N
  seconds" straight away.
- A role can name a backup (`*_FALLBACK_PROVIDER` / `*_FALLBACK_MODEL` in `.env`). It is used only when the main
  provider is busy or down, once, and only if the budget can pay for it. The answer then carries a highlighted line,
  for example "Backup used: Groq was busy, so Gemini (gemini-3-flash-preview) answered instead."
- "The free AI service is busy. Try again in 23 s." means Groq's per-minute limit was hit and no backup was set up,
  or the budget could not pay for it.
- "Today's free usage limit has been reached." means Groq's daily limit. The Benchmark and Traces pages still work;
  try later or set a backup model (see `.env.example`).

### Answer cache

The same question twice is answered instantly from an in-memory cache (1 hour): $0 and 0 calls. The original run's
numbers are shown, labelled as the original. **Run fresh** asks the models again.

### Status and long requests

- The top of the Route page shows whether the API is reachable, REAL or MOCK mode, and each provider as OK, "busy N s
  ago" or not configured. When Groq sends it, it also shows "Groq requests left today", one count per model.
- While a question runs, Route and Compare are greyed out and a line says what is happening, for example "Routing...
  calling the strong model". The UI waits as long as the slowest possible request (all retries, the backup, an
  escalation), computed from `config/settings.yaml`: about 14 minutes at most.

**Benchmarks are never affected by the cache or the backups.** They always run with both switched off, whatever
`.env` says, and `run.json` records `cache: false, fallback: false`.

## Public-demo limits

Set `NEUROROUTE_PUBLIC_DEMO=true` on a public host only; keep it `false` on your own computer.

- All visitors together: 6 model-calling questions per minute and 300 per UTC day (`DEMO_MAX_REQUESTS_PER_MINUTE`,
  `DEMO_MAX_REQUESTS_PER_DAY`). A cached answer does not count. Over the limit: "A few people are using the demo
  right now ... Try again in N s" or "Today's demo limit has been reached".
- With `NEUROROUTE_PUBLIC_API=true` (the live site): also 4 per minute and 40 per day per visitor
  (`DEMO_CLIENT_PER_MINUTE`, `DEMO_CLIENT_PER_DAY`), at most 4 open streams (`DEMO_MAX_STREAMS`), trace view tokens,
  no trace list, and no `/docs`.
- Streamlit dashboard only: each browser session gets 15 questions per 10 minutes (`DEMO_SESSION_LIMIT`; Compare
  counts 2).
- Smaller inputs: text up to 2000 characters, images up to 3 MB, audio up to 60 s / 5 MB.
- Resetting routing memory is turned off. Each visitor sees only their own traces.
- Optional access code: `DEMO_ACCESS_CODE`, enforced on the live site when `DEMO_REQUIRE_ACCESS=true`.
- All counts live in memory; a server restart forgets them.

## Troubleshooting

- **`error while attempting to bind on address ('127.0.0.1', 8000)`**: an API from an earlier session is still
  running. Close that window, or use another port and tell the dashboard:
  ```powershell
  .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8010
  $env:NEUROROUTE_API_URL = "http://127.0.0.1:8010"; .\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
  ```
  If 8501 is busy, Streamlit picks 8502 by itself and prints the URL.
- **Dashboard says the API is offline**: start the API first, then reload the page.
- **`Missing GROQ_API_KEY ...` (HTTP 503)**: real mode without a key. Add the key to `.env` or set
  `NEUROROUTE_MOCK=true`, then restart the API.
- **`HTTP 429` / rate limit**: the free tier's per-minute or per-day limit. Wait a minute, or move a role to Gemini.
- **Streamlit file uploads fail with a 403 on a host**: some proxies break Streamlit's upload check. Add
  `enableXsrfProtection = false` under `[server]` in `.streamlit/config.toml`, commit and push. It stays on by
  default because the check protects the upload form; switch it off only if uploads really fail.

## Code map

| part | where |
|---|---|
| config: roles, keys, budgets, prices | `.env`, `config/settings.yaml`, `config/confidence.yaml`, `config/pricing.yaml` |
| model adapter (official `openai` SDK) and mock | `neuroroute/adapters/` |
| analyzer, complexity estimator | `neuroroute/analysis/` |
| planner, registry, budget manager | `neuroroute/planning/` |
| DAG executor, LangGraph loop | `neuroroute/execution/` |
| retrieval, calculator | `neuroroute/components/` |
| audio check and transcription (`n0`) | `neuroroute/analysis/audio.py`, `neuroroute/execution/graph.py` |
| backup model (fallback) | `neuroroute/adapters/factory.py` |
| answer cache, public-demo limits | `neuroroute/api/cache.py`, `neuroroute/api/demo_limits.py` |
| confidence, verifier, escalation | `neuroroute/evaluation/` |
| traces | `neuroroute/observability/tracing.py` |
| API | `neuroroute/api/main.py` |
| web console | `neuroroute/web/` |
| benchmark: dataset, graders, runner, metrics, charts | `neuroroute/benchmark/`, `scripts/` |
| Streamlit dashboard | `dashboard/` |
