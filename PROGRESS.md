# PROGRESS

Update this at the end of every phase: what works, what doesn't, next step.

## Checklist
- [x] P0 Setup: planning docs, folder structure, `.venv`, dependencies installed
- [x] P1 Core: config, schemas, adapters + mock, smoke test, analyzer, estimator, budget, registry, planner, tests
- [x] P2 Execution: DAG executor, LangGraph loop, tracing, FastAPI, first real end-to-end calls
- [x] P3 Retrieval, calculator, vision + test images
- [ ] P4 Confidence, verifier, escalation, budget termination, demo scenarios
- [ ] P5 Baselines, 44-case dataset, graders, benchmark runner, charts
- [ ] P6 Streamlit dashboard
- [ ] P7 Hardening, README, demo script, final benchmark

## Log

### P0 — Setup (2026-12-02)
**Works:** `.gitignore`, `PROJECT_PLAN.md`, `ARCHITECTURE.md`, `CLAUDE.md`, `.env.example`,
`requirements.txt` (exact pins), empty package structure, `.venv` on Python 3.12, core imports OK.
Spec files copied into `docs/`. Added a MEDIUM_LLM role / `llm_medium` node (brief's "moderate →
RAG + medium model") and a $0 free-tier strategy (ARCHITECTURE section 7).
**Doesn't / open:** No code yet. MEDIUM, VISION and VERIFIER model names are still
`CHOOSE_AFTER_SMOKE_TEST` (resolved in P1 by the real smoke test). Audio (mentioned in the brief) is out of scope for the MVP.
**P0 audit (2026-12-02):** every Step 1-4 item verified (files, .gitignore entries, pinned deps, .venv 3.12, import check, package folders, .env untracked).
**Next:** P1 Core (after the user replies "approved").

### P1 — Core (2026-12-02)
Budget update from user: free tiers first, at most $1–3 total paid spend if really needed.

**Works (83 tests pass, mock mode, network blocked in tests):**
- `core/config.py`: 5 roles × 3 providers from env. Mock is explicit (never the default). Missing key / unset model / missing base URL → `ConfigError` naming the env var. Keys are held as SecretStr and registered for redaction.
- `core/schemas.py`: strict plan schema. Rejects unknown node types, unknown params or conditions, cycles, missing or self dependencies, duplicate ids, conditions without a matching ancestor, non-ancestor param refs, and a wrong `verification_required` flag.
- `core/redact.py`: key patterns, known values, sensitive dict keys, and a logging filter.
- `core/pricing.py`: reference cost vs billed cost (free tier and mock = $0).
- `adapters/`: OpenAI-compatible adapter (30 s timeout, ≤2 retries on 429/5xx, honours Retry-After, won't wait out daily limits, strips `<think>` blocks), throttle, deterministic `[MOCK]` adapter, factory. Images are blocked for every non-vision role.
- `analysis/`: analyzer (modality, image validation, regex markers, sub-question count) and rule-based estimator (score, category, task type, flags, reasons; no LLM).
- `planning/`: budget manager, registry (7 node types), deterministic planner + `dry_run`. Greeting → `llm_small`; handbook → `retrieve → llm_medium | llm_strong`; high-risk → `retrieve → llm_strong → verify`; math → `llm_small → calculator → llm_small | llm_medium`; image → `vision`.
- `scripts/smoke_test_models.py`: per-role tiny call, `--try ROLE=[PROVIDER:]MODEL`, `--list-models PROVIDER`.

**Calibration changes made during P1:** sub-questions joined by "and how/what/..." now count even without `?`. Added a `multi_step_extra` bonus (+0.10 for ≥2 different multi-step markers). The complex boundary moved from 0.60 to 0.50, because before that a multi-part analysis question could never reach `complex`.

**Not done / limits:**
- No real API call made yet: there is no `.env` in this repo. MEDIUM/VISION/VERIFIER model names still need the smoke test.
- Pricing values are TODO-VERIFY placeholders.
- The retrieval probe is a `NullProbe` until P3. Retrieval is currently triggered by document wording only.
- Mock `extract_expression` returns generic text; P3 makes the calculator flow work in mock mode.

**Real smoke test done (2026-12-02, Groq free tier, 12 tiny calls total, $0):** Groq's catalogue had
changed. The Llama 3.1/3.3/4 models are gone. Chat models available: gpt-oss-20b, gpt-oss-120b,
qwen3.8-27b, allam-2-7b. Chosen and written to `.env` (all 5/5 OK):
small=`openai/gpt-oss-20b` (~0.5–0.8 s), medium=`qwen/qwen3.8-27b` (~2 s), strong=`openai/gpt-oss-120b` (~2.6 s),
vision=`qwen/qwen3.8-27b` (correctly answered "Red" for the test image), verifier=`qwen/qwen3.8-27b`
(a different family from strong). `.env.example`, `pricing.yaml`, ARCHITECTURE.md and the tests were
updated to match.
**Risks found:** (1) qwen3.8-27b serves 3 roles and shares one free-tier daily quota. A free Gemini key
as backup is recommended. (2) The gpt-oss models spend hidden reasoning tokens: 43 output tokens for "OK".
That adds latency and tokens; P2 may set Groq's `reasoning_effort=low` for the small model.
(3) The medium model is slower than the small one, so the brief's latency ordering only partly holds.

**Gemini backup (2026-12-02, 5 tiny calls, $0):** the key works. `gemini-3-flash-preview` passes text and image
checks. `gemini-2.5-flash` is listed but returns 404 for chat. Groq stays primary; Gemini is used only by editing `.env`.

**P1 prompt reconciliation (2026-12-02):** P1 was first built from PROJECT_PLAN.md before the user's P1 prompt
arrived. Comparing against it found 8 gaps, all fixed:
- added `RouteRequest`, `Trace` (+ `TerminationReason`, `EscalationRecord`) schemas; `BudgetSnapshot` moved into schemas
- smoke test now lists model ids for every provider with a key (step 1) before the role calls (step 2)
- retrieval probe is now a plain pluggable function (`null_probe` returns 0)
- budget API renamed to `can_afford(estimate)`, `charge(actual)`, `remaining()`, `exhausted()`
- registry has `estimate_call()` / `cost_table()` (cost per call). The planner now uses it (single source)
- planner has `validate_plan()` with readable `PlanValidationError` messages
- new `scripts/plan_demo.py` + `neuroroute/planning/demo_samples.py` (8 requests -> 7 different graphs)
- tests: a 14-input estimator table, 8-inputs->>=4-graphs, validate_plan rejection, request/trace, plan_demo run
Estimator fix found by the new table: "... and explain/describe/compare ..." now counts as a 2nd sub-question.
Verified: 108 tests pass; plan_demo runs; real smoke test 5/5 OK (Groq), and models are listed for Groq and Gemini.

**Next:** P2 (executor, LangGraph loop, tracing, FastAPI, first real end-to-end calls).

### P2 — Execution (2026-12-02)
**Works (153 tests pass, mock mode, network blocked except loopback):**
- `execution/executor.py`: DAG executor (topological order; conditions; required vs optional inputs; budget check before
  every model call, stop + skip the rest when exhausted; try/except per node; failures recorded, never replaced with
  invented text; NodeResult for every node). Real nodes: llm_small, llm_medium, llm_strong. Stubs (`not_implemented`):
  retrieve, calculator, vision (P3), verify (P4). Pluggable `components={NodeType: fn}` for P3/P4.
- `execution/graph.py`: LangGraph StateGraph analyze -> plan -> execute -> evaluate -> (escalate -> execute) | finalize.
  Preflight: a missing key/model fails BEFORE any call (HTTP 503). Evaluate = placeholder (accepts any answer;
  termination `accepted_placeholder`). Escalate edge wired; off via `escalation.enabled: false`; escalate node is a stub.
  Minimal `baseline_strong` / `baseline_small` fixed plans (retrieve -> strong/small, vision for images).
- `observability/tracing.py`: JSONL trace per request in `data/traces/YYYY-MM-DD.jsonl` (redacted).
- `api/main.py`: /health, /plan, /route, /baseline?mode=, /traces?limit=. All responses redacted, UTF-8 charset.
- Fixed a P1 redaction bug: field names containing "token" (e.g. `input_tokens`) were being redacted.

**Real end-to-end (Groq free tier, 3 model calls, $0 billed):**
| request | category | plan | model | latency | tokens in/out |
|---|---|---|---|---|---|
| "Hi there" | trivial 0.00 | llm_small | gpt-oss-20b | 959 ms | 106/30 |
| sky is blue + sunsets | moderate 0.40 | llm_medium | qwen3.8-27b | 2688 ms | 65/512 |
| microservices vs monoliths | complex 0.50 | llm_strong -> verify (stub) | gpt-oss-120b | 2728 ms | 135/512 |
Deviation from the P2 prompt: it asked for a moderate question to use the STRONG model; with the medium tier
(user requirement) moderate -> medium, so a 3rd complex question was run to show the strong model.

**Doesn't / open:**
- ~~Long answers truncated at 512 output tokens~~ **FIXED (same day):** every call now records the API's
  `finish_reason`; `"length"` -> `truncated=true` on the call, the NodeResult (reason says TRUNCATED) and the trace.
  Per-role output limits (`adapter.max_tokens_by_role`): small 512, medium 1024, strong 2048, vision 512, verifier 512.
  Real re-test: medium 942/1024 tokens, complete; strong was still cut at 1024 (correctly flagged), and at 2048 it used
  1755 tokens, complete, 4.1 s. 3 extra free-tier calls, $0 billed.
- Planner token estimates are low for long answers (strong estimate 400 output tokens vs ~1700 real). Actual
  usage is always measured, so only the pre-run estimate is affected. Retune in P4 with the budget logic.
- Retrieval, calculator, vision and verify are stubs, so document, math and image requests fall back to plain model
  answers or produce no answer (images).
- Evaluate accepts everything (no confidence yet); escalation off.

**Next:** P3 (retrieval, calculator, vision + test images) after user approval.

### P3 — Retrieval, calculator, vision (2026-12-02)
**Works (265 tests pass, offline, mock):**
- `data/docs/`: 9 fictional **Kestrel Robotics** documents (handbook, leave and travel, KR-7 spec, Scout spec, warranty
  and refunds, IT security, on-call runbook, API rate limits, 2025 annual summary). 387-497 words each, specific
  numbers, names and dates. `README.md` says it is all fictional (not indexed).
- `components/retrieval.py`: paragraph chunking with 1-paragraph overlap (57 chunks, about 100 words each), BM25Okapi
  index built ONCE per router (test proves 1 build for 3 requests), `retrieve(query, k)`, relevance gate =
  0.6 x normalised top score + 0.4 x IDF-weighted query-term coverage (word terms only; numbers alone never count),
  threshold 0.35. The context cites `[doc:chunk]`. The Retriever is the estimator's probe (callable). With a real corpus,
  retrieval is decided by the probe, not by document-style wording.
  Calibration on 17 in-corpus vs 12 off-corpus questions: lowest in = 0.46, highest out = 0.31 (clean split at 0.35).
  Tried light stemming: it raised false matches ("receipt" -> expense "receipts", 0.62), so it was reverted.
- `components/calculator.py`: ast whitelist evaluator (no eval/exec/subprocess; a test checks the module's own AST),
  limits on length / tree size / exponent / result; `parse_expression` handles JSON in fences or prose. 49 malicious
  or invalid inputs rejected.
- Vision is a real model node; it is the ONLY node that gets the image (executor never attaches it elsewhere; the adapter
  guard is a second net). Tests: image + document question -> retrieve + vision, image only in the vision call.
- Math path retrieves first when the numbers live in the documents ("3 KR-7 arms" -> the extraction step sees
  EUR 18,900). A test checks the "retrieval" routing decision always matches the graph.
- `scripts/make_test_images.py`: 7 deterministic images + `data/images/answers.json`.
- Mock: the extraction step returns `[MOCK] {"expression": ...}` when the question contains an explicit expression, so
  offline demos can use the calculator path. Pure word problems make the calculator fail and fall back (no invented result).

**Real end-to-end (Groq free tier, 4 model calls, $0 billed):**
| path | question | plan | result | latency | tokens in/out |
|---|---|---|---|---|---|
| retrieval | vacation days per year | retrieve -> llm_small (medium fallback skipped) | 25 days (+28 after 5 yrs), correct | 1.2 s | 598/118 |
| calculator | 5000 EUR, 4% monthly, 3 yrs | llm_small -> calculator -> llm_small | `5000*(1+0.04/12)**(12*3)` = 5636.36, correct | 4.5 s | 289/371 |
| vision | receipt.png total | vision | EUR 14.40, correct | 2.6 s | 1339/169 |

**Doesn't / open:**
- Answers don't cite `[doc:chunk]` themselves (the context does). The money answer is not rounded to cents
  ("5636.359373 euros"). Both are small prompt tweaks; candidates for P4/P7.
- The ARCHITECTURE high-risk example no longer retrieves with the real corpus (dismissal law is not in the docs). Noted there.
- The receipt question's probe is 0.31, close to the 0.35 gate. Watch it in the P5 benchmark.
- verify is still a stub (P4); evaluate still accepts everything; escalation off.

**Next:** P4 (confidence, verifier, escalation, budget termination, demo scenarios) after user approval.

