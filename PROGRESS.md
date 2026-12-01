# PROGRESS

Update this at the end of every phase: what works, what doesn't, next step.

## Checklist
- [x] P0 Setup: planning docs, folder structure, `.venv`, dependencies installed
- [x] P1 Core: config, schemas, adapters + mock, smoke test, analyzer, estimator, budget, registry, planner, tests (real-key smoke test still pending, user action)
- [ ] P2 Execution: DAG executor, LangGraph loop, tracing, FastAPI, first real end-to-end calls
- [ ] P3 Retrieval, calculator, vision + test images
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
