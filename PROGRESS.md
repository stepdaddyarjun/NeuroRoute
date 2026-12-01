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
`CHOOSE_AFTER_SMOKE_TEST`. Audio (mentioned in the brief) is out of scope for the MVP.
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

**Next:** the user runs the smoke test with a real Groq key and chooses the MEDIUM/VISION/VERIFIER models. Then P2 (executor, LangGraph loop, tracing, FastAPI).
