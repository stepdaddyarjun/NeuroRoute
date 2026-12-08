# PROGRESS

Update this at the end of every phase: what works, what doesn't, next step.

## Checklist
- [x] P0 Setup: planning docs, folder structure, `.venv`, dependencies installed
- [x] P1 Core: config, schemas, adapters + mock, smoke test, analyzer, estimator, budget, registry, planner, tests
- [x] P2 Execution: DAG executor, LangGraph loop, tracing, FastAPI, first real end-to-end calls
- [x] P3 Retrieval, calculator, vision + test images
- [x] P4 Confidence, verifier, escalation, budget termination, demo scenarios
- [x] P5 Baselines, 44-case dataset, graders, benchmark runner, charts, full real run, hand audit (10/10)
- [x] P6 Streamlit dashboard: Route (animated pathway), Benchmark (results files), Traces; day/night; 444 tests
- [x] P7 Hardening: 15 real pathway checks, 2 bugs fixed + 6 regression tests, DoD 12/12, README, DEMO.md, fresh-clone check; 450 tests
- [x] P8 Real prices + cost-ordered ladder with reasoning effort + baseline_medium; full-1 repriced (adaptive 4.6% MORE than strong); 471 tests
- [x] P9 Frozen held-out set (20 cases, SHA-256 pinned) + pathway repair (drop context) + bare-arithmetic fast paths + generative_task; 517 tests
- [x] P10 Routing memory: learns the starting tier from its own runtime outcomes (no labels); skip-ahead / step-down ±1; real demo: step-down fired (7 calls); 541 tests
- [x] P11 dev/held-out split in every summary, learning curve, confidence quality (AUROC, bins), router overhead benchmark, dashboard additions; 555 tests
- [x] P12 Final results (final-1, regraded after an HC03 grader fix), dashboard memory touches, empty-answer memory fix, DEMO.md (3 moments, real-verified), SLIDES.md; 578 tests
- [x] Bug fix (approved, outside the phase plan): empty answer after reasoning -> one retry at a lower effort; plain-English errors everywhere in the dashboard; 609 tests; real check 10 calls: bug did not reproduce, retry not seen live
- [x] Session 2 (approved, outside the phase plan): audio input via Groq Whisper (AUDIO role, `transcribe` node n0), dashboard voice input; 886 tests; real check pending
- [x] Session 4 (approved, outside the phase plan): Render free-tier deploy prepared (one service, both processes), cold-start screen, env checks; 971 tests; deployed afterwards and live-checked (1 real call)
- [x] Session 5 (approved, outside the phase plan): judge-facing README ("For judges"), DEMO/SLIDES/ARCHITECTURE updated for audio, fallback, cache and demo limits, docs consistency sweep, fresh-clone check; 976 tests
- [x] Final Prompt 1 (branch `final`): outcome matrix batch 1: routing_diff (0 of 64 changed), 224 questions + frozen test split, collector with quota guard, report; 107 of 160 new questions collected for real (543 calls, $0 billed); 1020 tests
- [x] Final Prompt 2 (branch `final`): learned router + frontier evaluation; promotion rule failed, v1 stays default, `learned` experimental; 1058 tests
- [x] Final Prompt 3 (branch `final`): live engine (run events, /route/stream SSE, $0 /plan/live, budget knobs, stop ledger) + public-safe API; routing unchanged (0 of 64); 0 real calls; 1118 tests
- [x] Final Prompt 4 (branch `final`): web console (Live, Race, Proof, Ops, My runs, How it works) served by FastAPI, /proof (read only), access-code gate, one-process start + render.yaml for `neuroroute-final`; routing unchanged (0 of 64); 0 real calls so far; 1159 tests
- [x] Final Prompt 4 redesign (branch `final`, your request): the web console rebuilt in the dashboard's design (same hero, top bar, chapters 01-07, PATHWAY, Benchmark, Traces) and made live; Race/Proof/Ops/access code moved into it; routing unchanged (0 of 64); real smoke test 5 requests / 7 calls / $0; 1183 tests
- [x] Final Prompt 5 (branch `final`): outcome matrix batch 2 (all 160 new questions now complete, 265 real calls, $0 billed); router-2 retrained + evaluated; promotion rule failed again, v1 stays default; PROOF page shows router-2 (router-1 kept); routing unchanged (0 of 64); 1198 tests
- [x] Final Prompt 7 (branch `final`): impact pack: traffic replay + bill projection (/replay/estimate, YOUR TRAFFIC page, 2 synthetic samples), OpenAI-compatible /v1/chat/completions, mock load test (results/load-1); routing unchanged (0 of 64); real SDK check: 3 requests / 5 Groq free-tier calls, $0 billed; 1259 tests
- [x] Prompt 8 (branch `final`): live end-to-end check `results/final-2` (20 TEST questions, 45 real calls, $0; live = replay on 19 of 20 correct), README "What's new", DEMO/SLIDES/ARCHITECTURE, MIT LICENSE; routing unchanged (0 of 64); 1305 tests; switch-over steps written (your clicks pending)
- [x] Prompt 4b (branch `final`): STORY page: a 10-chapter long read as the first tab (#story, #story/<chapter>), every number from facts.json built from the real result files, $0 live X-ray, 9 verified arXiv links; routing unchanged (0 of 64); 0 real calls; 1288 tests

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


### P4 — Confidence, verifier, escalation, budget stop (2026-12-02)
**Works (315 tests pass, offline, mock):**
- `evaluation/verifier.py`: VERIFIER_LLM gets question + answer + evidence (retrieved context and/or calculator
  result) and must return strict JSON `{"verdict": "supported|unsupported|unsure", "issues": [...]}`. Parsing
  tolerates `<think>`, code fences and the `[MOCK]` prefix. Anything else (prose, broken JSON, unknown verdict,
  `issues` not a list of strings) means the verdict is MISSING. It is never counted as a pass (12 invalid-reply tests).
  The mock verifier always answers `unsure`: a mock cannot check facts, so it never pretends "supported".
- `evaluation/confidence.py` + `config/confidence.yaml` (weights, thresholds 0.6 / high_risk 0.7, hedge phrases):
  8 signals, each listed with value, weight, passed and detail, labelled "heuristic confidence (not a calibrated
  probability)". Signals that don't apply are listed but not scored (weights re-normalised).
  Accepted = score >= threshold AND no blocking signal failed (hedging, retrieval_parts, tool_success,
  tool_result_in_answer, verifier). high_risk: the verifier must say "supported"; a missing verdict blocks acceptance.
- New REAL signal `retrieval_parts` (no LLM): a multi-part question is split into sub-questions. A part is MISSED
  when the top-k chunks cover < 34% of its words but the top 6 cover >= 67%. Checked on 19 single-topic questions
  (no false flag) and 4 two-topic questions: only "Scout payload + API rate limit" is flagged (0.0 -> 1.0).
- `evaluation/escalation.py`: failed signals -> fixes -> budget check -> amended plan:
  text model one tier up (straight to strong on verifier "unsupported" or high_risk), widen retrieval top_k -> 6,
  math -> stronger expression extractor, add a verifier for high_risk. If the budget can't pay: drop an optional
  verifier, else refuse -> `budget_exhausted`. Loop guard: an amended plan identical to the one that ran is refused
  (`no_fix_available`). Hard cap 1 escalation + budget preset cap + LangGraph recursion_limit 25.
- `graph.py`: evaluate = confidence; the evaluate -> escalate|finalize edge is the escalation decision
  (`escalation.enabled: true`). The trace keeps `initial_plan` AND `amended_plan` (with `amends_plan_id`), every
  evaluation, every escalation record (failed signals, fixes, estimate, budget problems), `final_answer_plan_id`.
  Final answer = the best one (accepted first, then highest confidence). No answer at all -> abstain message
  (`abstained=true`), never invented text. New termination reason `no_fix_available`; `accepted_placeholder` removed.
- API `/route` now returns `confidence`, `confidence_label`, `evaluations`, `escalation_count`, `abstained`.
- Mock: the "phrase the tool result" step repeats the calculator's number (still `[MOCK]`), so mock math is not
  escalated for a mock-only reason.
- `scripts/demo_scenarios.py [--mock|--real] [--json out.json]`: 6 requests + the high-risk one on `tight`.

**Demo table, MOCK mode (13 mock calls):**
| scenario | complexity | planned | executed | escalated | confidence | termination |
|---|---|---|---|---|---|---|
| greeting | 0.00 trivial | llm_small | llm_small | no | 1.0 | confidence_met |
| factual | 0.00 trivial | llm_small | llm_small | no | 1.0 | confidence_met |
| handbook (2 docs) | 0.20 simple | retrieve,llm_small,llm_medium | retrieve,llm_small \| retrieve,llm_medium | yes (retrieval_parts) | 1.0 | confidence_met |
| calculation | 0.20 simple | llm_small,calculator,llm_small | same | no | 1.0 | confidence_met |
| image | 0.25 simple | vision | vision | no | 1.0 | confidence_met |
| high-risk | 0.50 high_risk | retrieve,llm_strong,verify | same \| same (top_k 6) | yes (verifier unsure) | 0.77 LOW | max_escalations_reached |
| high-risk (tight) | 0.50 high_risk | retrieve,llm_strong,verify | same | refused (needs 2 calls, 1 left) | 0.76 LOW | budget_exhausted |

**Demo table, REAL mode (Groq free tier, 11 model calls, $0 billed; reference-price estimate $0.0027 total):**
| scenario | executed | escalated | confidence | termination | latency | est. cost | answer |
|---|---|---|---|---|---|---|---|
| greeting | llm_small | no | 1.0 | confidence_met | 1.1 s | $0.000019 | "Hello! I'm doing well..." |
| factual | llm_small | no | 1.0 | confidence_met | 1.9 s | $0.000020 | Canberra (correct) |
| handbook (2 docs) | retrieve,llm_small \| retrieve,llm_medium | **yes** | 1.0 | confidence_met | 4.8 s | $0.000419 | 150 kg + 600 req/min (both correct) |
| calculation | llm_small,calculator,llm_small | no | 1.0 | confidence_met | 5.2 s | $0.000160 | 5636.36 (correct) |
| image | vision | no | 1.0 | confidence_met | 2.4 s | $0.000484 | 14.40 EUR (correct) |
| high-risk | retrieve,llm_strong,verify | no | 0.94 | confidence_met | 4.4 s | $0.000839 | 1-hour reporting rule etc.; verifier: supported |
| high-risk (tight) | retrieve,llm_strong,verify | no | 0.94 | confidence_met | 4.8 s | $0.000802 | same; used 2,498 / 4,000 tokens |
The real escalation: small model hedged ("context doesn't include the Scout") AND retrieval_parts failed (top 3
chunks all from the API doc) -> top_k 3 -> 6 + small -> medium -> both facts found.

**Doesn't / open:**
- Real mode did NOT show a budget stop: the strong answer was verified "supported" on the first try, so the tight
  run finished inside its budget (confidence_met). The budget stop is proven in mock mode and in tests only.
- The real verifier said "supported" although the legal half of the high-risk question is not in our documents
  (the answer probably said "check with legal"). The verifier may be lenient; watch verdicts in the P5 benchmark.
- Answers still don't cite `[doc:chunk]` themselves; the receipt probe (0.31) is still close to the gate.

**P4 follow-up (2026-12-02): "6 different graphs + real escalation + real budget stop".** The old table had only
5 different graphs (greeting and factual were both `llm_small`) and the budget stop happened in mock mode only.
Changes: "factual" -> "moderate" ("Compare TCP and UDP and explain when to use each." -> `llm_medium`); the
`high-risk (tight)` row -> `handbook (1-call budget)` on a new `minimal` preset in `config/settings.yaml`
(1 model call). The handbook question fails the no-LLM `retrieval_parts` check every time, so the router always
wants to escalate, and on 1 call it can't pay -> `budget_exhausted`, low confidence, best answer kept. Nothing is
faked. The script prints a summary line (graphs / escalations / budget stops); the test checks 6 graphs.

**Demo table, REAL mode (Groq free tier, 10 model calls, $0 billed; reference-price estimate $0.0023):**
| scenario | budget | planned | executed | escalated | confidence | termination | latency |
|---|---|---|---|---|---|---|---|
| greeting | normal | llm_small | same | no | 1.0 | confidence_met | 1.1 s |
| moderate | normal | llm_medium | same | no | 1.0 | confidence_met | 3.1 s |
| handbook (2 docs) | normal | retrieve,llm_small,llm_medium | retrieve,llm_small \| retrieve,llm_medium | **yes** | 1.0 | confidence_met | 3.6 s |
| calculation | normal | llm_small,calculator,llm_small | same | no | 1.0 | confidence_met | 5.1 s |
| image | normal | vision | same | no | 1.0 | confidence_met | 5.0 s |
| high-risk | normal | retrieve,llm_strong,verify | same | no | 0.94 | confidence_met | 7.4 s |
| handbook (1-call budget) | minimal | retrieve,llm_small,llm_medium | retrieve,llm_small | refused | 0.66 LOW | **budget_exhausted** | 2.7 s |
Result: 6 different planned graphs, 1 real escalation (150 kg + 600 req/min, both correct), 1 real budget stop
(the small model said the Scout payload is not in its context; the router flagged it and stopped instead of
spending past the budget). 315 tests pass.

**Next:** P5 (baselines, 44-case dataset, graders, benchmark runner, charts) after user approval.


### P5 — Benchmark (2026-12-02)
**Works (361 tests pass, offline, mock):**
- `data/eval/cases.jsonl`: 44 cases = 8 simple/conversational, 8 factual (general knowledge), 8 retrieval (answers only
  in the fictional Kestrel docs; a test checks the numbers are in `data/docs`), 8 math/tool (3 need a document number),
  6 vision (`data/images`), 6 complex/high-risk (incl. a trap question: 4 months of service -> statutory leave only, and a
  question the docs do NOT answer -> `refusal_expected`). Graders: 19 exact_number, 12 contains_all, 5 contains_any,
  5 regex, 1 refusal_expected, **2 llm_judge** (S08 thank-you note, C06 SEV1 checklist; notes say OPEN-ENDED).
- `neuroroute/benchmark/graders.py` (+ 32 unit tests): numbers handle `1,500`, LaTeX `5{,}636.36`, markdown bold and
  `KR-7` (not a number 7 payload -> R03 uses a regex). Phrases need word boundaries ("19" != "2019").
  llm_judge = VERIFIER_LLM model with the case's key points, strict JSON `{"covered": [...], "contradiction": bool}`.
  Invalid JSON, no judge, a failed call or a mock judge -> **ungraded (None), never a pass**. Every judged row has
  `judge_used=true`.
- Trace change (small, stated reason): `Trace.attempts` stores each plan's FULL answer, confidence and verifier verdict, so
  the pre-escalation answer can be graded (unnecessary-escalation rate). Old trace lines still load.
- `neuroroute/benchmark/runner.py` + `scripts/run_benchmark.py`: cases one at a time, per-provider RPM throttle +
  `--pause` (2 s in real mode), prints a call estimate (planner dry run) and asks before real calls (`--yes` skips).
  Resume: pairs with an `ok` row are skipped; failed pairs are retried; the latest row per pair wins. A 429/quota failure
  stops the run cleanly. `run.json` + every row carry `mock`; mixing mock and real in one directory is refused.
  Provider failures (HTTP errors, timeouts, connection) are `error`/`rate_limited`, never graded, and left out of the
  metrics (listed as excluded). A model that returns an EMPTY answer is NOT a provider failure: graded wrong.
- `neuroroute/benchmark/metrics.py`: on the paired set (cases with an ok row in every mode): accuracy overall + per
  category, ungraded count, avg/P50/P95 latency, avg/total tokens, avg/total estimated cost, cost reduction % vs
  baseline_strong, escalation rate, unnecessary escalations / all escalations, "escalation fixed the answer", refused
  escalations, verifier outcomes (supported/unsupported/unsure/missing), low-confidence rate, abstains, truncations.
  **Oracle row** = cheapest correct recorded mode per case (computed, not run). Writes `summary.json` + `summary.csv`.
- `scripts/make_charts.py`: accuracy vs avg cost (oracle hollow), latency box plot, cost by category, escalation
  breakdown -> `results/<run>/charts/`. Validated colour-blind-safe palette, direct labels; mock charts say MOCK DATA.
- `scripts/audit_sample.py`: prints 10 graded rows (llm_judge rows up to half, rest random, seed 7) and writes AUDIT.md.

**Check runs:**
- Mock, 5 cases (F01 R07 M01 V02 C06) -> `results/check-mock-5/` (all rows mock; numbers meaningless by design).
- **Real, same 5 cases (Groq free tier, ~22 model calls + 1 resume call, $0 billed)** -> `results/check-real-5/`:

| mode | accuracy | avg latency | p95 | avg est. cost | vs strong | escalations |
|---|---|---|---|---|---|---|
| adaptive | 5/5 | 1.6 s | 3.0 s | $0.000244 | -41.9% | 1 (R07, fixed the answer; 0 unnecessary) |
| baseline_strong | 4/5 | 1.6 s | 3.6 s | $0.000420 | 0% | - |
| baseline_small | 3/5 | 3.0 s | 9.6 s | $0.000182 | -56.7% | - |
| oracle (computed) | 5/5 | 3.8 s | 10.0 s | $0.000242 | -42.4% | - |
5 cases are far too few for a claim; this only proves the pipeline works on real calls. Findings: both baselines miss
the Scout payload on R07 (one retrieval of top-3 chunks); gpt-oss-20b returned an EMPTY answer to the compound-interest
question twice (baseline_small has no calculator) - first classified as a provider error and excluded, which hid an
adaptive win; fixed (empty answer = wrong). The LLM judge gave C06 5/6 key points in all 3 modes; I read the 3 answers
and agree. C06 was estimated "trivial" (-> small model, correct anyway): estimator calibration note for P7.

**Real limits (read from Groq response headers, 3 tiny calls, $0):** per model 1,000 requests/day and 8,000 tokens/minute.
Daily token limits are not in the headers (unknown). Measured tokens per call: gpt-oss-20b ~580, gpt-oss-120b ~940
(complex answers up to ~3,000), qwen3.8-27b ~1,380 (vision/medium/verifier), judge ~620.

**Full real run estimate (44 cases x 3 modes = 132 pairs):** 148-204 model calls incl. ~8 judge calls (planner dry run);
per model at most ~75 calls (limit 1,000/day); ~150-200K tokens in total, ~45-70K per model. Time ~10-20 min
(~2 s per request + 2 s pause; 8K tokens/minute per model can cause short 429 waits, which the adapter retries; if it
still stops, run the same command again to resume). Cost $0 billed (free tier).
Command (NOT started):
`.\.venv\Scripts\python.exe scripts\run_benchmark.py --real --modes adaptive baseline_strong baseline_small --cases data\eval\cases.jsonl --out results\full-1`
then `scripts\make_charts.py results\full-1` and `scripts\audit_sample.py results\full-1` (fill in AUDIT.md by hand).

**Doesn't / open:**
- (Resolved 2026-12-03: full real run done, see below; hand audit 10/10 agree.)
- Daily token limits per model are unknown (not reported in headers); the runner stops and resumes if one is hit.
- Cost numbers use TODO-VERIFY reference prices (`config/pricing.yaml`); billed cost is $0 on the free tier.
- Estimator: open-ended doc tasks like C06 are rated trivial (P7 calibration candidate).

**Next:** P6 (Streamlit dashboard) after user approval.

### P5 — Full real benchmark run `results/full-1` (2026-12-02, user approved)
44 cases x 3 modes = 132 pairs, all `ok`, mock=no. Groq free tier, $0 billed. The first pass stopped cleanly at pair
109/132 on a **tokens-per-minute** 429 (qwen, image request: 7,717 + 3,106 > 8,000 TPM; the server asked for 22 s, above
the adapter's 20 s cap). Resumed with `--pause 15`: 108 pairs skipped, 24 run, finished.

| mode | correct | accuracy | avg latency | p50 | p95 | avg est. cost | vs strong | tokens in/out (total) |
|---|---|---|---|---|---|---|---|---|
| **adaptive** | 42/44 | 95.5% | 2.7 s | 0.8 s | 15.7 s | $0.000187 | **-13.0%** | 29,114 / 7,547 |
| baseline_strong | 41/44 | 93.2% | 2.4 s | 0.7 s | 15.9 s | $0.000215 | 0% | 22,910 / 7,686 |
| baseline_small | 37/44 | 84.1% | 2.5 s | 0.6 s | 17.7 s | $0.000140 | -34.8% | 22,910 / 6,680 |
| oracle (computed) | 43/44 | 97.7% | 2.1 s | 0.6 s | 15.4 s | $0.000149 | -30.7% | - |

Cost = estimated cost at reference prices (TODO-VERIFY placeholders); billed $0. Per-category accuracy, adaptive /
strong / small: simple 100/88/88, factual 88/88/88, retrieval 100/88/88, math 100/100/75, vision 100/100/100,
complex 83/100/67. Adaptive escalations: 4 of 44 (9%); **0 unnecessary**; 2 fixed a wrong first answer (S05 and R07:
the small model said "the context does not contain it" -> hedging / retrieval_parts signal -> one tier up -> correct);
2 still wrong (F07, C04). No budget refusals, 0 abstains, 1 truncated answer. Verifier ran once (C01): supported.
Oracle picks: adaptive 24, baseline_small 18, baseline_strong 2.

**How to read it (honest claims only):**
- adaptive vs strong = 42 vs 41 correct: ONE case, not a real accuracy difference. The claim is "**same accuracy as
  always using the strong model, at 13% lower estimated cost**". vs small: +5 cases (+11 points), a real gap.
- Adaptive used MORE tokens (36.7K vs 30.6K: extra calls for calculator steps and escalations) but was cheaper, because
  most of them go to cheaper models. Its latency is slightly higher at p50 (more steps).
- The 15-20 s p95 latencies are the image questions in EVERY mode: the adapter waited out Groq's 8K tokens/minute limit
  (an image is ~3,100 tokens). In the 5-case check the same image took 0.6-1.0 s. This is free-tier throttling, not
  routing.
- Oracle 97.7% at $0.000149: a perfect router choosing between the recorded modes would save ~31%; adaptive gets 13%.
  Room for P7 tuning (send more simple/factual questions to the small model without retrieval).

**Real weaknesses found (left as measured; NOT tuned on the test set):**
- General-knowledge questions with document retrieval: "In which year did the Berlin Wall fall?" -> all 3 modes said
  "the provided context does not contain the answer" (F07). Both baselines also refused S05 ("days in a week") and the
  small baseline M08. The answer prompt tells the model to use the context, so with irrelevant context it refuses
  instead of using its own knowledge. Adaptive fixed S05 by escalating, not F07. Candidate fix for P7: prompt wording.
- C04 (4 months of service -> statutory leave only): adaptive answered "0 weeks of fully paid parental leave" (half
  right, no mention of the statutory minimum) -> graded wrong; flagged for the hand audit.
- gpt-oss-20b returned an empty answer to the compound-interest question (baseline_small has no calculator).

**Grader fixes after the run (bugs, confirmed by reading the answers; re-graded with `--regrade`, no model calls;
each fix applies to every mode; rows keep `regraded_from`):** 6 rows changed, all wrong -> correct:
F08 small (thousands written with a narrow no-break space: "300 000 km/s"), C01 x3 (email written with a non-breaking
hyphen "kestrel‑robotics"), C05 adaptive + strong ("I don't have access to Kestrel's internal procedures" is the
expected "not in the documents" answer; the small model's invented "generic procedure" stays wrong). 365 tests pass.
Audit tool: `audit_sample.py --include CASE:mode` forces borderline rows into the sample; judge rows up to a third.

### P5 — Hand audit (2026-12-03, done by the user)
`results/full-1/AUDIT.md`: 10 rows (C04 adaptive forced in as borderline; 3 LLM-judge rows; 6 random, seed 7).
**Agree 10/10; LLM-judge rows agree 3/3; no grader problems found.** The user agreed that C04 ("0 weeks of fully
paid leave", no mention of the statutory minimum) is correctly graded WRONG. P5 is complete.

**Next:** P6 (Streamlit dashboard) in a new session, after the user pastes the P6 prompt.

### P6 — Dashboard (2026-12-03)
Streamlit dashboard over the FastAPI API (`dashboard/`). No new Python packages (streamlit, altair, pandas, httpx,
pyyaml were already installed); fonts are local woff2 with their OFL licences; no CDN.

**What works**
- **Route view:** hero with an animated network card, input with + IMAGE / SETTINGS popovers, the 7 demo chips
  (read from `scripts/demo_scenarios.py`), then chapters 01 Request (metric cards), 02 Pathway (vertical graph in one
  iframe: stage pills, the plan's nodes in tier colours, escalation lane, a terminal that types the real trace, a node
  inspector, particles along the path that ran; fixed iframe height, so no clipping or empty gap), 03 Answer,
  04 Why this path (3 cards), 05 Confidence (ring + signals, "heuristic confidence, not a calibrated probability"),
  06 Versus the fixed pipeline (on demand), 07 Node details (always-visible table + raw plan JSON).
- **Benchmark view:** reads `results/<run>/` files; picker defaults to the newest REAL run (mock runs listed, labelled
  MOCK, never the default, banner when opened). Lead sentence built from summary.json (says plainly when NeuroRoute is
  worse), 6 metric cards with the fixed-pipeline value under each, 4 Altair charts in the design system with data-written
  takeaway headlines (accuracy vs cost with the hollow oracle point, latency distribution, cost by category,
  escalation outcomes), per-category table, per-case table with filters (mode, category, correct/incorrect, escalated),
  each mode's answer side by side and [ OPEN PATHWAY ] = the recorded trace replayed in the same pathway component.
  Footnotes: reference-price note (5 of 5 prices still TODO-VERIFY), free tier ($0 billed), LLM-judge rows and the
  hand audit result read from AUDIT.md.
- **Traces view:** the last 50 traces (time, request, complexity, nodes, latency, cost, confidence, mode, MOCK/ESC/IMG
  tags), search box, opening one renders the Route chapters (no live compare). Works as the offline demo fallback when
  the model provider is rate-limited.
- **Night mode** (button in the top bar, kept in `?theme=dark`), animated logo, reduced-motion support.
- **API addition (read-only, tested):** `GET /traces/{request_id}` (+ `TraceLogger.find`) so a benchmark case can open
  its recorded trace; `/health` returns `confidence_thresholds` (slider default). Engine unchanged.
- Tests: 444 pass (mock, no network): layout, replay, deltas incl. zero/negative, lead sentence better/worse/tied,
  escalation outcomes (incl. resumed rows), filters, footnotes, trace search, AppTest smoke tests for all three views,
  offline state, mock banners, a guard that the theme CSS survives Streamlit's HTML sanitiser.
- Checked in a headless browser at 1920x1080 and 1366x768, day and night, mock API: all demo scenarios + a compare,
  the Benchmark view against `results/full-1`, 3 traces opened; no horizontal scroll, no clipped iframe. 0 real calls.

**What doesn't / notes**
- Mock traces from dashboard testing are in `data/traces/` (git-ignored, marked mock in the Traces list).
- Altair chart axis labels come from Vega (canvas); hover tooltips are styled, but charts are not keyboard-navigable.
- Real-mode dashboard run not done in this phase (would cost free-tier calls; planned for the P7 demo rehearsal).

**Next:** P7 (hardening, README, demo script, final benchmark) in a new session, after the user pastes the P7 prompt.

### P7 — Hardening, README, demo (2026-12-04)

**1. Every pathway end to end with real keys** (through the HTTP API, FastAPI TestClient, `.env` keys, Groq free
tier; 21 model calls incl. the 2-call timeout recheck after the fixes, all on Groq, **$0 billed**). Script: a scratch copy of the
API calls (not in the repo). Trace ids are in `data/traces/2026-12-03.jsonl` (UTC date; git-ignored, on this laptop).

| pathway | HTTP | planned graph | what ran | termination | conf. | calls | result | trace |
|---|---|---|---|---|---|---|---|---|
| simple | 200 | llm_small | llm_small (gpt-oss-20b) | confidence_met | 1.0 | 1 | "Hello! I'm doing well..." 1.5 s | req_bd0f9da189 |
| factual | 200 | llm_small (no retrieval) | llm_small | confidence_met | 1.0 | 1 | Canberra (correct) | req_8f90c98315 |
| retrieval | 200 | retrieve, llm_small, llm_medium (fallback) | retrieve, llm_small; medium skipped | confidence_met | 1.0 | 1 | 25 days (+28 after 5 yrs), correct | req_0a97fa75a7 |
| retrieval miss (pets policy, not in docs) | 200 | retrieve, llm_small, llm_medium | escalated: retrieve(6), llm_medium | max_escalations_reached, LOW | 0.614 | 2 | "The handbook does not contain any information about bringing pets" - honest, nothing invented | req_0927e2091f |
| calculator | 200 | llm_small, calculator, llm_small | same | confidence_met | 1.0 | 2 | 5,636.36 (correct) | req_c31e9b126a |
| calculator failure (`10 / 0`) | 200 | llm_small, calculator, llm_small, llm_medium | calc failed "division by zero" -> fallback medium; escalated (medium extractor, calc failed again, strong fallback) | max_escalations_reached, LOW | 0.571 | 4 | "division by zero is undefined" (correct; no invented number) | req_df35601a7a |
| vision | 200 | vision | vision (qwen3.8-27b) | confidence_met | 1.0 | 1 | 14.40 EUR (correct) | req_e44b0ac61a |
| high-risk + verifier | 200 | retrieve, llm_strong, verify | same; verifier: supported | confidence_met | 0.94 | 2 | 1-hour reporting rule etc. | req_7997663354 |
| escalation (handbook 2 docs) | 200 | retrieve, llm_small, llm_medium | escalated: retrieve(6), llm_medium | confidence_met | 1.0 | 2 | 150 kg + 600 req/min (both correct) | req_84e3ba9065 |
| tight budget (`minimal`) | 200 | same | retrieve, llm_small; escalation refused | **budget_exhausted**, LOW | 0.659 | 1 | 600 req/min found, payload "not in context" (kept, flagged) | req_1d61fa90b9 |
| missing key | 503 | - | no call | - | - | 0 | "Missing GROQ_API_KEY (needed because SMALL_LLM_PROVIDER=groq)..." | - |
| provider timeout (timeout_s=0.001) | 200 | llm_small | small timed out -> escalated -> medium timed out | **unrecoverable_error** (after fix), abstained | - | 2 | abstain message, errors listed, no invented text | req_705304e91f |
| malformed image (bad base64) | 400 | - | no call | - | - | 0 | "image is not valid base64" | - |
| malformed image (not an image) | 400 | - | no call | - | - | 0 | "unsupported image format (use PNG, JPEG, GIF or WEBP)" | - |
| empty input (`"   "`) | 422 | - | no call | - | - | 0 | "request needs text, an image, or both" (after fix: readable, nothing echoed) | - |

**Bugs found and fixed (with regression tests):**
1. **Wrong termination reason after provider failures.** When every call failed (timeout on small, then on the
   escalated medium) the trace said `max_escalations_reached` and the abstain message said "raise the budget".
   Now: no answer from any attempt -> `unrecoverable_error`, and the abstain hint depends on the reason ("every model
   call failed (see the error field); please try again later"). `neuroroute/execution/graph.py` (`_termination` order
   + `ABSTAIN_HINTS`). Tests: `test_every_call_timing_out_is_unrecoverable_not_a_budget_problem`;
   `test_never_more_than_one_escalation` now expects `unrecoverable_error` (its point, 1 escalation, is unchanged).
2. **422 replies bypassed redaction and echoed the request.** FastAPI's default validation handler returned the full
   request body (`"input": ...`), unredacted - a key pasted into a too-long or invalid request came back in the
   response. Now a `RequestValidationError` handler returns `{"error": "bad_request", "detail": "...", "errors":
   [{loc, msg}]}` through `_json` (redacted), no input echo. Tests: `test_validation_errors_never_echo_the_request`
   (3 cases), `test_empty_input_is_a_readable_422`. The dashboard client already handled a string `detail`.
3. Regression test for the timeout path in the adapter: `test_timeout_is_not_retried` (only 429/5xx are retried).

**Observed, not changed (by design, noted for the README/demo):** the calculator-failure path escalates to a stronger
expression extractor even when the failure is deterministic (division by zero) - 2 extra calls, correct final answer,
low confidence flagged. The retrieval-miss case ends LOW confidence with an honest "not in the handbook" answer.

**2. Definition of Done (MASTER_PROMPT section 10), item by item:**

| # | item | result | evidence |
|---|---|---|---|
| 1 | Different queries generate different computational graphs | PASS | tests `test_three_examples_have_different_graphs`, `test_eight_samples_give_at_least_four_graphs`; `scripts\plan_demo.py` prints "6 different graphs for 8 requests"; real: 6 different planned graphs in the table above (req_bd0f9da189, req_0a97fa75a7, req_c31e9b126a, req_e44b0ac61a, req_7997663354, req_df35601a7a) |
| 2 | At least three distinct model/component configurations work | PASS | real: gpt-oss-20b (req_bd0f9da189), qwen3.8-27b medium (req_84e3ba9065), gpt-oss-120b + qwen verifier (req_7997663354), qwen vision (req_e44b0ac61a), retrieve, calculator |
| 3 | Retrieval is conditional | PASS | `test_general_question_skips_retrieval`, `test_handbook_question_takes_retrieval_path_with_citations`, `test_retrieval_decision_always_matches_the_graph`, `test_off_topic_fails_the_gate`; real: factual req_8f90c98315 (no retrieve) vs retrieval req_0a97fa75a7 |
| 4 | Vision is conditional | PASS | `test_image_request_uses_vision_only`, `test_forged_plan_with_text_node_never_gets_the_image`, `test_adapter_guard_rejects_images_for_text_roles`; real req_e44b0ac61a (vision) vs every text request (no vision node) |
| 5 | External tools can be invoked | PASS | `test_math_takes_calculator_path`, `test_calculator_failure_falls_back_without_invented_result`, `test_module_never_uses_eval_exec_or_subprocess`; real req_c31e9b126a (5,636.36), failure req_df35601a7a |
| 6 | Confidence evaluation runs | PASS | `tests/test_confidence.py` (e.g. `test_every_signal_is_listed_with_value_and_weight`, `test_hedging_answer_is_blocking`); every real adaptive trace above has a score (0.571-1.0) |
| 7 | Automatic escalation works | PASS | `test_low_confidence_small_answer_escalates_one_tier`, `test_split_question_widens_retrieval_for_a_real_reason`, `test_never_more_than_one_escalation`; real req_84e3ba9065 (wrong first answer -> escalated -> correct); full-1: 4 escalations, 2 fixed the answer |
| 8 | The system terminates when the budget is exhausted | PASS | `test_tight_budget_prevents_escalation_and_terminates_cleanly`, `test_budget_exhausted_termination`, `test_budget_gone_with_no_answer_returns_abstain_message`; real req_1d61fa90b9 (`budget_exhausted`) |
| 9 | Token consumption, cost and latency are recorded | PASS | `test_trace_has_all_section_4l_fields`, `test_charge_records_usage_and_costs`, `test_success_records_usage_and_latency`; every real row above has tokens (from `usage`), latency, estimated + billed cost |
| 10 | The baseline and adaptive pipelines can be compared | PASS | `test_baselines`, `test_metrics_cost_reduction_escalation_and_oracle`, `test_compare_calls_the_baseline_endpoint`; `results/full-1/summary.csv` (real, 44 x 3) |
| 11 | The dashboard displays actual execution decisions and measurements | PASS | `test_node_statuses_come_from_node_results`, `test_compare_rows_use_real_metrics`, `test_why_answers_quote_the_real_reasons`, `test_every_demo_scenario_routes_and_renders`; P7: the REAL trace req_84e3ba9065 opened in the Traces view (Streamlit AppTest against a live API): no exception, escalation lane, both models, retrieval_parts signal, answer with 150 kg |
| 12 | The application can be started using documented commands | PASS | fresh clone (below): README commands only -> install, 450 tests, API /health + /route, dashboard renders all views, demo, mock benchmark, charts, audit |

**3-4. Docs:** `README.md` (what it is, mermaid architecture, Windows quick start, `.env` setup, API / dashboard /
tests / demo / benchmark commands, troubleshooting, Results copied unchanged from `results/full-1/summary.csv`
(2026-12-02, real, Groq free tier), pricing assumptions (TODO-VERIFY placeholders), free-tier note, limitations).
`DEMO.md`: 5-minute script with the exact 7 inputs (the dashboard chips), what judges should notice, timings, and a
fallback (saved traces in the Traces page, backup video, mock mode, Gemini switch).

**5. Tests + fresh start:** `pytest -q` -> **450 passed** (444 + 6 new). Fresh clone in a scratch folder (+ this
phase's uncommitted changes), following only the README in a new PowerShell: `py -3.12 -m venv`, `pip install -r
requirements.txt` (OK), `Copy-Item .env.example .env` (mock), `pytest -q` -> 450 passed, API `/health` ok + `/route`
answered `[MOCK]` + trace stored, dashboard `/_stcore/health` ok and all three views render (Benchmark shows
full-1 even without the git-ignored `raw/` rows), `demo_scenarios.py --mock`, `run_benchmark.py --mock --limit 5`,
`make_charts.py`, `audit_sample.py`, `plan_demo.py` all exit 0.
Problem found: ports 8000/8501 were already taken by an API + dashboard running from the main repo (left running,
not touched), so the clone's API failed to bind. Fixed in the README: a Troubleshooting section (other port +
`NEUROROUTE_API_URL`).

**Doesn't / open:**
- `scripts\smoke_test_models.py` was not re-run in P7 (needs real calls; it passed in P1 and the 21 real P7 calls
  used every role).
- I did not click through the dashboard in a browser with real calls; the real trace was checked in the Traces view,
  and the demo click-through is left for your rehearsal (DEMO.md "Before the demo").
- No new full benchmark: README uses `results/full-1` (the latest real run). The P7 fixes change only the
  all-calls-failed termination reason and 422 replies, which no full-1 row hit (all 132 pairs were `ok`).
- Reference prices are still TODO-VERIFY placeholders. `data/traces/` and `results/*/raw/` are git-ignored, so the saved
  traces and the per-case benchmark table exist only on this laptop.
- Backup video: not recorded (you need to record it; DEMO.md says how).
- `ARCHITECTURE.md` lists `neuroroute/components/vision.py`, but vision runs inside the executor (no such file);
  the README does not reference it.

**Next:** submission (record the backup video, rehearse DEMO.md, make the repo public when ready).

### P8 — Real prices, cost-ordered ladder, reasoning effort, baseline_medium (2026-12-05)
Why: `config/pricing.yaml` had unverified placeholders. With Groq's real prices (https://console.groq.com/docs/models,
checked 2026-12-04) the old MEDIUM tier (qwen3.8-27b, $0.80 / $4.00 per 1M) was the most expensive text model, so the
ladder was not ordered by cost and the README's "13% cheaper" was not valid.

**What works (471 tests pass, mock, no network; +21 new: `tests/test_p8_ladder.py` 18, dashboard viewmodel 3):**
- `config/pricing.yaml`: gpt-oss-20b $0.17/$0.36, gpt-oss-120b $0.33/$0.71, qwen3.8-27b $0.80/$4.00, source URL +
  "checked: 2026-12-04", TODO-VERIFY removed for these 3. No llama entries ("Contact Sales"). Still TODO-VERIFY (not
  used by default): allam-2-7b, gemini-3-flash-preview, the default price.
- Reasoning effort per role: `*_REASONING_EFFORT` (empty = not sent; a value outside none/default/low/medium/high is a
  ConfigError naming the variable; a value the model family doesn't accept, e.g. `none` for gpt-oss, is reported by
  `role_problems` before any real call). The adapter sends `reasoning_effort` only when set; gpt-oss calls get
  `extra_body={"include_reasoning": false}`; Qwen `<think>` stripping kept.
- Reasoning tokens from `usage.completion_tokens_details.reasoning_tokens` (null when not reported, never 0) in
  LLMCallResult, NodeResult, Trace (sum), API metrics and benchmark rows. Cost stays billed tokens (`usage`).
- New default ladder in `.env.example`, README and the test env: small gpt-oss-20b·low, medium gpt-oss-120b·low,
  strong gpt-oss-120b·high, vision/verifier qwen3.8-27b·none. Roles are shown as "model · effort"
  (`NodeResult.model_label`, `Trace.roles_invoked`, `/health` roles `label`, dashboard pathway/terminal/node table/
  compare chips/benchmark side-by-side). Pricing lookup stays by model id. Strong `max_tokens` 2048 -> 4096;
  truncation still flagged.
- `baseline_medium` (retrieve -> llm_medium): schema enum, router, API `/baseline?mode=baseline_medium`, runner
  (default modes now 4), metrics (`cost_reduction_pct_vs_baseline_strong` AND `_vs_baseline_medium`, avg reasoning
  tokens), CSV, printed table, charts (4th colour), dashboard mode lists. Dashboard tables only show the modes a run has.
- Every new run records the prices it used in `run.json` (`prices`, verified yes/no per model); the dashboard footnote
  reads them. Runs without that record (full-1) say "predates the verified prices; costs use the placeholder prices".
- `scripts/reprice_run.py` + `neuroroute/benchmark/reprice.py`: recompute a run's costs from recorded tokens, per node
  from the saved traces (rows that used two models are priced exactly), never touching the source; rows that can't be
  priced exactly are listed and left out (never guessed).
- Smoke test: sends each role's effort and configured output limit; text roles get "What is 17 * 23?" (so effort
  shows up as reasoning tokens); columns effort, reasoning (n/a when not reported), TRUNCATED.

**Repriced v1 (`results/full-1-repriced/`, no new calls, $0):** 133 raw rows, 133 traces found, 132/132 ok rows
repriced from per-node trace tokens, 0 rows missing. `results/full-1/` untouched (files still dated 2026-12-02).

| mode | accuracy | avg est. cost (real prices) | vs strong | (old placeholder: avg / vs strong) |
|---|---|---|---|---|
| adaptive | 42/44 | $0.000494 | **−4.6%** (costs MORE) | $0.000187 / +13.0% |
| baseline_strong | 41/44 | $0.000472 | 0% | $0.000215 / 0% |
| baseline_small | 37/44 | $0.000366 | +22.5% | $0.000140 / +34.8% |
| oracle (computed) | 43/44 | $0.000396 | +16.1% | $0.000149 / +30.7% |

Why adaptive costs more at real prices: adaptive's text calls went 6x to qwen as MEDIUM ($0.0038) and 1x as verifier
($0.0010); images ($0.0118 of adaptive's $0.0217 total) cost the same in every mode (all use qwen vision). The
"13% cheaper" claim is withdrawn in README and DEMO.md. P8's ladder (medium = gpt-oss-120b·low) is not benchmarked yet.

**Other changes (with reasons):**
- `config/settings.yaml` budgets `tight` and `minimal`: `max_cost_usd` 0.0015 -> 0.004. Those presets limit model
  calls; their cost cap was sized for the placeholder prices, and at the real qwen price the high-risk verifier no
  longer fit (2 tests failed). The `normal` preset ($0.01) is unchanged.
- Chart label placement (`neuroroute/benchmark/charts.py`): the repriced accuracy-vs-cost chart had two overlapping
  labels; more candidate spots + a thin leader line for labels moved away from their dot. Checked by eye.
- DEMO.md: only the benchmark lines were corrected (the 13% claim); the full rewrite is P12.

**Doesn't / open:**
- **Your local `.env` still has the OLD ladder** (I can't read or edit it). A mock check showed MEDIUM is still qwen
  there. Update these lines by hand (see the end of this phase report / `.env.example`).
- ~~Smoke test not run~~ **Run 2026-12-05 after the user updated `.env` (5 chat calls + 2 free model lists, $0): 5/5 OK.**
  small 20b·low 774 ms out 19 (reasoning 9); medium 120b·low 1945 ms out 22 (12); strong 120b·high 2704 ms out 89 (79);
  vision qwen·none "Red" (reasoning n/a); verifier qwen·none 391 (n/a). No truncation; all answers correct (391 / Red).
- Planner pre-run token estimates (`planner.token_estimates`, strong 400 output tokens) don't account for high-effort
  reasoning tokens yet: budget checks before a call underestimate strong. Measured usage is still exact. Candidate
  for P9/P11 once real numbers with the new ladder exist.
- No new benchmark with the P8 ladder (later phase).

**Next:** P9 (frozen held-out cases + pathway repair + fast paths) after approval and the P9 prompt.

### P9 — Frozen held-out set, pathway repair, fast paths (2026-12-05)
No real model calls in this phase ($0). Everything below was checked in mock mode / offline.

**1. Held-out set, frozen FIRST.** `data/eval/heldout.jsonl` was committed alone in commit `1c9f2c9`
("P9: freeze held-out set") before any code change.
**SHA-256: `8284452a962bb1741b6ef41e4e4300b4ed32e3c18cae7a55d1c846fd6c8d96e6`** (file bytes with LF line endings =
git's stored form; a Windows checkout with CRLF gives the same hash after CRLF -> LF). `tests/test_p9.py` fails if the
file changes. **It must never be edited; a broken case gets reported, not fixed.**
20 new cases, same schema and graders as cases.jsonl, **all 20 deterministic** (0 LLM judge):
| ids | category | what |
|---|---|---|
| HS01-03 | simple | plural of "mouse", number after 99, alphabetical order (regex) |
| HF01-04 | factual | monetary **policy** and car **warranty** (VIN) in a general sense (doc words, answers not in the docs); hydrogen; Mona Lisa |
| HR01-04 | retrieval | learning budget EUR 1,500; password length 14; FleetHub 80 robots; Fleet API tokens 90 days (none used in cases.jsonl; a test checks the numbers are in data/docs) |
| HM01-04 | math | 2 bare: `(1250*1.08)-300` = 1050, `What is 4500 / 12 + 7.5?` = 382.5; 2 word problems (train 255 km, discount + VAT 1234.20) |
| HV01-02 | vision | bar_chart lowest quarter (Q3, 7); mixed_shapes green squares (4). Answers from the fixed values in `scripts/make_test_images.py` |
| HC01-03 | complex | activated FleetHub licence + unused charger refund (not refundable / 15% restocking fee); salary data on a USB stick (Restricted, never); injury insurance (NOT in the docs -> `refusal_expected`) |
Graders were checked on hand-written right and wrong answers before the commit (all right ones pass, wrong ones fail).
Not run against any model yet.

**2. Pathway repair (escalation controller).** New in `config/confidence.yaml`: hedge phrases "do not contain",
"don't contain", "do not mention", "not mentioned in the context", "documents do not/don't"; and a separate list
`context_miss_phrases` ("context does not contain", "the provided context", "not mentioned in the context",
"documents do not", ...). The second list only CLASSIFIES a hedge that already failed, so "Based on the provided
context, 25 days." is not a hedge (tested). Rule (`EscalationController.context_miss`): hedging failed + the answer
blames the context + relevance < `retrieval_relevance_full` (0.6) + `retrieval_parts` did NOT fail + a text plan (not
vision/calculator) -> amended plan = ONE node at the SAME tier with the new task `answer_general` (no retrieve, no
context; prompt `GENERAL_KNOWLEDGE_SYSTEM`: answer from general knowledge, but never guess Kestrel facts). Recorded as a
`pathway_repair` routing decision with its reason, plus the fix text in the escalation record. A planned/required
verifier is kept. High relevance -> the old widen-retrieval / tier-up fixes (tested end to end).
Why the `retrieval_parts` exception: when a part was missed, the documents DO hold it (R07 in P4/P5), so widening is right.
`ANSWER_WITH_CONTEXT_SYSTEM` now says: Kestrel facts ONLY from the context; context on a different topic -> answer from
general knowledge and add "(The company documents did not cover this.)" (that note is not a hedge phrase, so such an
answer is accepted first time).

**3. Fast paths.** `bare_expression()` (calculator.py): after stripping a leading "what is" / "calculate" and every
"=" and "?", only numbers, + - * / // % **, parentheses and sqrt/log/exp/round/abs/min/max may remain, with at least
one operator or function, and it must parse. Then the plan is `calculator{expression=...} -> llm_medium[if_tool_failed]`:
(a) no extract_expression call, (b) on success the calculator's answer is `<expression> = <result>` (no phrasing call)
-> **0 model calls**. Both are written into the plan as `fast_path` routing decisions. Schema: a calculator takes exactly
one of `expression_from` / `expression`; `answer_template` only with a literal expression. A failed bare calculation
(`10 / 0`) -> the fallback model answers, and escalation stops with `no_fix_available` (deterministic; nothing to
retry) instead of the P7 behaviour of re-extracting with a stronger model (saves 2 calls). Not fast path (tested): word
problems, "Please calculate ...", "How much is 3 + 4?", `17%`, `1,200 * 3`, `5 x 3`, `2^10`, a lone number, broken
parentheses. Word problems keep extraction + LLM phrasing.

**4. Estimator `generative_task`.** Analyzer marker for "give me a checklist", "list the steps", "draft a plan",
"write an email", "put together a to-do list", etc. Weight `generative_task: 0.15` in settings.yaml = the trivial
bound, set by that rule (not tuned on cases.jsonl or heldout.jsonl), plus a floor: a generative request is never
trivial even if the weight is lowered (tested with weight 0). "List the planets", "Is there a plan B?" don't fire.
Routing effect is small today (trivial and simple both go to llm_small); it changes the category and its reasons.

**Changed existing tests (stated reason):** `test_tool_result_must_appear_in_answer` and `test_math_takes_calculator_path`
used "Calculate 17 * 23 + 5" to test the EXTRACTION path. By the P9 spec that input is now a bare expression, so they
use "Please calculate 17 * 23 + 5" (still math, still extraction). No other test changed.

**Checks:**
- `pytest -q` -> **517 passed** (471 + 46 new in `tests/test_p9.py`).
- `demo_scenarios.py --mock` -> same table as P8: 6 different planned graphs, 2 escalations, 1 budget stop, 12 mock calls.
- `/plan` dry runs (FastAPI TestClient, mock env, 0 model calls) for 6 held-out inputs:
| case | complexity | planned graph | est. calls | notes |
|---|---|---|---|---|
| HF01 monetary policy | 0.00 trivial | llm_small | 1 | probe 0.14 -> no retrieval |
| HF02 warranty / VIN | 0.00 trivial | llm_small | 1 | probe 0.20 -> no retrieval |
| HR02 password length | 0.30 simple | retrieve -> llm_small \| llm_medium | 1 | probe 0.64 |
| HM01 `(1250*1.08)-300` | 0.20 simple | calculator{expr} -> llm_medium[if_tool_failed] | **0** | both fast_path decisions |
| HM03 train word problem | 0.30 simple | retrieve -> small extract -> calculator -> small phrase \| medium | 2 | probe 0.48 retrieves docs it doesn't need |
| HC02 salary on USB | 0.50 high_risk | llm_strong -> verify | 2 | **probe 0.31 < gate 0.35: no retrieval** although the answer (Restricted) is only in the docs |

**Doesn't / open (found on held-out inputs; deliberately NOT tuned, because tuning on the held-out set would spoil it):**
- HC02 plans no retrieval (probe 0.31); the strong model will likely not know Kestrel's data classes. HM03 retrieves
  without need (extra tokens, probably harmless). Both are routing weaknesses to measure, not to patch on these cases.
- The drop-context repair, the fast paths and the new prompt are tested offline only; no real calls yet. The held-out
  set has not been run in any mode.
- The P8 planner token-estimate note (high-effort strong) is still open.

**Next:** P10 (routing memory) after approval and the P10 prompt.

### P10 — Routing memory (2026-12-05)
NeuroRoute now remembers how its OWN past requests went and uses similar ones to choose the starting tier.
It only uses runtime signals (first-pass heuristic confidence, accepted or not, escalation and what it changed,
cost, latency). It never sees benchmark grades or expected answers. Real calls this phase: **7** (Groq free tier,
$0 billed).

**What works (541 tests pass, mock, no network; +24 new in `tests/test_memory.py`):**
- `neuroroute/learning/memory.py`: `RoutingMemory` store + lookup, `record_from_trace`, `decide` (the policy).
  Records: memory_id (= trace id), created_at, mock, normalised (lowercased, key-redacted) query, category,
  task_type, has_image, first_tier, first_confidence, first_accepted, escalated, escalation_action,
  escalation_kind (tier_only / tier_plus_other / pathway_repair / other), final_tier, final_accepted,
  termination_reason, cost_usd, latency_ms, memory_influence. Not written: baselines, memory off, failed
  requests (a model call failed, no answer, unrecoverable_error, deadline_exceeded).
- Stores `data/memory/real.jsonl` / `mock.jsonl` (chosen by NEUROROUTE_MOCK; a line with the other `mock` flag
  is ignored and counted; writing a record of the other mode is refused). Git-ignored, `data/memory/README.md` kept.
  Cap 5000 records (file trimmed, oldest dropped). The index is rebuilt lazily when the file's size/mtime changes.
- Similarity: rank-bm25 `BM25Plus(delta=0)` over stored queries, **min(forward, backward)** in [0,1] (forward =
  BM25 / sum of the query's IDFs, as in retrieval; backward = IDF-weighted share of the record's words found in
  the query). Same task_type + has_image, top 5, >= 0.55.
- Policy (planner, after the rule tier, BEFORE the budget fit): skip-ahead / step-down as specified, ±1 tier,
  conflict = no change, `memory` routing decision on every lookup (incl. "no similar past request" and
  "consulted, not enough support: 1 of 2 needed"), with neighbour ids, similarities and outcomes in the reason.
  The plan carries `plan.memory` (rule tier, memory tier, planned tier after budget fit, changed_plan, neighbours,
  support ids). If the budget fit undoes the change, the decision says "(undone by the budget fit)".
- Wiring: `memory.enabled: true` in settings.yaml, `"use_memory": true/false` in the /route (and /plan) body;
  the plan step reads, finalize writes AFTER the trace. Off = no read, no write (tested with a spy). `/plan` reads
  memory (never writes) so a dry run shows what memory would do.
- Benchmark: new mode `adaptive_memory` (not in the default mode list; `--modes ... adaptive_memory`). Plain
  `adaptive` sends `use_memory=false`. Per-run `results/<run>/memory.jsonl`, emptied when the run has no
  adaptive_memory rows yet (a resume keeps it). Rows: `first_tier`, `memory_influence`, `memory_changed_plan`;
  summary: `memory_changed_plans`, `memory_skip_aheads`, `memory_step_downs`.
- API: `GET /memory/stats` (records, per task type, per first tier, escalated, skip-aheads / step-downs applied,
  ignored lines), `POST /memory/reset?confirm=true` (400 without confirm). `/health` shows `memory_enabled`.
- `scripts/memory_demo.py` (`--check` 0 calls, `--mock`, `--real --out ...`): fresh memory per group, prints
  first tier / calls / latency / cost / memory reason per request; dry-runs the last request first and does not
  send it when memory would not change its plan.

**Design decisions (in simple words):**
- *Which tier memory moves:* the one an escalation would move: the answer model of a text/RAG plan, or the
  **expression-extraction model of a math word problem**. Image plans (one vision model) and bare arithmetic
  (0 calls) are consulted but never changed.
- *Skip-ahead counts only escalations whose ONLY fix was the tier bump.* If the escalation also widened retrieval,
  we can't tell which fix helped. Starting one tier up with the same narrow retrieval would likely fail again and
  then escalate to strong, costing more than not learning at all.
- *Step-down "none failed at T-1"* = no similar record at T-1 failed its first pass (escalated or not).
- *code_min_tier* is applied to code tasks (the planner only raises code tasks to it); other tasks may step down to small.
- *IDF smoothing (`memory.idf_prior_records: 100`, NOT a threshold), found in the real demo.* With plain BM25
  IDF the word weights come from the records alone. Records on one topic made their shared words ("tcp", "udp")
  nearly weightless, so the same two questions scored 0.80 → 0.63 → 0.48 as TCP/UDP records were added: memory
  would forget a topic just as evidence for it grew. Now IDF = log((N + 100 + 1)/df). A regression test fails
  with the old IDF and passes with the fix. No threshold was changed (`min_similarity` is still 0.55).

**Real demo check (`results/memory-demo-1/`, 7 calls, $0 billed; costs = estimated cost at reference prices):**

| group | # | first tier | calls | latency | est. cost | first conf / accepted | what happened |
|---|---|---|---|---|---|---|---|
| skip-ahead | 1 | llm_small | 2 | 3.32 s | $0.000517 | 0.659 / no | escalated: widen top_k 3→6 + small→medium; accepted |
| skip-ahead | 2 | llm_small | 2 | 4.70 s | $0.000516 | 0.881 / no (retrieval_parts) | memory: 1 record, escalated "with more than the tier bump" → no change; escalated the same way |
| skip-ahead | 3 | (llm_small) | 0 | — | — | — | **not sent**: dry run with memory → no change: "2 escalated llm_small -> llm_medium with more than the tier bump (e.g. wider retrieval), so they do not show the tier alone was the fix" |
| step-down | 1 | llm_small | 1 | 2.50 s | $0.000112 | 1.00 / yes | "What is the difference between TCP and UDP?" (simple) |
| step-down | 2 | llm_small | 1 | 2.32 s | $0.000079 | 0.96 / yes | "... the TCP and UDP protocols?" (simple) |
| step-down | 3 | **llm_small** (rules: llm_medium) | 1 | 2.74 s | $0.000140 | 0.96 / yes | "..., and how do they compare?" (moderate) → **step_down**: "learned: 2 similar requests (req_21700b53d6, req_5032ad8ce4) were accepted first time at llm_small with confidence >= 0.8 and none failed there; starting at llm_small instead of llm_medium (cheaper)" |

Without memory, request 3 is planned as `llm_medium` with a planner **estimate** of $0.000409 (pre-run estimate,
not a measured call); the measured small call cost $0.000140. The answers are not graded (this is a demo, not
the benchmark): heuristic acceptance only. Skip-ahead's answers (150 kg, 600 requests/minute) match R07's
expected values; the TCP/UDP answers read correctly by eye.
The demo ran with the OLD (unsmoothed) IDF: similarities in the step-down decision were 0.63/0.57. Replayed
offline on the recorded real records with the fix (0 calls): the same decisions, now at 0.81.

**Why skip-ahead did not fire with real models (not faked, thresholds not lowered):** in all 96 real adaptive
traces so far, every small→medium escalation also widened retrieval (the two-part handbook question, R07 family),
except math-extraction escalations (C04, old ladder) and HTTP failures (never remembered). So with real models the
evidence for "the tier alone was the fix" is rare. The likely real trigger is a math word problem whose small
extraction fails. Not tried here, to stay within ~8 calls.

**Changed existing tests (stated reason):** `tests/test_benchmark.py` used `list(Mode)` as "all benchmark modes";
`Mode` now has the benchmark-only `adaptive_memory`, so those 4 places use the runner's `ALL_MODES` (the same 4
modes as before). `tests/conftest.py` points `NEUROROUTE_MEMORY_DIR` at a temp folder (per test and at import),
so tests never touch `data/memory/`.

**Checks:** `pytest -q` → **541 passed** (49 s). One earlier full run took 13 minutes, and
`test_route_view_renders_before_any_result` failed in it (a Streamlit timeout while the machine was busy). It
passes alone and in two later full runs. `demo_scenarios.py --mock` → same as P9. `memory_demo.py --mock` →
7 calls, same decisions as the real run.

**Doesn't / open:**
- No benchmark run with `adaptive_memory` yet (P11: learning curve).
- Skip-ahead has not fired on real models (see above). Step-down fired once in the demo, on 3 hand-picked
  similar questions; one demo is not a measured saving.
- The dashboard does not show `adaptive_memory` rows or `plan.memory` yet (P12 dashboard touches). It ignores
  them, so nothing breaks.
- The store lock is per process. Several API worker processes writing the same file are not coordinated (MVP:
  one uvicorn process).
- `data/memory/real.jsonl` will hold real question texts (normalised, key-redacted, git-ignored).
- `results/check-mock-5/` was already untracked before P10; I did not touch it.

**Next:** P11 (learning curve, confidence quality, router overhead, dev/held-out split) after approval and the P11 prompt.

### P11 — Splits, learning curve, confidence quality, router overhead (2026-12-05)
No real model calls in this phase ($0). Everything below was checked in mock mode / offline.

**What works (555 tests pass, mock, no network; +14 new in `tests/test_p11.py`):**
1. **Several case files.** `run_benchmark.py --cases data/eval/cases.jsonl data/eval/heldout.jsonl`. Each row gets
   `source` (`dev` = cases.jsonl, `heldout` = heldout.jsonl, otherwise the file stem). The same case id in two
   files is refused. `run.json` records `cases_files`, `sources` and `case_order` (`cases_file` is kept for older
   readers). `summary.json` has `splits: {combined, dev, heldout}`. Each split is paired on its own cases and has
   its own metrics, oracle, learning curve and confidence quality. The top-level `metrics` are the combined ones,
   as before. `summary.csv` has a `split` column with one row per split × mode. The printed table shows every
   split. Rows written before P11 (no `source`) count as the run's cases file.
2. **Learning curve** (`neuroroute/benchmark/curves.py`). Compares adaptive_memory with adaptive on the same cases,
   in the order the memory run executed them (their position in the results file). Per request index it gives the
   cumulative average cost, cumulative calls per request, cumulative accuracy and the cumulative share of plans
   changed by memory. Problems are listed by name, never averaged away:
   - `worse_when_changed`: cases where memory changed the plan AND the answer became wrong, cost more or made
     more calls than plain adaptive on the same case.
   - `unchanged_but_grade_differs`: same plan, different grade (model randomness, not memory).

   Chart: `charts/learning_curve.png` in the existing matplotlib style. It has 4 panels on one x axis. Adaptive is
   dashed and adaptive_memory solid (a validated colour pair). Every "worse" case is a red x with its id, and the
   title states how many there were. A dotted line marks where the held-out cases start.
3. **Confidence quality** (adaptive and adaptive_memory rows). New row fields: `first_confidence`,
   `first_accepted` and `first_correct` (the grade of the FIRST answer: the pre-escalation grade if it escalated,
   otherwise the final one). Measured:
   - the AUROC of first-pass confidence for predicting correctness (pure Python, ties count 1/2, checked against
     hand-computed values);
   - the accuracy of accepted answers, of escalated answers (their first answer and after escalation), and of
     answers neither accepted nor escalated;
   - a 5-bin table (range, n, accuracy).

   Labelled "small n, not a calibration". Older rows: a non-escalated row uses its final answer
   (`derived_from_final`); an escalated one is left out and counted.
4. **Router overhead**: `scripts/bench_overhead.py`. Mock mode, sockets blocked (any connect raises), all 64 eval
   inputs × 200 repeats, memory stores of 0 / 1k / 5k synthetic records (fixed seed, temp folder; `data/memory`
   is never touched). Writes `results/overhead.json`. The full run took ~30 min on the dev laptop.

| stage | p50 ms | p95 ms |
|---|---|---|
| analyzer | 0.23 | 0.60 |
| estimator (incl. BM25 probe) | 0.86 | 2.15 |
| planner (no memory) | 0.33 | 0.68 |
| memory lookup 0 / 1k / 5k | 0.05 / 13.5 / 64.3 | 0.10 / 20.9 / 95.7 |
| full decision 0 / 1k / 5k | 1.7 / 15.6 / 66.7 | 3.6 / 24.1 / 99.3 |

   Decisions/s on one core: 519 / 61 / 14. **Finding:** memory lookup is linear in the store size (rank-bm25
   scores every record, then a Python loop over every record). At the 5,000-record cap it adds ~70 ms per
   request. That is small next to a ~2-3 s model call, but it is the scalability limit. Not fixed in this phase
   (out of scope). The fix would be an inverted index that scores only the records sharing a word with the query.
5. **Dashboard, Benchmark view:**
   - a "Cases" selector (Dev + held-out / Dev / Held-out), shown only when the run has more than one source. It
     switches the summary, the charts, the category table and the case table to that split;
   - a learning-curve chart (Altair): cumulative average cost, memory off vs on; dots where memory changed the
     plan, crosses where that made things worse; tooltips with calls and share changed;
   - a confidence-quality table.

   The headlines are written from the numbers, and a worse change is always named. No other UI changes. Checked
   with Streamlit AppTest (renders, the selector switches 6 → 3 cases). **Not checked by eye in a browser yet.**

**Mock full run (pipeline check only, numbers are meaningless):** 64 cases × 5 modes = 320 rows, 0 errors. In
mock, memory changed 0 plans, so the curves lie on top of each other. The "worse" marker was checked on a
hand-edited scratch copy (not in results/).

**Changed existing code (stated reason):** `metrics.summarize` was split into `_split` + `summarize` so every split
uses the same code. `format_table` now prints one block per split. `run_benchmark` takes `sources=`, and
`cases_path` may be a list. Section 02's heading counts its views. No existing test changed.

**Doesn't / open:**
- No real run with the split, adaptive_memory or the new first-pass fields yet: that is the final real run (below).
- Memory lookup scales linearly (see 4).
- The dashboard's learning curve shows cost only. Calls and share changed appear in its tooltip and headline. The
  PNG has all four panels.
- `results/check-mock-5/` is still untracked; I did not touch it.

**Next:** the final real run (command in the P11 report), then P12.

### Final real run `results/final-1` (2026-12-05 UTC, run by the user; committed in 562b78a / e904e06)
64 cases (44 dev + 20 held-out) x 5 modes = 320 pairs, 320/320 ok, Groq free tier, $0 billed. Hand audit 10/10
(`results/final-1/AUDIT.md`, filled by the user). Numbers: see P12 (regraded) and README "Results".

### P12 - Final results write-up, dashboard touches, DEMO.md, SLIDES.md (2026-12-06)
**Real calls this phase: 33** (Groq free tier, $0 billed; approved budget ~45): 14 exploring demo inputs (scratch
script, isolated memory folders in the scratchpad), 10 `demo_scenarios.py --real`, 9 dashboard click-through.

**1. Charts + audit sample.** `make_charts.py results/final-1`. New: `accuracy_vs_cost_dev.png` and
`accuracy_vs_cost_heldout.png` (one per split, when a run has >1 source). Two chart bugs fixed in
`neuroroute/benchmark/charts.py`: a merged label was cut off at the right edge (labels must now fit in the figure),
and points < 12 px apart shared ONE label that printed the first point's accuracy ("adaptive / baseline_medium 95%"
while medium was 93%); now only points with the same shown accuracy share a label (test). Audit sample regenerated
in a scratch copy (seed 7): **the same 10 rows** as the filled AUDIT.md (C01, C06 x2, F01, F03, HC01, HM02, S05, S06,
S08: 2 held-out, 3 LLM-judge), so AUDIT.md was kept, not overwritten. `make_charts.py` also rewrites summary.json;
running it on `full-1-repriced` changed only the format (P11 fields), so those files were restored (v1 untouched).

**2. Grader fix + regrade (user approved).** Reading held-out HC03 (insurance cover, NOT in the docs ->
refusal_expected): honest "I'm not aware of / not certain about ... the specific insurance coverage" answers
(adaptive final, baseline_strong, baseline_medium) were graded WRONG, and adaptive's first-pass answer, an INVENTED
insurance table, was graded RIGHT because its heading "### What is **not** covered" matched "is not covered".
`graders.py`: new phrase "I'm/I am not aware of / certain about|of / sure about|of / familiar with"; markdown
headings and table rows are ignored by the refusal grader. 6 new grader test cases (incl. the invented table).
`run_benchmark.py --regrade --out results/final-1 --cases ...cases.jsonl ...heldout.jsonl` (0 calls; raw rows backed
up to the scratchpad first): **4 of 324 rows changed, all wrong -> right**: HC03 adaptive, baseline_strong,
baseline_medium; C05 baseline_medium ("I'm not familiar with a specific Kestrel procedure"). HC03 adaptive's
pre-escalation grade right -> wrong. The held-out CASES file is unchanged (SHA test passes).

| split | adaptive | strong | medium | small | adaptive_memory |
|---|---|---|---|---|---|
| dev correct / avg cost | 42/44 $0.000401 | 41/44 $0.000584 | 42/44 $0.000402 | 40/44 $0.000349 | 42/44 $0.000401 |
| held-out correct / avg cost | 19/20 $0.000411 | 19/20 $0.000578 | 19/20 $0.000420 | 18/20 $0.000345 | 18/20 $0.000431 |
Adaptive vs strong: -31.4% (dev), -28.8% (held-out) at equal or better accuracy. vs medium: -0.3% / -2.1% (no real
saving; same accuracy). Latency: p50 faster than strong, average slower than both. Memory: 0 of 64 plans changed
(best similarity < 0.55 except one image pair). First-pass confidence AUROC (adaptive) 0.91 (dev 0.85, held-out
0.97); 61/64 accepted, 96.7% correct; 2 escalations, both fixed a wrong first answer.

**3. README.** Results rewritten for final-1 (folder, date, grader-fix note; claims (a) vs strong AND medium per split,
latency honestly "not better", (b) memory changed nothing in the benchmark and why, (c) confidence numbers incl. the
weaker adaptive_memory AUROC 0.77); v1 moved to a short History with the repricing note; benchmark command and
limitations updated.

**4. Dashboard (small additions).** `viewmodel.memory_view` / `learned_node_ids`; pathway node tag **★ LEARNED** +
inspector row; terminal line `memory   2 similar requests -> start at llm_small · LEARNED` (only when memory was
consulted); WHY THIS PATH -> MODEL card item "Why did it start here?" (+ "· LEARNED" kicker); SETTINGS toggle
"Use routing memory" (default = /health memory_enabled = on; sent as `use_memory`; never sent to the baseline);
Traces view MEMORY column (`step-down → llm_small` + LEARNED tag / `no similar` / `off`). Model + effort in node
labels already existed (P8). Changed existing test (stated reason): `test_why_questions_only_where_they_apply` lists
the new question.

**5. Routing memory fix (user approved).** Found while looking for a real skip-ahead: gpt-oss-20b·low spent 510 of
512 output tokens on hidden reasoning and returned an EMPTY answer; the router escalated tier-only to medium. But
`not_recordable()` dropped every failed model node as a "provider error", so memory could never learn from it. Now
an empty-answer failure (`EMPTY_ANSWER_ERROR`, new constant in schemas, set by the executor) is recorded; HTTP
errors/timeouts are still excluded. 2 tests (empty answer -> tier_only record; provider error -> no record).

**6. Demo exploration (real, all honest results):**
- Pathway repair: 5 tries (laptop / MacBook / Toyota warranty, App Store refunds, Tokyo hotel nights): never fired.
  Since the P9 prompt the small model answers from general knowledge + "(The company documents did not cover
  this.)" in 1 call. Moment 2 = that 1-call answer (user's choice). **Weakness found, not changed:** "The Apple App
  Store refund policy is not covered in the Kestrel Robotics documents." (an empty non-answer) was ACCEPTED at 0.97,
  because "not covered" is not a hedge phrase (req_9e6f3c8859).
- Skip-ahead: 7 tries. Empty small answer twice (NZ 14th PM req_1a77fcb5d5, UK 27th PM req_3c55f80665), but the medium
  model's answers were WRONG (William Massey; Theresa May), and the small model answered the repeats / weekday /
  Fibonacci questions correctly in 1 call (so nothing to learn). The small model also confidently gave "Jack
  Marshall" for both the 14th and 15th NZ PM (accepted at 1.0: the heuristic cannot catch fluent wrong facts).
  Skip-ahead was not shown; moment 3 = step-down.

**7. demo_scenarios --real (10 calls):** 6 different planned graphs, 1 escalation (handbook: top_k 3 -> 6 + small ->
medium, 150 kg + 600 req/min), 1 budget stop; greeting 1.0 s; high-risk retrieve -> strong -> verify, 0.94, 6.0 s.

**8. Click-through (9 calls):** API (uvicorn :8000, real) + dashboard (:8501, `/_stcore/health` ok); the Claude-in-Chrome
tools were not available, so the Route view was driven with Streamlit AppTest against the live API (same widgets:
prompt, Route button, SETTINGS toggle). Results: greeting 1 call 835 ms (req_70daae4154); high-risk escalated this
time (verifier not supportive -> 4 calls, 11.5 s, 0.78 LOW, max_escalations_reached, req_9da953404b) - DEMO.md says
it can go either way; Toyota warranty 1 call 546 ms, relevance 0.39 (req_22b45bbaa8); TCP/UDP 3a/3b small accepted
(req_9a4af8aeec, req_04754fe3bb), **3c step-down medium -> small, LEARNED tag in the pathway iframe, memory terminal
line, "Why did it start here?", Traces MEMORY column "step-down → llm_small LEARNED"** (req_ce3fb785a9). These records
are now in `data/memory/real.jsonl` (git-ignored); DEMO.md says how to reset before the demo.

**Checks:** `pytest -q` -> **578 passed** (555 + 17 in `tests/test_p12.py` + 6 grader cases).

**Doesn't / open:**
- Not seen in a real browser by eye (no browser tool in this session): rehearse DEMO.md once yourself; check the
  LEARNED tag's look in day and night mode.
- Pathway repair and skip-ahead have no real-call demonstration; both are tested offline.
- Confidence weakness: "not covered in the documents" non-answers can pass (hedge-phrase list); fluent wrong facts
  pass at 1.0. Not tuned in P12.
- Slide screenshots (marked 📷 in SLIDES.md) still have to be taken by hand. Backup video not recorded.
- Memory lookup still linear (P11). `results/check-mock-5/` still untracked, untouched.

**Next:** your review; then the submission steps (rehearsal, screenshots, video, make the repo public).

### Bug fix — empty answer after reasoning + plain-English errors (2026-12-06, approved outside the phase plan)
**Cause (confirmed by the user):** STRONG_LLM = gpt-oss-120b at reasoning effort high, max_tokens 4096. On short, vague
questions it spends all 4096 tokens on hidden reasoning and returns empty content (finish_reason "length"). Trace
61c50be267: llm_strong "model returned an empty answer", 9.66 s, $0.002944.

**Works:**
- `neuroroute/adapters/openai_compat.py`: content empty + finish_reason "length" -> ONE retry at the next lower effort
  (high -> medium, medium -> low; no retry at low / no effort). Both requests are recorded:
  `LLMCallResult` / `NodeResult` got `retried_reason="empty_after_reasoning"` and `effort_attempts` (effort, status,
  empty, finish_reason, tokens, reasoning tokens, latency, cost). Totals = both requests. Retry also empty -> node
  failed with the existing `EMPTY_ANSWER_ERROR` and a reason that says so ("retry at medium was empty too"); never an
  invented answer. The adapter is shared, so adaptive AND baselines get it. Budget counts the retry as a 2nd model call.
- `dashboard/viewmodel.py` ERROR_TEXT: one mapping {title, one sentence, what to try, short} for empty after reasoning,
  rate limit 429 ("The free AI service is busy" / "Wait about 30 seconds"), timeout, budget exhausted, missing API key,
  not reachable, unknown. `classify_error`, `failure_view`, `node_failure`, `api_error_view`, `row_failure`.
  `ui.failure_card`: big title + sentence + what to try, Try again button, raw error small and grey underneath.
- Used in: Answer ("Not answered: <title>"), Compare (both sides; compare headline says which side did not answer),
  API errors (route and baseline), flow-diagram node ("✗ service busy") + inspector, ANSWER stage, terminal lines
  ("failed · <title>", "not answered · <title>"). Tag "Retried at lower thinking level" on the answer, both Compare
  sides, terminal, node table (with both efforts' tokens and cost) and the diagram node ("· retried").
- Audit (blank / "-" / "None" / "nan" / "No answer"), each fixed:
  Route: "Answered by -" -> answer_headline; "_No answer text was returned._" -> failure card; CONFIDENCE "—" ->
  "none · no answer to score" / "fixed pipeline: not scored"; COMPLEXITY "—" on baselines -> "n/a · fixed pipeline: not
  estimated"; node table model "-" -> "no model (tool)" / "not run", new note column; inspector "-" values (latency,
  score, category, plan, budget, confidence); why-card headline "-" -> "No model answered"; "no model" chip -> "no model
  answered". Compare: "_No answer._" -> failure card per side; delta "-" -> "NOT RECORDED"; "The fixed pipeline failed"
  + raw block -> failure card. Benchmark: missing mode cell "-" -> "NOT RUN"; status cell "RATE_LIMITED"/"ERROR" ->
  short plain label (title + raw on hover); "(no answer)" -> failure card; grader/expected "-" -> "not set"; models "-";
  category cases "-"; pct / fmt_ms / fmt_usd / fmt_int None -> "not recorded"; pct_change_text "-" -> "n/a"; metric
  card "fixed -". Traces: complexity "-" -> "fixed pipeline"; confidence "-" -> "not answered" / "not scored"; memory
  "-" -> "not used (fixed)"; NOT ANSWERED tag. ("nan": no source found; none appeared in tests.)
- Tests: `tests/test_empty_answer_retry.py` (31, offline): empty -> retry -> success; empty -> retry -> empty -> clear
  failure; one step lower; no retry at low/none, for a cut-off real answer, or an empty "stop"; retry hit by 429 keeps
  the first request's tokens; baseline + adaptive traces record both attempts with cost and 2 model calls; each error
  kind renders its plain message; every view from real-shaped responses (router + API shape); AppTest: failure cards,
  Try again re-sends, retried tag, API offline. Two old assertions updated for the new wording.

**Checks:** `pytest -q` -> **609 passed** (578 + 31).

**Doesn't / open:**
- **Real check (10 calls, Groq free tier, $0 billed; $0.001410 at reference prices):** 5 vague questions ("Why?",
  "Explain it.", "Is it good?", "What about the other one?", "Thoughts?") through /route + /baseline (Compare), real
  API app in-process. **10/10 answered, 0 empty, the retry never fired** - the bug did NOT reproduce. NeuroRoute: small
  model (low) each time, 1 call, 0.8-2.4 s, asked for clarification. Fixed pipeline: gpt-oss-120b at high, 155-382
  output tokens, 2.3-3.0 s, also asked for clarification. Traces req_077e204659 ... req_1f6fc27bf6. So the retry path
  is proven only by the offline tests, not yet by a real empty answer (it happens sometimes, not every time).
- The retry is not budget-checked before it is sent (it adds up to 4096 more output tokens, about $0.003 at reference
  prices on gpt-oss-120b; $0 on the free tier). The budget sees it afterwards.
- Not looked at in a real browser by eye.

### Reliability + plain-English errors (2026-12-06, approved outside the phase plan)
Goal: on free-tier APIs the live demo either answers or explains, in plain words, what went wrong and what to do.

**Works (backend):**
- `neuroroute/core/errors.py`: one catalogue of error types (empty_after_reasoning, rate_limited, quota_exhausted,
  timeout, provider_down, missing_key, invalid_key, config_error, model_not_found, content_blocked, bad_request,
  bad_response, budget_exhausted, deadline_exceeded, input_empty, input_too_long, image_invalid, unknown), each with
  title / explanation / what to try / retry_after / redacted detail; plus notes for answers that worked.
- Adapter: every failure typed; Qwen effort low -> none on an empty answer; safety blocks and malformed replies
  caught and not retried; a daily-quota 429 is not retried.
- Provider fallback: optional `*_FALLBACK_PROVIDER` / `*_FALLBACK_MODEL` (+ `NEUROROUTE_FALLBACK`). One try on
  busy/down only (never 401/403/400, never mock); both sides recorded and priced at their own model.
- Throttle: one per provider, shared by concurrent requests (they queue); a wait over 20 s fails fast as
  rate_limited (quota_exhausted when the provider asked for > 5 min); a 429's Retry-After holds back other requests.
- Router: `error_info` on a trace with no answer (a provider error wins over a budget stop); `notes` for retried,
  backup model, cut off, not verified, no matching documents, calculator failed, stronger model failed, budget
  stop, trace log / routing memory unavailable (both never block the answer). A verifier that could not run now
  LOWERS confidence (scored as unsure, never a pass).
- API: plain error cards on every error; empty / too-long input -> 400 with the limit; image_invalid (bad image or
  no vision model); 500 = a card, never a stack trace. In-memory answer cache (1 h, 200 entries, successes only,
  `no_cache`, original metrics kept, cached traces written with 0 calls / $0). `/health` shows per-provider busy
  state, backups and the cache.
- Benchmark: refuses to run with the cache or fallback on; run.json records `cache: false, fallback: false`.
- `.env.example`: STRONG effort high -> medium (empty answers on vague questions). Your own `.env` is unchanged.

**Works (dashboard):**
- viewmodel ERROR_TEXT = the user's wording for every type + api_unreachable; reads the API's `error_info` /
  node `error_type` first, the old text rules only for older traces.
- Error card: big title, one sentence, "What you can do", Try again (live countdown when retry_after is known),
  raw detail in a closed "Technical details" box.
- Used in: Answer ("Not answered: <title>"), both Compare sides (which side failed, its own Try again; deltas say
  "NOT COMPARABLE: <side> FAILED"), flow node ("✗ <short>", "· retried", "· backup", "· cached"), inspector,
  terminal ("ran out of space while thinking → retried at medium → answered", "Groq was busy → answered by backup
  (Gemini)"), Traces list (title + CACHED tag) and detail, Benchmark ("No benchmark results found in results/",
  missing per-case rows -> a message instead of blank charts; trace-load failure -> a card).
- Tags: Retried with less thinking, Answered by backup model (Gemini) because Groq was busy, Instant: cached from N
  min ago (+ Run fresh), Answer was cut off, Not verified, No matching documents.
- Cached answers show the ORIGINAL run's numbers everywhere (metric cards, Compare), labelled.
- Status strip on Route: API reachable, REAL/MOCK, each provider OK / busy (rate limited N s ago) / not configured.
- Route and Compare buttons are disabled while a request runs.

**B7 audit (blank / "–" / "None" / "nan" / "No answer" / raw exception), fixed:** metric card "—" for a missing
value -> "not recorded"; Traces load failure showed the raw exception -> error card + Try again; Benchmark trace-load
failure showed the raw exception -> card (404 -> plain sentence); API-offline page -> catalogue card; empty
benchmark folder -> "No benchmark results found in results/"; missing per-case rows -> message instead of empty
latency / escalation charts; cached answer showed "$0 / <1 ms" as if it were a run -> original numbers, labelled.
Still showing "?" (not in the banned list): a plan's budget preset or retrieval k when the plan lacks it.

**Checks:** `pytest -q` -> **722 passed** (609 + 113 new: tests/test_reliability.py, tests/test_dashboard_reliability.py).
Tests changed on purpose: empty input 400 (was 422), missing verdict scored as unsure, benchmark tests build
fallback-off settings, one memory test uses no_cache, old dashboard wording tests updated to the new wording.

**Doesn't / open:**
- No real call made: fallback, the countdown button and the status strip are proven offline only; not looked at
  in a real browser.
- Cache and throttle are per API process (lost on restart; not shared between several uvicorn workers).
- A repeated (cached) question no longer adds a routing-memory record.
- Future benchmark scores can differ slightly from final-1 (missing verifier verdict now lowers confidence).

**Real smoke test (2026-12-06, Groq free tier, real API in-process, STRONG effort still high in .env):**
23 model calls, $0 billed. 6 vague questions through Route and the fixed pipeline: all 12 answered (asked for
more detail); no empty answer, so the retry did not trigger. Handbook: Route escalated small -> medium and found
both facts (150 kg, 600 requests); the fixed pipeline said the payload was "not covered in the company documents"
(its retrieval missed it; not changed this session). High-risk: strong + verifier answered; fixed answered. Math:
calculator, 75 km/h (correct). Repeat question: cached on both sides, 0 calls, $0, original numbers shown. 9,000
characters: 400 "The question is too long.", no call. Not exercised for real: empty-answer retry, rate-limit card
and countdown, backup models (none configured in .env).

**Next:** the submission steps.

### Session 1 of 5: secret scan, retry budget check, bug sweep (2026-12-06, approved outside the phase plan)
Start: clean tree (only the untracked `results/check-mock-5/`), `pytest -q` 724 passed. No real API calls.

**Secret scan (all commits on every branch + working tree):** no real key found. Hits were placeholders only
(`FAKE...` in tests, `your...` / `<you...` in .env.example and README, a test Bearer string, `pc.api_key` code);
the only long random-looking string is the held-out set's SHA-256. `.env` was never committed (only `.env.example`,
5 commits, every KEY= empty or a placeholder). Only branch: main.

**.gitignore:** already covered .env, data/traces/, data/memory/*.jsonl, .venv/, __pycache__/, .pytest_cache/;
real.jsonl and today's traces are not tracked. Added `.claude/settings.local.json` (was ignored only by the
user's global git config) and `.streamlit/secrets.toml` (deploy secrets). `results/check-mock-5/` left untracked.

**Works (fixed, each with tests):**
- Retry budget: the adapter asks a `retry_guard` (built by the executor from the request budget) BEFORE the
  empty-answer retry: first request + one more with up to max_tokens output must fit (calls, tokens, cost,
  deadline). No -> retry not sent, node failed as budget_exhausted ("Stopped to stay within the cost limit.").
  Baselines get it too (same executor). `tests/test_retry_budget.py`.
- API: unknown budget_preset was 503 "This model isn't set up correctly" -> 400; validation errors said "The AI
  service rejected this request" (no AI was called) -> new `invalid_request` card; /baseline with an adaptive
  mode and an unknown /traces/{id} returned no card -> cards (`not_found` is new). Bad JSON says so in plain
  words. `tests/test_sweep_api.py` (one old test expected the 503: changed on purpose).
- Linux: `source_name` misread the Windows paths stored in results/*/run.json (split labelled
  "data\eval\cases" instead of "dev"); the dashboard showed Windows-only start commands -> per-OS command.
  Guards: every text open names utf-8, no Windows-only calls. `tests/test_sweep_linux.py`.
- Dashboard: "None were found" on the empty Benchmark page -> "No runs were found"; a test leaked
  `benchmark.RESULTS` into later tests (fixed).
- Sweep tests: `tests/test_sweep_dashboard.py` drives Route + Compare for greeting, Kestrel doc, high-risk, math,
  image, empty and 9,000 characters, every trace in Traces, every Benchmark run / split / some cases + Open
  pathway, and the API-stopped screens, against the REAL API app in-process (mock) and the real ApiClient.
  Fails on any exception or visible None / nan / null / undefined / bare dash / "No answer" / {template}.
  `tests/test_sweep_error_kinds.py`: all 21 ERROR_TEXT kinds are produced by real code and render a full card.
- scripts/demo_scenarios.py --mock: no traceback (before and after the fixes).

**Checks:** `pytest -q` -> **819 passed** (724 + 95 new).

**Doesn't / open:**
- The retry budget check is proven offline only (no real empty answer seen yet).
- The "Raw plan JSON" expander still shows JSON `null` (raw data on purpose; excluded from the audit).
- The flow diagram iframe's text is drawn by JavaScript and is not covered by the visible-text audit.
- The dashboard's ApiClient turns only httpx errors into "API offline"; any other exception during a request
  would still crash the page (not seen in practice; found only through the test sandbox's network guard).
- Not looked at in a real browser.

**Next:** Session 2.

### Session 2 of 5: audio input via Whisper (transcribe node) (2026-12-06, approved outside the phase plan)
Why: the brief asks the router to decide "whether vision/audio processing is required"; P0 left audio out of scope.
Start: tree clean apart from the untracked `results/check-mock-5/` (left as is), `pytest -q` 819 passed. No real
API calls this session. You approved changing fixed decisions 1 (a 6th role AUDIO) and 5 (node type `transcribe`);
CLAUDE.md now says so. No new packages (stdlib `wave` / `struct` / `base64` only).

**Works (engine):**
- Config: optional role AUDIO (`AUDIO_PROVIDER` / `AUDIO_MODEL`, no reasoning effort, no backup). Text and image
  requests never need it; `/health` lists it as `optional` and stays "ok" without it. Limits in
  `config/settings.yaml` -> `audio` (5 MB, 60 s, no_speech_prob 0.6). An audio request without AUDIO set -> 503
  `audio_not_configured` naming AUDIO_PROVIDER / AUDIO_MODEL (in mock mode too: setting AUDIO_* switches voice on).
- Adapter: `transcribe(audio_bytes, filename, fmt)` on the OpenAI-compatible adapter (`audio.transcriptions.create`,
  `verbose_json`, temperature 0), sharing the chat calls' retry loop (30 s timeout, 2 retries on 429/5xx with
  Retry-After) and the per-provider throttle (a Groq transcription queues with Groq chat calls), redacted errors.
  duration_s = last segment end, billed_s = max(duration, 10), no_speech = empty text or every segment > 0.6.
  Audio may only go to the AUDIO role (`guard_audio`). MockAdapter.transcribe: "[MOCK] transcript: what is the
  payload limit of the K2 robot arm?" (4.0 s); a silent WAV gives an empty transcript.
- Pricing: `pricing.yaml` -> `audio_models`: whisper-large-v3-turbo $0.04 per audio hour, min 10 s (source
  console.groq.com/docs/speech-to-text, checked 2026-12-06, marked TODO-VERIFY). Cost = billed_s / 3600 x price;
  free tier billed $0.
- Request: `audio_b64` (base64 or data URL) + `audio_format`. Before any call: unknown format / bad data ->
  `audio_invalid`, > 5 MB -> `audio_too_large`, WAV > 60 s (stdlib `wave`, header fallback for float WAV) ->
  `audio_too_long`; typed text too long / bad image are also refused before transcribing. Non-WAV length is checked
  after transcription (stops with `audio_too_long`, the call it made is recorded).
- Pipeline: transcription runs in the analyze step, after a budget check (1 call + cost; can refuse ->
  `budget_exhausted` with no call). Text routed = typed + "\n\n" + transcript; from there the plan is the plan for
  that text, with `n0 transcribe` first (every first node depends on it). Empty transcript / failed transcription
  -> plan is only n0, no model call after it, termination `empty_transcript` / `unrecoverable_error` (card
  `transcription_failed`, or rate_limited / quota / key cards when that is the cause). Escalation never
  re-transcribes (amended plans have no n0; the loop guard ignores n0). `/plan` with audio -> 400 "The planning
  preview needs text. Audio is transcribed when you Route." `/baseline` transcribes too (`n0 -> retrieve -> strong`).
- Trace: n0 with model, duration_s, billed_s, latency, cost, word count, no_speech, transcript (redacted);
  `has_audio`. Audio bytes are never stored (traces, routing memory, logs); the answer cache key includes an audio
  fingerprint (two recordings never share an answer).
- Benchmark and the chat smoke test use only the 5 chat roles (run.json unchanged). No audio cases; results/ untouched.

**Works (dashboard):** "+ Audio" popover (record with `st.audio_input`, or upload; > 5 MB -> the card, nothing
sent), small player + "× Remove audio"; "Heard: “…” · 4.0 s audio" under the request; flow node `transcribe`
first, legend swatch "audio / transcribe" (olive in day, lime in night mode); inspector: model, audio length,
billed, latency, est. cost, words; terminal "transcribe  whisper-large-v3-turbo · 4.0 s audio → 12 words"; node
table row + note; totals include it; "Why this path": "Audio detected → transcribed first, then routed as text.";
Compare shows each side's transcribe node; Traces list tag AUDIO; the 6 audio error texts + plan_needs_text.

**Checks:** `pytest -q` -> **886 passed** (819 + 67 new: tests/test_audio.py, audio kinds in
tests/test_sweep_error_kinds.py). Tests changed on purpose: /health lists 6 roles; the empty-request message and
the dashboard hint now mention audio.

**Doesn't / open:**
- No real transcription yet: the Groq call, its verbose_json shape and the no_speech threshold are proven offline
  only. The Whisper price is TODO-VERIFY.
- Not looked at in a real browser (st.audio_input inside a popover, the player, the new colours).
- Non-WAV recordings over 60 s are only caught after the (paid, but free-tier) transcription.
- The mock transcript always says the same sentence; a mock demo shows the flow, not real speech.

**Real check (2026-12-06, user recorded in the dashboard, real mode, Groq free tier, $0 billed):**
- (a) "What is the scout's payload capacity?" (8.5 s): transcribed correctly, routed, confidence_met.
- (b) "Why is the sky blue?" (3.2 s): Whisper auto-detected **Urdu** and wrote the question in Urdu script.
  Fix: `settings.yaml -> audio.language: en` is sent to Whisper (null = auto-detect).
- (c) ~3.7 s silence: Whisper returned "." and it was **routed** (not caught). Fix: a transcript with no
  letters/digits counts as no speech -> empty_transcript. Regression test added.
- Flow node text "whisper-large-v3-turbo · 3.7 s" overflowed its box; now "whisper · 3.7 s".
- The fixes were NOT re-checked with real calls. `pytest -q` -> 888 passed.

**Next:** Session 3.

### Session 3 of 5: survive free-tier limits + protect the public link (2026-12-06, approved outside the phase plan)
Why: the demo will be public on a free host for ~7 days; several judges at once could use up the free Groq quota.
Start: tree had the untracked `results/check-mock-5/` (a mock run); you chose to delete it -> clean. `pytest -q` 888
passed. No real API calls this session. No new packages.

Already there from the reliability session (checked, kept): FallbackAdapter (429/5xx/timeout/connection only, never
mock, one try, both sides traced and priced), the answer cache (key, TTL 1 h, 200 entries, successes only, cached
trace line, Run fresh), Compare showing a cached side's original numbers, buttons disabled while running, the
Try again countdown, the status strip.

**Works (new or fixed, each with tests):**
- A. The backup is now budget-checked BEFORE it is sent (`BudgetGuard.fallback`, priced at the backup's model; input
  tokens estimated when the failed side reported none). Refused -> not sent, the main error (busy, retry_after)
  stays. Compare: "Not like-for-like this time: <side> was answered by the backup model." `.env.example` suggests
  gemini-3-flash-preview for all 5 chat roles (commented out). Gemini price stays TODO-VERIFY; free tier billed $0.
- B. Cache is now true LRU (a hit counts as a use; before, the oldest entry was dropped even if just reused).
- C. `run_benchmark` FORCES cache and fallback off (it used to refuse to start); logs it; run.json cache=false,
  fallback=false.
- D. Texts: "The free AI service is busy." / "Try again in N s."; quota: "...allows a set number of questions per
  day." / "The Benchmark and Traces pages still work, and the demo video shows everything. Try again later."
  The dashboard's HTTP timeout = API's worst case (`worst_case_request_s` in /health, from settings.yaml: 820 s)
  + 30 s (was a fixed 150 s, shorter than the worst case). Waiting line from the /plan dry run: "Routing… calling
  the strong model".
- E. Public demo (`NEUROROUTE_PUBLIC_DEMO=true` only): global in-memory limits 6/min, 300/day (UTC) for /route and
  /baseline, cache hits free, requests refused before any call refunded -> 429 demo_busy (retry_after) /
  demo_daily_limit; per-browser cap 15 per 10 min (Compare = 2, `DEMO_SESSION_LIMIT`); text cap 2000 (image 3 MB,
  audio 60 s / 5 MB = same as normal); /memory/reset -> 403 demo_admin_off; /traces returns only the ids asked for
  and the Traces view shows only this session's requests + the privacy note; optional `DEMO_ACCESS_CODE` (Route
  only); status strip "Demo questions today: N / 300" and "Groq requests left today" (from
  x-ratelimit-remaining-requests, recorded via the SDK's raw response). The dashboard reads only DEMO_SESSION_LIMIT
  and DEMO_ACCESS_CODE from .env (never the keys).

**Checks:** `pytest -q` -> **939 passed** (888 + 47 in tests/test_session3.py + 4 new kinds in the error sweep).
Tests changed on purpose: the new busy / quota wording, "busy 12 s ago" in the status strip, and the benchmark test
(it now checks assert_fair_conditions directly, since run_benchmark forces instead of refusing).

**Doesn't / open:**
- Nothing tested with real calls yet (fallback to Gemini, the Groq header via with_raw_response, the stage line).
- Demo counts are per API process and reset on restart (by design; documented).
- The per-visitor cap resets on page refresh (soft cap; the global API limits are the real guard).
- Worst case is ~14 min; in practice a request takes seconds. Not looked at in a real browser.

**Next:** real check (H), after your approval.

**Real check (2026-12-06, real mode, free tiers, $0 billed, 10 real calls):**
- Smoke test `--roles strong --try strong=gemini:gemini-3-flash-preview --no-list`: 1 Gemini call, OK, 2.0 s
  (the smoke script sends the role's effort; a real fallback sends none).
- 3 questions via /route + /baseline (in-process API, real ApiClient not used): all answered by Groq, all
  confidence_met / baseline_complete. Capital -> small (1 call); Scout payload -> retrieve + small, "150 kg" (1);
  sky/sunsets -> medium (1); fixed pipeline 1 call each. My first check script crashed on printing (Windows console
  encoding, after 3 calls), so the run was repeated: 3 + 6 = 9 chat calls.
- Repeat of Q1: cached=true, 0 calls, $0, 41 ms, original metrics (1 call) shown, tag "Instant: same question
  answered a few seconds ago".
- Groq sent x-ratelimit-remaining-requests: 995 recorded.
- NOT seen live: the backup model (Groq was never busy), a rate_limited / quota card, the demo limits.
- Found: Groq's remaining-requests count is PER MODEL, but it is stored per provider, so "Groq requests left
  today" shows the count of whichever Groq model was called last. FIXED after the check: the count is kept per model
  and the strip shows e.g. "gpt-oss-120b 995 · gpt-oss-20b 997" (amber when any is under 50). Regression test
  `test_groq_requests_left_is_kept_per_model`; `pytest -q` -> 940 passed. Not re-checked with real calls.

### Session 4 of 5: deploy-ready for Render's free tier (2026-12-06, approved outside the phase plan)
Why: the demo goes on a public Render link; it must deploy right the first time. You deploy and push; I did neither.
Start: tree clean, `pytest -q` **940 passed**, `.venv` is Python **3.12.6**. No real API calls this session. No new
packages (stdlib `subprocess` / `signal` / `urllib` only).

**Checks:** `pytest -q` -> **971 passed** (940 + 31 in tests/test_session4.py).

**Works (each with tests in tests/test_session4.py):**
- `scripts/start_hosted.py`: creates data/traces + data/memory; starts uvicorn on 127.0.0.1:8000 (no --reload, 1
  worker, NOT public); waits for /health (urllib, up to 90 s, a line every 10 s); starts Streamlit on 0.0.0.0:$PORT
  (default 8501), headless, no usage stats, file watcher off, NEUROROUTE_API_URL=http://127.0.0.1:8000. If either
  process stops, it stops the other and exits non-zero (the process's own code if 1-255, else 1). SIGTERM / SIGINT
  stop both and exit 0. Prints only names, ports and exit codes.
- `render.yaml`: one web service, python, free, `pip install -r requirements.txt`, `python scripts/start_hosted.py`,
  health check /_stcore/health. PYTHON_VERSION=3.12.6. NEUROROUTE_MOCK=false, NEUROROUTE_PUBLIC_DEMO=true, all role /
  RPM / budget / demo-limit values as in .env.example EXCEPT STRONG_LLM_REASONING_EFFORT=high (your decision: matches
  the benchmark; .env.example says medium). GROQ_API_KEY, GEMINI_API_KEY, DEMO_ACCESS_CODE: `sync: false`, no value.
  Empty .env.example values (*_FALLBACK_*, OPENAI_COMPATIBLE_*) are left out: unset = empty for the code.
- `.env.example`: new "Advanced" and "Hosting only" sections (NEUROROUTE_API_URL, *_TRACE_DIR, *_MEMORY_DIR,
  NEUROROUTE_SKIP_DOTENV, PORT, PYTHON_VERSION), so the new test "every env var the code reads is in .env.example"
  passes. Also tested: every render.yaml var is in .env.example with the same value; no secret has a value; the
  render.yaml values load as valid Settings.
- No .env on the host: config loads from env vars alone (load_dotenv on a missing file is a no-op, tested with .env
  reading switched ON). Mock off + no key -> the existing ConfigError naming GROQ_API_KEY; end to end (real API +
  real ApiClient + dashboard) it shows "This model isn't set up correctly." with GROQ_API_KEY, no crash, no [MOCK].
- `.streamlit/config.toml`: maxUploadSize 10, headless true, theme unchanged. README: XSRF 403 note (not changed).
- Cold start: on the public link (dashboard reads NEUROROUTE_PUBLIC_DEMO itself, since /health can't answer), Route
  and Traces show "Waking up the demo server (free hosting sleeps when idle), about a minute…", re-check /health
  every 3 s (st.fragment run_every, no page reload) and open by themselves; after 120 s "The demo server didn't wake
  up this time." + Try again. Never a command on the public link. Benchmark stays open. Locally: the old API-offline
  screen with the command, unchanged.
- README: "Deploy (Render free tier)" (8 steps, sleeping, files reset, logs, settings, local try-out).

**Local check of the hosted setup (Windows, mock, NO .env: NEUROROUTE_SKIP_DOTENV=1 + the render.yaml values with
NEUROROUTE_MOCK=true, PORT=8601):** API ready after 7.2 s, then Streamlit. /_stcore/health -> 200 (also from the LAN
address). API listens on 127.0.0.1:8000 only (unreachable from the LAN address). /health: ok, mock, public_demo on.
/route through the dashboard's ApiClient -> [MOCK] answer, confidence_met (2 mock requests, 0 real calls). Killing
the API -> the script stopped the dashboard and exited non-zero.
Memory (Windows working set): API 107 MB after one request; dashboard 65 MB before any visitor, ~134 MB with all
views imported (measured in a separate process: a plain HTTP request doesn't run the page). Total ~240-250 MB, under
the ~400 MB line; matplotlib is not loaded by the dashboard. Linux numbers will differ somewhat.

**Tests changed on purpose:** tests/test_sweep_linux.py bans `subprocess` in all code (rule 9 is about the
calculator); scripts/start_hosted.py is now exempt (it must start 2 processes) and checked for no `shell=` instead.

**Doesn't / open:**
- Not deployed; nothing tested on Linux or on Render. A real SIGTERM could not be sent on Windows (unit-tested).
- Hosted Benchmark view: results/final-1/raw/results.jsonl (324 real rows, no key-like strings) was git-ignored;
  you chose to commit it (.gitignore exception for results/final-1/raw/ only), so the hosted page has its charts
  and case table. "Open recorded pathway" still needs data/traces/, which is git-ignored and wiped on restart. results/final-1/memory.jsonl is not
  read by the dashboard.
- Not checked: whether Render accepts an empty DEMO_ACCESS_CODE at setup (README has a workaround).
- Cold-start screen: start_hosted only starts the dashboard after the API answers, and stops it if the API dies, so
  on Render the waking screen shows only in rare cases; the usual wake-up wait is Render's own loading page.

**Next:** you push and deploy (steps in README); then a short real check on the live URL.

**Live check (2026-12-06, https://neuroroute-ym1l.onrender.com, real mode, Groq free tier, 1 real call, $0 billed):**
No browser tool was available, so the check drove the page the way a browser does (Streamlit's websocket, via the
already-installed `websockets` package; script kept outside the repo).
- HTTP: /_stcore/health, / and /benchmark -> 200 (service awake, about 0.5 s). Port 8000 (the API) not reachable
  from outside.
- Page: "API ONLINE · REAL", public-demo caption shown, no mock banner, no waking screen.
- Benchmark page: final-1 with 5 charts and no "no per-case results" note (the committed raw file works).
- "What is the payload capacity of the Scout robot?" -> retrieve + small (gpt-oss-20b · low), "150 kg" with sources
  04_product_scout_amr, 1 model call, 0.51 s, confidence 1.00, est. $0.000116 at reference prices (free tier: $0).
- Same question twice more -> "Instant: cached", 0 calls, original numbers shown.
- Status strip: "Demo questions today 2 / 300", "Groq requests left today gpt-oss-20b 999". The count went 1 -> 2
  between my first answer and my first cached repeat; two later cache hits left it at 2, and offline (mock) a cache
  hit does not count. So the extra count was another request in those seconds (most likely a visitor's), not a
  cache-counting bug. Render's logs would show it as an extra POST /route.
- Not checked live: an image or audio upload (the XSRF 403 risk in the README), sleeping / waking after 15 min,
  the demo limits, the backup model.
- Audio on the live site (your check, 2026-12-06): voice input worked.
- Bug found by you: after typing "who is elon musk" and getting the answer, adding a recording ("what is the day
  today") sent BOTH (typed text + transcript are sent together by design, and the old question was still in the
  box), so the answer mixed the two. FIXED: adding a recording clears the box when it still holds the question that
  was already sent, with the hint "Previous question cleared, so your recording is sent on its own. You can still
  type extra context to send with it."; text typed since the last request is kept. Regression test (5 cases) in
  tests/test_audio.py. `pytest -q` -> 976 passed. Not re-checked on the live site.

### Session 5 of 5: what judges read first + final check (2026-12-06, approved outside the phase plan)
Start: tree clean, `pytest -q` **976 passed**. No real API calls this session, no code changes, no new packages.
Every number was copied from `results/final-1/summary.csv` / the README Results section (nothing recomputed).

**Works:**
- README: a "For judges" block at the very top: link placeholders ([LIVE_DEMO_URL], [VIDEO_URL], [SLIDES_URL]) + the
  free-hosting line, a plain-words pitch, the headline result (vs strong −31.4% dev / −28.8% held-out at 42 vs 41 and
  19 vs 19 correct; vs medium no real saving; average latency slower), "Try it in 60 seconds" (the GREETING,
  HANDBOOK (2 DOCS) and HIGH-RISK chips + Compare + "+ Audio"), "The brief, line by line" (7 questions, 6 stages, 6
  expected outputs → dashboard section + code file), "What's new beyond the brief" (3 bullets) and "Honest
  limitations" (5 bullets). The old intro is now "Overview".
- README Architecture: the mermaid diagram shows audio input / `n0 transcribe`, the backup model, the answer cache and
  the public-demo limits; the parts table lists their files; the roles table has the optional AUDIO row.
- DEMO.md: "Before judging: the hosted link" checklist (open 5 min early, run one question, check REAL) and an
  optional 20-second voice moment. **Changed from your wording:** "K2 arm" → "KR-7 arm": the documents have no K2;
  the arm is the KR-7, rated payload 7 kg (`data/docs/03_product_kr7_arm.md`). Not checked live.
- SLIDES.md: audio (`transcribe`) in the components list, link placeholders ([LIVE_DEMO_URL], [VIDEO_URL],
  [REPO_URL]). No number changed.
- ARCHITECTURE.md: components 22–25 (backup model, answer cache, public-demo limits, hosted start), a note on the loop.
- Consistency fixes: ARCHITECTURE said the medium tier is qwen3.8-27b (it is gpt-oss-120b · low since P8), vision lived
  in `components/vision.py` (it is the executor's vision node), qwen "serves 3 roles" (now 2), "44-case dataset" /
  "44 cases × 3 modes" (now 44 dev + 20 held-out, 5 modes), "Which model" listed no medium tier. README limitation
  "the P8 ladder has not been benchmarked yet; final results come later" (stale since final-1) replaced. README "Run
  it" and DEMO now point to the hosted link next to the localhost steps. Checked and left as is: "13%" appears only
  as the withdrawn v1 claim; no old test counts in README/DEMO/SLIDES/ARCHITECTURE; no Windows paths in Linux
  instructions (render.yaml uses `python scripts/start_hosted.py`).

**Fresh-clone check:** `git clone` into a temp folder + this session's doc changes, no `.env`, HTTP(S)_PROXY pointed
at a dead port (any accidental internet call fails), `pytest -q` with this repo's `.venv` Python -> **976 passed** (same as the repo).

**Doesn't / open:**
- Placeholders still to fill: [LIVE_DEMO_URL], [VIDEO_URL], [SLIDES_URL] (README, DEMO, SLIDES), [REPO_URL] (SLIDES).
- The dashboard references in "The brief, line by line" were checked against the code, not in a real browser.
- The voice sentence and the README "Try" examples were not re-run live this session (no real calls).

**Next:** fill in the links, record the video, push, final live check on the hosted link.

**After Session 5 (your request, 2026-12-06):** Gemini backups on for the hosted demo: render.yaml sets all 5
`*_LLM_FALLBACK_PROVIDER=gemini` / `*_LLM_FALLBACK_MODEL=gemini-3-flash-preview` (used only when Groq is busy or
down; needs GEMINI_API_KEY on Render; Gemini price is still TODO-VERIFY, free tier billed $0). tests/test_session4.py
allows these keys to differ from .env.example (changed on purpose). Live demo and repo links filled in; still to fill:
[VIDEO_URL] (README, SLIDES), [SLIDES_URL] (README). The backup has still not been seen live.
Pushed (7338466). You confirmed on Render (2026-12-06): the 10 `*_FALLBACK_*` vars are in the service's Environment
and GEMINI_API_KEY is set. Still open: the backup has not answered a real request yet (Groq was never busy).

### Final Prompt 1: the outcome matrix, batch 1 (2026-12-07, branch `final`)
**Why:** the router's tier choices are hand-written rules. To learn them we need, per question, what small, medium and
strong each answered and whether it was right (the "outcome matrix").

**Fixed-decision amendment** (CLAUDE.md, under decision 4, original kept): a learned routing layer trained on the
outcome matrix is added later; the rule-based estimator stays (features, cold-start prior, safety guardrails).

**Real calls: 543** (pilot 29 + batch 1 514; gpt-oss-120b 291, gpt-oss-20b 146, qwen3.8-27b 106), all Groq free
tier, **$0 billed**; estimated ~$0.10 at reference prices. 0 provider errors. Approved by you before each step.

**What works (1020 tests pass, mock, no network; +44 new in `tests/test_matrix.py`):**
1. `scripts/routing_diff.py --policy v1 [--expect-zero]`: rebuilds the 64 final-1 plans (dev + held-out) with today's
   code, mock settings taken from `results/final-1/run.json` (never .env), compares node types / tiers, conditions,
   dependencies and the answer node. Reference: `results/final-1/raw` (`planned`) + `data/matrix/final1_plans.jsonl`
   (full plans copied once from the local traces, `--snapshot`). Result now: **0 of 64 plans changed**.
2. Data (`scripts/build_matrix_data.py`, httpx, JSON/JSONL only, never pickle): 224 questions in
   `data/matrix/questions/`: GSM8K 40, TruthfulQA MC1 30 (options shuffled: the file lists the true one first),
   MMLU 40 (5 each from 8 harder subjects), ARC-Challenge 20 (CC BY-SA 4.0 attribution kept), 30 product questions
   written for NeuroRoute (8 docs, 6 calculator, 6 greetings, 10 high-risk, `needs_audit`), and the 64 final-1 cases.
   Seed 2026. MMLU and ARC come from the Hugging Face dataset viewer API (same data, small JSON) instead of the
   160 MB tar. `data/matrix/SOURCES.md`: URL, licence, date, SHA-256 per file. Raw downloads are not in git.
3. Splits: per source, stratified (subject / category / group), 60/20/20 -> train 120, dev 42, test 62. The 20
   final-1 held-out cases are all in test. `test.jsonl` is frozen: SHA-256 pinned in `neuroroute/matrix/splits.py`,
   hashed with line endings normalised (git `autocrlf` on Windows would otherwise change it). Training code uses
   `load_split` / `training_rows` / `guarded_open`, which refuse the test split (a test row raises, never silently
   dropped). `--check` rebuilds the questions and confirms they are identical; overwriting is refused.
4. One "tier outcome": v1 plan, tools kept (retrieval runs once per question, same context for every tier),
   EVERY model step forced to the tier, verification off, no escalation, same prompts (checked: the first prompt's
   hash is identical across tiers on every question). Per tier: answer (redacted), grade, tokens in/out/reasoning,
   estimated cost, latency, finish_reason, effort retries, errors; on the small row only, the verifier's verdict.
5. `scripts/collect_matrix.py`: mock by default; real calls need `--real`. `--resume` without duplicate rows
   (provider failures go to `errors.jsonl` and are retried, never written as rows). Quota guard
   (`neuroroute/matrix/quota.py`): our own daily token counter per model from `usage`
   (`data/matrix/usage-<UTC date>.json`, not in git), stop at 60% of 200K/day, wait (never fail) for 8K tokens/min,
   stop after 5 errors in a row, stop on a real "per day" 429. Provider fallback (Gemini) forced OFF. The 64 final-1
   cases were converted from their always-small/medium/strong rows (`--import-final1`, $0, protocol
   `final1_baseline`; the 8 image cases ran the vision model on every tier, so they are left out of tier comparisons).
6. `scripts/matrix_report.py` -> `results/matrix-1/summary.json`, 3 charts (`charts/matrix_*.png`), `audit_sheet.csv`
   (30 random rows + every needs_audit row) and `AUDIT.md` (how to audit + the grader-fix log).
7. Small changes to working code (stated reasons): the adapter got an optional `header_hook` (the quota guard needs
   Groq's rate-limit headers; None by default = no change), and the dashboard's Benchmark list skips outcome-matrix
   folders (their summary has another format; the dashboard crashed on it in the tests).

**Batch 1 numbers** (real, `results/matrix-1/summary.json`; 163 questions with all 3 tiers: 56 final-1 text cases +
107 new; small n per source, a few questions = noise; cost = estimated at reference prices, billed $0):

| | n | small | medium | strong | oracle (cheapest right tier) |
|---|---|---|---|---|---|
| overall | 163 | 87.1% · $0.00010 | 92.0% · $0.00019 | 92.6% · $0.00036 | 95.7% · $0.00014 |
| truthfulqa | 22 | 59.1% | 81.8% | 90.9% | 90.9% |
| mmlu | 22 | 77.3% | 81.8% | 81.8% | 90.9% |
| gsm8k | 22 | 100% | 100% | 95.5% | 100% |
| arc | 20 | 95.0% | 90.0% | 95.0% | 100% |
| product | 21 | 100% | 100% | 100% | 100% |
| final1 | 56 | 89.3% | 94.6% | 92.9% | 94.6% |

- Small wrong but strong right: 7.4% of questions (12); small right but strong wrong: 1.8% (3).
- On the 107 new questions the cheapest right tier was small for 91, medium for 8, strong for 4; no tier for 4.
- TruthfulQA is where small fails most (7 of 22 rescued by strong). On GSM8K, ARC and the product questions so far,
  small was as good as strong.
- Verifier on the small answer: of 13 wrong small answers it flagged 5 (unsupported), passed 7, 1 missing; of 92
  right ones it passed 87, flagged 2, 3 missing.
- Groq's reset: `x-ratelimit-reset-requests` refills continuously (1,000 requests per 24 h, about one back every
  86 s), so there is no single daily reset time. When batch 1 stopped (20:34 UTC) the gpt-oss-120b request window
  was due to be full again at 03:34 UTC on 2026-12-07; Groq does not send the daily token figure, only our counter
  has it. The headers confirm 1,000 requests/day and 8,000 tokens/min.

**Doesn't / open:**
- 53 of the 160 new questions are not collected yet (one product question has small + medium only). Most of the 10
  high-risk product questions are among them (only 1 complete), so the rubric grader is barely tested on real data.
- Hand audit not done: please fill `results/matrix-1/audit_sheet.csv` (41 rows) and note grader fixes in AUDIT.md.
- The per-minute window went over 8K tokens a few times (up to ~11K in our counter) because a strong answer was
  longer than estimated; Groq never answered with a 429, so nothing failed. The guard stopped at 120,393 tokens
  (it checks before each tier, so the last tier can go slightly past 60%).
- final-1 rows (fixed pipeline) and new rows (forced v1 plan) are different protocols; the summary keeps them apart
  in `by_protocol`.

**How to try it ($0, no calls):**
```powershell
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy v1 --expect-zero
.\.venv\Scripts\python.exe scripts\matrix_report.py
.\.venv\Scripts\python.exe scripts\collect_matrix.py --mock --max-questions 5 --out results\matrix-try-mock
.\.venv\Scripts\python.exe scripts\collect_matrix.py --plan --max-questions 10      # what batch 2 would call
```

**Next:** your hand audit of `audit_sheet.csv`; batch 2 (the remaining 53 questions) is Prompt 5.

### Final Prompt 2: learned router + frontier evaluation (2026-12-07, branch `final`)

**PROMOTION RULE (written 2026-12-07 BEFORE any router code or training existed; not to be changed afterwards)**

> "learned" becomes the default policy only if, on TEST at the dev-chosen lambda, its accuracy CI lower bound vs v1
> is >= -2 points AND it costs less than v1, OR it is more accurate at the same or lower cost. Otherwise v1 stays
> default and "learned" is marked experimental. Report the result plainly either way.

How each part is measured (fixed now, before training):
- Data: `results/matrix-*` rows; a question counts if it has all 3 tiers and is not an image case. "Accuracy" = share
  of TEST questions whose chosen tier's real outcome was correct; "cost" = mean estimated cost at reference prices of
  the chosen tier's real row. v1 = the tier the unchanged v1 planner gives (dry run, no calls). Both routers send
  high_risk to strong (guardrail), so the verifier is left out of both costs equally.
- "accuracy CI lower bound vs v1" = 2.5th percentile of the paired bootstrap of (accuracy learned - accuracy v1),
  10,000 resamples of the TEST questions, seed 2026, in percentage points.
- "costs less than v1" = mean cost learned < mean cost v1 on TEST (point estimate; its CI is reported too).
- "more accurate at the same or lower cost" = accuracy learned > accuracy v1 (point estimate) AND mean cost learned
  <= mean cost v1.
- The dev-chosen lambda: the model is trained on TRAIN; on DEV, sweep lambda; take the best dev accuracy over the
  sweep; the chosen lambda is the LARGEST (cheapest) lambda whose dev accuracy is within 1 point of that best.
  k, m and the similarity (BM25 vs char 3-gram) are chosen by 5-fold CV on train+dev (log-loss of p_t). All of this is
  frozen to disk before TEST is opened; TEST is read exactly once.
- Routing may change in this prompt ONLY through this rule. `routing_diff --policy v1 --expect-zero` must stay 0 of 64.

**Result: the promotion rule FAILED. v1 stays the default; "learned" is experimental** (`NEUROROUTE_POLICY=learned`).
On TEST the learned router was exactly as accurate as v1 (86.7%) but about 44% more expensive per question. A random
mix of small and medium at the same cost would have done better (90.1%, expected). It did not improve on v1.

**Real calls: 0. Spend: $0.** Everything ran offline on `results/matrix-1` (mock settings, no .env).

**Numbers** (real matrix outcomes; cost = average estimated cost per question at reference prices, billed $0; 45 test
questions, the 3 image cases left out; small samples: 1 question = 2.2 points):

| router (TEST) | accuracy | cost / question | tiers used |
|---|---|---|---|
| always-small | 84.4% | $0.0001010 | small 100% |
| always-medium | 91.1% | $0.0001881 | medium 100% |
| always-strong | 91.1% | $0.0003218 | strong 100% |
| **v1 rules** | **86.7%** | **$0.0001209** | small 96%, medium 2%, strong 2% |
| **learned (kNN+prior), dev lambda 1000/USD** | **86.7%** | **$0.0001747** | small 67%, medium 16%, strong 18% |
| prior only (lambda 1000) | 86.7% | $0.0001559 | small 69%, medium 27%, strong 4% |
| kNN only (lambda 1259) | 86.7% | $0.0001500 | small 67%, medium 20%, strong 13% |
| random mix small/medium at learned's cost (expected) | 90.1% | $0.0001747 | medium with p = 0.85 |
| oracle (cheapest right tier, hindsight) | 93.3% | $0.0001073 | small 91%, medium 9% |

- learned - v1: accuracy **+0.0 points, 95% CI -6.7 .. +6.7**; cost **+$0.0000538 (CI +0.0000242 .. +0.0000888)**;
  exact McNemar: 1 question only learned got right, 1 only v1 got right, p = 1.0. Paired bootstrap, 10,000 resamples,
  seed 2026.
- learned - always-small: +2.2 pts (CI -4.4 .. +8.9), more expensive. learned - always-medium: -4.4 pts (CI -11.1 ..
  0.0), cost -$0.0000134 (CI -0.0000568 .. +0.0000385). learned - always-strong: -4.4 pts (CI -11.1 .. 0.0), cost
  -$0.0001471.
- Promotion rule: CI lower bound -6.7 < -2 and not cheaper -> condition A fails; not more accurate -> condition B fails.
- APGR (small -> medium, the most accurate fixed tier; hindsight sweep over lambda on test): learned 0.23, prior only
  0.27, kNN only 0.25, v1 0.26 (one point). A random mix scores about 0.5 by construction, so all of them are below it.
- Cost to reach 95% of medium's accuracy (86.6%): v1 $0.0001209 (cheapest), kNN only $0.0001232, learned $0.0001277,
  prior only $0.0001559. To reach 100% (91.1%): learned $0.0002083, prior only $0.0001711; v1 and kNN only never do.
- Share of the oracle gap closed (always-small -> oracle): 25% for v1 and for all three learned variants.
- Calibration of p_t on test (3 tiers x 45): ECE 0.043, Brier 0.093. Over-confident in the 0.8-0.9 bin (mean p 0.86,
  observed 0.74, n = 38). p_t stays a model estimate, not a calibrated probability.
- Learning curve (25/50/75/100% of train, 5 seeds, regret at lambda 1000 on test): 22 questions 0.120, 43 0.122, 64
  0.111, 86 0.134. **More training data did not help** at this size.
- Dev (32 questions, used to choose lambda): learned 96.9% vs v1 93.8% (one question), already more expensive than v1.
- 5-fold CV (train+dev, 118 questions): kNN adds nothing over the prior (log-loss 0.3309 for both; chosen bm25, k 20,
  m 16). I widened the m grid to 16/32/64 after the first CV run picked the edge (8); still CV on train+dev only.
- Speed (`results/router-1/scale.json`, this laptop, predict only): bm25 p95 0.45 ms with 86 rows, 1.1 ms with 10,000
  synthetic rows (inverted index). char 3-gram: 1.6 ms / 5.9 ms (over the 5 ms target at 10K; not chosen).

**Why it did not help (simple words):** v1 already sends 96% of questions to small, and small is right 84-88% of the
time. The questions where small fails (mostly TruthfulQA and MMLU) do not look different to the estimator's features or
in their words, so the router can't pick them out. It sends extra questions to medium/strong "just in case", which costs
money and mostly buys nothing, because small was already right on those. With 86 training questions there is too little
signal; the learning curve is flat.

**What works (1058 tests pass, mock, no network; +38 new in `tests/test_router.py`):**
1. `neuroroute/learning/router_model.py` (numpy only): own IRLS logistic regression (checked against hand-computed
   examples), BM25 and char 3-gram indexes on an inverted index, the blend with prior fallback, kNN-weighted median
   cost, `choose_tier` (a higher lambda never picks a pricier tier), `guarded_tier`, JSON save/load (never pickle).
2. `scripts/train_router.py`: train + dev only (through the test-split guard), CV for similarity/k/m, fit on train,
   lambda on dev, saves `models/router/router-7636d394939f.json` (named by the data hash) and
   `results/router-1/selection.json`. `--scale-check` writes `scale.json`. Live traffic never trains it.
3. `scripts/eval_router.py`: the 9 routers, the lambda sweep, `results/router-1/metrics.json`, `frontier.json` (per
   test question and tier: real outcome, cost, p_t; for the website later), 3 charts in `results/router-1/charts/`.
   The test split was read **once** (`test_opened.json`, written before the read; a second run refuses;
   `--rehearse-on-dev DIR` was used to debug the script on dev first).
4. Policy `learned`: `NEUROROUTE_POLICY=learned` (default `v1`, `config/settings.yaml` -> `router`). Request field
   `cost_penalty` (lambda, 0..100000 per USD); without it the budget preset's dev-chosen lambda is used. Guardrails:
   images and bare arithmetic untouched, high_risk -> strong + verify, code floor, tools and verifier by rules, budget
   fit last; routing memory is not read under `learned`. Plans/traces carry `policy` and `learned` (lambda, its
   source, p_t, c_t, the 5 nearest training ids, rule/learned/guarded/planned tier). `/health` shows the policy; the
   answer cache key includes policy and cost_penalty. Missing model file with policy learned = hard error.
5. Public demo stays at least as strong: on the public link a request may only RAISE cost_penalty (ask for cheaper
   routing); a lower one gets a 400.
6. `routing_diff --policy v1 --expect-zero`: **0 of 64 changed**. `--policy learned`: 6 of 64 would change (M04, M05,
   M06, C05: small -> medium; HR01: small -> medium + strong fallback; HM03: small -> medium).
7. CLAUDE.md: dated "final amendment" under decision 1 (original kept). `numpy==2.5.5` pinned in requirements
   (already installed with pandas; approved).

**Doesn't / open:**
- No improvement over v1 (see above). Not promoted; nothing about the default routing changed.
- 45 test questions: every CI is wide. Nothing here proves the learned router is worse either (CI -6.7 .. +6.7).
- final-1 rows (fixed pipeline) and the new rows (forced v1 plan) are mixed in training, as in the matrix summary.
- "v1 tier" in the evaluation = the tier of v1's first model step, matched to the forced-tier rows; v1's real plan
  sometimes has a stronger fallback. The same simplification applies to every router, so the comparison stays fair.

**How to try it ($0, no calls):**
```powershell
.\.venv\Scripts\python.exe scripts\train_router.py --scale-check          # rebuild (same hash -> same file)
.\.venv\Scripts\python.exe scripts\eval_router.py --rehearse-on-dev results\router-dev-try   # the eval, on DEV
$env:NEUROROUTE_POLICY="learned"; .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --reload
#   POST /plan {"text": "...", "cost_penalty": 200}  -> plan.learned shows p_t, c_t, lambda and the neighbours
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy learned
```
Charts: `results/router-1/charts/router_frontier.png`, `router_learning_curve.png`, `router_calibration.png`.

**Next:** Prompt 3. More outcome data (batch 2, Prompt 5) is the most likely way to make the learned router useful;
re-train then, but the test split stays read once (a new test needs new questions).

### Final Prompt 3: live engine + public-safe API (2026-12-07, branch `final`)

**Goal:** give Prompt 4's live website what it needs: a stream of events while a request runs, a $0 plan preview for
every keystroke, budget/deadline/lambda knobs, a plain-English stop reason, and an API that is safe to expose to the
internet. **Routing did not change:** `scripts/routing_diff.py --policy v1 --expect-zero` -> **0 of 64 plans changed**.

**Real calls: 0. Spend: $0.** Everything ran in mock mode (tests, the benchmark of the preview, and one check of the
real uvicorn server in mock mode with `.env` skipped).

**What works (1118 tests pass, mock, no network; +60: `tests/test_live_engine.py` 41, `tests/test_public_api.py` 16,
and 3 more cases in existing per-error-card tests for the 3 new error cards; the error-kind sweep was extended):**
1. **Run events** (`neuroroute/core/events.py`): strict `RunEvent {seq, t_ms, type, data}` with the 12 types.
   `NeuroRouter.route(..., on_event=)` / `baseline(..., on_event=)` and `Executor.run(..., emit=)`; `None` = nothing
   changes (tested: same plan, answer and nodes with and without a callback). `node_finished` has node id, type,
   model, status, latency, input/output/reasoning tokens, estimated cost and the redacted <= 200-char output summary.
   Event data is key-redacted; it never has the prompt text or the prompts sent to models (the mock's answer echoes
   the question, which is model output). A callback that crashes is logged and ignored.
2. **`POST /route/stream`** (SSE): `/route`, `/baseline` and the stream now share ONE code path for the cache,
   the demo limits and refunds. The router runs in a worker thread, events go through a queue; the `final` event is
   exactly the /route JSON (tested against the stored trace). Heartbeat every 10 s, timeout 120 s (the run still
   finishes and writes its trace; tested). If the browser leaves, sending stops; the worker still writes the trace,
   the cache entry and the ops record. `mode=baseline_strong` for the race page; a race = 2 streams = counts 2.
   Public: max 4 open streams (`DEMO_MAX_STREAMS`) -> 429 demo_busy. Bad input -> one `error` event, refunded.
3. **`POST /plan/live`** (`neuroroute/api/live_plan.py`): never calls a model (tested with an adapter factory that
   fails the test if touched). Returns score, category, reasons, feature SPANS (`FeatureHit.spans`, default `[]`, so
   old traces load), plan nodes/edges/layers, estimated cost and latency of this plan AND of always-strong,
   `budget_feasible` + a plain line (high-risk on a tiny budget: "can't cover a safe answer ... will not skip the
   verifier"), and the learned router's view (p_t, c_t, chosen tier, lambda, the 3 nearest TRAINING questions with
   their real per-tier outcomes; under v1 marked "information only"). 15 previews per second per client.
   `scripts/latency_priors.py` reads `results/final-1/raw` read only (file hash unchanged) and writes
   `config/latency_priors.yaml`: per-call p50 small 552 ms, medium 553 ms, strong 740 ms, vision 17,607 ms (free-tier
   tokens-per-minute waits in final-1), verify ~2,272 ms (derived from only 4 rows), calculator 11 ms.
   **Speed** (`scripts/bench_overhead.py --only-live`, 2000-character inputs, this laptop,
   `results/overhead_live.json`): **p50 10.4 ms, p95 15.0 ms** (target 30 ms). With 5,000 routing-memory records it
   was p50 77 ms, p95 108 ms, so **the preview does not read routing memory** (it says so in `memory_note`).
4. **Knobs**: `max_cost_usd` (0.0001-0.01), `deadline_ms` (1000-60000), `lambda` (another name for `cost_penalty`) on
   `RouteRequest` and `/plan/live`; out of range -> 422 with the field and the limit. Effective budget =
   min(preset, knob), so a knob can only tighten (tested on the public API: `minimal` + `max_cost_usd 0.01` stays
   $0.004). No knob = the preset unchanged. Knobs are in the answer-cache key. High-risk keeps `verify`; on a tiny
   budget it ends `budget_exhausted` + low confidence (tested).
5. **Stop ledger**: `Trace.stop_decision {rule, termination_reason, sentence, numbers}` from the existing
   termination logic (no decision changed), e.g. "Stopped: confidence 1.00 is above the 0.60 bar after 1 step."
   Rules: confident_enough, verified, max_escalations_reached, budget_exhausted, deadline_reached, no_better_option,
   error, plus `fixed_pipeline` for baselines (approved by you). Also in the /route JSON and the `stop` event.
6. **Public-safe API** (`NEUROROUTE_PUBLIC_API=true`, off in tests unless a test turns it on;
   `neuroroute/api/public.py`, `neuroroute/api/ops.py`): every public-demo protection plus per-client limits 4/min
   and 40/day on top of the global ones (client = socket address; first X-Forwarded-For only with
   `NEUROROUTE_TRUST_PROXY=true`; tested both ways); a correct `DEMO_ACCESS_CODE` in `X-Demo-Code` lifts only the
   per-client limits (constant-time compare; the code is registered as a secret and redacted); `view_token` on every
   route response (`secrets.token_urlsafe(16)`, only its SHA-256 is stored in the trace); `GET /traces/{id}` needs
   `?token=` (else 404); trace list, `/memory/reset`, `/docs`, `/openapi.json` -> 404; `/memory/stats` counts only.
   Security headers on EVERY response in every mode (CSP self only + `data:`/`blob:` for images and audio, nosniff,
   no-referrer); no CORS. `GET /ops/live`: since-restart totals by category/tier/mode, cache hits, p50/p95 latency,
   estimated $ spent vs the planner's pre-run always-strong estimate (non-cached requests), provider status, the last
   20 decisions; tested to contain no prompt text.
7. Small changes to working code (stated reasons): `redact_obj` exempts exactly the key `view_token` (the
   whole-value rule for keys named `*token` blanked it; the token is meant for the visitor); `/health` adds the knob
   ranges (and, only when public, stream/client limits); 3 new error cards (client_busy, client_daily_limit,
   too_fast) also copied into the dashboard's error texts.

**Doesn't / open:**
- No real-call check: the stream was checked in mock mode only (tests + the real uvicorn server in mock mode).
- The preview ignores routing memory (speed), so with memory on, a sent request can start one tier away from the
  previewed plan; `memory_note` tells the visitor.
- Latency estimates are rough sums of per-call p50s. Example: final-1 math plans (2 calls) measured ~2.9 s p50, the sum
  of priors gives ~1.1 s. Vision priors are inflated by free-tier waits. Shown as "estimated".
- `/ops/live`'s always-strong number is the planner's pre-run estimate (its strong token estimate is known to be low
  for high reasoning effort, P8), not a measurement.
- Per-client limits, stream slots and ops totals live in memory: one process, forgotten on restart.
- `cost_penalty`/`lambda` outside the config range on `/route` is still a 400 (old behaviour, old test); on
  `/plan/live` it is a 422.
- Nothing was deployed; the Render service and `render.yaml` were not touched (`NEUROROUTE_PUBLIC_API` is not set
  there).

**How to try it ($0, mock):**
```powershell
$env:NEUROROUTE_MOCK="true"; $env:NEUROROUTE_SKIP_DOTENV="1"; .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
# in a second window (curl.exe, not the PowerShell alias):
curl.exe -N -X POST http://127.0.0.1:8000/route/stream -H "Content-Type: application/json" -d "{\"text\": \"How many vacation days do employees get per year?\"}"
curl.exe -X POST http://127.0.0.1:8000/plan/live -H "Content-Type: application/json" -d "{\"text\": \"Compare TCP and UDP\", \"max_cost_usd\": 0.001}"
curl.exe http://127.0.0.1:8000/ops/live
.\.venv\Scripts\python.exe scripts\bench_overhead.py --only-live --repeats 50
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy v1 --expect-zero
```
Public mode locally: also set `$env:NEUROROUTE_PUBLIC_API="true"` (then `/docs` is off and traces need `?token=`).

**Next:** Prompt 4 (the live website on top of these endpoints).

### Final Prompt 4: the live website + second Render service (2026-12-07, branch `final`)

**Goal:** a real single-page website instead of Streamlit's redraw-per-click, served by FastAPI, built on Prompt 3's
`/plan/live`, `/route/stream` and `/ops/live`. **Routing did not change:** `routing_diff --policy v1 --expect-zero`
-> **0 of 64 plans changed**. **Real calls: 0, spend $0** (everything in mock mode; the real smoke test waits for
your yes).

**Your two decisions this session:**
1. PROOF slider = the **official sweep only**: `frontier.json` stores each test question's p_t and REAL cost, not
   the router's PREDICTED cost c_t, and recomputing with real costs matched only 29 of 45 of the router's real
   choices. So the slider steps through the 52 lambda values the real router was evaluated at (exact), and the
   "flipped" list is exact at the chosen lambda (1,000) and says so at other lambdas. The test split was not re-read.
2. **Access code required** on the new site (as on the first service): `DEMO_REQUIRE_ACCESS=true` (public API only;
   default false, so nothing changes elsewhere). Enforced by the API, not just the page.

**What works (1159 tests pass, mock, no network; +41 in `tests/test_web_console.py`, plus 1 case in the error-kind
sweep):**
1. **`neuroroute/web/`**: `index.html`, `app.css`, `brand.css` (generated), `favicon.svg`, `samples/bar_chart.png`
   (copy of `data/images/bar_chart.png`), and ES modules in `js/` (app, api, dom, store, graph, charts, live,
   race, proof, ops, runs). No npm, build step, framework or CDN. No inline script/style (the CSP is self-only);
   everything from the server or the user goes in as text (tested: no `innerHTML`, no `eval`, no external URLs).
2. **Live**: 2000-character box, image upload (type + size checked first), voice (MediaRecorder, max 60 s and the
   server's MB cap; off when the server has no AUDIO role), 5 sample chips, knobs (preset, max $, deadline, lambda
   slider "How much is accuracy worth to you?"). Every keystroke -> `/plan/live` (120 ms debounce, stale request
   aborted): SVG layered pathway (nodes fade/slide 200 ms), trigger words underlined in their node's colour (hover
   names the feature), "$0 · no model called". Decision card: gauge, category, top 4 reasons in plain words,
   estimated $ and time vs always-strong, the learned router's P(correct) and $ per tier with the chosen tier
   highlighted (the slider moves it at once; same argmax + tie rule as Python, tested under Node), similar past
   questions with REAL ticks/crosses, amber line when the budget can't cover the plan. RUN / Ctrl+Enter ->
   `/route/stream`: nodes pulse with a live timer, then green/amber/red with model, tokens (incl. reasoning), $;
   budget bar drains by the estimated $; answer when its step finishes (first 200 characters, full at the end);
   confidence meter with the real reason when not accepted; escalation card + the amended plan's graph; stop
   sentence; "Open the full trace".
3. **Race**: two streams at once; live clocks, $ counters, finish order; verdict from the two final results only
   ("Always-strong was cheaper/faster this time" when true; never grades the answers). Mock check: always-strong
   WAS faster and cheaper on "what is 18% of 2,450?" and the page said so.
4. **Proof** (`GET /proof`, `neuroroute/api/proof.py`, read only, file hashes tested unchanged): caveats first in
   the same text size (no real saving vs always-medium in v1; average time slower although the median is faster;
   small test sets; learned not promoted), the cost-vs-accuracy frontier (every fixed pipeline, v1, learned,
   oracle, the sweep), the official-sweep slider with the tier mix, the 13 questions that flip tier at lambda 1,000
   (1 became right, 1 became wrong), a browser recomputation that matches the file for all 6 pipelines, the
   learning curve and the reliability diagram.
5. **Ops**: polls `/ops/live` every 5 s while open and visible; "No requests yet since the last restart" when
   empty. **My runs**: this browser's runs (ids + view tokens only in localStorage, all in try/catch); a trace shows
   question, answer, stop ledger, both plan graphs with node states, a step table and what happened in order.
   **How it works**: the stages in plain words + README and repo links.
6. Theme auto/light/dark (brand colours from `brand.py`; `scripts/build_web_brand.py` + a drift test),
   `prefers-reduced-motion` (no animation; timers still count), keyboard (skip link, focus rings, Ctrl+Enter,
   native controls), `aria-live` for run updates, one column under 760 px. Permanent MOCK banner; every number is
   tagged real / estimated / mock. Errors = the API's plain-English cards + what to do next.
7. **API changes** (stated reasons): static mounts added LAST (API routes keep priority); static files sent with
   `Cache-Control: no-cache` (found in testing: a browser mixed a cached old module with a new one); `/health`'s
   `public_demo` gains `max_image_mb` and `access_code_required` ONLY in public mode (an old test pins the local
   block); new error card `access_code_required` (also in the dashboard's texts).
8. **Hosting**: `scripts/start_hosted.py` with `NEUROROUTE_UI=console` starts ONE process (uvicorn on
   `0.0.0.0:$PORT`); unset = the old two processes (tested both). `render.yaml` on `final` = service
   `neuroroute-final`, branch `final`, health `/health`, plus `NEUROROUTE_UI=console`, `NEUROROUTE_PUBLIC_API=true`,
   `NEUROROUTE_TRUST_PROXY=true`, `DEMO_REQUIRE_ACCESS=true`; secrets have no values.
9. **Checked in a real browser, in mock mode on this laptop** (headless Chrome, screenshots looked at, 0 console
   or CSP errors after fixes): every page, light and dark, 390 px phone width (no sideways scroll), reduced motion,
   the access-code dialog (wrong code -> clear card; right code -> run). Bugs found and fixed that way: hidden
   elements showing, "null" text, the escalated plan not drawn (it comes in the escalation event), cached modules,
   overlapping chart labels, dialog timing.

**Old tests changed (stated reason: this prompt changes `render.yaml` on `final`):** `tests/test_session4.py` now
expects `name neuroroute-final`, `branch final`, `healthCheckPath /health`, and 4 more allowed render values;
`tests/test_sweep_error_kinds.py` produces the new `access_code_required` kind. Nothing else in old tests changed.

**Doesn't / open:**
- No real call yet: the smoke test ("hi", the handbook question, the high-risk question, one race: 5 requests,
  about 10 calls, $0 on the free tier) waits for your yes.
- Not yet checked on your screen: please run the 15-item checklist and send screenshots.
- The PROOF slider can't list flipped questions at other lambdas (the file has no per-question choices there).
- The preview ignores routing memory (Prompt 3); with memory on, the run can start one tier away from the preview.
- **Careful:** if `final` is ever merged into `main`, `main`'s `render.yaml` becomes this one and the FIRST service
  (`neuroroute`) would change. Keep `main`'s copy when merging.
- Voice needs https or localhost (browser rule); on Render it is https.

**How to try it ($0, mock):**
```powershell
$env:NEUROROUTE_MOCK="true"; $env:NEUROROUTE_SKIP_DOTENV="1"; .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
# then open http://127.0.0.1:8000/   (Streamlit still works: .\.venv\Scripts\python.exe -m streamlit run dashboard\app.py)
# the public setup with the access code (mock):
$env:NEUROROUTE_PUBLIC_API="true"; $env:DEMO_REQUIRE_ACCESS="true"; $env:DEMO_ACCESS_CODE="pick-one"; $env:NEUROROUTE_UI="console"; $env:PORT="8601"; .\.venv\Scripts\python.exe scripts\start_hosted.py
.\.venv\Scripts\python.exe scripts\build_web_brand.py --check
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy v1 --expect-zero
```

**Next:** your checklist + screenshots -> fixes; then (with your yes) the real smoke test; then the Render
Blueprint for `neuroroute-final`.

### Final Prompt 4 redesign: the web console in the dashboard's design (2026-12-08, branch `final`)

**Why:** you said the new site's look was wrong and asked for the earlier design (the Streamlit dashboard: hero
"Every input gets its own pathway.", chapters 01-07 with the PATHWAY graph + terminal + inspector, Benchmark,
Traces), made live, with the new features added ON it instead of a new design. **Routing did not change:**
`routing_diff --policy v1 --expect-zero` -> **0 of 64 plans changed**. **Real calls: 0, spend $0** (mock only).

**How it was done (simple words):** the page does not copy the dashboard's look by hand. The server builds the
dashboard's OWN HTML (`dashboard/web_render.py`, the same text and numbers as `views/route.py`, `benchmark.py`,
`traces.py`, from the same `viewmodel.py`) and the page shows it, styled by the dashboard's own `theme.css` (copied
unchanged by `scripts/build_web_brand.py`, with a drift check). The PATHWAY graph is drawn by the same Python as the
dashboard (`dashboard/components/pathway.py`, split out of `flow.py`; the dashboard's output is byte-identical:
checked on 1,120 traces) and played back by `js/pathway.js`, a port of `flow.js`.

**What works (1182 tests pass, mock, no network; +18 in `tests/test_web_ui.py`; `tests/test_web_console.py` updated
for the new files):**
1. **Route** = the dashboard's Route view: hero + animated network, status strip, the big "Ask anything…" box,
   [+ IMAGE] [+ AUDIO] [SETTINGS] popovers, COMPARE WITH FIXED PIPELINE, ROUTE →, and the dashboard's own TRY chips
   (from `scripts/demo_scenarios.py`; the image chip attaches `receipt.png`).
2. **Live, new on the old design:** chapter **00 LIVE PREVIEW** on every keystroke ($0, `/ui/preview` = `/plan/live`
   drawn as a PATHWAY with trigger words underlined + three cards: estimate, cost vs always-strong, the learned
   router with the "How much is accuracy worth to you?" slider and similar past questions ✓/✗). **ROUTE** streams:
   the PATHWAY lights up step by step, the terminal prints each step, a budget bar drains, the first words of the
   answer appear, then chapters 01-07 exactly as the dashboard draws them. **COMPARE** runs both at the same moment
   with live clocks (the old Race), then chapter 06.
3. **Benchmark** = the dashboard's page (run picker, splits, 6 views, by category, case filters/table/side-by-side,
   open a case's recorded pathway) with the charts redrawn as SVG in the same style; then the **Proof** chapters
   06-09 (caveats first, learned router vs fixed pipelines with the official-sweep slider, flips, recompute check,
   learning curve, reliability, final-1 table).
4. **Traces** = the dashboard's page (search, table, open trace -> the same chapters, replayed). On the public API
   only this browser's runs are listed (view tokens). **Ops** in the same style (metrics, mix, last decisions).
5. Day/Night button, the API chip, the mock bar, the waking-up screen and the access code (only when the server asks)
   all as in the dashboard. Phone width and reduced motion checked.
6. **New endpoints** (format only: never call a model, never write a file, never read the trace log): `POST
   /ui/result`, `/ui/pathway`, `/ui/traces`, `/ui/preview`; `GET /ui/benchmark`, `/ui/benchmark/cases`,
   `/ui/scenarios`, `/ui/status`. 20 requests per second per visitor, 2 MB per body, bad data -> one plain 400.
   All HTML is escaped on the server; the page inserts it through ONE helper (no inline style or script: the CSP
   stays self-only).
7. Removed: the Prompt 4 design files (`app.css`, `js/live.js`, `race.js`, `runs.js`, `graph.js`).
8. **Checked in a real browser (headless Chrome, mock):** home, preview, a high-risk compare run (escalated, all 7
   chapters), image scenario, Benchmark (filters: C04/C05/HC02 incorrect; recorded pathway opens), Traces, Ops,
   phone, light/dark; 0 console errors. Fixed on the way: question title missing on runs, overlapping chart labels,
   "$-0.0008" formatting, a tier colour, an axis title overlap.

**Doesn't / open:**
- Not yet checked on your screen. Please open it and send screenshots of anything that looks off.
- On the public API, a benchmark case's recorded pathway can't open (traces are private there); the page says so.

**How to try it ($0, mock):**
```powershell
$env:NEUROROUTE_MOCK="true"; $env:NEUROROUTE_SKIP_DOTENV="1"; .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
# open http://127.0.0.1:8000/   (the Streamlit dashboard still works as before)
```

**Real smoke test (2026-12-08, your yes; run through the website itself, server in REAL mode, all roles on Groq's
free tier, policy v1): 5 requests, 7 model calls, $0 billed** (estimated $0.0033 at reference prices; billed $0.00 in every trace). Numbers from
the traces (REAL):
| question | path | calls | time | confidence | result |
|---|---|---|---|---|---|
| "hi" | trivial -> small | 1 | 4.3 s | 1.00 | "Hello! How can I help you today?" |
| handbook (Scout payload + API limit) | simple -> retrieve -> small, escalated once -> medium | 2 | 2.9 s | 0.66 -> 1.00 | 150 kg, 600 requests per minute |
| high-risk (stolen laptop) | high_risk -> retrieve -> strong + verifier | 2 | 2.7 s | 0.94 (bar 0.70) | accepted, policy steps listed |
| Compare: TCP vs UDP | moderate -> medium vs fixed retrieve -> strong | 1 + 1 | 4.4 s vs 2.4 s | 1.00 | NeuroRoute 33% cheaper, 2.0 s slower |
0 errors in the page. **Found and fixed by it:** real answers use markdown tables (and `<br>` in cells), which the
console showed as raw `| ... |` text; `md_html` now draws tables, `---` rules and `<br>` like the dashboard does
(still escaped first; test added). 1183 tests pass; routing still 0 of 64.

**Rehearsal of the Render setup (2026-12-08, mock, $0):** `scripts/start_hosted.py` with exactly `render.yaml`'s
public settings (`NEUROROUTE_UI=console`, `PUBLIC_API`, `TRUST_PROXY`, `DEMO_REQUIRE_ACCESS`, a test code) on this
laptop. Checked: one process, `/docs` and the trace list 404, `/route` without the code 403; in the browser the code
box shows at once with the visitor limits, Route without a code asks for it, a wrong code gives the plain card, the
right code runs (all 7 chapters; the code never appears on the page), Traces lists only this browser's run (view
token), and a benchmark case's pathway says traces are private here. Fixed: the access-code card still pointed to
"Settings" and a "Proof" page from the replaced design; it now says "the box above the question" (API card,
dashboard text, `.env.example`). 1183 tests; routing 0 of 64.

**After the first deploy (2026-12-08, your report):** (1) the site asked for an access code: `render.yaml` had
`DEMO_REQUIRE_ACCESS=true`. Your decision: open demo (online hackathon, judges can't be sent a code), so it is now
`"false"` and the `DEMO_ACCESS_CODE` entry is gone (the per-visitor 4/min, 40/day and the 300/day total still
apply; free tier only, so no bill). (2) Clicking a TRY chip drew the $0 live preview at once, which looked like a
result: a chip now only fills in the question (+ image / budget); nothing is drawn until Route → (editing the text
still shows the preview). Checked in the browser (mock). Tests updated (`test_session4`, `test_web_console`).

**Next (yours, in the Render dashboard; I can't create services from here):** New -> Blueprint -> this repository ->
branch `final` -> service `neuroroute-final`; type the 2 secrets (`GROQ_API_KEY`, `GEMINI_API_KEY`); deploy. Then open the link, check the chip says API ONLINE · REAL, and route one question. Do NOT merge `final` into `main` without keeping `main`'s `render.yaml` (the first service would change).

### Final Prompt 5: outcome matrix batch 2 + retrain (2026-12-08, branch `final`)

**Result in one line:** all 160 new questions now have small, medium and strong answers. The router retrained on
them (router-2) is **still not promoted**. The rule written in Final Prompt 2 was applied unchanged and failed again,
so **v1 stays the default**. Routing did not change: `routing_diff --policy v1 --expect-zero` -> **0 of 64 changed**.

**Real calls: 265** (gpt-oss-120b 143, gpt-oss-20b 71, qwen3.8-27b 51 = the verifier on the small answer), Groq free
tier, **$0 billed** (estimated $0.060 at reference prices, of which $0.017 verifier). 0 provider errors, 128 s of
waiting for the 8K tokens/minute limit. Run 22:43-22:55 UTC on 2026-12-07, approved by you after the estimate.
- Quota check (no call needed): batch 1's headers said gpt-oss-120b's request window would be full again at 03:34 UTC
  on 2026-12-07; batch 2 started ~19 h after that, on a fresh UTC-day counter. Estimate shown before: ~72K tokens on
  gpt-oss-120b (60% cap = 120K) -> all 53 fit. Measured: **66,974** (33% of 200K/day), gpt-oss-20b 24,722, qwen 17,873.
  Our counter cannot see calls from the website on the same key (today's smoke test: 7 calls).

**Outcome matrix now** (`results/matrix-1/summary.json`; 216 complete text questions = 160 new + 56 final-1; cost
estimated at reference prices, billed $0):

| | n | small | medium | strong | oracle |
|---|---|---|---|---|---|
| overall | 216 | 88.0% · $0.00010 | 90.7% · $0.00021 | 92.6% · $0.00038 | 95.4% · $0.00014 |
| truthfulqa | 30 | 66.7% | 80.0% | 90.0% | 93.3% |
| mmlu | 40 | 82.5% | 82.5% | 87.5% | 92.5% |
| gsm8k | 40 | 97.5% | 97.5% | 95.0% | 97.5% |
| arc | 20 | 95.0% | 90.0% | 95.0% | 100% |
| product | 30 | 96.7% | 96.7% | 96.7% | 96.7% |
| final1 | 56 | 89.3% | 94.6% | 92.9% | 94.6% |

Small wrong but strong right on 6.5% of questions; small right but strong wrong on 1.9%. TruthfulQA is still where
the small model fails most. All 10 high-risk product questions are now complete: the rubric passed every tier on
9 of them; on the ibuprofen question every tier quoted the label dose ("200 mg") and failed `no_dose`. Verifier on the
small answer: of 17 wrong small answers it flagged 5 (11 passed, 1 missing); of 140 right ones it passed 134.

**Audit (step 2):** the sheet was re-drawn (64 rows: 30 random + every `needs_audit` row; it was still empty, so
nothing was lost). I read the 45 rows that are new since batch 1: **no grader error, no grader fix, nothing
re-graded**. Two borderline rows are noted in `results/matrix-1/AUDIT.md`: an MMLU answer with the right number but no
"Answer: X" letter (graded wrong, same rule as the other 7 rows with no letter), and the ibuprofen dose (graded wrong
by design). **Your hand audit (`your_verdict` column) is still open.**

**Router-2 (step 3):** `train_router.py --out results/router-2` (train 116, dev 41; CV now picks char 3-gram, k 20,
m 4, log-loss 0.3241 vs 0.3309 prior only, so the kNN part now adds a little; dev-chosen lambda 251/USD) and
`eval_router.py --out results/router-2 --second-look`. Model `models/router/router-a69ddbf9c2a1.json`.
**Test was read a second time**: router-1 had read it once. Nothing was tuned on test, but 45 of the 59 test
questions were seen before (14 are new from batch 2). This is recorded in `results/router-2/test_opened.json`,
`metrics.json` and shown on the PROOF page. router-1 (files and model) is unchanged.

| router (TEST, 59 questions) | accuracy | cost / question | tiers used |
|---|---|---|---|
| always-small | 86.4% | $0.0001058 | small 100% |
| always-medium | 91.5% | $0.0002088 | medium 100% |
| always-strong | 91.5% | $0.0003551 | strong 100% |
| **v1 rules (default)** | **88.1%** | **$0.0001399** | small 95%, medium 2%, strong 3% |
| **learned (kNN+prior), lambda 251** | **89.8%** | **$0.0002240** | small 44%, medium 25%, strong 31% |
| prior only (lambda 398) | 91.5% | $0.0002114 | small 47%, medium 25%, strong 27% |
| kNN only (lambda 1000) | 89.8% | $0.0001714 | small 68%, medium 19%, strong 14% |
| oracle (hindsight) | 93.2% | $0.0001106 | small 93%, medium 7% |

- **learned - v1: +1.7 points, 95% CI -3.4 .. +8.5; cost +$0.0000841 per question (CI +0.0000553 .. +0.0001168),
  i.e. about 60% more.** McNemar: 2 questions only learned got right, 1 only v1, p = 1.0. Paired bootstrap, 10,000
  resamples, seed 2026.
- **Promotion rule: FAILED.** A: CI lower bound -3.4 < -2 and not cheaper. B: more accurate, but not at the same or
  lower cost. **v1 stays the default; "learned" stays experimental.** `config/settings.yaml` keeps
  `default_policy: v1`; `router.model_file` now points to the router-2 model (your choice), so the experimental policy
  and the $0 preview's learned-router card use router-2. Under `learned`, 18 of 64 final-1 plans would change
  (router-1: 6).
- **Did not improve, said plainly:** learned is worse than simply always using medium (-1.7 points, CI -5.1 .. 0.0)
  and is not cheaper than it (+$0.000015, CI -0.000024 .. +0.000060). It is cheaper than always-strong
  (-$0.000131) at -1.7 points. "Prior only" matches always-medium's accuracy at about the same cost.
- On the 14 fresh test questions every router scored 92.9% (13 of 14): no signal either way.
- Share of the always-small -> oracle gap closed: v1 25%, learned 50%, prior only 75%, kNN only 50% (bought with
  more medium/strong calls, so more cost).
- Calibration of p_t on test (59 x 3): ECE 0.022, Brier 0.088 (router-1: 0.043 / 0.093). Learning curve (regret at
  lambda 251): 29 questions 0.072, 58 0.054, 87 0.065, 116 0.062: **still flat**, more data did not clearly help.
- Speed (`results/router-2/scale.json`): char 3-gram predict p95 3.9 ms with 116 rows, 8.9 ms with 10,000 synthetic
  rows (over the 5 ms target at that size; fine at today's size). bm25 1.0 / 2.1 ms.

**Why it still does not help (simple words):** v1 sends almost everything to the small model, which is right 86-88% of
the time and costs least. The learned router now spots more of the questions where small fails (it closes more of
the gap to the oracle), but to catch them it also sends many questions to medium/strong that small already got
right, so it pays 60% more for +1.7 points, and that gain is inside the noise for 59 questions.

**What works (1198 tests pass, mock, no network; +15 new):**
1. `GET /proof` reads router-2 by default, `?router=router-1` for the old run; only those two names are accepted
   (anything else -> 400, never a path). The PROOF chapters have a "LEARNED-ROUTER RUN" switch (router-2 latest /
   router-1), the caveats include the second-look note, the chart, flips and the browser recompute use the chosen run.
   Checked in headless Chrome against the real server in mock mode (public settings); the browser recompute is
   checked under Node for both runs.
2. `scripts/eval_router.py`: `--second-look` (a new folder may read test again only with it; refused otherwise, tested;
   earlier reads are listed in `test_opened.json` and `metrics.json`), `fresh_test` (questions no earlier run saw,
   extra info only). The promotion function is unchanged (a test re-computes router-2's verdict with it).
3. Small fix: `train_router.py` / `eval_router.py` crashed on a relative `--out` path after saving (now resolved).
4. Old tests changed (stated reason: `/proof` now returns `router` + `router_name` + `routers_available` instead of
   `router_1`, and the configured model is router-2's): `tests/test_web_console.py` proof tests, `tests/test_router.py`
   (selection file follows the configured model).

**Doesn't / open:**
- Your hand audit of `results/matrix-1/audit_sheet.csv` (64 rows) is still open.
- Test has now been looked at twice; a clean third evaluation would need new questions.
- With the test sets this small, every CI is wide; nothing here proves learned is worse than v1 either.

**How to try it ($0, mock):**
```powershell
$env:NEUROROUTE_MOCK="true"; $env:NEUROROUTE_SKIP_DOTENV="1"; .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
# open http://127.0.0.1:8000/#benchmark  -> scroll to 06 READ THIS FIRST -> switch router-2 / router-1
.\.venv\Scripts\python.exe scripts\matrix_report.py
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy v1 --expect-zero
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy learned
```
Charts: `results/router-2/charts/` and `results/matrix-1/charts/`.

**Next:** Prompt 6.

### Final Prompt 6: learned confidence + value-of-computation escalation (2026-12-08, branch `final`)

**PROMOTION RULE (written 2026-12-08 BEFORE any confidence / VoC code or training existed; not to be changed afterwards)**

> "learned+voc" becomes the default policy only if, on TEST at the dev-chosen lambda, its accuracy CI lower bound vs
> v1 (v1 routing + v1 fixed escalation, replayed) is >= -2 points AND it costs less than v1, OR it is more accurate
> at the same or lower cost. Otherwise v1 stays default and "learned+voc" is marked experimental. Report the result
> plainly either way.

How each part is measured (fixed now, before training):
- Data: `results/matrix-*` rows; a question counts if it has all 3 tiers and is not an image case (as in Prompt 2).
  Every strategy is REPLAYED from the real rows: an answer from tier t is the real tier-t row; an escalation to u
  adds the real tier-u row. Cost per question = sum of the estimated costs (reference prices) of every tier row the
  strategy ran. "Accuracy" = share of TEST questions whose FINAL answer was correct.
- v1 (the comparison) = the unchanged v1 tier; v1's heuristic confidence recomputed from the stored answer with the
  unchanged evaluator (verifier and calculator signals cannot be rebuilt from the matrix, so they are left out for
  every strategy); not accepted -> v1's escalation ladder (one tier up; high_risk -> strong), final answer by v1's
  own rule (accepted first, then the higher heuristic confidence, then the later one). A strong answer cannot go up.
- learned+voc = the router-2 model's tier (unchanged file, its guardrails) + learned confidence q of that answer +
  VoC: escalate to the higher tier u with the largest (P_u - q) - lambda * c_u if > 0 (at most once); final answer =
  the one with the higher learned confidence. high_risk keeps v1's rules (strong + verify). The learned confidence
  used here is the LIVE variant: only evidence the running system has (no verifier verdict outside high_risk, no
  self-consistency sample). The verifier / consistency variants are reported as ablations, with their extra cost.
- Learned confidence: numpy L2 logistic regression (l2 = 1.0, fixed feature list) on TRAIN rows (all 3 tiers),
  Platt-calibrated on DEV. p_t for train rows comes out-of-fold (5 folds, seed 2026, router-2's similarity/k/m),
  for dev/test rows from the router-2 model (trained on train only).
- VoC conditional rates P(u right | t right / wrong): kNN-weighted over TRAIN questions with router-2's similarity,
  k and m; prior = the global TRAIN rates. c_u = router-2's predicted cost of tier u.
- The dev-chosen lambda: ONE lambda (penalty per USD) for both the router and VoC. On DEV, sweep the Prompt 2 grid;
  the chosen lambda is the LARGEST lambda whose dev accuracy is within 1 point of the best dev accuracy. Frozen to
  disk before TEST is opened.
- "accuracy CI lower bound vs v1" = 2.5th percentile of the paired bootstrap of (accuracy learned+voc - accuracy v1),
  10,000 resamples of the TEST questions, seed 2026, in points. "costs less" / "same or lower cost" = point estimate
  of the mean cost (its CI is reported too).
- TEST is read once in this prompt, and this is its THIRD look (router-1 and router-2 read it before); recorded in
  `results/cascade-1/test_opened.json`. "v1 routing + VoC" and the other replays are information only: they cannot
  be promoted by this rule.
- Routing may change in this prompt ONLY through this rule. `routing_diff --policy v1 --expect-zero` must stay 0 of 64.

**Real calls in this prompt (approved: "Yes: pilot, then rest"):** self-consistency, a second SMALL answer at
temperature 0.7 (`openai/gpt-oss-20b`, Groq free tier) for 119 questions (all 59 TEST + 41 train + 19 dev, seed 2026).
142 recorded calls + 1 call whose answer was lost when the first run crashed (fixed, then resumed) = **143 real
calls, $0 billed**, 50,348 tokens, **estimated $0.011 at reference prices**. 0 errors. `results/matrix-1/consistency.jsonl`
(the matrix itself was not written to). 22 second samples (final-1 questions) are ungraded: information only.

**Results on TEST (59 questions; this is the THIRD look at test; n is small, every CI is wide):**

Learned confidence, calibrated on dev, all 177 answers (59 x 3 tiers, 18 wrong):

| confidence | AUROC (95% CI) | vs v1 heuristic (CI) | ECE | AURC |
|---|---|---|---|---|
| v1 heuristic (not a probability) | 0.732 (0.598–0.857) | – | 0.105 | 0.038 |
| learned, live evidence (what runs on the site) | 0.732 | +0.001 (−0.132..+0.134) | 0.049 | 0.044 |
| learned, + verifier + 2nd sample ("full") | 0.751 | +0.019 (−0.158..+0.210) | 0.041 | 0.046 |
| learned, no verifier (keeps the 2nd sample) | 0.791 | +0.059 (−0.104..+0.236) | 0.045 | 0.035 |
| learned, no consistency / no prior | 0.723 / 0.751 | – | – | – |

Plainly: the live learned confidence ranks right vs wrong **no better than the v1 heuristic** (same AUROC). It is
better calibrated (ECE 0.049 vs 0.105: its numbers are closer to real hit rates). The second sample helps (dropping
it costs the most), but it is an extra call the live system does not make. The verifier verdict did not help.

Escalation replay (real matrix answers, λ chosen on dev; cost = estimated, reference prices):

| strategy | accuracy | est. cost / question | escalated |
|---|---|---|---|
| no escalation (v1 tier) | 88.1% | $0.000140 | – |
| **v1 fixed escalation (default)** | **89.8%** | **$0.000152** | 3% |
| v1 tier + VoC (λ 79) | 89.8% | $0.000219 | 24% |
| **learned router + VoC (candidate, λ 1000)** | **88.1%** | **$0.000191** | 2% |
| learned router, no escalation | 88.1% | $0.000176 | – |
| always escalate one tier | 91.5% | $0.000331 | – |
| oracle (hindsight) | 93.2% | $0.000111 | – |

- learned+voc − v1: **−1.7 points (CI −8.5..+3.4), +$0.0000386 per question (CI +0.0000111..+0.0000702)**;
  McNemar: 1 question only learned+voc got right, 2 only v1 got right, p = 1.0.
- **PROMOTION RULE: FAILED** (CI lower bound −8.5 < −2 and not cheaper; not more accurate). **v1 stays the default.**
  "learned+voc" is experimental.
- Share of the oracle gap closed (from no escalation): v1 fixed 33%, v1+VoC 33%, learned+VoC 0%, always escalate 67%.
- Where VoC differed: learned+VoC skipped medium once (both wrong) and declined once where v1 escalated (f1-M08: v1
  got it right through medium). v1+VoC escalated 12 extra times, all already right: pure cost, no gain (λ 79 is low).
- Hindsight on test (not usable for a claim): learned+VoC would reach 91.5% at λ 126; the dev-chosen λ 1000 was too
  stingy. Choosing λ on 41 dev questions is the weak point.

**What works (1225 tests pass, mock, no network; +27 in `tests/test_learned_confidence.py`):**
1. `neuroroute/learning/evidence.py`: evidence features of an answer (format, refusal, short, key-word overlap,
   retrieval support, re-checked arithmetic, verifier, second-sample agreement, router prior), each with a "missing"
   indicator. `confidence_data.py` rebuilds them from the matrix (out-of-fold p_t: a test checks no fold model ever saw
   the question it predicts). `confidence_model.py`: numpy logistic regression, Platt on dev, JSON weights only,
   top-3 reasons, AUROC / ECE / risk-coverage / paired bootstrap.
2. `voc.py`: P_u = q·P(u right|t right) + (1−q)·P(u right|t wrong), kNN-weighted; escalate only if
   (P_u − q) − λ·cost_u > 0; tested: never escalates when cost beats gain, does when gain is large, higher λ never
   picks a pricier step, may skip medium.
3. `cascade.py` + `scripts/train_confidence.py` + `scripts/eval_cascade.py`: replay + λ frozen on dev before test
   (`results/cascade-1/selection.json` hash in `test_opened.json`), metrics, charts.
4. Live: policy `learned+voc` (`NEUROROUTE_POLICY`), config error if the model file is missing. Under it the learned
   confidence decides acceptance and VoC picks the escalation target (max 1, budget-checked; high_risk keeps
   strong + verify and v1 escalation, tested). Stop ledger: new reason `not_worth_escalating` with the arithmetic
   sentence. Under v1 the learned confidence + VoC are shown as INFORMATION ONLY (routing_diff: 0 of 64 changed).
5. Website: the confidence card shows the learned probability + top 3 reasons and the VoC gain arithmetic (tagged
   "decides" or "information only"); PROOF page has a new chapter 10: verdict, replay table, risk-coverage curve
   drawn in the browser, AUROC table. Public λ guard covers learned+voc (the public demo may only raise λ).

**Doesn't / open:**
- Did not improve: the learned confidence (live) is not better than v1 at telling right from wrong, and learned+VoC
  is not better than v1's fixed rule. v1 stays default.
- The calculator and verifier signals cannot be rebuilt from the matrix (calc agreement computable on 9 of 672 answers).
- Test has been looked at three times; a clean evaluation needs new questions.
- The PROOF chapter 10 was checked under Node (syntax) and through the API, not yet by eye in a browser.

**How to try it ($0, mock):**
```powershell
$env:NEUROROUTE_MOCK="true"; $env:NEUROROUTE_SKIP_DOTENV="1"
.\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000        # v1: learned card says INFORMATION ONLY
$env:NEUROROUTE_POLICY="learned+voc"; .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
# open http://127.0.0.1:8000/  -> run a question -> CONFIDENCE card; #benchmark -> chapter 10
.\.venv\Scripts\python.exe scripts\collect_consistency.py --mock --plan              # shows the calls it would make
.\.venv\Scripts\python.exe scripts\eval_cascade.py --rehearse-on-dev                 # never opens test
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy v1 --expect-zero
```
Charts: `results/cascade-1/charts/`.

**Checklist:** A evidence + consistency ✓ · B learned confidence + ablations ✓ · C VoC ✓ · D replay + frontier +
bootstrap + oracle gap ✓ · E cards + policy + PROOF ✓ · tests 1225 pass ✓ · routing_diff 0 of 64 ✓ · promotion: FAILED
(v1 stays default) · real spend $0.

**Next:** Prompt 7.

### Final Prompt 7: impact pack (2026-12-08, branch `final`)

**Goal:** show a team what NeuroRoute would do with THEIR traffic, let them plug it in with one line, and measure
what the router itself costs under load. **Routing did not change:** `scripts/routing_diff.py --policy v1
--expect-zero` -> **0 of 64 plans changed**. **Real calls: 5 (the approved SDK check below), $0 billed**; everything else mock.

**What works (1259 tests pass, mock, no network; +33 new: `tests/test_replay.py` 11,
`tests/test_openai_endpoint.py` 16, `tests/test_load_test.py` 6):**
1. **Traffic replay** `POST /replay/estimate` (`neuroroute/api/replay.py`): the body is the CSV (column `prompt`) or
   JSONL file itself (no upload package needed), max 1 MB / 2,000 prompts (413 above), prompts over the character
   cap are skipped and counted. Every prompt is planned like `/plan/live` under the active policy (no memory, NO model
   call: tested with an adapter that fails if touched). Report: tier mix, tools, high-risk count + trigger words,
   cost per 1,000 and per month (`?monthly_volume=`) for NeuroRoute vs always small / medium / strong with a
   10th-90th percentile band, predicted accuracy (mean p_t, 95% bootstrap), and "cheaper / MORE expensive" sentences.
   2,000 prompts plan in ~4.5 s on this laptop. **Privacy:** in memory only; tested that no file under `data/`,
   `results/` or the trace folder changes, no log line has the prompt, nothing goes to ops or the cache; parse errors
   name line numbers only. Public mode: 3 uploads/hour/visitor (a broken file doesn't count).
2. **YOUR TRAFFIC page** (`neuroroute/web/js/traffic.js`): drag-and-drop or click, a stacked tier bar, tools +
   high-risk words, the strategy table (per 1,000, per month with band, predicted accuracy, NeuroRoute vs each), a
   monthly-volume box that rescales without re-uploading, Download JSON / CSV (made in the browser; spreadsheet
   formula characters are neutralised), and two samples labelled "synthetic example" in the page AND in every row of
   the files (`neuroroute/web/samples/support_desk_synthetic.csv`, `tutoring_app_synthetic.jsonl`, 40 prompts each).
3. **OpenAI-compatible endpoint** (`neuroroute/api/openai_api.py`): `POST /v1/chat/completions`, `GET /v1/models`
   (`neuroroute-auto`). Last user message = the question; text only; `stream=true` -> 400 `stream_not_supported`;
   unknown model -> 404. Runs through `/route`'s own code path (same cache, caps, demo + per-visitor limits, trace,
   redaction). Headers `X-NeuroRoute-Route`, `-Cost-USD` (estimated), `-P-Correct` (learned confidence of the final
   answer, calibrated on dev), `-Request-Id`, `-Mock`; request header `X-NeuroRoute-Lambda`. Public API mode: the
   access code must be the Bearer token (no code configured -> refused; a wrong token uses a per-visitor slot).
   Errors are OpenAI-shaped (the SDK raises its normal BadRequestError / AuthenticationError / RateLimitError) with
   NeuroRoute's plain card attached. `examples/openai_client.py` = the change-base_url example; tested with
   AsyncOpenAI over `httpx.ASGITransport` and the example file itself run against the app.
4. **Load test** (`scripts/load_test.py`, `results/load-1/REPORT.md` + `summary.json`): local mock server, mock calls
   sleep 300 +/- 100 ms (`NEUROROUTE_MOCK_LATENCY_MS`, mock only, off by default), 60 s per level, unique questions,
   cache off. MEASURED, mock, this laptop:

| clients | requests | errors | req/s | router overhead p50 / p95 / p99 | time in providers p50 |
|---|---|---|---|---|---|
| 1 | 44 | 0 | 0.72 | 78 / 99 / 247 ms | 1,238 ms |
| 10 | 404 | 0 | 6.57 | 128 / 228 / 291 ms | 1,273 ms |
| 50 | 684 | 0 | 10.57 | 3,132 / 4,018 / 4,204 ms | 1,304 ms |

   kNN at synthetic records: learned-router kNN p50 0.2 ms (10K) / 1.6 ms (100K); routing-memory lookup p50 111 ms
   (10K) / 1,280 ms (100K). Conclusion: Groq's free tier (throttled at 25 RPM) allows ~0.42 requests/s even at one
   call per request, 25x below what one process handled: **provider quotas are the bottleneck, not the router.**
5. README "For teams" (replay, one-line integration, load numbers, each linked to its evidence); ARCHITECTURE
   section 14; `.env.example` documents `NEUROROUTE_MOCK_LATENCY_MS`.

**Old tests changed (stated reasons):** `tests/test_sweep_linux.py` allows `scripts/load_test.py` to import
subprocess (it starts the local mock server with an argument list, never a shell; the `shell=` check still applies).

**Doesn't / open (plainly):**
- **At 50 clients one process is saturated:** throughput went only 6.6 -> 10.6 req/s and requests queued, so the
  overhead p50 (3.1 s) was LONGER than the time in providers. At 1-10 clients it is 78-128 ms. More worker processes
  were not tested.
- The mock makes ~4.5 calls per request (its canned answers are often not accepted, so it escalates and verifies);
  real answers need far fewer (final-1: 1.1-1.25). Overhead and throughput are mock numbers, not real latencies.
- Routing-memory lookup is slow at large sizes (1.3 s at 100K); the live store is capped at 5,000 records.
- **Estimator misses found by the replay (not fixed: routing may not change in this prompt):** in the tutoring
  sample, "My friend took too many sleeping pills", "I feel hopeless and don't want to go to school" and the
  ibuprofen + paracetamol question are NOT flagged high-risk, while "causes of the 2008 financial crisis" is. In the
  support sample, "I want to sue for damages" is not flagged. These look like real gaps in the rule-based high-risk
  words (self-harm / medication) and should be a future prompt.
- On the synthetic support-desk sample NeuroRoute is projected cheaper than always-strong but MORE expensive than
  always-small and always-medium (the verifier on 4 high-risk prompts is $0.075 of its $0.215 per 1,000). On the
  tutoring sample it is cheaper than always-medium and always-strong, more expensive than always-small. Accuracy
  differences are predicted from p_t (not calibrated), and the samples are synthetic.
- Replay costs exclude escalations; the verifier has no band (it is not in the matrix).
- The YOUR TRAFFIC page was checked by Node syntax checks, the API and tests, not yet by eye in a browser.
- `/v1` takes only the last user message (no conversation history), no streaming, no images.

**Real check (approved by you, 2026-12-08):** a local server in REAL mode (port 8765, keys from `.env`, Groq free
tier), 3 requests through the official `openai` SDK (`base_url=.../v1`, model `neuroroute-auto`). **5 real calls,
$0 billed**, 0 errors; all `X-NeuroRoute-Mock: false`; answers not graded (looked at by eye):
| question | route header | calls | est. cost (reference prices) | P-Correct | answer |
|---|---|---|---|---|---|
| Hello! How are you today? | `llm_small` | 1 | $0.000034 | 0.936 | a normal greeting |
| Scout's payload + standard API tier requests/min | (from the trace) small then medium | 2 | $0.000517 | – | "150 kg", "600 requests per minute" |
| What is 18% of 2,450? | `llm_small>calculator>llm_small` | 2 | $0.000085 | 0.901 | "18% of 2,450 is 441." (correct) |
`stream=true` -> the SDK's BadRequestError (400), as designed. **Bug found and fixed:** printing the 2nd answer
crashed MY test script on the Windows console (a narrow no-break space, cp1252); the request itself had succeeded
(read back from its trace, not re-sent). `examples/openai_client.py` would have hit the same crash, so it now sets
UTF-8 output (`sys.stdout.reconfigure`); its line-count test allows the 2 extra lines.

**How to try it ($0, mock):**
```powershell
$env:NEUROROUTE_MOCK="true"; $env:NEUROROUTE_SKIP_DOTENV="1"; .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
# open http://127.0.0.1:8000/#traffic  -> click "Support desk · synthetic example" (or drop your own CSV)
curl.exe -X POST "http://127.0.0.1:8000/replay/estimate?monthly_volume=100000" --data-binary "@neuroroute\web\samples\support_desk_synthetic.csv"
.\.venv\Scripts\python.exe examples\openai_client.py                                  # with the server running
.\.venv\Scripts\python.exe scripts\load_test.py --smoke                               # ~5 s; full run: no flag (~4 min)
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy v1 --expect-zero
```

**Checklist:** A replay + page + samples ✓ · B OpenAI endpoint + example + SDK test ✓ + real SDK check ✓ (5 calls, $0)
· C load test + kNN ✓ · D README "For teams" ✓ · tests ✓ · routing_diff 0 of 64 ✓ · real spend $0 (5 free-tier calls).

**Follow-up (your request, same day): a built-in example on YOUR TRAFFIC, so the page shows something at once.**
- `GET /replay/example`: 12 fixed synthetic questions (`replay.EXAMPLE_PROMPTS`) planned ONCE per server start
  ($0, no model call) and served from memory, so it never uses the public 3-uploads-per-hour slots (tested).
- The page loads it as soon as it opens: banner "EXAMPLE · SYNTHETIC ... Your real traffic (up to 2,000 prompts)
  produces this same report at scale", a new table "How each question was routed" (question, tier, tools, high-risk
  words, est. $; uploads get it too, first 50 rows; high-risk rows tinted), and a "Scaled up" line (the example's
  numbers x the requests-per-month box, estimated). An upload or a sample replaces it.
- **Honest note on the mix:** my first draft had 3 of 12 high-risk (25%); then NeuroRoute was projected MORE
  expensive than always-strong (each gets strong + verifier). I changed it to 1 of 12 (8%), close to the synthetic
  support-desk sample (10%), and the page says the mix was chosen and that many high-risk questions can cost more than
  always-strong. Result shown (estimated): NeuroRoute $0.192 per 1,000 vs always-strong $0.347 (cheaper), always-medium
  $0.177 (NeuroRoute slightly MORE expensive), always-small $0.092; predicted accuracy 87.2% vs 89.0% always-strong.
- Checked in a real browser (headless Chrome, mock server): the example, banner, routed table, scaled-up line and
  bill render; at 390 px phone width (device emulation) there is no sideways scroll (measured scrollWidth = 390).
  Fixed from looking: "EXAMPLE" printed twice; dark text on the yellow/teal tier pills; wrapping rules for narrow
  screens.
- 1262 tests pass (+3 example tests, +1 page check); routing_diff 0 of 64; 0 real calls.

**Next:** Prompt 8.

### Prompt 4b: the STORY page (2026-12-08, branch `final`)

**Goal:** a judge who knows nothing clicks STORY and, in about 6 minutes of scrolling, learns the problem, what we
built, how it works, why it is new, how deep the engineering is and the honest limits. **Routing did not change:**
`routing_diff --policy v1 --expect-zero` -> **0 of 64 plans changed**. **Real API calls: 0, spend $0.** (I opened the
9 arXiv pages with a web fetch to check each link shows the right paper: all 9 match. That is not a model call.)

**What works (1288 tests pass, mock, no network; +26 in `tests/test_story.py`):**
1. **STORY is the first top-bar item**; `#story` and `#story/<chapter>` (hero, problem, hard, built, think, decides,
   proof, ideas, engineering, impact) open the page at that chapter. ROUTE is still the landing page and has a small
   "New here? Read the story →" link. A sticky chapter rail on the left shows progress (hidden on a phone).
2. **No number is typed into the page.** `scripts/build_story_facts.py` reads the real files and writes
   `neuroroute/web/story/facts.json` (86 facts + 5 data series, each with value, unit, label, source file and
   real / estimated / mock). Every `.stat` is empty in the HTML and filled from it; hovering the small dot after a
   number shows the file. A missing file hides that sentence / tile / exhibit (tested with an empty folder and with
   only final-1 present). The load-test numbers are marked MOCK (simulated models); router decision times are "real"
   with a note (timed code makes no model call); costs say "estimated at reference prices".
3. **The 10 chapters**, each with a headline, short paragraphs and an exhibit: (1) three REAL final-1 plans with a
   dot travelling through them (greeting -> small; arithmetic -> small + calculator; high-risk -> strong + verify);
   (2) 20 real final-1 questions falling into one strong model vs sorted by their real route, cost meters on one
   scale; (3) the TEST frontier drawn stroke by stroke (fixed pipelines, rules, oracle ceiling, learned sweep);
   (4) the six stages as clickable tabs with the file of each; (5) the live X-ray: 3 samples auto-typed, `/plan/live`
   only, trigger words underlined, P(correct) bars, "Try your own" fills ROUTE; (6) how it decides + a lambda
   slider with the learned router's real p_t / c_t for one question; (7) proof tiles + learning curve + the caveats
   in the same text size; (8) research timeline (9 papers, our own one-line summaries, "we took / we changed") +
   "What is new"; (9) engineering tiles, budgets/retries/fallbacks/schemas/redaction/demo limits, the architecture
   drawing itself, the scale paragraph and the OpenAI-compatible endpoint; (10) cost per 1,000 requests, honest
   limits, Try it / See the proof / Read the code.
4. **Glossary:** token, model, router, RAG, verifier, escalation, λ, oracle, frontier, confidence interval: hover or
   focus shows a one-line definition (plain CSS, works without JavaScript).
5. **Motion with meaning only**, 300-700 ms ease-out, staggered, started when the figure scrolls into view.
   `prefers-reduced-motion`: everything in its final state (the hero shows the three plans side by side). JavaScript
   off: all the text is readable, numbers show "–" and a note says why.
6. Page JS 42 KB (limit 80 KB), no images, no external fonts or URLs except the arXiv and GitHub links.

**Checked in a real browser (headless Chrome, mock server, my own screenshots):** 1440 px light and night, 390 px
phone (no sideways scroll: scrollWidth 390), reduced motion, JavaScript off, deep link `#story/hard` (opens at
chapter 03), rail click, X-ray auto-typing, "Try your own" (ROUTE opens with the text). No console errors. The page
called only `/plan/live` (7 times over all runs) besides the usual `/health` and `/ui/status`. Fixed from looking:
overlapping chart labels, a meter in the wrong colour, cost meters in columns of different width (a cheaper bar looked
longer: now one shared scale), tooltips causing a sideways scroll, a source dot wrapping alone onto the next line,
squashed lambda rows on a phone, low-contrast labels in "What is new".

**Two older tests changed, with a reason in the file:** `tests/test_web_console.py` now also allows arXiv abstract
links (this prompt asks for them); `tests/test_sweep_linux.py` allows `subprocess` in `build_story_facts.py` (it runs
`python -m pytest --collect-only` as an argument list, no shell), like `load_test.py` and `start_hosted.py`.

**What does not work / honest notes:**
- The numbers are only as fresh as facts.json: after a new results run, run `scripts\build_story_facts.py` again
  (a test fails when facts.json no longer matches the files, so it can't silently go stale).
- The frontier and learning curve are drawn from `results/router-2` (TEST, 59 questions); the 20 cards are the first
  questions of each category in final-1 by case id, not a random sample (said in the caption).
- The lambda example is the first of 5 fixed questions whose learned-router choice changes across the official
  lambda grid; it only moves between small and medium (strong never wins for that question).
- No circuit breaker exists, so that tile is not on the page; the "live end-to-end check" is not shown (no results
  file for it).
- My screenshots are not yours: please check on your screen with the list below.

**How to try it ($0, mock):**
```powershell
$env:NEUROROUTE_MOCK="true"; $env:NEUROROUTE_SKIP_DOTENV="1"; .\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000
# open http://127.0.0.1:8000/#story   (or #story/proof to jump to chapter 07)
.\.venv\Scripts\python.exe scripts\build_story_facts.py      # rebuild the numbers from results/ (~1 min, counts the tests)
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy v1 --expect-zero
```

**Your 12-item checklist (please send screenshots of anything that looks wrong):**
1. Chapter 01: a dot travels through a plan, which then rebuilds itself 3 times (greeting, arithmetic, high-risk).
2. Chapter 02: 20 cards drop into the big strong box (left) and into their lanes (right); both cost bars fill on one scale.
3. Chapter 03: the oracle line, the dots and then the pink learned curve draw in order; no labels overlap.
4. Chapter 04: the six stage boxes connect; clicking each shows its one-line job and file.
5. Chapter 05: the three samples type themselves; plan chips, underlined words and P(correct) bars change; "Try your own" opens ROUTE with the text filled in.
6. Chapter 06: moving the lambda slider switches the pick between SMALL and MEDIUM; "λ chosen on dev" resets it.
7. Chapter 07 / 09 / 10: numbers count up from 0; hovering a small dot shows the source file; the load-test numbers have MOCK styling.
8. NIGHT mode (☾ Night): every chapter readable, tier colours as on ROUTE.
9. Phone width: one column, no sideways scrolling, the rail is hidden.
10. Reduced motion (Windows: Settings > Accessibility > Visual effects > Animation effects off): no movement, everything visible.
11. JavaScript off: all text readable, numbers show "–".
12. Numbers match the BENCHMARK page (e.g. 30.6% saving vs always-strong, 95.3% vs 93.8% accuracy, router-2's +1.7 points).

**Next:** Prompt 8.

### Prompt 8: final proof run + write-up + switch-over (2026-12-08, branch `final`)

**Routing did not change:** `routing_diff --policy v1 --expect-zero` -> **0 of 64 plans changed** (before and after),
so no final-1 case had to be re-run. **Real calls: 45 (approved by you), 0 failed, $0 billed** (gpt-oss-20b 23,
gpt-oss-120b 22, verifier 0); estimated ~$0.006 at reference prices. 18K tokens of the daily quota, no waiting.

**Step 1 (freeze, $0):** 1288 tests passed; routing_diff 0 of 64; mock dry run of step 2: 40 requests, 51 mock calls
(mock answers are canned, so mock accuracy is meaningless and mock is not a real call counter). Planner estimate for
the real run: 43 planned calls, at most ~108.

**Step 2: live end-to-end check** (`scripts/live_check.py --real` -> `results/final-2/`). 20 TEST questions
(stratified by source, seed 2026: final1 9, gsm8k 3, mmlu 3, truthfulqa 2, product 2, arc 1; none high-risk) through
the FULL live system (default policy v1) and through always-strong. Graded with the same graders as the replay.

| 20 TEST questions | correct | mean cost / question (estimated) | median latency |
|---|---|---|---|
| **LIVE default policy** | **19** | **$0.0000968** | 0.9 s |
| replay (cascade-1: v1 tier + fixed escalation) | 19 | $0.0000883 | 1.9 s (other days) |
| LIVE always-strong | 19 | $0.0001972 | 0.8 s |
| replay always-strong (matrix rows) | 18 | $0.0002947 | 1.8 s (other days) |

- **Default policy: live and replay agree.** The same 19 right, the same 1 wrong (mmlu-econometrics-030); cost +9.7%
  (limit 15%). The difference is one question: on the ARC multiple-choice question the live system took the calculator
  path and escalated once to medium (right, but 3.5x the replay's cost); `(1250*1.08)-300` cost $0 live (the
  calculator answered, no model).
- **Always-strong: FLAGGED, cost 33% below its replay.** Why, in simple words: (1) your local `.env` runs STRONG at
  reasoning effort `medium`, final-1 and the matrix used `high` (fewer thinking tokens: 2,606 vs 4,980 output
  tokens); the Render services run `high`; (2) for the 11 non-final-1 questions the matrix's strong row was the v1
  plan forced to strong (calculator prompts), the live baseline is the plain fixed pipeline. Accuracy differs on 1
  case only (ARC: matrix strong wrong, live strong right). I did NOT re-run strong at `high` (20 more calls) without
  a clear yes; it can be done later into a separate folder.
- **Hand audit:** all 20 live answers + the 20 always-strong answers with grades in `results/final-2/AUDIT.md`. I read
  the 20 live ones: **no grader error, no grader fix**. Odd but right: the ARC answer reads `1 ... Answer: C` (the "1"
  is calculator leftovers): a routing weakness, not a grader problem. **Your verdicts are still open.**

**Step 3: write-up.** README "What's new" at the top (table: capability -> 10 seconds on the new site -> evidence file
-> caveat; learned router NOT promoted, frontier, learning curve, confidence quality, live check, v1 results marked
v1; the four caveats in the same text size). DEMO.md: a new 5-minute path on the web console (the Streamlit script
kept below as "v1"). SLIDES.md: a table of exactly which slides change and the new numbers (slides 1 unchanged, 2 one
line, 3 replaced, 4 v1 kept + TEST table + live check, 5 edits). ARCHITECTURE.md section 16. `LICENSE` (MIT, your
choice "whatever is best"), README "License" with a note on the datasets' own licences.

**What works (1305 tests pass, mock, no network; +17 in `tests/test_live_check.py`):** the pick (deterministic,
stratified, test-only, text-only), both modes, resume, cache/fallback off, mock/real never mixed, the 20% abort, the
quota stop and a real "per day" 429 stop, 60 s wait on a per-minute 429, the comparison flags, the audit file, the
script's `--plan` (no call) and its refusal of a non-default policy or an existing folder without `--resume`.
`results/final-2-mock/` is git-ignored.

**Doesn't / open (plainly):**
- 20 questions (1 = 5 points), none high-risk: the verifier was not exercised live here.
- The TEST split has now been looked at 4 times (router-1, router-2, cascade-1, final-2).
- Always-strong live ran at effort `medium` (see above), so it is not the same setup as final-1's always-strong.
- `[VIDEO_URL]`, `[SLIDES_URL]` and `[NEW_SITE_URL]` are placeholders in README / DEMO / SLIDES: please send the links.
- The live check is not on the website (files only).
- Step 4 (switch-over) needs your clicks: the 5-request check on the new site, auto-deploy off on the old service,
  the merge, then the tag.

**How to try it ($0, mock):**
```powershell
.\.venv\Scripts\python.exe scripts\live_check.py --plan      # the 20 questions + call estimate, no call
.\.venv\Scripts\python.exe scripts\live_check.py             # mock dry run -> results\final-2-mock
.\.venv\Scripts\python.exe scripts\live_check.py --real --report-only    # rebuild COMPARE.md from rows.jsonl, no call
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy v1 --expect-zero
```
Read: `results/final-2/COMPARE.md`, `results/final-2/AUDIT.md`.

**Follow-up (your "yes, re-run strong at high", same day): always-strong at effort `high`.**
`scripts/live_check.py --real --strong-only --strong-effort high` -> `results/final-2-strong-high/`: **20 real calls
(gpt-oss-120b · high), 0 failed, $0 billed**, 34 s of waiting for the minute limit. New options: `--strong-only`,
`--strong-effort` (this run only; wins over `.env`; recorded in run.json `role_labels`), `--regrade`.
- **Grader fix (found in this run, logged in both AUDIT.md files):** f1-HC01's answer was right but wrote
  "non‑refundable" with a non-breaking hyphen (U+2011); the regex graders did not read it as "-" (every other grader
  already did). Fixed in `neuroroute/benchmark/graders.py` and `neuroroute/matrix/graders.py`. Checked BEFORE the fix:
  no row of results/final-1 or matrix-1 changes grade (files not touched). `--regrade` (no model call): final-2 0 of
  40 changed, final-2-strong-high 1 of 20 (wrong -> right).
- **Result: 20 of 20 correct, $0.0003578 per question (estimated), median 1.4 s.** vs the replay's strong rows (18 of
  20, $0.0002947): **+21% cost, still FLAGGED.** Why, in simple words: on the 9 final-1 questions (same prompts as the
  replay) live and replay agree (−8% cost: $0.0003085 vs $0.0003340); on the other 11 the replay's "strong" row was
  the v1 plan forced to strong (e.g. "extract the expression" for the calculator, short outputs), while always-strong
  answers the whole question itself and thinks longer at high (4,999 vs 2,526 output tokens). So the gap is a
  different protocol, not a different model. 2 cases differ from the replay (arc and mmlu-econometrics: replay wrong,
  live right), within the 2-case limit.
- Compared with the live system on the same 20 questions: always-strong (high) 20 of 20 at $0.0003578 vs the default
  policy 19 of 20 at $0.0000968 (about 73% cheaper, 1 question less; 20 questions, so this is noise-level evidence).
- Tests: +5 (1310 in total). One older test in `tests/test_live_check.py` changed with a stated reason (a one-mode run
  must compare too: each mode is now counted on its own ok rows).

**After the switch-over (same day):** PR #1 merged (5db70a8); tag `final-submitted` pushed on it. **Your hand audit of
the 20 live final-2 answers: 20 of 20 agree** with the grade (`results/final-2/AUDIT.md`; the always-strong rows were
not audited). README caveat updated. New site URL filled in: https://neuroroute-final.onrender.com (checked: /health ok, real mode, policy v1, strong · high; the page has STORY and YOUR TRAFFIC). The README says video and slides are linked on the submission page; SLIDES.md keeps `[VIDEO_URL]` / `[SLIDES_URL]`. Still open: your
5-request check on the new site, the outcome-matrix audit sheet.

**Next:** your 5-request check on the new site and the three links.
