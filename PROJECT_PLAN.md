# NeuroRoute — Project Plan

A 4-day hackathon MVP built in 7 phases (P0-P7), then extended with P8-P12, one session per phase. Each phase ends with: run the tests,
update `PROGRESS.md`, report, and suggest a commit. **Stop and wait for approval before starting
the next phase.**

Rough mapping to the 4 days: Day 1 = P0–P2, Day 2 = P3–P4, Day 3 = P5–P6, Day 4 = P7.

All commands are for Windows 11 PowerShell, run from the repo root, using `.venv`.

**Budget: $0.** Free API tiers only (Groq, with Gemini as backup). Development and tests use mock mode.
Real calls are made only for smoke tests, demos and the benchmark.

---

## P0 — Setup (done in the planning session)
- `.gitignore`, planning documents, `.env.example`, `requirements.txt`, folder structure, `.venv`.

**Acceptance**
- [x] `.\.venv\Scripts\python.exe -c "import fastapi, langgraph, openai, rank_bm25"` prints no error
- [x] `git status` does not list `.env` or `.venv`

## P1 — Core
Config loader (`.env` + `config/settings.yaml` + `config/pricing.yaml`), Pydantic schemas, redaction,
`OpenAICompatAdapter` + `MockAdapter` + role factory, `scripts/smoke_test_models.py`, input analyzer,
complexity estimator, budget manager, registry, planner (+ dry run), unit tests.

**Acceptance**
- [x] `pytest` passes in mock mode with no network
- [x] With mock off and `GROQ_API_KEY` removed, startup fails with a message naming `GROQ_API_KEY`
- [x] Smoke test reports OK/FAIL, latency and tokens for each of the 5 roles (1 tiny call each, free tier). MEDIUM/VISION/VERIFIER model names are chosen and written to `.env`
- [x] Greeting, handbook and high-risk example inputs produce 3 different valid plans, using `llm_small`, `llm_medium` and `llm_strong`+`verify` respectively (brief's easy/moderate/high-risk tiers)
- [x] The planner rejects plans with an unknown node type, a cycle or a missing dependency (tests)
- [x] Estimator reasons are readable, and a long-but-easy question does not score as complex (test)
- [x] Redaction test: a fake key string never appears in log output
- [x] (P1 prompt) Schemas include Request and Trace (with initial/amended plan, mode, mock flag)
- [x] (P1 prompt) Smoke test lists model ids for every provider with a key, then 1 call per role + 1 image to VISION
- [x] (P1 prompt) Retrieval probe is a pluggable function returning 0 until P3
- [x] (P1 prompt) Budget API: can_afford(estimate), charge(actual), remaining(), exhausted()
- [x] (P1 prompt) Registry gives node type, model role and estimated cost per call
- [x] (P1 prompt) `scripts/plan_demo.py` runs; 8 sample requests give >= 4 different graphs (got 7)
- [x] (P1 prompt) Estimator tested on >= 12 inputs incl. short-but-hard and long-but-easy (14 in the table)

## P2 — Execution
DAG executor (topological order, conditions, per-node results), LangGraph outer loop (escalate is a
stub here), JSONL tracing, FastAPI (`/health`, `/plan`, `/route`, `/baseline`, `/traces`), first real
end-to-end calls.

**Acceptance**
- [x] Executor tests: correct order, false-condition nodes are `skipped`, a failed node is recorded as `failed`
- [x] `uvicorn neuroroute.api.main:app` starts. `/health` returns the roles with no keys in the output
- [x] `/plan` returns a plan without any model call
- [x] `/route` works in mock mode and with real Groq calls. The trace line has every section 4L field
- [x] A failed real call gives an error result, not an invented answer
- [x] (P2 prompt) retrieve / calculator / vision / verify are stubs returning `not_implemented`; llm_small / llm_medium / llm_strong are real
- [x] (P2 prompt) Budget checked before every model call; execution stops (remaining nodes skipped) when it is exhausted
- [x] (P2 prompt) LangGraph loop analyze -> plan -> execute -> evaluate -> finalize; evaluate is a placeholder; escalate edge wired, off by `escalation.enabled: false`
- [x] (P2 prompt) API tests in mock mode with TestClient
- [x] (P2 prompt) Real calls: "Hi there" -> small model only; moderate -> medium; complex -> strong (+ verify stub)

## P3 — Retrieval, calculator, vision
8–10 short fictional company documents in `data/docs/`, BM25 index with overlapping paragraph chunks,
relevance gate, safe ast calculator + word-problem flow, vision node, `scripts/make_test_images.py`.

**Acceptance**
- [x] Handbook questions retrieve the right document. Off-topic questions fail the gate (tests)
- [x] Calculator tests: correct results, rejects `__import__`, attribute access, huge exponents, long input
- [x] Generated images have known answers. A real vision call answers at least one correctly
- [x] Images never reach a text-only node (test)
- [x] (P3 prompt) 9 fictional Kestrel Robotics documents (387-497 words each) + data/docs/README.md (fictional notice)
- [x] (P3 prompt) BM25 index built once at startup; retrieve(query, k); relevance gate; context with [doc:chunk] citations; real probe feeds the estimator
- [x] (P3 prompt) Calculator rejects malicious input (__import__, attribute access, lambda, huge exponents, long input, ...): 49 cases
- [x] (P3 prompt) scripts/make_test_images.py: 7 images + answers.json (bar chart, receipt total, shape counts, sign text, pie, line)
- [x] (P3 prompt) Planner: retrieval only when the estimator says so; calculator for math; vision only with an image; image guard test
- [x] (P3 prompt) Real calls: handbook (retrieval), compound interest (calculator), receipt image (vision) - all correct

## P4 — Confidence, verifier, escalation, budget stop
Heuristic confidence with weighted signals, verifier node, escalation controller, amended plans,
budget presets `normal`/`tight`, per-request overrides, demo scenarios.

**Acceptance**
- [x] Confidence output lists every signal, its value and its weight, labelled "heuristic confidence (not a calibrated probability)"
- [x] Escalation tests: small → strong, widen retrieval, add verifier. At most 1 escalation
- [x] Budget scenario ends with `termination_reason="budget_exhausted"` and `low_confidence=true` — mock (`tight`, high-risk, in tests) **and real** (`minimal` 1-call preset, 2-doc handbook question, demo table)
- [x] (P4 follow-up) Demo table shows 6 different graphs, 1 real escalation and 1 real budget stop (real mode, 10 calls, $0)
- [x] The trace holds both the original and the amended plan, plus any overrides
- [x] At least 4 scripted demo scenarios work in mock mode and in real mode (7 rows each)
- [x] (P4 prompt) Verifier node with strict JSON {"verdict", "issues"}; invalid JSON = signal missing, never a pass (12 invalid-reply tests)
- [x] (P4 prompt) Confidence weights + threshold in config/confidence.yaml
- [x] (P4 prompt) Escalation controller is the LangGraph conditional edge; amended plan stored next to the original with the reason; hard cap 1 + loop guard + recursion limit
- [x] (P4 prompt) Budget termination: best answer flagged low confidence, or an abstain message when there is no answer
- [x] (P4 prompt) Tests: low-confidence small answer escalates (one tier; straight to strong on "unsupported"); high confidence doesn't; tight budget stops cleanly; never > 1 escalation; invalid verifier JSON handled
- [x] (P4 prompt) scripts/demo_scenarios.py: 6 requests + high-risk on `tight`; one REAL escalation (2-document question, first retrieval missed half) in mock and real mode

## P5 — Benchmark
`baseline_strong` and `baseline_small` pipelines, a 44-case dataset (simple, reasoning, retrieval,
math/tool, multimodal, complex/verification), deterministic graders (exact, number, keyword), a
runner that exports CSV/JSON, and charts.

**Acceptance**
- [x] The runner runs the 3 modes on the same cases and writes `results/<run_id>/` (CSV + JSON + charts)
- [x] Free-tier friendly: `--limit`, `--ids`, `--modes`, `--pause`, resume after a rate-limit stop, and a call-count estimate printed before the run starts
- [x] Metrics: accuracy, avg/P50/P95 latency, tokens, estimated cost, cost reduction %, escalation rate, unnecessary escalation rate, verification outcomes (+ oracle row)
- [x] Mock runs are labelled mock and are never mixed into real results (refused per run directory and per row)
- [x] Any LLM-judge use is labelled, and a sample is audited by hand — **labelled: yes; hand audit of `results/full-1` by the user: 10/10 agree, LLM-judge rows 3/3**
- [x] (P5 prompt) data/eval/cases.jsonl: 44 cases (8 simple, 8 factual, 8 retrieval, 8 math, 6 vision, 6 complex); 42 deterministic graders, 2 labelled llm_judge
- [x] (P5 prompt) Graders module with unit tests; run_benchmark.py / make_charts.py / audit_sample.py
- [x] (P5 prompt) 5-case check in mock mode and with real keys; full-run estimate from the real Groq limits; full run NOT started
- [x] (user request) Full real run `results/full-1`: 44 x 3 pairs all ok; summary + charts; AUDIT.md template (hand check pending)

## P6 — Dashboard
Streamlit app calling the API over HTTP.

**Acceptance**
- [ ] Shows the request input, complexity with reasons, planned graph vs executed graph (visually different), per-node model/tool details, confidence signals, escalation history, latency and cost, and a baseline comparison
- [ ] Works while the API runs in mock mode and in real mode

## P7 — Hardening and demo
Bug fixes, error paths, README (setup, commands, free-tier = $0 note, limitations), demo script,
final real benchmark.

**Acceptance**
- [x] Fresh-clone setup works from the README commands alone
- [x] Full `pytest` run passes
- [x] Final benchmark is run with real calls, and its numbers are copied into the README unchanged
- [x] Every MASTER_PROMPT section 10 "Definition of Done" item is checked off

---

# Extension (P8-P12)

## P8 — Real prices + cost-ordered ladder with reasoning effort + baseline_medium
Real Groq prices in `config/pricing.yaml` (source URL + checked date). Optional `*_REASONING_EFFORT` per role, sent
only when set (gpt-oss also gets `include_reasoning=false`). Reasoning tokens recorded (NodeResult, traces,
benchmark rows). New default ladder: small gpt-oss-20b·low, medium gpt-oss-120b·low, strong gpt-oss-120b·high
(max_tokens 4096), vision/verifier qwen3.8-27b·none. Roles shown as model + effort. New mode `baseline_medium`.
Reprice `results/full-1` at real prices without new calls. Smoke test sends each role's effort.

**Acceptance**
- [x] pricing.yaml: gpt-oss-20b, gpt-oss-120b, qwen3.8-27b at the real prices, source URL, "checked: 2026-12-04", no TODO-VERIFY for them; no llama entries
- [x] `*_REASONING_EFFORT` per role (empty = not sent; invalid value = ConfigError naming the variable); adapter sends `reasoning_effort` only when set; gpt-oss gets `extra_body={"include_reasoning": false}`; Qwen `<think>` stripping kept
- [x] Reasoning tokens from `usage.completion_tokens_details.reasoning_tokens` (else null) in NodeResult, traces and benchmark rows; cost stays billed tokens
- [x] New ladder in `.env.example` and README; roles shown as "model · effort" in traces, API and dashboard; pricing lookup by model id; strong max_tokens 4096, truncation still flagged
- [x] `baseline_medium` in the runner, metrics (cost reduction vs baseline_strong AND vs baseline_medium), charts, API (`/baseline?mode=baseline_medium`) and dashboard mode lists
- [x] `results/full-1-repriced/` written from recorded tokens (per node, from traces), `full-1` untouched; adaptive vs baseline_strong at real prices reported (−4.6%, i.e. 4.6% MORE expensive)
- [x] Smoke test sends each role's effort and reports reasoning tokens + truncation (command + call count given; not run)
- [x] README labels full-1 "v1: old ladder, placeholder prices"
- [x] pytest (mock, no network) passes

## P9 — Frozen held-out cases + pathway repair + fast paths

**Acceptance** (from the P9 prompt)
- [x] `data/eval/heldout.jsonl`: 20 new cases (3 simple, 4 general knowledge incl. 2 with doc words in a general sense, 4 retrieval, 4 math incl. 2 bare expressions, 2 vision, 3 complex/high-risk), all deterministic graders; committed ALONE before any code change; SHA-256 in PROGRESS.md; a test fails if it changes
- [x] Pathway repair: context-miss hedge + relevance < `retrieval_relevance_full` -> "drop context: answer from general knowledge at the same tier" (amended plan without retrieve, `pathway_repair` routing decision); high relevance keeps widen / tier-up; tests for both branches
- [x] `ANSWER_WITH_CONTEXT_SYSTEM`: off-topic context -> general knowledge + "documents did not cover this"; Kestrel facts only from the context
- [x] Fast path a: bare arithmetic skips the extract_expression call; b: bare computation answer is the template `<expression> = <result>`; word problems keep LLM phrasing; reasons in the plan; tests incl. inputs that must NOT take the fast path
- [x] Estimator `generative_task` feature (weight in settings.yaml, not tuned on eval results): checklist / steps / plan / email requests are at least simple; tests
- [x] pytest passes; `demo_scenarios --mock` runs; `/plan` dry runs shown for 6 held-out inputs

## P10 — Routing memory (self-optimization from its own traces, no labels)

**Acceptance** (from the P10 prompt)
- [x] `neuroroute/learning/memory.py` `RoutingMemory`: append-only JSONL `data/memory/real.jsonl` / `mock.jsonl` (never mixed), one record per finished adaptive request with all listed fields; baselines and failed requests never write; `data/memory/*.jsonl` git-ignored, README kept
- [x] Lookup: BM25 (rank-bm25) over stored queries, similarity in [0,1], same task_type + has_image, top 5, `min_similarity` 0.55; lazy rebuild when the file changes; cap 5000 (oldest dropped)
- [x] Policy in the planner after the rule tier, before the budget fit: SKIP-AHEAD and STEP-DOWN with `min_support` 2, thresholds in settings.yaml; ±1 tier; never removes retrieve/calculator/verify; budget wins; conflict = no change; every lookup recorded as a `memory` routing decision (incl. "not enough support")
- [x] Written in finalize after the trace; `memory.enabled` + per-request `use_memory`; benchmark mode `adaptive_memory`; plain adaptive neither reads nor writes
- [x] Online learning in the benchmark: file order, per-run `results/<run>/memory.jsonl` starting empty; rows store `memory_influence` and `memory_changed_plan`
- [x] API: `GET /memory/stats`, `POST /memory/reset?confirm=true`
- [x] Offline tests (similarity/filtering, support 2 not 1, step-down blocks, ±1, conflict, baselines never write, plain adaptive never reads, mock/real apart)
- [x] Real demo check: 7 calls; step-down fired on the 3rd similar request; skip-ahead did not fire, and the run shows why

## P11 — Learning curve, confidence quality, router overhead, dev/held-out split

## P12 — Final results write-up, dashboard touches, DEMO.md, SLIDES.md
Final real run `results/final-1` (44 dev + 20 held-out × 5 modes). Write the results up honestly, small dashboard
additions for routing memory, a 3-moment demo verified with real calls, slide content.

**Acceptance**
- [x] Charts regenerated; audit sample regenerated (10 rows incl. held-out and llm_judge rows; same rows as the filled AUDIT.md, which was kept)
- [x] README Results = final-1 (folder + date named, numbers copied from the summary): (a) cost/latency vs baseline_strong AND baseline_medium per split, (b) what memory changed, (c) confidence quality; unsupported parts written as what IS true; v1 in a short History with the repricing note
- [x] Dashboard: LEARNED tag, memory line in the terminal replay, "Why did it start here?", model + effort in node labels (since P8), "use memory" toggle in SETTINGS (default on), Traces view shows memory decisions
- [x] DEMO.md: 3 moments with exact inputs verified by real calls (moment 2 and 3 adapted, with user approval: 1-call general answer instead of a live pathway repair; step-down instead of skip-ahead)
- [x] SLIDES.md: 5 slides (title, 3 bullets, chart/screenshot)
- [x] demo_scenarios --real (call count stated first), pytest, API + dashboard click-through of the 3 moments (AppTest against the live API; no visual browser available)
