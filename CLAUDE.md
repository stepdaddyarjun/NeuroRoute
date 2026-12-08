# CLAUDE.md — rules for every session

NeuroRoute: a 4-day hackathon MVP of an adaptive inference router. The user is a beginner. Claude
writes and tests all code. The user approves actions, adds API keys and runs the demo. Explain
important decisions in simple words.

## Scope
- Spec: `docs/MASTER_PROMPT.md` sections 4, 6, 7, 8, 10 + `docs/PROBLEM_STATEMENT.md`. Design: `ARCHITECTURE.md`. Phases: `PROJECT_PLAN.md`. Status: `PROGRESS.md`.
- Work on **one phase per session**. Never add features outside the current phase.
- At the end of a phase: run the tests, update `PROGRESS.md` (what works, what doesn't, next step), report, suggest a commit message, **stop** and wait for approval.
- Never rewrite working modules without a stated reason. If the same error happens 3 times, stop and explain.
- Do not clone, install or read the reference repositories (RouteLLM, LiteLLM, …).

## Fixed decisions (these win over MASTER_PROMPT)
0. **Tiny API budget (user is a student): free tiers first (Groq primary, Gemini backup), at most $1–3 total paid spend, and only if really needed. Ask before anything that could cost money.** Use mock mode by default. Make real calls only for smoke tests, demos and the benchmark, and say beforehand roughly how many calls a command will make.
1. No LiteLLM. One adapter on the official `openai` SDK. Providers: groq, gemini, openai_compatible. **Five** roles SMALL/MEDIUM/STRONG/VISION/VERIFIER_LLM via `*_PROVIDER`/`*_MODEL` env vars, plus an optional 6th role AUDIO (`AUDIO_PROVIDER`/`AUDIO_MODEL`, speech-to-text; approved in Session 2). The medium tier is required (brief: "moderate → RAG + medium model"). Tiers: trivial/simple → small, moderate → medium, complex → strong, high_risk → strong + verify. Escalation goes one tier up. Timeout 30 s, max 2 retries on 429/5xx (exponential backoff, honour Retry-After), per-provider RPM throttle. Record model, tokens (from `usage`), latency, status and error.
   - final amendment (approved by the user, 2026-12-07): under policy "learned" (`NEUROROUTE_POLICY=learned`) the
     answering tier comes from the learned router (argmax p_t - lambda*c_t); high_risk -> strong + verify, tools and
     the budget fit stay rules. The tier table above is unchanged and is policy "v1", the default unless the
     promotion rule in PROGRESS.md (Final Prompt 2) is met.
2. Mock: `NEUROROUTE_MOCK=true` → MockAdapter, outputs start with `[MOCK]`, `mock=true` on every trace and benchmark row. A missing key with mock off is a hard error that names the env var. Never fall back to mock silently. Never fabricate an answer after a failed call.
3. Cost: `config/pricing.yaml` (source URL + checked date, `TODO-VERIFY` placeholders). Wording: "estimated cost at reference prices". Free tier = $0.
4. Estimator: rule-based, no LLM, score 0–1 + category + reasons. Length is only a weak feature.
   - final amendment (approved by the user, 2026-12-07): we add a learned routing layer trained on the outcome
     matrix (`data/matrix/`, `results/matrix-*/`). The rule-based estimator stays: it supplies features, the
     cold-start prior and the safety guardrails. Routing policy "v1" (the rules) stays available and unchanged.
5. Planner: deterministic, strict Pydantic v2 (`extra="forbid"`), registry enum node types (retrieve, calculator, vision, llm_small, llm_medium, llm_strong, verify, + `transcribe`: Session 2, only as the first node n0 and only for audio requests), condition enum, reject unknown types, cycles and missing deps. Dry run available.
6. LangGraph only for the outer loop (pinned version). A plain Python DAG executor runs inside. Max 1 escalation.
7. Retrieval: rank-bm25 over `data/docs/`, no ChromaDB, no embedding downloads.
8. Images go only to VISION_LLM (base64 data URL).
9. Calculator: `ast` whitelist. Never `eval`/`exec`/`subprocess`.
10. Confidence: weighted heuristic, "heuristic confidence (not a calibrated probability)".
   - final amendment (approved by the user, 2026-12-08): a learned confidence (numpy logistic regression over the
     answer's evidence, JSON weights, Platt-calibrated on dev; wording "learned confidence, calibrated on dev") is
     added. It decides only under policy "learned+voc"; under "v1" it is shown as information. The heuristic above
     stays unchanged and is still computed for every answer (its blocking rules still apply under every policy).
11. Escalation: signals → fix → budget check → amended plan (keep the original). Can't afford → `low_confidence`, `termination_reason="budget_exhausted"`.
   - final amendment (approved by the user, 2026-12-08): under policy "learned+voc" the escalation target is chosen
     by value of computation: the higher tier u with the largest (P_u - q) - lambda*cost_u, only if > 0; it may skip
     medium (this also amends decision 1's "one tier up" for that policy only). Still at most 1 escalation, still
     budget-checked, high_risk keeps its rule-based verification and v1 escalation. Policy "v1" is unchanged.
12. Traces: `data/traces/YYYY-MM-DD.jsonl`, one line per request.
13–17. Baselines strong/small, FastAPI, Streamlit over HTTP, pytest in mock mode with no network, minimal dependencies (**ask before adding any package**).
   - final amendment (approved by the user, 2026-12-07): a second UI, the web console (`neuroroute/web`: plain
     HTML + CSS + ES modules, no npm / build step / CDN), is served by FastAPI itself at `/` and talks to the same API.
     The Streamlit dashboard stays (local use and the first Render service); the console runs as the second Render
     service `neuroroute-final` (`NEUROROUTE_UI=console`: one process). Optional `DEMO_REQUIRE_ACCESS=true` (public
     API only): running a question needs `DEMO_ACCESS_CODE`, as on the first service.

## Security
- **Never commit `.env`.** Never read or print `.env` values. Never log keys. Redact key-like strings in logs, traces and API responses.
- Never fabricate results or benchmark numbers. Mock results are never presented as real.

## Commands (Windows PowerShell, repo root)
```powershell
py -3.12 -m venv .venv                                   # create venv (once)
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\Activate.ps1                             # optional; if blocked: Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
.\.venv\Scripts\python.exe -m pytest -q                  # tests (mock, no network)
.\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --reload   # API (from P2)
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py             # dashboard (from P6)
```
