# NeuroRoute: slide content (5 slides)

Numbers are copied from `results/final-1/summary.csv` (real run 2026-12-05 UTC, Groq free tier, $0 billed; regraded
2026-12-06 after the HC03 grader fix, no model calls) and `results/overhead.json`. Cost always means **estimated
cost at reference prices** (real Groq prices). Confidence is a **heuristic, not a calibrated probability**.
Screenshots marked 📷 must be taken by hand from the dashboard (none are in the repo yet).

**Links for the last slide (fill in):** Live demo: https://neuroroute-ym1l.onrender.com · Demo video: [VIDEO_URL] · Code:
https://github.com/stepdaddyarjun/NeuroRoute

---

## Slide 1: The problem

**Title:** Every request takes the same expensive road

- A fixed AI pipeline sends a "hello" and a legal question through the same path: retrieval + the biggest model.
- Most requests don't need that. The ones that do also need a check that the answer is supported, which a fixed
  pipeline doesn't do.
- Goal: spend computation **per request**: which model, how much reasoning, which tools, and when to stop.

**Visual:** 📷 Route view hero ("Every input gets its own pathway.") or a two-row sketch: `hello → big model` vs
`legal question → big model`.

---

## Slide 2: How it works (the lifecycle)

**Title:** Estimate → plan → execute → check → escalate (once) → trace

- A rule-based estimator (no LLM, ~1 ms) scores the request. A deterministic planner builds a small, validated graph
  of registered nodes: retrieve (BM25), calculator (`ast` whitelist), vision, audio (`transcribe`, Whisper; only
  for voice questions, then routed as text), small / medium / strong model, verifier.
- It allocates **two budgets per request: the model AND its thinking budget** (reasoning effort):
  small = gpt-oss-20b · low, medium = gpt-oss-120b · low, strong = gpt-oss-120b · high.
- A heuristic confidence check (hedging, retrieval coverage, tool result, verifier verdict) accepts the answer or
  escalates **once**, if the budget allows. Every step goes into a JSONL trace.

**Visual:** 📷 the dashboard **02 Pathway** block for the HIGH-RISK demo (graph + terminal with `· high` / `· none`
labels), or the mermaid diagram in README "Architecture".

---

## Slide 3: What's new

**Title:** Fix the pathway, not just the model, and learn from your own outcomes

- **Pathway repair:** when the answer blames off-topic documents (relevance < 0.6), the router drops the context and
  re-asks the **same** tier instead of buying a bigger model. Together with the new answer prompt, general questions
  that trip the document search are now answered in **1 call** (demo: Toyota warranty, relevance 0.39, 1 call, 0.5 s).
- **Label-free routing memory:** similar past requests move the starting tier ±1, using only the router's own runtime
  signals (accepted? escalated? why?), never benchmark grades. Live: the 3rd of 3 similar questions started at small
  instead of medium (★ LEARNED in the pathway, "Why did it start here?").
- Honest scope: memory changed **0 of 64** benchmark plans (no two cases were similar). Skip-ahead (start higher) has
  not fired with real models yet.

**Visual:** 📷 Route view of DEMO moment 3 (TCP/UDP, 3rd request): the `LLM_SMALL` node with **★ LEARNED** and the
terminal line `memory   2 similar requests -> start at llm_small · LEARNED`.

---

## Slide 4: Results

**Title:** Same accuracy as always-strong, about 30% cheaper, on dev AND held-out

| split | adaptive | always-strong | always-medium | always-small |
|---|---|---|---|---|
| dev (44): correct | **42** | 41 | 42 | 40 |
| dev: avg est. cost / request | **$0.000401** | $0.000584 | $0.000402 | $0.000349 |
| held-out (20): correct | **19** | 19 | 19 | 18 |
| held-out: avg est. cost / request | **$0.000411** | $0.000578 | $0.000420 | $0.000345 |

- vs always-strong: **−31% cost on dev, −29% on held-out**, same or +1 correct.
- vs always-medium: **no cost saving** (same accuracy, cost within 0.3% / 2.1%). Medium = the strong model at low effort.
- Latency: median faster than strong (622 vs 777 ms dev), average slower (1.1–1.25 calls per request). The 17–20 s
  p95 values are free-tier image throttling in every mode.
- Confidence: first-pass AUROC **0.91** (dev 0.85, held-out 0.97). 61/64 accepted first time, 96.7% of those correct.
  Both escalations fixed a wrong answer.

**Visual:** `results/final-1/charts/accuracy_vs_cost_dev.png` and `results/final-1/charts/accuracy_vs_cost_heldout.png`
side by side (hollow = oracle, computed, not run).

---

## Slide 5: Trust and scale

**Title:** Numbers you can check

- **Real prices with a source:** <https://console.groq.com/docs/models>, checked 2026-12-04, recorded per run in
  `run.json`. The v1 "13% cheaper" claim was **withdrawn** after repricing showed +4.6%.
- **Held-out set frozen first:** 20 cases, SHA-256-pinned in commit `1c9f2c9` before pathway repair, fast paths and
  memory existed, never tuned on. **Hand audit 10/10** (incl. held-out + LLM-judge rows). One grader fix after the run
  (4 rows, all wrong → right, applied to every mode, documented).
- **Safety rails:** a hard **budget stop** (`budget_exhausted`, LOW confidence, best answer kept); **never invents an
  answer** after a failed call (abstains, says why); keys redacted everywhere.
- **Live link:** https://neuroroute-ym1l.onrender.com (free hosting: the first load can take ~1 minute; rate-limited to stay free).
- **Router overhead:** 1.7 ms p50 per routing decision (519 decisions/s on one core); memory lookup is linear:
  13.5 ms at 1k records, 64 ms at 5k (the next thing to fix: an inverted index).

**Visual:** 📷 Benchmark view footnotes (prices, $0 billed, audit result) + `results/final-1/charts/learning_curve.png`,
or a small table of the router overhead numbers.
