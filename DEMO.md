# NeuroRoute: the 5-minute demo script

## The new demo path (branch `final`, the web console at https://neuroroute-final.onrender.com)

One website, served by the API itself (Render service `neuroroute-final`). No access code (open demo, with the
per-visitor and daily limits). Wake it 5 minutes early: open the URL, click the **GREETING** chip, **Route →**, wait
for the answer, and check the status strip says **REAL** (not MOCK).

| time | page | do this | say this (every number is from a file) |
|---|---|---|---|
| 0:00–0:40 | **STORY** | Scroll chapter 01 (a dot travels through three real final-1 plans), then chapter 02 | "A hello and a legal question should not take the same road. Here are three real plans from our final run." |
| 0:40–1:40 | **ROUTE** | Type slowly in the box: the $0 plan preview redraws on every keystroke (no model call). Then chip **GREETING** → **Route →** (1 node, 1 call), then chip **HIGH-RISK** → **Route →** (`retrieve → llm_strong → verify`) | "The plan is chosen before any model runs. High-risk gets the strong model and an independent verifier." |
| 1:40–2:20 | **ROUTE** | On the HIGH-RISK result: the stop reason, the CONFIDENCE card (heuristic + learned probability, tagged "information only"), then **Compare with fixed pipeline** | "It says why it stopped. The learned confidence is shown, but the rules decide: it was not promoted." |
| 2:20–3:30 | **BENCHMARK** | The final-1 chart (marked v1), then chapter 06 **READ THIS FIRST**, then chapter 10 | "v1: about 30% cheaper than always-strong at the same accuracy, but **no saving vs always-medium**. We then measured small, medium and strong on 216 questions and trained a learned router on 116 of them: +1.7 points on 59 test questions, inside the noise, at 60% more cost. Our rule written before training said: don't promote. We didn't." |
| 3:30–4:20 | **STORY** → chapter 03 and 07 | The frontier (fixed pipelines vs rules vs learned vs the oracle) and the flat learning curve | "This is the honest picture: the rules are cheap, medium is more accurate, and more training data did not help yet." |
| 4:20–5:00 | **YOUR TRAFFIC** | The built-in example (12 synthetic questions) → the monthly bill line | "Drop your own prompts here and see the route and the bill, for $0, no model call. And our live check: 20 test questions through the real system, 19 right, exactly the 19 the replay predicted." |

Numbers used above: final-1 = [`results/final-1/summary.json`](results/final-1/summary.json) (v1); learned router =
[`results/router-2/metrics.json`](results/router-2/metrics.json); live check =
[`results/final-2/COMPARE.md`](results/final-2/COMPARE.md). If the provider is rate-limited during the demo, the
STORY, BENCHMARK, TRACES and YOUR TRAFFIC pages still work (they make no model call); say so and continue there.

---

## The v1 demo script (Streamlit dashboard, original submission)

**Goal:** show the judges three moments where NeuroRoute spends computation *per request*, then the measured result.
1. A greeting takes **one fast call**, while a high-risk question gets the **strong model + an independent verifier**.
2. A general-knowledge question that trips the **document search** is answered from general knowledge in **one call**,
   with an honest note, and is **not escalated**.
3. **The learning moment:** after two similar requests, the third one starts at a different tier, and the dashboard
   marks the node **★ LEARNED**.

Every input below was **verified with real calls on 2026-12-06** (Groq free tier, $0 billed), through the live API
and the real dashboard code (Streamlit AppTest against `http://127.0.0.1:8000`). Request ids are in `PROGRESS.md`
(P12). Real models vary a little from run to run. Where a moment varied during the checks, that is written under
"Expect".

---

## Before judging: the hosted link

If the judges use the public link (https://neuroroute-ym1l.onrender.com) instead of your laptop:
1. **Open it 5 minutes early** to wake it up (free hosting sleeps after 15 minutes without visitors; waking takes
   about a minute).
2. **Run one question**, e.g. the **GREETING** chip, and wait for the answer (this also wakes the model provider).
3. **Check the status strip at the top says REAL** (not MOCK), with "API ONLINE".
4. Keep the tab open. Remember the shared limits: 6 questions per minute and 300 per day for all visitors together,
   15 per visitor per 10 minutes (Compare counts 2). A repeated question is answered from the cache and is free.

## Before the demo on your laptop (15 minutes earlier)

1. `.env` has `NEUROROUTE_MOCK=false` and your `GROQ_API_KEY` (see README).
2. Window 1: `.\.venv\Scripts\python.exe -m uvicorn neuroroute.api.main:app --port 8000`
3. Window 2: `.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py`, then open the browser at <http://localhost:8501>.
4. The top bar must say **REAL** (not MOCK). Under **[ SETTINGS ]**, **Use routing memory** must be **on** (the default).
5. **Moment 3 needs a memory store without other TCP/UDP questions.** If you rehearsed moment 3 already, either
   reset the memory store before the demo (this deletes the learned records in `data/memory/real.jsonl`):
   `Invoke-RestMethod -Method Post -Uri "http://127.0.0.1:8000/memory/reset?confirm=true"`,
   or skip requests 3a and 3b on stage: after a rehearsal the store already holds them, so 3c alone shows LEARNED.
6. **Saved traces for the fallback:** run the demo once (about 10 calls). Every request is saved to `data/traces/` and
   listed on the **Traces** page. Or run `.\.venv\Scripts\python.exe scripts\demo_scenarios.py --real` (10 calls in the check).
7. Have the backup video on the laptop (see "Fallback"). Free tier: about 1,000 requests/day and 8,000 tokens/minute
   per model, so don't run the benchmark on demo day.

---

## The script

### 0:00 – 0:30 · The problem (talk, no clicks)
> "Most AI apps send every request down the same pipeline, usually the biggest model. A 'hello' costs as much as a
> legal question. NeuroRoute looks at each request first and allocates two things: which model, and how much
> thinking it is allowed (reasoning effort). Then it checks its own answer and escalates only when it must, within a
> budget."

### 0:30 – 1:40 · Moment 1: one fast call vs strong model + verifier
- Type (or click the chip **GREETING**): `Hello! How are you today?` → **Route →**
- **Expect:** complexity *trivial 0.00*. The graph is a single node, `LLM_SMALL · gpt-oss-20b · low`. **1 call, about
  0.8–1.0 s** (checked: 835 ms and 1.0 s).
- Then the chip **HIGH-RISK**: `A contractor's laptop with customer data was stolen. What must we do under Kestrel's IT security policy, and are we legally required to notify customers?`
- **Expect:** complexity *high_risk* → `retrieve → llm_strong (gpt-oss-120b · high) → verify (qwen3.8-27b · none)`.
  Usually the verifier says **supported**: 2 calls, about 6 s, confidence 0.94 (checked in `demo_scenarios`).
  **It can also go the other way** (seen once in the dashboard check): the verifier did not support the first
  answer, the router escalated once (4 calls, 11.5 s) and ended **LOW confidence** (0.78, `max escalations
  reached`). If that happens, say so: "it would rather flag the answer than pretend."
- **Point out:**
  - **02 Pathway**: node labels show model **and** reasoning effort (`· low` vs `· high`).
  - **Terminal**: one line per step, with real tokens and latency.
  - **04 Why this path**: the estimator's rule reasons (no LLM decides the route).
  - Optionally **Compare with fixed pipeline**: always `retrieve → strong`, with no tier choice and no verifier.

### 1:40 – 2:30 · Moment 2: a general question with document words is not escalated
- Type: `How long is the standard warranty on a new Toyota car in Europe?` → **Route →**
- **Expect:** the word "warranty" makes the BM25 document search fire (Kestrel has a warranty document), so the graph is
  `retrieve → llm_small`. Retrieval relevance comes back **0.39** (weakly relevant). The small model answers from
  general knowledge: *"typically 3 years or 100,000 km, whichever comes first. (The company documents did not cover
  this.)"*. **1 call, about 0.5–1.2 s**, confidence 0.90, no escalation.
- **Point out:** the old v1 router answered questions like this with *"the provided context does not contain the
  answer"* (F07, the Berlin Wall question in v1). Now the answer prompt says: Kestrel facts only from the documents,
  anything else from general knowledge, with a note. Behind that sits **pathway repair**: if the model still blames
  the context and relevance is below 0.6, the router drops the context and re-asks the **same** tier, instead of
  paying for a bigger model that would get the same useless context.
- **Be honest if asked:** pathway repair itself did not fire in any real request since the prompt change (0 times in
  the final benchmark, 0 in 5 real tries for this demo). It is covered by tests. The live demo shows the 1-call answer.

### 2:30 – 3:40 · Moment 3: the learning moment (★ LEARNED)
Three similar requests, one after another (each about 0.4–0.8 s, 1 call):
- 3a `What is the difference between TCP and UDP?` → rules: *simple* → `llm_small`, accepted (confidence 1.00).
  Terminal: `memory   no similar past request · no change`.
- 3b `What is the difference between the TCP and UDP protocols?` → `llm_small`, accepted (0.96).
  Terminal: `memory   1 similar request · not enough evidence · no change`.
- 3c `What is the difference between TCP and UDP, and how do they compare?` → by the rules this is *moderate*, so
  it should start at `llm_medium`.
- **Expect on 3c:** the terminal shows `★ memory   2 similar requests -> start at llm_small · LEARNED`. The
  `LLM_SMALL` node carries a **★ LEARNED** tag, and **04 Why this path → Why did it start here?** says: *"LEARNED. The
  rules chose llm_medium. 2 similar past requests (…) were accepted first time one tier lower, so routing memory
  started this one at llm_small (step-down)."* The answer is accepted (0.96). Checked: req_ce3fb785a9.
- **Point out:**
  - Memory learns only from NeuroRoute's **own runtime outcomes** (confidence, acceptance, escalation), never from
    benchmark labels.
  - It moves at most one tier. The budget always wins.
  - **Traces** view → MEMORY column: `step-down → llm_small` + **LEARNED**.
  - The **[ SETTINGS ] → Use routing memory** toggle turns it off: then memory is neither read nor written.
- **Be honest if asked:** the other direction, **skip-ahead** (start one tier *higher* after similar requests failed at
  the lower tier), did not fire live. With real models, the small one rarely fails in a way that only a bigger model
  fixes. In 7 tries for this demo it happened twice, both times on obscure "who was the Nth prime minister" questions
  where the bigger model then gave a wrong answer, so it is not shown. P12 fixed one reason it could never fire: an
  **empty** answer (the small model spent its whole output budget on hidden reasoning) is now remembered as a real
  outcome.
- And in the benchmark, memory changed **0 of 64** plans: the cases are all different questions. That is a limit of
  the benchmark, and we say it.

### Optional, 20 seconds · Ask by voice
- Click **+ Audio**, record: *"What's the payload limit of the KR-7 arm?"* → **Route →** (say "K R seven"; the
  documents call the arm KR-7, rated payload **7 kg**, in `data/docs/03_product_kr7_arm.md`).
- **Expect:** a "Heard: …" line under the request, and the pathway starts with **`n0 transcribe`** (whisper), then
  the same graph a typed question would get (document search → a model). Transcription is 1 extra call. This exact
  sentence was not checked live; Whisper may write "KR7" or "K R 7". Read the "Heard" line aloud either way.
- **Point out:** audio is transcribed first, then routed exactly like text. **Be honest if asked:** audio is not
  part of the benchmark. Skip this moment if time is short.

### 3:40 – 4:40 · BENCHMARK view: the measured result
- Open **Benchmark**, run **final-1** (real, 2026-12-05, 64 cases × 5 modes, 320/320 ok, $0 billed). Use the **Cases**
  selector: **Dev**, then **Held-out**.
- **Say exactly what the numbers say** (README "Results"):
  - **Dev:** adaptive 42/44 at $0.000401 per request vs always-strong 41/44 at $0.000584 → **31% cheaper**, same
    accuracy.
  - **Held-out** (frozen before pathway repair, the fast paths and memory were written): 19/20 vs 19/20 → **29%
    cheaper**.
  - **vs always-medium: no saving** (same accuracy, cost within 0.3% / 2.1%). Our medium tier is the strong model's
    own model at low effort.
  - **Latency:** the median is faster than always-strong (622 vs 777 ms dev), the average is slower (extra calls).
- **Confidence:** first-pass AUROC **0.91**. 61 of 64 answers were accepted first time, 96.7% of them correct. Both
  escalations fixed a wrong first answer.
- **Point out the footnotes:** real Groq prices with source + check date, $0 billed, the grader fix after the run
  (4 rows, all wrong → right, applied to every mode), hand audit 10/10.

### 4:40 – 5:00 · Close
> "A different graph and thinking budget per request, tools and vision only when needed, escalation only when the
> answer is weak, a hard budget stop, a memory that learns from its own outcomes, and every decision in a trace.
> Same accuracy as always using the strong model, at about 30% lower cost, also on cases it was never tuned on."

---

## What judges should notice (summary)

| Moment | Input | Graph | What it proves |
|---|---|---|---|
| 1 | Greeting | `llm_small · low`, 1 call | cheap path for easy requests |
| 1 | High-risk | `retrieve → llm_strong · high → verify` | strong model + reasoning effort + independent check; flags instead of pretending |
| 2 | Toyota warranty | `retrieve → llm_small`, 1 call | a weakly relevant document search does not trigger a costly escalation |
| 3 | TCP/UDP × 3 | 3c: `llm_small` instead of `llm_medium`, ★ LEARNED | label-free routing memory, shown in pathway, terminal, Why, Traces |
| optional | Voice (+ Audio) | `n0 transcribe → retrieve → llm_*` | audio processing only when the request has audio, then routed like text |
| — | Benchmark view | — | measured accuracy / cost / latency vs 3 fixed pipelines, dev and held-out separately |

Optional chips (if there is time): **HANDBOOK (2 DOCS)** = a real escalation (top_k 3 → 6 + small → medium → 150 kg and
600 requests/minute); **HANDBOOK (1-CALL BUDGET)** = the budget stop (`budget_exhausted`, LOW confidence, nothing
invented); **CALCULATION** = the safe calculator (5,636.36); **IMAGE** = vision only for images (14.40 EUR).

---

## Fallback: the API is rate-limited or the network is down

Signs: a request ends with `HTTP 429` / `rate limit`, or **unrecoverable error** ("every model call failed").
NeuroRoute never invents an answer in that case. Say so: it is a feature.

1. **Saved traces (no model calls needed):** open the **Traces** view. The warm-up run is listed there (newest first;
   real runs are not tagged MOCK; the MEMORY column shows the learned request). Click a trace: it renders the same
   Route chapters (pathway with replay, LEARNED tag, reasons, confidence). The Benchmark view works offline too.
   *Note:* `data/traces/` is git-ignored, so the saved traces exist only on the laptop that ran the warm-up.
2. **Backup video:** record the full script once with real calls before demo day (Windows: `Win + Alt + R` starts and
   stops Xbox Game Bar recording; the file lands in `Videos\Captures`).
3. **Last resort, mock mode:** set `NEUROROUTE_MOCK=true` in `.env` and restart the API. Graphs, reasons, the budget
   stop and the dashboard work offline, but every answer starts with `[MOCK]` and a MOCK banner shows. Say clearly
   that these are not real answers.
4. If only one model hits its daily limit: move that role to Gemini in `.env` (e.g. `MEDIUM_LLM_PROVIDER=gemini`,
   `MEDIUM_LLM_MODEL=gemini-3-flash-preview`) and restart the API.
