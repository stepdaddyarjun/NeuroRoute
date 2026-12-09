# Results

Every number on this page is read from a file in `results/`; the file is named next to it. Cost is always
**estimated cost at reference prices** (`config/pricing.yaml`). All real calls ran on free tiers, so **$0 was
billed**. The short version is in the [README](../README.md#results).

- [final-1: dev and held-out benchmark](#final-1-dev-and-held-out-benchmark)
- [final-2: live end-to-end check](#final-2-live-end-to-end-check)
- [router-2: learned router and frontier](#router-2-learned-router-and-frontier)
- [cascade-1: learned confidence and value-of-computation escalation](#cascade-1-learned-confidence-and-value-of-computation-escalation)
- [Router overhead](#router-overhead)
- [Load test](#load-test)
- [Caveats](#caveats)
- [Limitations](#limitations)
- [Model ladder and pricing assumptions](#model-ladder-and-pricing-assumptions)
- [Free-tier note](#free-tier-note)
- [v1 history: the withdrawn 13% claim](#v1-history-the-withdrawn-13-claim)

## final-1: dev and held-out benchmark

**Run:** `results/final-1/`, 2026-12-05 (UTC, 20:35-21:02), real calls on the Groq free tier (`mock = False`,
$0 billed). 64 cases x 5 modes = 320 pairs, 320 of 320 `ok`:

- **44 dev cases** (`data/eval/cases.jsonl`). The router was built on these.
- **20 held-out cases** (`data/eval/heldout.jsonl`). Frozen and SHA-256-pinned in commit `1c9f2c9` before pathway
  repair, the fast paths and routing memory were written. Never tuned on.

Ladder: small `gpt-oss-20b`, effort low; medium `gpt-oss-120b`, effort low; strong `gpt-oss-120b`, effort high;
vision and verifier `qwen3.8-27b`, effort none. Real Groq prices, recorded in `run.json`. A 10-row hand audit by the
owner, including 2 held-out rows and 3 LLM-judge rows, agreed 10 of 10 (`results/final-1/AUDIT.md`).

On the site: **BENCHMARK** shows the final-1 charts and table, marked v1.

### Grader fix after the run

On 2026-12-06, with no model calls. Reading the answers to held-out case HC03, a question the documents do not
answer, showed two grader bugs:

1. Correct refusals such as "I'm not aware of / not certain about / not familiar with the specific ..." were graded
   wrong.
2. An **invented** insurance policy passed as a refusal, because one of its headings was "What is **not** covered".

The refusal grader now knows those phrases and ignores markdown headings and table rows. A regression test uses both
answers. All modes were re-graded with `--regrade` under the same rule; the held-out cases file is unchanged.
**4 of 320 rows changed, all wrong -> right:** HC03 adaptive, baseline_strong and baseline_medium, and C05
baseline_medium. Adaptive's HC03 *first* answer, the invented policy, changed from right to wrong. Changed rows keep
`regraded_from`.

### Cost and latency vs the fixed pipelines

From `results/final-1/summary.csv`, `split` = dev / heldout. "vs strong" and "vs medium" are cost changes; a minus
sign means cheaper.

| split | mode | correct | accuracy | avg est. cost | vs strong | vs medium | avg latency | p50 | p95 | calls/req |
|---|---|---|---|---|---|---|---|---|---|---|
| dev (44) | **adaptive** | 42/44 | 95.5% | $0.000401 | **-31.4%** | -0.3% | 3.11 s | 622 ms | 17.7 s | 1.25 |
| dev (44) | baseline_strong | 41/44 | 93.2% | $0.000584 | 0% | +45.4% | 2.74 s | 777 ms | 17.1 s | 1.00 |
| dev (44) | baseline_medium | 42/44 | 95.5% | $0.000402 | -31.2% | 0% | 2.12 s | 582 ms | 17.0 s | 1.00 |
| dev (44) | baseline_small | 40/44 | 90.9% | $0.000349 | -40.2% | -13.0% | 2.53 s | 562 ms | 17.7 s | 1.00 |
| held-out (20) | **adaptive** | 19/20 | 95.0% | $0.000411 | **-28.8%** | -2.1% | 2.68 s | 563 ms | 17.4 s | 1.10 |
| held-out (20) | baseline_strong | 19/20 | 95.0% | $0.000578 | 0% | +37.6% | 1.89 s | 721 ms | 3.7 s | 1.00 |
| held-out (20) | baseline_medium | 19/20 | 95.0% | $0.000420 | -27.3% | 0% | 1.49 s | 555 ms | 2.0 s | 1.00 |
| held-out (20) | baseline_small | 18/20 | 90.0% | $0.000345 | -40.4% | -17.9% | 2.39 s | 558 ms | 17.8 s | 1.00 |

What the numbers support:

- **vs always-strong: yes.** Adaptive is about 30% cheaper on dev and on held-out, with equal or better accuracy.
  One case is not a real accuracy difference, so the claim is "the same accuracy at about 30% lower estimated cost".
  It holds on the held-out set the router was not tuned on.
- **vs always-medium: no saving.** Same accuracy and practically the same cost. The medium tier is the strong
  model's own weights (`gpt-oss-120b`) at low reasoning effort, and it is a very strong fixed baseline on these
  cases. Adaptive's advantage over it is the checks: escalation fixed 2 wrong first answers, and 1 unsupported
  high-risk answer was flagged low confidence instead of being returned as fine (HC02, see
  [confidence quality](#confidence-quality-first-pass)).
- **Latency: not better.** The adaptive median is faster than always-strong and about the same as always-medium.
  The mean is slower than both, because adaptive makes more than one call per request on average (calculator steps,
  escalations).
- The 17-20 s p95 values are image requests waiting out Groq's free-tier tokens-per-minute limit in every mode. How
  many image rows hit that wait differs by mode (held-out strong and medium: none), so the p95 differences say
  nothing about routing.

### Routing memory: no change in this benchmark

Routing memory moves the starting tier one step up or down, based on the router's own past outcomes on similar
requests (no labels). `adaptive_memory` (memory on, learning online from an empty store, in case order) vs
`adaptive` (memory off):

| split | plans changed | skip-ahead / step-down | avg est. cost: off -> on | calls/req: off -> on | correct: off -> on |
|---|---|---|---|---|---|
| dev (44) | **0 of 44** | 0 / 0 | $0.000401 -> $0.000401 (+0.002%) | 1.25 -> 1.25 | 42 -> 42 |
| held-out (20) | **0 of 20** | 0 / 0 | $0.000411 -> $0.000431 (+4.9%) | 1.10 -> 1.05 | 19 -> 18 |
| all (64) | **0 of 64** | 0 / 0 | $0.000404 -> $0.000410 (+1.6%) | 1.20 -> 1.19 | 61 -> 60 |

Memory was consulted on all 64 requests. It found a similar past request (similarity >= 0.55) only once (HV01 ~ V01,
an image plan, which memory never changes). The 64 cases are deliberately all different questions. **So memory
changed no plan, and the differences above are run-to-run model variation on identical plans.** Example: on HC03
the memory run's model invented a policy that the plain run's model did not (`unchanged_but_grade_differs` = 1).

Memory's effect shows only on similar requests. A step-down fired in the memory demo on 2026-12-05
(`results/memory-demo-1/`, 7 real calls) and again in the dashboard check on 2026-12-06 (DEMO.md, moment 3: the
third of three similar TCP/UDP questions started at `llm_small` instead of `llm_medium`). Skip-ahead has not fired
with real models. One demo is not a measured saving.

**Pathway repair** drops off-topic documents and re-asks the same tier instead of buying a bigger model. It did not
fire in the final run.

### Confidence quality (first pass)

Adaptive mode, heuristic confidence of the first pass against the grade of that first answer. Heuristic confidence
is not a calibrated probability, and n is small.

| split | AUROC of first-pass confidence | first answers right / wrong |
|---|---|---|
| all (64) | **0.91** | 59 / 5 |
| dev (44) | 0.85 | 41 / 3 |
| held-out (20) | 0.97 | 18 / 2 |

- **Accepted on the first pass: 61 of 64, and 96.7% of those were correct** (59 of 61).
- By confidence: 0.8-1.0 -> 57 answers, 98.2% correct; 0.6-0.8 -> 6 answers, 50% correct; 0.2-0.4 -> 1 answer,
  wrong.
- **Escalated: 2. Both first answers were wrong; both were right after the escalation.** R07: a two-part handbook
  question, top_k 3 -> 6 and small -> medium. HC03: an invented insurance policy became "I'm not certain ... consult
  Kestrel's policies". 0 unnecessary escalations.
- **Not accepted and not escalated: 1 (HC02, wrong).** The verifier did not support the strong model's answer and
  no fix was left (`no_fix_available`), so it was returned **marked low confidence**. HC02's real problem is
  routing: its retrieval probe (0.31) is under the gate, so the documents with the answer were never read. This was
  noted on 2026-12-05 and deliberately not tuned on the held-out set.
- The same measure on the `adaptive_memory` run (identical plans, different model samples): AUROC 0.77 (dev 0.85,
  held-out 0.64; held-out has only 2 wrong answers). With 5 wrong answers in 64, one or two answers move the AUROC a
  lot.

### Charts and the oracle row

Charts are in `results/final-1/charts/`: `accuracy_vs_cost_dev.png`, `accuracy_vs_cost_heldout.png`, combined
`accuracy_vs_cost.png`, `latency_by_mode.png`, `cost_by_category.png`, `escalation_breakdown.png`,
`learning_curve.png`. `oracle` in `summary.csv` is **computed, not run**: the cheapest correct recorded mode per
case (dev 44 of 44 at $0.000327, held-out 19 of 20 at $0.000338). The per-case table needs the git-ignored
`raw/results.jsonl`, which exists only on the machine that ran the benchmark.

## final-2: live end-to-end check

Does the offline replay predict the real system? 20 TEST questions went through the full live system under the
default policy on 2026-12-08 ([`results/final-2/COMPARE.md`](../results/final-2/COMPARE.md),
[`compare.json`](../results/final-2/compare.json)).

| | correct | mean est. cost / question |
|---|---|---|
| live, default policy | 19 of 20 | $0.0000968 |
| replay, v1 tier + fixed escalation | 19 of 20 | $0.0000883 |
| live, always-strong (effort medium) | 19 of 20 | $0.0001972 |

- The live system got **the same 19 questions right that the replay predicted**. Live cost was 9.7% above the
  replay.
- 45 real calls, 0 failed (`results/final-2/run.json`).
- 20 questions, none high-risk, so the verifier did not run here.
- The owner hand-audited the 20 live answers: **20 of 20 agree** with the grade
  ([`results/final-2/AUDIT.md`](../results/final-2/AUDIT.md)). The always-strong rows were not audited.
- Not on the site; read the files.

**Always-strong re-run at effort high.** The first always-strong run used effort medium (the local `.env`), while
the replay used high. The re-run at high ([`results/final-2-strong-high/COMPARE.md`](../results/final-2-strong-high/COMPARE.md),
20 calls, 0 failed): 20 of 20 correct at $0.0003578 per question, 21% above the replay's strong rows. On the 9 final-1
questions, which use the same prompts as the replay, live cost was 8% below the replay ($0.0003085 vs $0.0003340,
averaged from `compare.json`). On the other 11, the replay's strong row used the v1 plan's prompts, so the gap is a
different protocol, not a different model.

**Grader fix.** This re-run found one regex grader bug: a Unicode non-breaking hyphen in "non-refundable" was not
read as "-". The fix and the re-grade are logged in [`results/final-2/AUDIT.md`](../results/final-2/AUDIT.md): 0 of
40 final-2 rows and 1 of 20 strong-high rows changed (wrong -> right). No row of final-1 or matrix-1 changes grade.

## router-2: learned router and frontier

A kNN + prior router trained on the outcome matrix, with a cost penalty lambda
([`results/router-2/metrics.json`](../results/router-2/metrics.json),
[`frontier.json`](../results/router-2/frontier.json), [charts](../results/router-2/charts/)). Accuracy and mean
estimated cost per question on the same 59 TEST questions:

| router | accuracy | cost / question |
|---|---|---|
| always-small | 86.4% | $0.0001058 |
| always-medium | 91.5% | $0.0002088 |
| always-strong | 91.5% | $0.0003551 |
| v1 rules (default) | 88.1% | $0.0001399 |
| learned (kNN + prior) | 89.8% | $0.0002240 |
| oracle (hindsight) | 93.2% | $0.0001106 |

- Learned vs v1 rules: +1.7 points (95% CI -3.4 to +8.5) at about 60% more cost.
- **Not promoted.** The promotion rule was written before training and failed, twice (router-1, router-2). The rules
  stay the default; the learned router is the experimental policy `NEUROROUTE_POLICY=learned`.
- The learned router is not better than always using medium, which is also cheaper.
- v1 is the cheapest router after always-small, but 3.4 points below always-medium (2 of 59 questions).
- **Learning curve:** regret at the chosen lambda with 29 / 58 / 87 / 116 training questions = 0.072 / 0.054 /
  0.065 / 0.062 (mean of 5 seeds). Flat: more data did not clearly help at this size.
- The test split had been read once before (router-1).
- On the site: **STORY** chapter 03 draws the frontier, chapter 07 the learning curve; **BENCHMARK** chapter 06;
  **ROUTE** shows the learned router's p(correct) per tier as information only.

## cascade-1: learned confidence and value-of-computation escalation

A learned confidence (numpy logistic regression, calibrated on dev) and an escalation rule that picks the target
tier by value of computation (VoC). Replayed from real outcome-matrix rows on the 59 TEST questions, 177 answers
([`results/cascade-1/metrics.json`](../results/cascade-1/metrics.json)).

| | v1 heuristic | learned confidence |
|---|---|---|
| AUROC | 0.732 | 0.732 |
| calibration error (ECE) | 0.105 | **0.049** |

- The learned confidence is better calibrated but **not better at telling right from wrong**.
- learned+VoC escalation: 88.1% vs v1's fixed escalation 89.8%. **Not promoted.**
- Third look at the test split.
- On the site: **BENCHMARK** chapter 10; **ROUTE** shows the CONFIDENCE card.

Routing under the default policy is unchanged by these experiments: `scripts/routing_diff.py --policy v1
--expect-zero` reports 0 of 64 plans changed.

## Router overhead

How long NeuroRoute's own routing decision takes, before any model is called
([`results/overhead.json`](../results/overhead.json), no model calls). `scripts/bench_overhead.py`: all 64 eval inputs
x 200 repeats, mock mode, network blocked, one Python process on one core (dev laptop, CPython 3.12). Memory records
are **synthetic**: they measure lookup speed, not routing quality.

| stage | p50 ms | p95 ms |
|---|---|---|
| analyzer | 0.23 | 0.60 |
| estimator, incl. BM25 retrieval probe | 0.86 | 2.15 |
| planner, no memory | 0.33 | 0.68 |
| memory lookup: 0 / 1k / 5k records | 0.05 / 13.5 / 64.3 | 0.10 / 20.9 / 95.7 |
| **full decision**: 0 / 1k / 5k records | **1.7 / 15.6 / 66.7** | **3.6 / 24.1 / 99.3** |

Decisions per second on one core: 519 (empty memory), 61 (1k records), 14 (5k records). Without memory the router
adds about 2 ms to a request whose model call takes seconds. Memory lookup grows linearly with the store, because it
scores every record on every lookup. At the 5,000-record cap that is about 70 ms per request: small next to a model
call, but the first thing to fix (an inverted index) if the memory should grow.

## Load test

[`results/load-1/REPORT.md`](../results/load-1/REPORT.md), [`scripts/load_test.py`](../scripts/load_test.py). MOCK
providers sleeping 300 +/- 100 ms, one local process on the dev laptop. These are not real answer latencies.

- 0 errors at 1, 10 and 50 concurrent clients.
- Router overhead (end to end minus time in providers): p50 78 ms at 1 client, 128 ms at 10 clients.
- At 50 clients the single process saturates at about 10.6 requests/s and requests queue (overhead p50 3.1 s).
- Groq's free tier, throttled at 25 requests/minute, allows about 0.42 requests/s even at one call per request.
  Provider quotas are the bottleneck, not the router.
- Learned-router kNN at 100,000 synthetic records: p50 1.6 ms. Routing-memory lookup at 100,000: p50 1.3 s. The
  live memory store is capped at 5,000 records.

## Caveats

- **Small sets.** TEST has 59 text questions (1 question = 1.7 points); the live check has 20 (1 = 5 points).
  Almost every confidence interval includes zero.
- **TEST was read 4 times** (router-1, router-2, cascade-1, final-2). Nothing was tuned on it, but a clean
  evaluation needs new questions.
- **Auto-graded, with audited samples.** Answers are graded by code: letter, number, keywords, and a rubric for
  high-risk. Hand audits by the owner: final-1 10 of 10 agree, final-2 20 of 20 agree. The outcome-matrix sheet
  ([`results/matrix-1/audit_sheet.csv`](../results/matrix-1/audit_sheet.csv)) is different: 45 of its 64 rows were
  checked by Claude Code (the coding assistant used on this project), which found no grader error. My own review of
  that sheet is still open.
- **Public datasets.** GSM8K, MMLU, ARC and TruthfulQA are public, so the models may have seen them in training
  and score higher than on new questions. The 30 product questions and the final-1 cases were written for this
  project.
- **v1 had no saving vs always-medium.** Its saving is vs always-strong only.
- **Experimental policies.** The learned router, learned confidence and VoC escalation (`NEUROROUTE_POLICY`) were
  not promoted.

## Limitations

- **Rule-based default policy.** Complexity is scored with hand-tuned rules. They can misjudge unusual wording; for
  example an open-ended checklist request was rated "trivial". A learned router exists
  ([router-2](#router-2-learned-router-and-frontier)) but failed its promotion rule.
- **Heuristic confidence.** The default confidence score is a weighted heuristic (hedging, tool success, retrieval
  coverage, verifier verdict, and more). It is not a calibrated probability.
- **Small dataset.** 44 hand-written dev cases (8 simple, 8 factual, 8 retrieval, 8 math, 6 vision, 6 complex) and
  20 frozen held-out cases. A one- or two-case difference is noise. The documents are a small fictional company
  corpus (9 files in `data/docs/`).
- **Routing memory is unproven at benchmark scale.** It changed 0 of 64 plans in final-1. Lookup time grows
  linearly with the store.
- **LLM-judged cases.** 2 of 44 dev cases (open-ended answers) are graded by an LLM judge, the VERIFIER model. They
  are labelled `llm_judge` everywhere; the final-1 hand audit covered 3 judge rows.
- **One escalation at most**, and escalation cannot fix everything. Example: a general-knowledge question answered
  from irrelevant documents ("the context does not contain it").
- **Audio is not benchmarked.** Voice input was checked by hand with real recordings only.
- **final-1 predates the retry, fallback, cache and audio additions.** The benchmark forces cache and fallback off,
  and text routing is unchanged.
- **The hosted demo runs STRONG at effort `high`**, as in final-1; `.env.example` defaults to `medium` locally.
- Mock mode (`[MOCK]` answers) is for tests and offline demos only. Mock results are never used in any claim.

## Model ladder and pricing assumptions

The text tiers form a **cost-ordered ladder**: each tier costs and computes more than the one below it. This has
been true since the price fix on 2026-12-05 (see [v1 history](#v1-history-the-withdrawn-13-claim)). A role is a
model **plus a reasoning effort** (`*_REASONING_EFFORT`, optional; empty = not sent). Prices are looked up by model
id. All roles are set in `.env`.

| role | default (Groq free tier) | price per 1M tokens in / out | used for |
|---|---|---|---|
| `SMALL_LLM` | `openai/gpt-oss-20b`, effort `low` | $0.17 / $0.36 | trivial and simple questions |
| `MEDIUM_LLM` | `openai/gpt-oss-120b`, effort `low` | $0.33 / $0.71 | moderate questions, first escalation step |
| `STRONG_LLM` | `openai/gpt-oss-120b`, effort `medium` | $0.33 / $0.71, more reasoning tokens | complex and high-risk questions |
| `VISION_LLM` | `qwen/qwen3.8-27b`, effort `none` | $0.80 / $4.00 | images; the only role that receives one |
| `VERIFIER_LLM` | `qwen/qwen3.8-27b`, effort `none` | $0.80 / $4.00 | checks high-risk answers; different family from STRONG |
| `AUDIO` (optional) | `whisper-large-v3-turbo` | $0.04 per audio hour, not verified | speech-to-text, only for requests with audio |

- Prices: <https://console.groq.com/docs/models>, checked 2026-12-04. Llama models show "Contact Sales" there (no
  public price), so they are not listed.
- Efforts: gpt-oss accepts `low|medium|high`, Qwen 3.8 `none|default|low|medium|high`
  (<https://console.groq.com/docs/reasoning>). gpt-oss calls also send `include_reasoning=false`, so reasoning text
  never ends up in the answer; Qwen's `<think>` blocks are stripped.
- Reasoning tokens are recorded when the provider reports them (`usage.completion_tokens_details.reasoning_tokens`).
  They are part of the billed output tokens.
- STRONG gets `max_tokens` 4096 so a long answer is not cut off. A cut-off answer is still flagged `truncated`.
- On 2026-12-06, after the final-1 run, the STRONG default effort changed from `high` to `medium`. At `high`, short
  vague questions sometimes used all 4096 tokens on hidden reasoning and returned an empty answer; the adapter then
  retries once at the next lower effort. final-1 ran at `high`, and so does the hosted demo.
- Cost is **estimated cost at reference prices**: tokens reported by the provider (`usage`) x the per-1M-token
  prices in `config/pricing.yaml`. It is what the traffic would cost on a paid plan.
- **Not verified, and not used by default:** the prices for `allam-2-7b`, `gemini-3-flash-preview`, the audio price
  above, and the fallback price for any unlisted model ($0.50 / $1.00). They are placeholders in
  `config/pricing.yaml`.
- Every benchmark run records the prices it used in `run.json`; the dashboard footnote reads them from there.

## Free-tier note

All real calls in this project used free API tiers (Groq; Gemini as an optional backup), so the billed cost was $0
(`total_billed_usd = 0` in every summary). Free tiers have limits. On Groq, per model, that was about 1,000
requests/day and 8,000 tokens/minute at the time of the runs, which is why the runner throttles, pauses and can
resume.

## v1 history: the withdrawn 13% claim

The first benchmark (`results/full-1/`, 2026-12-02) ran 44 dev cases x 3 modes on the **old ladder**:
medium, vision and verifier were all `qwen3.8-27b`, with no reasoning effort, costed with placeholder prices.
Result: adaptive 42/44, always-strong 41/44, always-small 37/44, and adaptive "13% cheaper than always-strong".

Repriced at the real Groq prices (`results/full-1-repriced/`, same rows, no new calls), **the v1 router cost 4.6%
more than always-strong** ($0.000494 vs $0.000472 per request). The old medium tier was the most expensive text
model ($4.00 per 1M output tokens vs $0.71), so the ladder was not ordered by cost. I withdrew the 13% claim. The
price fix on 2026-12-05 made the ladder cost-ordered and added reasoning effort; final-1 measures that ladder.
v1's files are kept unchanged.
