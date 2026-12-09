# Benchmarking

How to run the benchmark, reprice a run, audit a sample, and estimate what NeuroRoute would do with your own traffic.
Results already recorded are in [RESULTS.md](RESULTS.md).

## Run the benchmark

By default this runs the 44 dev cases x 4 modes: adaptive, baseline_strong, baseline_medium, baseline_small.

```powershell
# offline pipeline check: mock numbers are meaningless and labelled MOCK
.\.venv\Scripts\python.exe scripts\run_benchmark.py --mock --limit 5 --out results\my-mock-check
# a real run on dev + held-out, 5 modes. It prints a call estimate and asks before any call.
.\.venv\Scripts\python.exe scripts\run_benchmark.py --real --cases data\eval\cases.jsonl data\eval\heldout.jsonl --modes adaptive adaptive_memory baseline_strong baseline_medium baseline_small --out results\my-run
.\.venv\Scripts\python.exe scripts\make_charts.py results\my-run
.\.venv\Scripts\python.exe scripts\audit_sample.py results\my-run     # 10 rows to check by hand -> AUDIT.md
```

The real command above uses the same cases and modes as the recorded `results/final-1` run. Always write a new run
to a new folder: `results/final-1` and `results/final-2` hold recorded results.

- **Several case files** can be given, as above. Every row is tagged `dev` or `heldout`, and `summary.json` reports
  dev, held-out and combined separately. It also reports the learning curve when the run has `adaptive` and
  `adaptive_memory`, and the confidence quality of the adaptive modes.
- **Resume.** If a free-tier rate limit stops the run, run the same command again. Finished pairs are skipped.
- **`--pause 15`** waits between calls if the tokens-per-minute limit keeps tripping.
- Benchmarks always run with the answer cache and the backup models switched off, whatever `.env` says.
  `run.json` records `cache: false, fallback: false`.

## Reprice a recorded run

After a price change, recompute costs without any model call. This writes a new folder and leaves the source
untouched:

```powershell
.\.venv\Scripts\python.exe scripts\reprice_run.py results\full-1 results\full-1-repriced
```

## Check that the default routing did not change

```powershell
.\.venv\Scripts\python.exe scripts\routing_diff.py --policy v1 --expect-zero
```

This rebuilds the 64 final-1 plans with today's code under policy `v1`, with no model call, and exits 1 if any
plan differs from what final-1 recorded.

## Live end-to-end check

```powershell
.\.venv\Scripts\python.exe scripts\live_check.py --plan      # the 20 questions + call estimate, no call
.\.venv\Scripts\python.exe scripts\live_check.py             # mock dry run -> results\final-2-mock
```

The recorded real run is [`results/final-2`](../results/final-2/COMPARE.md).

## For teams: replay your own traffic

What would NeuroRoute do with **your** traffic? This costs $0 and makes no model call.

Drop a CSV (column `prompt`) or JSONL file of up to 2,000 prompts on the **YOUR TRAFFIC** page, or send it to
`POST /replay/estimate`. Every prompt is planned by the same $0 planner as the live preview. You get:

- the tier mix and the tools it would use;
- the high-risk prompts, with the words that triggered them;
- an **estimated** bill per 1,000 requests and per month vs always-small, -medium and -strong, with a 10th-90th
  percentile band from the real token spread in the outcome matrix;
- a **predicted** accuracy from the learned router's p(correct).

The file is processed in memory only: never written to disk, traces or logs. The page opens with a built-in
example (12 synthetic questions: each one's route, then the bill scaled to your monthly volume), and two more
synthetic example files are one click away.

On the synthetic support-desk sample, NeuroRoute is projected cheaper than always-strong but more expensive than
always-small and always-medium. The verifier on high-risk prompts is most of the difference.

Code and tests: [`neuroroute/api/replay.py`](../neuroroute/api/replay.py),
[`tests/test_replay.py`](../tests/test_replay.py), [samples](../neuroroute/web/samples/).
