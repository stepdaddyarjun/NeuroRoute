"""Run the benchmark: every case in every mode, one at a time, then write the summary.

  .\\.venv\\Scripts\\python.exe scripts\\run_benchmark.py --mock --limit 5
  .\\.venv\\Scripts\\python.exe scripts\\run_benchmark.py --modes adaptive baseline_strong baseline_small ^
        --cases data\\eval\\cases.jsonl --out results\\<timestamp>

P11: several case files, e.g. --cases data\\eval\\cases.jsonl data\\eval\\heldout.jsonl. Every row is
tagged with its source (dev = cases.jsonl, heldout = heldout.jsonl); summaries report dev, held-out and combined.
Resume: run the same command with the same --out. Pairs that already have an "ok" row are skipped.
Mock and real rows are never mixed: a run directory is either mock or real.
Before running it prints an estimate of the model calls (planner dry run, no model call).
Outputs: results/<run>/raw/results.jsonl (git-ignored), summary.csv, summary.json, run.json.
"""
from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    modes = ["adaptive", "baseline_strong", "baseline_medium", "baseline_small"]
    # P10: adaptive_memory (adaptive + online routing memory, per-run memory.jsonl starting empty) on request
    ap.add_argument("--modes", nargs="+", default=modes, choices=modes + ["adaptive_memory"])
    ap.add_argument("--cases", type=Path, nargs="+", default=[ROOT / "data" / "eval" / "cases.jsonl"],
                    help="one or more case files (rows are tagged dev / heldout / <file stem>)")
    ap.add_argument("--out", type=Path, help="run directory (default results/<timestamp>); reuse it to resume")
    ap.add_argument("--limit", type=int, help="only the first N cases (after --ids)")
    ap.add_argument("--ids", nargs="+", help="only these case ids")
    ap.add_argument("--pause", type=float, default=None,
                    help="seconds to wait between requests (default 0 in mock, 2 in real mode)")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="force mock mode (no network, free)")
    mode.add_argument("--real", action="store_true", help="force real calls (keys from .env)")
    ap.add_argument("--estimate-only", action="store_true", help="print the call estimate and stop")
    ap.add_argument("--yes", action="store_true", help="real mode: do not ask for confirmation")
    ap.add_argument("--regrade", action="store_true",
                    help="re-grade the stored answers in --out with the current graders (no model calls) and stop")
    args = ap.parse_args(argv)
    if args.mock or args.real:
        os.environ["NEUROROUTE_MOCK"] = "true" if args.mock else "false"

    from neuroroute.benchmark.dataset import load_sources
    from neuroroute.benchmark.metrics import format_table, write_summary
    from neuroroute.benchmark.runner import (MixedRunError, benchmark_settings, estimate_calls, make_judge, regrade,
                                             run_benchmark)

    if args.regrade:
        if not args.out:
            print("--regrade needs --out <run directory>")
            return 2
        r = regrade(args.out, load_sources(args.cases)[0])
        print(f"Re-graded {args.out} with the current graders (no model calls): {r['changed']} of {r['rows']} "
              "rows changed grade (llm_judge rows kept).")
        print(format_table(write_summary(args.out)))
        return 0
    from neuroroute.core.config import ConfigError, load_settings
    from neuroroute.core.schemas import Mode
    from neuroroute.execution.graph import NeuroRouter

    settings = benchmark_settings(load_settings())   # provider fallback OFF: every row is the configured model
    if not settings.mock:
        problems = settings.real_mode_problems()
        if problems:
            print("Real mode is not ready:", problems)
            return 2
    cases, sources = load_sources(args.cases)
    if args.ids:
        wanted = set(args.ids)
        cases = [c for c in cases if c.id in wanted]
    if args.limit:
        cases = cases[:args.limit]
    modes = [Mode(m) for m in args.modes]
    out = args.out or ROOT / "results" / datetime.now().strftime("%Y%m%d-%H%M%S")
    pause = args.pause if args.pause is not None else (0.0 if settings.mock else 2.0)

    router = NeuroRouter(settings)
    est = estimate_calls(router, cases, modes)
    per_src = {s: sum(1 for c in cases if sources[c.id] == s) for s in dict.fromkeys(sources.values())}
    print(f"{'MOCK' if settings.mock else 'REAL'} benchmark: {len(cases)} cases "
          f"({', '.join(f'{n} {s}' for s, n in per_src.items())}) x {len(modes)} modes "
          f"({', '.join(m.value for m in modes)}) -> {out}")
    print(f"Estimated model calls: {est['min_calls']}-{est['max_calls']} (incl. llm_judge calls; already-done pairs "
          "are skipped, so a resume makes fewer).")
    if args.estimate_only:
        return 0
    if not settings.mock and not args.yes:
        if input("Real API calls (free tier = $0 billed). Continue? [y/N] ").strip().lower() != "y":
            print("Cancelled.")
            return 1

    try:
        result = run_benchmark(router, cases, modes, out, cases_path=args.cases, sources=sources, judge=make_judge(settings),
                               pause_s=pause)
    except MixedRunError as exc:
        print(f"REFUSED: {exc}")
        return 3
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 2
    summary = write_summary(out)
    print()
    print(format_table(summary))
    print(f"\nWrote {out / 'summary.csv'} and {out / 'summary.json'} (raw rows: {out / 'raw' / 'results.jsonl'})")
    if result["stopped"]:
        print(f"NOT FINISHED: {result['stopped']}")
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
