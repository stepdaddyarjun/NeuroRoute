"""Make the benchmark charts for one run directory (reads summary.json + raw rows; no model calls).

  .\\.venv\\Scripts\\python.exe scripts\\make_charts.py results\\<run>

Writes results/<run>/charts/: accuracy_vs_cost.png, latency_by_mode.png, cost_by_category.png,
escalation_breakdown.png. Mock runs say MOCK DATA in every chart title.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    args = ap.parse_args(argv)
    from neuroroute.benchmark.charts import make_charts
    from neuroroute.benchmark.metrics import write_summary

    if not (args.run_dir / "raw" / "results.jsonl").is_file():
        print(f"No raw results in {args.run_dir}")
        return 2
    write_summary(args.run_dir)            # always chart the latest rows
    for p in make_charts(args.run_dir):
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
