"""Reprice a recorded benchmark run with the current config/pricing.yaml (no model calls, $0).

  .\\.venv\\Scripts\\python.exe scripts\\reprice_run.py results\\full-1 results\\full-1-repriced

Reads results/<src>/raw/results.jsonl and the saved traces (data/traces/, for per-node tokens), writes a NEW
directory with recomputed costs (old cost kept per row as estimated_cost_usd_before_reprice), summary.json/csv and
charts. The source run is not touched. Rows that can't be repriced exactly are listed and left out.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("src", type=Path)
    ap.add_argument("dst", type=Path)
    ap.add_argument("--note", default="config/pricing.yaml, Groq prices checked 2026-12-04 (repriced; no new calls)")
    args = ap.parse_args(argv)
    from neuroroute.benchmark.charts import make_charts
    from neuroroute.benchmark.metrics import format_table, write_summary
    from neuroroute.benchmark.reprice import reprice_run
    from neuroroute.core.config import DEFAULT_PRICING_PATH
    from neuroroute.core.pricing import PriceTable

    try:
        rep = reprice_run(args.src, args.dst, PriceTable.load(), pricing_path=DEFAULT_PRICING_PATH,
                          prices_note=args.note)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ERROR: {exc}")
        return 2
    print(f"{rep['rows']} rows, {rep['traces_found']} traces found; methods: {rep['methods']}")
    if rep["not_repriced"]:
        print(f"NOT repriced (left out of the metrics): {rep['not_repriced']}")
    s = write_summary(args.dst)
    for p in make_charts(args.dst):
        print(f"wrote {p}")
    print()
    print(format_table(s))
    a = s["metrics"].get("adaptive", {})
    for ref in ("baseline_strong", "baseline_medium"):
        v = a.get(f"cost_reduction_pct_vs_{ref}")
        if ref in s["metrics"]:
            print(f"adaptive vs {ref}: cost reduction {v:+.1f}% (negative = adaptive costs MORE)" if v is not None
                  else f"adaptive vs {ref}: no cost figure")
        else:
            print(f"adaptive vs {ref}: this run has no {ref} rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
