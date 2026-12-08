"""Outcome-matrix report: summary.json, 3 charts, an audit sheet. No model call.

  .\\.venv\\Scripts\\python.exe scripts\\matrix_report.py                         # results/matrix-1
  .\\.venv\\Scripts\\python.exe scripts\\matrix_report.py results\\matrix-1-mock  # the mock dry run
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.matrix.report import TIERS, report  # noqa: E402
from neuroroute.matrix.sources import ROOT, load_questions  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", nargs="?", type=Path, default=ROOT / "results" / "matrix-1")
    args = ap.parse_args(argv)
    qs = {q.id: q.model_dump() for q in load_questions()}
    s = report(args.out_dir, qs)
    print(s["label"])
    print(f"rows {s['rows']} (ok {s['rows_ok']}), complete questions {s['complete_questions']} "
          f"{s['complete_by_split']}, image rows left out {s['image_rows_left_out']}")
    head = f"{'':<12}{'n':>4}  " + "  ".join(f"{t:>14}" for t in TIERS) + f"  {'oracle':>14}  s<L%  s>L%"
    print(head)
    for name, b in [("overall", s["overall"])] + sorted(s["by_source"].items()):
        if not b.get("questions"):
            continue
        cells = [f"{b['tiers'][t]['accuracy_pct']:>5.1f}% ${b['tiers'][t]['avg_cost_usd']:.5f}" for t in TIERS]
        o = b["oracle"]
        print(f"{name:<12}{b['questions']:>4}  " + "  ".join(cells) + f"  {o['accuracy_pct']:>5.1f}% "
              f"${o['avg_cost_usd']:.5f}  {b['small_fails_strong_right_pct']:>4.1f}  {b['small_right_strong_fails_pct']:>4.1f}")
    print("s<L% = small wrong, strong right; s>L% = small right, strong wrong. Cost = estimated at reference prices.")
    print(f"verifier on small answer: {json.dumps(s['verifier_on_small_answer'])}")
    print(f"audit sheet: {s['audit_sheet_rows']} rows -> {args.out_dir / 'audit_sheet.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
