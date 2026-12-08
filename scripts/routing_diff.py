"""Rebuild the 64 final-1 plans with today's code and compare them with what final-1 recorded. No model call.

  .\\.venv\\Scripts\\python.exe scripts\\routing_diff.py --policy v1                 # table + "N of 64 plans changed"
  .\\.venv\\Scripts\\python.exe scripts\\routing_diff.py --policy v1 --expect-zero   # exit 1 if any plan changed
  .\\.venv\\Scripts\\python.exe scripts\\routing_diff.py --snapshot                  # one time: copy the full final-1
                                                                                   # plans out of data/traces/
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.matrix.routing_diff import (POLICIES, ROOT, SNAPSHOT_PATH, format_diff,  # noqa: E402
                                            routing_diff, snapshot_from_traces)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--policy", default="v1", choices=POLICIES)
    ap.add_argument("--expect-zero", action="store_true", help="exit 1 if any plan changed")
    ap.add_argument("--snapshot", action="store_true",
                    help="write data/matrix/final1_plans.jsonl from the local trace files, then stop")
    args = ap.parse_args(argv)

    if args.snapshot:
        rows = snapshot_from_traces(sorted((ROOT / "data" / "traces").glob("*.jsonl")))
        SNAPSHOT_PATH.parent.mkdir(parents=True, exist_ok=True)
        SNAPSHOT_PATH.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8",
                                 newline="\n")
        print(f"wrote {len(rows)} final-1 plans to {SNAPSHOT_PATH.relative_to(ROOT)}")
        return 0

    rows, had_snapshot = routing_diff(args.policy)
    print(f"policy {args.policy}, dry run (no model called)")
    print(format_diff(rows, had_snapshot))
    changed = sum(r.changed for r in rows)
    if args.expect_zero and changed:
        print(f"FAIL: expected 0 changed plans, got {changed}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
