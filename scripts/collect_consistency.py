"""Collect ONE extra small answer (temperature 0.7) per chosen question: the self-consistency evidence.

Chosen questions: every complete TEST text question + 60 train/dev questions (seeded draw; ids only).

MOCK by default (no network, no cost):
  .\\.venv\\Scripts\\python.exe scripts\\collect_consistency.py --mock                 # mock run -> results/matrix-1-mock
  .\\.venv\\Scripts\\python.exe scripts\\collect_consistency.py --plan                 # count the calls, call nothing

REAL calls need NEUROROUTE_MOCK=false in .env AND --real (it refuses otherwise):
  .\\.venv\\Scripts\\python.exe scripts\\collect_consistency.py --real --pilot --resume   # 5 questions
  .\\.venv\\Scripts\\python.exe scripts\\collect_consistency.py --real --resume           # the rest
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.benchmark.runner import benchmark_settings  # noqa: E402
from neuroroute.core.config import load_settings  # noqa: E402
from neuroroute.core.schemas import ModelRole  # noqa: E402
from neuroroute.learning.confidence_data import consistency_targets  # noqa: E402
from neuroroute.matrix.consistency import (FILE, ConsistencyCollector, complete_ids, done_ids,  # noqa: E402
                                           stored_small_rows, summary_line)
from neuroroute.matrix.quota import QuotaGuard  # noqa: E402
from neuroroute.matrix.sources import MATRIX_DIR, ROOT, load_questions  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from collect_matrix import split_map  # noqa: E402

MATRIX = ROOT / "results" / "matrix-1"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="output folder (default results/matrix-1, mock: results/matrix-1-mock)")
    ap.add_argument("--mock", action="store_true", help="force mock mode (no network)")
    ap.add_argument("--real", action="store_true", help="required for real API calls (NEUROROUTE_MOCK=false)")
    ap.add_argument("--resume", action="store_true", help="skip questions already in consistency.jsonl")
    ap.add_argument("--pilot", action="store_true", help="only the first 5 questions still to do")
    ap.add_argument("--max-questions", type=int)
    ap.add_argument("--plan", action="store_true", help="print the calls that would be made, call nothing")
    args = ap.parse_args(argv)

    settings = load_settings()
    if args.mock:
        settings = settings.model_copy(update={"mock": True})
    settings = benchmark_settings(settings)            # provider fallback OFF
    out_dir = args.out or ROOT / "results" / ("matrix-1-mock" if settings.mock else "matrix-1")
    if not settings.mock and not args.real and not args.plan:
        print("NEUROROUTE_MOCK is false: real API calls need --real (after the user approved the call count).")
        return 2

    raw = MATRIX / "raw.jsonl"
    split_of = split_map()
    qs = {q.id: q for q in load_questions()}
    complete = {i for i in complete_ids(raw) if qs[i].image is None}
    targets = consistency_targets(split_of, complete)
    stored = stored_small_rows(raw)
    out_path = out_dir / FILE
    if out_path.is_file() and not (args.resume or args.plan):
        print(f"{out_path} exists: use --resume (questions already there are skipped)")
        return 2
    done = done_ids(out_path, settings.mock)
    todo = [qs[i] for i in targets if i not in done]
    if args.pilot:
        todo = todo[:5]
    elif args.max_questions is not None:
        todo = todo[:args.max_questions]

    quota = QuotaGuard(MATRIX_DIR if not settings.mock else out_dir)
    collector = ConsistencyCollector(settings, out_dir=out_dir, quota=quota, split_of=split_of)
    n_test = sum(1 for i in targets if split_of[i] == "test")
    if args.plan:
        calls = sum(collector.planned_calls(q, stored[q.id]["protocol"]) for q in todo)
        print(f"targets: {len(targets)} questions ({n_test} test + {len(targets) - n_test} train/dev); "
              f"already done {len(done)}; to do now {len(todo)}")
        print(f"model: {collector.mc.model_of(ModelRole.small)} at temperature 0.7; at most {calls} model calls (a calculator plan makes 2-3; an empty-answer "
              "retry makes one more)")
        return 0

    print(f"{'MOCK' if settings.mock else 'REAL'} consistency samples: {len(todo)} questions -> {out_path}")
    result = collector.collect(todo, stored, done)
    print(result)
    print("file now:", summary_line(out_path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
