"""Collect the outcome matrix: for each question, the small / medium / strong answer and whether it was right.

MOCK by default (no network, no cost):
  .\\.venv\\Scripts\\python.exe scripts\\collect_matrix.py --mock --max-questions 10      # mock dry run
  .\\.venv\\Scripts\\python.exe scripts\\collect_matrix.py --import-final1               # convert final-1 rows ($0)
  .\\.venv\\Scripts\\python.exe scripts\\collect_matrix.py --plan --pilot                # show calls, call nothing

REAL calls need NEUROROUTE_MOCK=false in .env AND --real (it refuses otherwise):
  .\\.venv\\Scripts\\python.exe scripts\\collect_matrix.py --real --pilot --resume       # 5 questions, ~20 calls
  .\\.venv\\Scripts\\python.exe scripts\\collect_matrix.py --real --resume               # batch: until the quota guard stops

Order: one question from each new source in turn (gsm8k, truthfulqa, mmlu, arc, product), so a batch that stops
early still covers every source. Rows: results/matrix-1/raw.jsonl (mock: results/matrix-1-mock/raw.jsonl).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from itertools import zip_longest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.benchmark.runner import benchmark_settings  # noqa: E402
from neuroroute.core.config import load_settings  # noqa: E402
from neuroroute.matrix.collector import (PROTOCOL, TIERS, MatrixCollector, append_row,  # noqa: E402
                                         check_out_file, final1_rows, force_tier, read_raw)
from neuroroute.matrix.quota import GROQ_LIMITS_SOURCE, QuotaGuard  # noqa: E402
from neuroroute.matrix.routing_diff import FINAL1_DIR  # noqa: E402
from neuroroute.matrix.sources import MATRIX_DIR, ROOT, load_questions  # noqa: E402
from neuroroute.matrix.splits import SPLITS_DIR  # noqa: E402

NEW_SOURCES = ("gsm8k", "truthfulqa", "mmlu", "arc", "product")


def split_map() -> dict[str, str]:
    """Which split each question is in (labels only: the collector records it on each row; it does not train)."""
    out = {}
    for name in ("train", "dev", "test"):
        for line in (SPLITS_DIR / f"{name}.jsonl").read_text(encoding="utf-8").splitlines():
            if line.strip():
                out[json.loads(line)["id"]] = name
    return out


def ordered(questions, sources) -> list:
    by_source = {s: sorted((q for q in questions if q.source == s), key=lambda q: q.id) for s in sources}
    return [q for group in zip_longest(*by_source.values()) for q in group if q is not None]


def pilot(questions, done) -> list:
    """One not-yet-done question per new source."""
    picked = []
    for s in NEW_SOURCES:
        q = next((q for q in questions if q.source == s and any((q.id, t) not in done for t in TIERS)), None)
        if q is not None:
            picked.append(q)
    return picked


def write_meta(out_dir: Path, settings, args) -> None:
    from neuroroute.core.schemas import ModelRole
    roles = {r.value: {"model": settings.roles[r].model, "reasoning_effort": settings.roles[r].reasoning_effort}
             for r in (ModelRole.small, ModelRole.medium, ModelRole.strong, ModelRole.verifier)}
    meta_path = out_dir / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {"batches": []}
    meta.update({"run_id": out_dir.name, "protocol": PROTOCOL, "mock": settings.mock, "roles": roles,
                 "max_tokens_by_role": settings.app.adapter.max_tokens_by_role,
                 "fallback": False, "cache": False, "memory": False, "escalation": False,
                 "limits_source": GROQ_LIMITS_SOURCE,
                 "notes": "v1 plan, tools kept (retrieval once per question), every model step forced to the tier, "
                          "verification off, verifier verdict on the SMALL answer only"})
    meta["batches"].append({"started_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                            "pilot": args.pilot, "max_questions": args.max_questions})
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, help="output folder (default results/matrix-1, mock: results/matrix-1-mock)")
    ap.add_argument("--mock", action="store_true", help="force mock mode (no network)")
    ap.add_argument("--real", action="store_true", help="required for real API calls (NEUROROUTE_MOCK=false)")
    ap.add_argument("--resume", action="store_true", help="skip (question, tier) rows already in raw.jsonl")
    ap.add_argument("--pilot", action="store_true", help="one question per new source (5 questions)")
    ap.add_argument("--max-questions", type=int, help="stop after this many questions")
    ap.add_argument("--sources", nargs="+", default=list(NEW_SOURCES), choices=NEW_SOURCES)
    ap.add_argument("--no-verifier", action="store_true", help="skip the verifier call on the small answer")
    ap.add_argument("--plan", action="store_true", help="print the calls that would be made, call nothing")
    ap.add_argument("--import-final1", action="store_true",
                    help="convert final-1's always-small/medium/strong rows into matrix rows ($0, no call)")
    args = ap.parse_args(argv)

    settings = load_settings()
    if args.mock:
        settings = settings.model_copy(update={"mock": True})
    settings = benchmark_settings(settings)            # provider fallback OFF: each row = the configured model
    out_dir = args.out or ROOT / "results" / ("matrix-1-mock" if settings.mock else "matrix-1")
    raw_path = out_dir / "raw.jsonl"

    if args.import_final1:
        if settings.mock:
            out_dir = args.out or ROOT / "results" / "matrix-1"
            raw_path = out_dir / "raw.jsonl"
        meta = json.loads((FINAL1_DIR / "run.json").read_text(encoding="utf-8"))
        have = {(r["question_id"], r["tier"]) for r in read_raw(raw_path)}
        rows = [r for r in final1_rows(FINAL1_DIR / "raw" / "results.jsonl", split_map(), meta)
                if (r["question_id"], r["tier"]) not in have]
        for r in rows:
            append_row(raw_path, r)
        print(f"imported {len(rows)} final-1 rows into {raw_path.relative_to(ROOT)} ({len(have)} were already there)")
        return 0

    if not settings.mock and not args.real and not args.plan:
        print("NEUROROUTE_MOCK is false: real API calls need --real (after the user approved the call count).")
        return 2

    questions = ordered([q for q in load_questions() if q.source in args.sources], args.sources)
    done = check_out_file(raw_path, settings.mock, args.resume or args.plan)   # --plan writes nothing
    if args.pilot:
        questions = pilot(questions, done)
    elif args.max_questions is not None:
        questions = [q for q in questions if any((q.id, t) not in done for t in TIERS)][:args.max_questions]

    quota = QuotaGuard(MATRIX_DIR if not settings.mock else out_dir)
    collector = MatrixCollector(settings, out_dir=out_dir, quota=quota, split_of=split_map(),
                                run_id=out_dir.name, verifier=not args.no_verifier)
    if args.plan:
        total = 0
        for q in questions:
            _, est, plan = collector.plan_v1(q)
            n = [sum(1 for x in force_tier(plan, t).nodes if x.type.value.startswith("llm_")) for t in TIERS]
            calls = sum(n) + (0 if args.no_verifier else 1)
            total += calls
            print(f"  {q.id:<34} v1 {plan.complexity.category.value:<9} {','.join(x.type.value for x in plan.nodes):<48}"
                  f" model nodes/tier {n[0]}  -> up to {calls} calls")
        print(f"{len(questions)} questions, at most {total} model calls (a conditional branch that does not run "
              "makes fewer; an empty-answer retry makes one more)")
        return 0

    write_meta(out_dir, settings, args)
    print(f"{'MOCK' if settings.mock else 'REAL'} collection: {len(questions)} questions -> {raw_path}")
    summary = collector.collect(questions, done=done)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
