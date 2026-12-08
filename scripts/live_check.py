"""Final Prompt 8: live end-to-end check -> results/final-2 (real) or results/final-2-mock (mock, the default).

20 TEST questions of the outcome matrix (stratified by source, seed 2026) through the FULL live system with the
default policy AND through always-strong, then compared with the replay (results/cascade-1, results/router-2).

  .\\.venv\\Scripts\\python.exe scripts\\live_check.py --plan               # the 20 questions + call estimate, no call
  .\\.venv\\Scripts\\python.exe scripts\\live_check.py                      # MOCK dry run (free, no network)
  .\\.venv\\Scripts\\python.exe scripts\\live_check.py --real               # REAL calls (asks first; keys from .env)
  .\\.venv\\Scripts\\python.exe scripts\\live_check.py --real --resume      # continue a stopped run

Quota guard as in Prompt 1 (data/matrix/usage-<UTC date>.json in real mode). Aborts when more than 20% of the calls
fail. Writes rows.jsonl, run.json, compare.json, COMPARE.md and AUDIT.md in the output folder.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--real", action="store_true", help="real calls (keys from .env); without it: mock")
    ap.add_argument("--out", type=Path, help="output folder (default results/final-2, mock: results/final-2-mock)")
    ap.add_argument("--resume", action="store_true", help="continue: (question, mode) pairs already ok are skipped")
    ap.add_argument("--plan", action="store_true", help="print the 20 questions and the call estimate, then stop")
    ap.add_argument("--yes", action="store_true", help="real mode: do not ask for confirmation")
    ap.add_argument("--pause", type=float, default=None, help="seconds between requests (default 0 mock, 2 real)")
    ap.add_argument("--report-only", action="store_true", help="rewrite compare/COMPARE/AUDIT from rows.jsonl")
    ap.add_argument("--regrade", action="store_true",
                    help="re-grade the stored answers with the current graders (no model call), then rewrite reports")
    ap.add_argument("--strong-only", action="store_true",
                    help="run only the always-strong requests (default out: results/final-2-strong-<effort>)")
    ap.add_argument("--strong-effort", choices=["low", "medium", "high"],
                    help="STRONG_LLM_REASONING_EFFORT for this run only (wins over .env; recorded in run.json)")
    args = ap.parse_args(argv)
    if args.strong_effort:
        os.environ["STRONG_LLM_REASONING_EFFORT"] = args.strong_effort
    os.environ["NEUROROUTE_MOCK"] = "false" if args.real else "true"
    if not args.real:
        os.environ.setdefault("NEUROROUTE_SKIP_DOTENV", "1")      # mock never needs .env

    from neuroroute.benchmark import live_check as lc
    from neuroroute.benchmark.runner import MixedRunError, benchmark_settings
    from neuroroute.core.config import ConfigError, load_settings
    from neuroroute.execution.graph import NeuroRouter
    from neuroroute.core.schemas import ModelRole
    from neuroroute.matrix.quota import QuotaGuard

    if args.real:
        settings = benchmark_settings(load_settings())
    else:      # mock: final-1's model names + reasoning efforts (so plans and prices match the real setup), no .env
        from neuroroute.matrix.routing_diff import final1_settings
        settings = benchmark_settings(final1_settings())
    if settings.policy != settings.app.router.default_policy:
        print(f"REFUSED: the active policy is {settings.policy!r} (NEUROROUTE_POLICY), but this check must run the "
              f"DEFAULT policy {settings.app.router.default_policy!r}. Unset NEUROROUTE_POLICY.")
        return 2
    if not settings.mock:
        problems = settings.real_mode_problems()
        if problems:
            print("Real mode is not ready:", problems)
            return 2
    from neuroroute.core.schemas import Mode
    modes = (Mode.baseline_strong,) if args.strong_only else lc.MODES
    if args.strong_only and not settings.mock:
        default_out = f"final-2-strong-{settings.roles[ModelRole.strong].reasoning_effort or 'default'}"
    else:
        default_out = "final-2-mock" if settings.mock else "final-2"
    out = args.out or ROOT / "results" / default_out
    picked = lc.load_picked(ROOT)
    cases = lc.load_final1_cases(ROOT)

    if args.regrade:
        r = lc.regrade(out, picked, cases)
        print(f"Re-graded {out} with the current graders (no model call): {len(r['changed'])} of {r['rows']} rows "
              f"changed: {r['changed']}")
        return write_reports(lc, out, picked, settings.mock)
    if args.report_only:
        return write_reports(lc, out, picked, settings.mock)
    if lc.read_rows(out) and not (args.resume or args.plan):
        print(f"REFUSED: {out} already has rows. Use --resume (rows already ok are skipped).")
        return 3

    quota = QuotaGuard(ROOT / "data" / "matrix" if not settings.mock else out)
    pause = args.pause if args.pause is not None else (0.0 if settings.mock else 2.0)
    check = lc.LiveCheck(lambda s, f: NeuroRouter(s, adapter_factory=f), settings, out_dir=out, quota=quota,
                         pause_s=pause, modes=modes)
    est = lc.planned_calls(check.router, picked, modes)
    print(f"{'MOCK' if settings.mock else 'REAL'} live check, policy {settings.policy}: {len(picked)} TEST questions "
          f"x {len(modes)} mode(s) ({', '.join(m.value for m in modes)}) -> {out}")
    print(f"Strong role: {settings.label_for(ModelRole.strong)}")
    for q in picked:
        print(f"  {q.id:<32} {q.source:<10} {est['per_question'][q.id]['planned']}")
    print(f"Estimated model calls: {est['min_calls']} planned (live plans + 1 per always-strong row), at most about "
          f"{est['max_calls']} (every live request escalates once, every fallback fires). llm_judge calls extra.")
    print("Models: " + ", ".join(f"{r}={settings.model_for(r)}" for r in settings.roles if r.value in
                                 ("small", "medium", "strong", "verifier")))
    if args.plan:
        return 0
    if not settings.mock and not args.yes:
        if input("REAL API calls (Groq free tier = $0 billed). Continue? [y/N] ").strip().lower() != "y":
            print("Cancelled.")
            return 1
    lc.write_run_meta(out, settings, picked, est, modes)
    try:
        result = check.run(picked, cases)
    except MixedRunError as exc:
        print(f"REFUSED: {exc}")
        return 3
    except ConfigError as exc:
        print(f"Configuration error: {exc}")
        return 2
    meta_path = out / "run.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta.setdefault("sessions", []).append(result)
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    print(f"\nModel calls this session: {result['calls_this_session']} ({result['failed_calls_this_session']} failed) "
          f"by model: {result['calls_by_model']}; waited {result['waited_for_minute_limit_s']} s for the minute limit")
    write_reports(lc, out, picked, settings.mock)
    if result["stopped"]:
        print(f"NOT FINISHED: {result['stopped']}")
        return 4
    return 0


def write_reports(lc, out: Path, picked, mock: bool) -> int:
    rows = lc.read_rows(out)
    ids = [q.id for q in picked]
    cascade = json.loads((ROOT / "results" / "cascade-1" / "frontier.json").read_text(encoding="utf-8"))
    router2 = json.loads((ROOT / "results" / "router-2" / "frontier.json").read_text(encoding="utf-8"))
    matrix = lc._matrix_rows(ROOT / "results" / "matrix-1" / "raw.jsonl")
    cmp = lc.compare(rows, ids, cascade=cascade, router2=router2, matrix=matrix)
    cmp["mock"] = mock
    (out / "compare.json").write_text(json.dumps(cmp, indent=2, ensure_ascii=False), encoding="utf-8", newline="\n")
    (out / "COMPARE.md").write_text(lc.compare_markdown(cmp, mock), encoding="utf-8", newline="\n")
    audit = out / "AUDIT.md"
    if not audit.is_file() or mock:          # a real AUDIT.md may hold your verdicts + the fix log: never overwrite
        audit.write_text(lc.audit_markdown(rows, ids, mock), encoding="utf-8", newline="\n")
    else:
        (out / "AUDIT.new.md").write_text(lc.audit_markdown(rows, ids, mock), encoding="utf-8", newline="\n")
    print(lc.compare_markdown(cmp, mock).split("## Per question")[0])
    print(f"Wrote {out / 'compare.json'}, {out / 'COMPARE.md'}, {audit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
