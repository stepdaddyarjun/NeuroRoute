"""Print 10 random graded rows of a run and write AUDIT.md for a manual check of the graders.

  .\\.venv\\Scripts\\python.exe scripts\\audit_sample.py results\\<run> [--n 10] [--seed 7]

--include rows first, then llm_judge rows (up to a third of the sample) (the spec asks for a hand audit of LLM-judge grades);
the rest are drawn at random (fixed seed, so the sample can be reproduced). Fill in the "Agree?" column of
AUDIT.md by hand: y = the grade is right, n = the grader got it wrong (and say why).
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GRADE = {True: "correct", False: "WRONG", None: "ungraded"}


def _short(text, n: int) -> str:
    t = " ".join(str(text if text is not None else "").split())
    return t if len(t) <= n else t[:n - 3] + "..."


def pick(rows: list[dict], n: int, seed: int, include: list[str] = ()) -> list[dict]:
    """`include` = rows that must be checked ("CASE:mode", e.g. a borderline grade). Then llm_judge rows (up to a
    third of the sample), then random rows."""
    graded = [r for r in rows if r.get("status") == "ok"]
    forced = [r for r in graded if f"{r['case_id']}:{r['mode']}" in set(include)]
    graded = [r for r in graded if r not in forced]
    judged = [r for r in graded if r.get("judge_used")]
    rest = [r for r in graded if not r.get("judge_used")]
    rng = random.Random(seed)
    judged = rng.sample(judged, min(len(judged), max(1, n // 3)))
    room = max(0, n - len(forced) - len(judged))
    sample = forced + judged + rng.sample(rest, min(len(rest), room))
    return sorted(sample, key=lambda r: (r["case_id"], r["mode"]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run_dir", type=Path)
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--include", nargs="*", default=[], help='rows that must be in the sample, e.g. "C04:adaptive"')
    args = ap.parse_args(argv)
    from neuroroute.benchmark.runner import latest_rows, read_rows

    rows = list(latest_rows(read_rows(args.run_dir)).values())
    if not rows:
        print(f"No rows in {args.run_dir}")
        return 2
    mock = any(r.get("mock") for r in rows)
    sample = pick(rows, args.n, args.seed, args.include)

    banner = "MOCK RUN - answers are [MOCK] placeholders, not real results" if mock else "REAL RUN"
    print(f"{banner}: {len(sample)} graded rows (seed {args.seed})\n")
    for i, r in enumerate(sample, 1):
        print(f"{i}. {r['case_id']} [{r['category']}] mode={r['mode']} grader={r['grader']}"
              + ("  (LLM JUDGE)" if r.get("judge_used") else ""))
        print(f"   Q:        {_short(r['input'], 200)}")
        print(f"   expected: {_short(r.get('expected'), 200)}")
        print(f"   answer:   {_short(r.get('answer'), 400)}")
        print(f"   grade:    {GRADE[r.get('correct')]} - {_short(r.get('grade_detail'), 200)}\n")

    md = [f"# Grader audit: run `{args.run_dir.name}`", "",
          f"{banner}. {len(sample)} rows (--include rows, then llm_judge rows (up to a third), the rest random, seed {args.seed}).",
          "Fill in **Agree?** by hand: `y` = the automatic grade is right, `n` = the grader is wrong (say why).", "",
          "| # | case | mode | grader | expected | answer (start) | auto grade | Agree? (y/n) | note |",
          "|---|---|---|---|---|---|---|---|---|"]
    for i, r in enumerate(sample, 1):
        cells = [str(i), r["case_id"], r["mode"], r["grader"] + (" (LLM judge)" if r.get("judge_used") else ""),
                 _short(r.get("expected"), 80), _short(r.get("answer"), 160), GRADE[r.get("correct")], "", ""]
        md.append("| " + " | ".join(c.replace("|", "\\|") for c in cells) + " |")
    md += ["", "## Result (fill in)", "", f"- Rows checked: {len(sample)}", "- Agree: __ / " + str(len(sample)),
           "- LLM-judge rows agree: __ / " + str(sum(1 for r in sample if r.get("judge_used"))),
           "- Grader problems found (and fixed?):", "",
           "## Details (full question, expected answer, full model answer, grader's reason)", ""]
    for i, r in enumerate(sample, 1):
        expected = r.get("expected")
        if isinstance(expected, list):
            expected = "; ".join(map(str, expected))
        md += [f"### {i}. {r['case_id']} - {r['mode']} - {r['grader']}"
               + (" (LLM judge)" if r.get("judge_used") else ""), "",
               f"**Question:** {_short(r['input'], 600)}", "", f"**Expected:** {expected}", "",
               f"**Automatic grade:** {GRADE[r.get('correct')]} - {_short(r.get('grade_detail'), 400)}", "",
               "**Model answer:**", "", "```text", (r.get("answer") or "(no answer)").strip()[:3000], "```", ""]
    out = args.run_dir / "AUDIT.md"
    out.write_text("\n".join(md), encoding="utf-8")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
