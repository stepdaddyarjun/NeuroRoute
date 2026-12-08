"""Outcome-matrix report: accuracy and cost per tier (overall and per source), the oracle, disagreement rates, three
charts, and an audit sheet for checking grades by hand. Nothing here calls a model.

- Only rows with status "ok" count. Image rows from final-1 (tier_insensitive: every tier ran the vision model) are
  left out of the tier comparison and counted separately.
- A question counts when ALL THREE tiers have an ok row ("complete"), so every tier is compared on the same questions.
- Oracle = for each question, the cheapest tier that was right (by that question's recorded cost; ties -> the
  smaller tier). If no tier was right, the oracle is wrong and pays the small tier's cost. It is a ceiling computed
  from recorded rows, not a system that ran.
- Cost = estimated cost at reference prices (config/pricing.yaml). The free tier billed $0.
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict
from pathlib import Path

from neuroroute.matrix.collector import TIERS, read_raw

COST_LABEL = "estimated cost at reference prices (USD)"
TIER_COLORS = {"small": "#00b894", "medium": "#8a5a00", "strong": "#f47230"}   # same as the baseline_* colours
AUDIT_SEED = 2026
AUDIT_RANDOM = 30


def _pct(x: float | None) -> float | None:
    return None if x is None else round(100 * x, 1)


def complete_questions(rows: list[dict]) -> dict[str, dict[str, dict]]:
    """question_id -> {tier: row} for questions with an ok row on every tier (image rows excluded)."""
    by: dict[str, dict[str, dict]] = defaultdict(dict)
    for r in rows:
        if r["status"] == "ok" and r.get("correct") is not None and not r.get("tier_insensitive"):
            by[r["question_id"]][r["tier"]] = r
    return {q: t for q, t in by.items() if all(x in t for x in TIERS)}


def oracle_pick(tiers: dict[str, dict]) -> tuple[str | None, float]:
    right = [(t, tiers[t]["estimated_cost_usd"] or 0.0) for t in TIERS if tiers[t]["correct"]]
    if not right:
        return None, tiers["small"]["estimated_cost_usd"] or 0.0
    best = min(right, key=lambda x: (x[1], TIERS.index(x[0])))
    return best


def block(qs: dict[str, dict[str, dict]]) -> dict:
    n = len(qs)
    if n == 0:
        return {"questions": 0}
    out: dict = {"questions": n, "tiers": {}}
    for t in TIERS:
        rs = [qs[q][t] for q in qs]
        out["tiers"][t] = {
            "correct": sum(bool(r["correct"]) for r in rs),
            "accuracy_pct": _pct(sum(bool(r["correct"]) for r in rs) / n),
            "avg_cost_usd": round(sum(r["estimated_cost_usd"] or 0 for r in rs) / n, 8),
            "avg_tokens": round(sum((r["input_tokens"] or 0) + (r["output_tokens"] or 0) for r in rs) / n, 1),
            "avg_latency_ms": round(sum(r["latency_ms"] or 0 for r in rs) / n, 1),
            "truncated": sum(bool(r.get("truncated")) for r in rs),
            "effort_retries": sum(r.get("effort_retries") or 0 for r in rs),
        }
    picks = {q: oracle_pick(qs[q]) for q in qs}
    out["oracle"] = {
        "correct": sum(p[0] is not None for p in picks.values()),
        "accuracy_pct": _pct(sum(p[0] is not None for p in picks.values()) / n),
        "avg_cost_usd": round(sum(p[1] for p in picks.values()) / n, 8),
        "cheapest_correct_tier": {t: sum(p[0] == t for p in picks.values()) for t in TIERS},
        "no_tier_correct": sum(p[0] is None for p in picks.values()),
    }
    s_wrong_l_right = sum((not qs[q]["small"]["correct"]) and qs[q]["strong"]["correct"] for q in qs)
    s_right_l_wrong = sum(qs[q]["small"]["correct"] and (not qs[q]["strong"]["correct"]) for q in qs)
    out["small_fails_strong_right_pct"] = _pct(s_wrong_l_right / n)
    out["small_right_strong_fails_pct"] = _pct(s_right_l_wrong / n)
    out["small_fails_strong_right"] = s_wrong_l_right
    out["small_right_strong_fails"] = s_right_l_wrong
    return out


def summarize(rows: list[dict]) -> dict:
    collected = [r for r in rows if r.get("protocol") == "forced_tier_v1"]
    mocks = {bool(r.get("mock")) for r in collected}
    if len(mocks) > 1:
        raise ValueError("mock and real rows are mixed in this file: never summarised together")
    mock = mocks == {True}
    qs = complete_questions(rows)
    sources = sorted({r["source"] for r in rows})
    by_source = {s: block({q: t for q, t in qs.items() if t["small"]["source"] == s}) for s in sources}
    by_protocol = {p: block({q: t for q, t in qs.items() if t["small"]["protocol"] == p})
                   for p in sorted({r.get("protocol") for r in rows})}
    by_split = {s: len([q for q, t in qs.items() if t["small"]["split"] == s]) for s in ("train", "dev", "test")}
    verdicts: dict[str, int] = defaultdict(int)
    for t in qs.values():
        v = t["small"].get("verifier") or {}
        if v.get("status") == "ok":
            key = f"{v.get('verdict') or 'missing'} / small {'right' if t['small']['correct'] else 'wrong'}"
            verdicts[key] += 1
    return {
        "mock": mock,
        "label": ("MOCK DATA - not real results. " if mock else "") + "Cost = " + COST_LABEL + "; free tier billed $0.",
        "rows": len(rows), "rows_ok": sum(r["status"] == "ok" for r in rows),
        "rows_not_ok": sum(r["status"] != "ok" for r in rows),
        "image_rows_left_out": sum(bool(r.get("tier_insensitive")) for r in rows),
        "complete_questions": len(qs), "complete_by_split": by_split,
        "overall": block(qs), "by_source": by_source, "by_protocol": by_protocol,
        "verifier_on_small_answer": dict(verdicts),
        "notes": ["final1 rows come from final-1's fixed baseline pipeline (protocol final1_baseline); new rows force "
                  "the v1 plan's model steps (forced_tier_v1). Compare them with care.",
                  "Oracle = cheapest tier that was right on each question: a ceiling from recorded rows, not a "
                  "system that ran.",
                  "Small n per source: differences of a few questions are noise."],
    }


# ---------------------------------------------------------------- charts

def make_charts(summary: dict, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from neuroroute.benchmark.charts import ORACLE, TEXT, TEXT2, _style

    mock = summary["mock"]
    charts = Path(out_dir) / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    paths = []
    ov = summary["overall"]
    if not ov.get("questions"):
        return paths

    # 1. accuracy vs cost, overall
    fig, ax = plt.subplots(figsize=(7, 4.4), dpi=150)
    pts = [(t, ov["tiers"][t]["avg_cost_usd"], ov["tiers"][t]["accuracy_pct"], TIER_COLORS[t]) for t in TIERS]
    for t, x, y, c in pts:
        ax.scatter([x], [y], s=70, color=c, edgecolor="white", linewidth=2, zorder=3)
        ax.annotate(f"{t} {y:.0f}%", (x, y), textcoords="offset points", xytext=(9, -4), fontsize=9, color=TEXT)
    o = ov["oracle"]
    ax.scatter([o["avg_cost_usd"]], [o["accuracy_pct"]], s=70, facecolor="none", edgecolor=ORACLE, linewidth=2,
               zorder=3)
    ax.annotate(f"oracle (cheapest right tier) {o['accuracy_pct']:.0f}%", (o["avg_cost_usd"], o["accuracy_pct"]),
                textcoords="offset points", xytext=(9, 6), fontsize=9, color=TEXT2)
    ax.set_xlabel("average " + COST_LABEL + " per question", color=TEXT2, fontsize=9)
    ax.set_ylabel("accuracy (%)", color=TEXT2, fontsize=9)
    xmax = max(p[1] for p in pts + [("o", o["avg_cost_usd"], 0, "")])
    ax.set_xlim(0, xmax * 1.45 if xmax else 1)
    ax.set_ylim(0, 105)
    _style(ax, f"Outcome matrix: accuracy vs cost per tier ({ov['questions']} questions, all 3 tiers)", mock)
    fig.tight_layout()
    p = charts / "matrix_accuracy_vs_cost.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # 2. accuracy per source and tier
    srcs = [s for s, b in summary["by_source"].items() if b.get("questions")]
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.75 * len(srcs) * 1.0 + 0.6), dpi=150)
    h = 0.26
    for i, s in enumerate(srcs):
        b = summary["by_source"][s]
        for j, t in enumerate(TIERS):
            y = i + (j - 1) * (h + 0.02)
            v = b["tiers"][t]["accuracy_pct"]
            ax.barh([y], [v], height=h, color=TIER_COLORS[t])
            ax.text(v + 1, y, f"{t} {v:.0f}%", va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(srcs)))
    ax.set_yticklabels([f"{s} (n={summary['by_source'][s]['questions']})" for s in srcs])
    ax.invert_yaxis()
    ax.set_xlim(0, 118)
    ax.set_xlabel("accuracy (%)", color=TEXT2, fontsize=9)
    _style(ax, "Accuracy per source and tier", mock)
    fig.tight_layout()
    p = charts / "matrix_accuracy_by_source.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)

    # 3. where small and strong disagree
    fig, ax = plt.subplots(figsize=(7.5, 0.9 + 0.6 * len(srcs) + 0.6), dpi=150)
    rows_ = srcs + ["overall"]
    blocks = [summary["by_source"][s] for s in srcs] + [ov]
    for i, b in enumerate(blocks):
        a, c = b["small_fails_strong_right_pct"], b["small_right_strong_fails_pct"]
        ax.barh([i - 0.17], [a], height=0.32, color=TIER_COLORS["strong"])
        ax.barh([i + 0.17], [c], height=0.32, color=TIER_COLORS["small"])
        ax.text(a + 0.8, i - 0.17, f"small wrong, strong right {a:.0f}% ({b['small_fails_strong_right']})",
                va="center", fontsize=8, color=TEXT)
        ax.text(c + 0.8, i + 0.17, f"small right, strong wrong {c:.0f}% ({b['small_right_strong_fails']})",
                va="center", fontsize=8, color=TEXT)
    ax.set_yticks(range(len(rows_)))
    ax.set_yticklabels(rows_)
    ax.invert_yaxis()
    top = max([b["small_fails_strong_right_pct"] for b in blocks] + [b["small_right_strong_fails_pct"] for b in blocks])
    ax.set_xlim(0, max(10, top) * 2.2)
    ax.set_xlabel("% of questions", color=TEXT2, fontsize=9)
    _style(ax, "Where the small and strong tiers disagree", mock)
    fig.tight_layout()
    p = charts / "matrix_disagreement.png"
    fig.savefig(p)
    plt.close(fig)
    paths.append(p)
    return paths


# ---------------------------------------------------------------- audit sheet

AUDIT_COLUMNS = ["question_id", "tier", "source", "protocol", "grader", "needs_audit", "why_in_sheet",
                 "grader_said_correct", "grade_detail", "question", "expected", "answer", "your_verdict", "your_note"]


def audit_rows(rows: list[dict], questions: dict[str, dict], seed: int = AUDIT_SEED,
               n_random: int = AUDIT_RANDOM) -> list[dict]:
    """30 random collected rows (seeded) + every needs_audit row. The answer is never changed here."""
    ok = [r for r in rows if r["status"] == "ok"]
    collected = sorted((r for r in ok if r.get("protocol") == "forced_tier_v1"),
                       key=lambda r: (r["question_id"], r["tier"]))
    rnd = random.Random(seed).sample(collected, min(n_random, len(collected)))
    keys = {(r["question_id"], r["tier"]) for r in rnd}
    flagged = [r for r in ok if r.get("needs_audit") and (r["question_id"], r["tier"]) not in keys]
    out = []
    for why, group in (("random", rnd), ("needs_audit", flagged)):
        for r in sorted(group, key=lambda r: (r["question_id"], TIERS.index(r["tier"]))):
            q = questions.get(r["question_id"], {})
            out.append({"question_id": r["question_id"], "tier": r["tier"], "source": r["source"],
                        "protocol": r.get("protocol"), "grader": r["grader"], "needs_audit": bool(r.get("needs_audit")),
                        "why_in_sheet": why, "grader_said_correct": r["correct"],
                        "grade_detail": r.get("grade_detail"), "question": q.get("input", ""),
                        "expected": json.dumps(q.get("expected"), ensure_ascii=False),
                        "answer": r.get("answer") or "", "your_verdict": "", "your_note": ""})
    return out


def write_audit_sheet(rows: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=AUDIT_COLUMNS)
        w.writeheader()
        w.writerows(rows)


AUDIT_TEMPLATE = """# Outcome matrix 1: hand audit

Open `audit_sheet.csv` (Excel works). For each row, read the question, the expected answer and the model's answer,
then fill in:
- `your_verdict`: `right` or `wrong` (is the ANSWER actually right?)
- `your_note`: anything odd (optional)

Rows: {n_random} random rows (seed {seed}) + every `needs_audit` row (rubric-graded high-risk answers, LLM-judged
final-1 cases).

**Rule: graders get fixed, answers never do.** If the grader disagrees with you, write the fix below; Claude then
changes the grader and re-grades the stored answers (no new model calls).

## Grader fixes

| date | grader | what was wrong | fix | rows that changed |
|------|--------|----------------|-----|-------------------|
"""


def report(out_dir: Path, questions: dict[str, dict], *, charts: bool = True) -> dict:
    out_dir = Path(out_dir)
    rows = read_raw(out_dir / "raw.jsonl")
    summary = summarize(rows)
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8", newline="\n")
    if charts:
        summary["charts"] = [p.name for p in make_charts(summary, out_dir)]
    sheet = audit_rows(rows, questions)
    write_audit_sheet(sheet, out_dir / "audit_sheet.csv")
    audit_md = out_dir / "AUDIT.md"
    if not audit_md.is_file():
        audit_md.write_text(AUDIT_TEMPLATE.format(n_random=AUDIT_RANDOM, seed=AUDIT_SEED), encoding="utf-8",
                            newline="\n")
    summary["audit_sheet_rows"] = len(sheet)
    return summary
