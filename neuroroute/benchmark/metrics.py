"""Summary metrics from recorded benchmark rows (raw/results.jsonl). Nothing here calls a model.

Fair comparison: metrics use only the cases that have an "ok" row in EVERY mode of the run (the paired set),
so every mode is scored on the same questions. Cases left out (infra errors, unfinished runs) are listed.

Oracle: computed only from recorded rows. For each case it picks the cheapest mode whose answer was graded correct
(ties: lower latency). If no mode was correct, it takes the cheapest row (and counts it as wrong). It is an upper
bound for a perfect router choosing between the recorded modes, not a system we ran.
"""
from __future__ import annotations

import csv
import json
import math
from collections import Counter
from pathlib import Path

from neuroroute.benchmark.runner import RUN_FILE, latest_rows, read_rows

COST_LABEL = "estimated cost at reference prices"
CATEGORIES = ["simple", "factual", "retrieval", "math", "vision", "complex"]
MODE_ORDER = ["adaptive", "adaptive_memory", "baseline_strong", "baseline_medium", "baseline_small"]
# Cost reduction is reported against each of these fixed pipelines (when the run has it).
COST_REFERENCES = ["baseline_strong", "baseline_medium"]


def percentile(values: list[float], q: float) -> float | None:
    """Linear interpolation between closest ranks (same as numpy's default)."""
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def _avg(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


def _accuracy(rows: list[dict]) -> tuple[float | None, int, int]:
    graded = [r for r in rows if r.get("correct") is not None]
    if not graded:
        return None, 0, len(rows)
    return sum(1 for r in graded if r["correct"]) / len(graded), len(graded), len(rows) - len(graded)


def mode_metrics(rows: list[dict]) -> dict:
    acc, n_graded, n_ungraded = _accuracy(rows)
    lat = [r["latency_ms"] for r in rows]
    per_cat = {}
    for cat in CATEGORIES:
        cr = [r for r in rows if r["category"] == cat]
        if cr:
            a, g, _ = _accuracy(cr)
            per_cat[cat] = {"accuracy": a, "n": len(cr), "graded": g,
                            "avg_estimated_cost_usd": _avg([r["estimated_cost_usd"] for r in cr]),
                            "avg_latency_ms": _avg([r["latency_ms"] for r in cr])}
    m = {
        "n": len(rows), "accuracy": acc, "graded": n_graded, "ungraded": n_ungraded,
        "llm_judge_rows": sum(1 for r in rows if r.get("judge_used")),
        "avg_latency_ms": _avg(lat), "p50_latency_ms": percentile(lat, 50), "p95_latency_ms": percentile(lat, 95),
        "avg_input_tokens": _avg([r["input_tokens"] for r in rows]),
        "avg_output_tokens": _avg([r["output_tokens"] for r in rows]),
        "total_input_tokens": sum(r["input_tokens"] for r in rows),
        "total_output_tokens": sum(r["output_tokens"] for r in rows),
        # included in output tokens (billed); None when no row reported it (older runs, mock)
        "avg_reasoning_tokens": _avg([r["reasoning_tokens"] for r in rows if r.get("reasoning_tokens") is not None]),
        "reasoning_tokens_reported_rows": sum(1 for r in rows if r.get("reasoning_tokens") is not None),
        "avg_estimated_cost_usd": _avg([r["estimated_cost_usd"] for r in rows]),
        "total_estimated_cost_usd": sum(r["estimated_cost_usd"] for r in rows),
        "total_billed_usd": sum(r.get("billed_cost_usd") or 0 for r in rows),
        "avg_model_calls": _avg([r["model_calls"] for r in rows if r.get("model_calls") is not None]),
        "truncated_rows": sum(1 for r in rows if r.get("truncated")),
        "per_category": per_cat,
    }
    if any(r["mode"] in ("adaptive", "adaptive_memory") for r in rows):
        esc = [r for r in rows if r.get("escalated")]
        unnecessary = [r for r in esc if r.get("pre_escalation_correct") is True]
        verdicts = Counter(v for r in rows for v in r.get("verifier_verdicts") or [])
        m.update({
            "escalation_rate": len(esc) / len(rows) if rows else None,
            "escalations": len(esc),
            "unnecessary_escalations": len(unnecessary),
            "unnecessary_escalation_rate": len(unnecessary) / len(esc) if esc else None,
            "escalation_fixed_answer": sum(1 for r in esc if r.get("pre_escalation_correct") is False and r["correct"]),
            "escalations_refused": sum(1 for r in rows if r.get("escalation_refused")),
            "low_confidence_rate": sum(1 for r in rows if r.get("low_confidence")) / len(rows) if rows else None,
            "abstained": sum(1 for r in rows if r.get("abstained")),
            "verifier_outcomes": {k: verdicts.get(k, 0) for k in ("supported", "unsupported", "unsure", "missing")},
            "avg_confidence": _avg([r["confidence"] for r in rows if r.get("confidence") is not None]),
        })
    if any(r["mode"] == "adaptive_memory" for r in rows):      # P10: what routing memory changed
        acts = Counter((r.get("memory_influence") or {}).get("action") for r in rows if r.get("memory_changed_plan"))
        m.update({"memory_changed_plans": sum(1 for r in rows if r.get("memory_changed_plan")),
                  "memory_skip_aheads": acts.get("skip_ahead", 0), "memory_step_downs": acts.get("step_down", 0)})
    return m


def oracle(by_case: dict[str, dict[str, dict]]) -> tuple[list[dict], Counter]:
    chosen, picks = [], Counter()
    for case_id, modes in by_case.items():
        rows = list(modes.values())
        correct = [r for r in rows if r.get("correct") is True]
        pool = correct or rows
        best = min(pool, key=lambda r: (r["estimated_cost_usd"], r["latency_ms"]))
        chosen.append({**best, "mode": "oracle", "oracle_pick": best["mode"]})
        picks[best["mode"]] += 1
    return chosen, picks


def summarize(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / RUN_FILE).read_text(encoding="utf-8")) if (out_dir / RUN_FILE).is_file() else {}
    latest = latest_rows(read_rows(out_dir))
    modes = [m for m in MODE_ORDER if any(k[1] == m for k in latest)]
    ok = {k: r for k, r in latest.items() if r["status"] == "ok"}
    case_ids = sorted({k[0] for k in latest})
    paired = [c for c in case_ids if all((c, m) in ok for m in modes)]
    excluded = {c: sorted(m for m in modes if (c, m) not in ok) for c in case_ids if c not in paired}
    mocks = {bool(r.get("mock")) for r in latest.values()}
    if len(mocks) > 1:
        raise ValueError("mock and real rows are mixed in this run; refusing to summarise")

    per_mode = {m: mode_metrics([ok[(c, m)] for c in paired]) for m in modes}
    by_case = {c: {m: ok[(c, m)] for m in modes} for c in paired}
    orc_rows, picks = oracle(by_case) if paired else ([], Counter())
    orc = mode_metrics(orc_rows) if orc_rows else {}
    if orc:
        orc["picks"] = dict(picks)
        per_mode["oracle"] = orc

    for ref in COST_REFERENCES:
        base = per_mode.get(ref, {}).get("avg_estimated_cost_usd")
        for m in per_mode.values():
            c = m.get("avg_estimated_cost_usd")
            m[f"cost_reduction_pct_vs_{ref}"] = (100 * (base - c) / base) if (base and c is not None) else None

    status_counts = Counter((r["mode"], r["status"]) for r in latest.values())
    return {
        "run_id": meta.get("run_id", out_dir.name), "mock": mocks.pop() if mocks else None,
        "labels": {"cost": COST_LABEL, "confidence": "heuristic confidence (not a calibrated probability)",
                   "llm_judge": meta.get("judge", "llm_judge rows are graded by a model and audited by hand"),
                   "oracle": "cheapest correct recorded mode per case (computed, not run)",
                   "unnecessary_escalation_rate": "escalated although the pre-escalation answer already graded correct"
                                                  " / all escalations"},
        "models": meta.get("models"), "modes": modes, "paired_cases": len(paired), "total_cases": len(case_ids),
        "excluded_cases": excluded,
        "status_counts": {f"{m}:{s}": n for (m, s), n in sorted(status_counts.items())},
        "metrics": per_mode,
    }


CSV_COLS = ["mode", "n", "accuracy", "graded", "ungraded", "llm_judge_rows", "avg_latency_ms", "p50_latency_ms",
            "p95_latency_ms", "avg_input_tokens", "avg_output_tokens", "avg_estimated_cost_usd",
            "total_estimated_cost_usd", "cost_reduction_pct_vs_baseline_strong", "cost_reduction_pct_vs_baseline_medium",
            "total_billed_usd", "avg_model_calls", "avg_reasoning_tokens",
            "escalation_rate", "escalations", "unnecessary_escalations", "unnecessary_escalation_rate",
            "escalation_fixed_answer", "escalations_refused", "low_confidence_rate", "abstained", "truncated_rows",
            "verifier_supported", "verifier_unsupported", "verifier_unsure", "verifier_missing",
            "memory_changed_plans", "memory_skip_aheads", "memory_step_downs"]


def write_summary(out_dir: Path) -> dict:
    out_dir = Path(out_dir)
    s = summarize(out_dir)
    (out_dir / "summary.json").write_text(json.dumps(s, indent=2), encoding="utf-8")
    cols = CSV_COLS + [f"acc_{c}" for c in CATEGORIES] + ["mock"]
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for mode, m in s["metrics"].items():
            row = {k: m.get(k) for k in CSV_COLS if k != "mode"}
            row["mode"] = mode
            for k, v in (m.get("verifier_outcomes") or {}).items():
                row[f"verifier_{k}"] = v
            for c in CATEGORIES:
                row[f"acc_{c}"] = (m["per_category"].get(c) or {}).get("accuracy")
            row["mock"] = s["mock"]
            w.writerow({k: (round(v, 6) if isinstance(v, float) else v) for k, v in row.items()})
    return s


def format_table(s: dict) -> str:
    def f(v, spec):
        return "-" if v is None else format(v, spec)

    def pct(v):
        return "-" if v is None else f"{v:8.1f}%"
    lines = [f"run {s['run_id']}  mock={'yes' if s['mock'] else 'no'}  paired cases {s['paired_cases']}/"
             f"{s['total_cases']}  cost = {COST_LABEL}",
             f"{'mode':16s} {'acc':>6s} {'avg s':>6s} {'p50 s':>6s} {'p95 s':>6s} {'in tok':>7s} {'out tok':>7s} "
             f"{'avg cost $':>11s} {'vs strong':>9s} {'vs medium':>9s} {'esc':>5s} {'unnec':>5s}"]
    for mode, m in s["metrics"].items():
        lines.append(
            f"{mode:16s} {f(m['accuracy'] and 100 * m['accuracy'] if m['accuracy'] is not None else None, '5.1f'):>6s}"
            f" {f(m['avg_latency_ms'] and m['avg_latency_ms'] / 1000, '6.2f'):>6s}"
            f" {f(m['p50_latency_ms'] and m['p50_latency_ms'] / 1000, '6.2f'):>6s}"
            f" {f(m['p95_latency_ms'] and m['p95_latency_ms'] / 1000, '6.2f'):>6s}"
            f" {f(m['avg_input_tokens'], '7.0f'):>7s} {f(m['avg_output_tokens'], '7.0f'):>7s}"
            f" {f(m['avg_estimated_cost_usd'], '11.6f'):>11s}"
            f" {pct(m.get('cost_reduction_pct_vs_baseline_strong')):>9s} {pct(m.get('cost_reduction_pct_vs_baseline_medium')):>9s}"
            f" {f(m.get('escalation_rate') and 100 * m['escalation_rate'] if m.get('escalation_rate') is not None else None, '4.0f'):>5s}"
            f" {f(m.get('unnecessary_escalation_rate') and 100 * m['unnecessary_escalation_rate'] if m.get('unnecessary_escalation_rate') is not None else None, '4.0f'):>5s}")
    if s["excluded_cases"]:
        lines.append(f"excluded (no ok row in every mode): {s['excluded_cases']}")
    return "\n".join(lines)
