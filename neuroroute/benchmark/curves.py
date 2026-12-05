"""P11 measurements on recorded benchmark rows (nothing here calls a model):

- learning_curve: adaptive_memory vs adaptive on the same cases, in the order the memory run saw them.
  Per request index: cumulative average cost, cumulative model calls per request, cumulative accuracy and the
  share of plans memory changed. Every case where memory changed the plan and the result got WORSE (wrong
  answer, higher cost or more calls than plain adaptive on the same case) is listed, never hidden.
- confidence_quality: how well the FIRST-pass heuristic confidence predicts that first answer's grade.
  AUROC (pure Python), accuracy of accepted vs escalated answers, a 5-bin table. Small n, not a calibration.
"""
from __future__ import annotations

from typing import Any

CQ_LABEL = ("small n, not a calibration: heuristic confidence (not a calibrated probability) of the FIRST pass, "
            "against the grade of that first answer")
LC_LABEL = ("adaptive_memory (memory on, learning online from an empty store) vs adaptive (memory off) on the same "
            "cases in the order the memory run saw them; cost = estimated cost at reference prices")
BINS = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]


def _avg(values: list[float]) -> float | None:
    return sum(values) / len(values) if values else None


# ---------------------------------------------------------------- learning curve

def learning_curve(ok: dict[tuple[str, str], dict], cases: list[str], pos: dict[tuple[str, str], int]) -> dict | None:
    """ok: {(case_id, mode): latest ok row}; cases: case ids with an ok row in BOTH modes; pos: file position of
    each latest row (= the order the run executed them). None when the run lacks adaptive or adaptive_memory."""
    cases = [c for c in cases if (c, "adaptive") in ok and (c, "adaptive_memory") in ok]
    if not cases:
        return None
    cases.sort(key=lambda c: pos.get((c, "adaptive_memory"), 0))
    points, worse = [], []
    sums = {"cost_a": 0.0, "cost_m": 0.0, "calls_a": 0, "calls_m": 0, "changed": 0,
            "right_a": 0, "graded_a": 0, "right_m": 0, "graded_m": 0}
    noise = 0
    for i, c in enumerate(cases, 1):
        a, m = ok[(c, "adaptive")], ok[(c, "adaptive_memory")]
        changed = bool(m.get("memory_changed_plan"))
        action = (m.get("memory_influence") or {}).get("action") if changed else None
        ca, cm = a.get("estimated_cost_usd") or 0.0, m.get("estimated_cost_usd") or 0.0
        ka, km = a.get("model_calls") or 0, m.get("model_calls") or 0
        sums["cost_a"] += ca
        sums["cost_m"] += cm
        sums["calls_a"] += ka
        sums["calls_m"] += km
        sums["changed"] += changed
        for key, r in (("a", a), ("m", m)):
            if r.get("correct") is not None:
                sums[f"graded_{key}"] += 1
                sums[f"right_{key}"] += bool(r["correct"])
        points.append({
            "i": i, "case_id": c, "source": m.get("source"), "category": m.get("category"),
            "changed": changed, "action": action,
            "first_tier_adaptive": a.get("first_tier"), "first_tier_memory": m.get("first_tier"),
            "cost_adaptive": ca, "cost_memory": cm, "calls_adaptive": ka, "calls_memory": km,
            "correct_adaptive": a.get("correct"), "correct_memory": m.get("correct"),
            "cum_avg_cost_adaptive": sums["cost_a"] / i, "cum_avg_cost_memory": sums["cost_m"] / i,
            "cum_calls_per_request_adaptive": sums["calls_a"] / i, "cum_calls_per_request_memory": sums["calls_m"] / i,
            "cum_accuracy_adaptive": sums["right_a"] / sums["graded_a"] if sums["graded_a"] else None,
            "cum_accuracy_memory": sums["right_m"] / sums["graded_m"] if sums["graded_m"] else None,
            "cum_share_changed": sums["changed"] / i,
        })
        problems = []
        if a.get("correct") is True and m.get("correct") is False:
            problems.append("answer became wrong")
        if cm > ca:
            problems.append(f"cost more (${cm:.6f} vs ${ca:.6f})")
        if km > ka:
            problems.append(f"more model calls ({km} vs {ka})")
        if changed and problems:
            worse.append({"i": i, "case_id": c, "action": action, "problems": problems})
        elif not changed and a.get("correct") is not None and m.get("correct") is not None \
                and a["correct"] != m["correct"]:
            noise += 1
    n = len(cases)
    last = points[-1]
    return {
        "label": LC_LABEL, "n": n, "points": points,
        "final": {
            "avg_cost_adaptive": last["cum_avg_cost_adaptive"], "avg_cost_memory": last["cum_avg_cost_memory"],
            "cost_change_pct": (100 * (last["cum_avg_cost_memory"] - last["cum_avg_cost_adaptive"])
                                / last["cum_avg_cost_adaptive"]) if last["cum_avg_cost_adaptive"] else None,
            "calls_per_request_adaptive": last["cum_calls_per_request_adaptive"],
            "calls_per_request_memory": last["cum_calls_per_request_memory"],
            "accuracy_adaptive": last["cum_accuracy_adaptive"], "accuracy_memory": last["cum_accuracy_memory"],
            "plans_changed": sums["changed"], "share_changed": last["cum_share_changed"],
            "skip_aheads": sum(1 for p in points if p["action"] == "skip_ahead"),
            "step_downs": sum(1 for p in points if p["action"] == "step_down"),
        },
        # memory changed the plan AND the result was worse than plain adaptive on the same case
        "worse_when_changed": worse,
        "unchanged_but_grade_differs": noise,   # same plan, different grade: model randomness, not memory
    }


# ---------------------------------------------------------------- confidence quality

def auroc(scores: list[float], labels: list[bool]) -> float | None:
    """P(score of a random correct answer > score of a random wrong one); ties count 1/2 (Mann-Whitney U).
    None when either class is empty."""
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    # rank-based, O(n log n): average ranks over ties
    order = sorted(range(len(scores)), key=lambda k: scores[k])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(r for r, y in zip(ranks, labels) if y)
    return (rank_sum - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg))


def _acc(rows: list[tuple[float, bool, dict]]) -> dict:
    return {"n": len(rows), "accuracy": (sum(1 for _, y, _ in rows if y) / len(rows)) if rows else None}


def confidence_quality(rows: list[dict]) -> dict:
    """rows: ok rows of ONE adaptive mode. Uses first_confidence / first_correct / first_accepted (P11 rows).
    Rows written before P11 have no first-pass fields: a NOT escalated row's first pass is its final answer
    (counted in derived_from_final); an escalated one is left out (counted in missing_first_pass)."""
    pts: list[tuple[float, bool, dict]] = []
    missing = ungraded = derived = 0
    accepted_flags: list[bool | None] = []
    for r in rows:
        if "first_confidence" in r:
            conf, correct, acc = r.get("first_confidence"), r.get("first_correct"), r.get("first_accepted")
        elif not r.get("escalated"):
            conf, correct = r.get("confidence"), r.get("correct")
            acc = not r.get("escalation_refused") and not r.get("low_confidence")
            derived += 1
        else:
            missing += 1
            continue
        if conf is None:
            missing += 1
            continue
        if correct is None:
            ungraded += 1
            continue
        pts.append((float(conf), bool(correct), r))
        accepted_flags.append(acc)
    accepted = [p for p, a in zip(pts, accepted_flags) if a]
    escalated = [p for p in pts if p[2].get("escalated")]
    neither = [p for p, a in zip(pts, accepted_flags) if not a and not p[2].get("escalated")]
    esc_final = [p[2].get("correct") for p in escalated if p[2].get("correct") is not None]
    bins = []
    for lo, hi in BINS:
        inside = [p for p in pts if lo <= p[0] < hi or (hi == 1.0 and p[0] == 1.0)]
        bins.append({"range": f"{lo:.1f}-{hi:.1f}", "lo": lo, "hi": hi, **_acc(inside)})
    return {
        "label": CQ_LABEL, "n": len(pts),
        "auroc": auroc([p[0] for p in pts], [p[1] for p in pts]),
        "correct": sum(1 for p in pts if p[1]), "wrong": sum(1 for p in pts if not p[1]),
        "accepted": _acc(accepted),
        "escalated": {**_acc(escalated),
                      "accuracy_after_escalation": (sum(esc_final) / len(esc_final)) if esc_final else None},
        "not_accepted_not_escalated": _acc(neither),
        "bins": bins,
        "left_out": {"missing_first_pass": missing, "ungraded": ungraded}, "derived_from_final": derived,
    }
