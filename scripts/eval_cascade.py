"""Final evaluation of learned confidence + VoC escalation on the frozen TEST split -> results/cascade-1/. $0, no calls.

  .\\.venv\\Scripts\\python.exe scripts\\eval_cascade.py                         # THE evaluation (reads test ONCE)
  .\\.venv\\Scripts\\python.exe scripts\\eval_cascade.py --rehearse-on-dev DIR   # same code on DEV, to debug; no test

This is the THIRD look at the test split (router-1 and router-2 read it before). test_opened.json is written BEFORE
the read and lists the earlier reads; a second run into the same folder refuses. Everything the strategies use
(confidence models, Platt scaling, lambda) comes from train/dev: <out>/selection.json + the model it names.

Outputs: metrics.json (confidence quality, replays, bootstrap, promotion verdict), frontier.json (lambda sweeps and
the per-question outcomes of every strategy), charts/ (risk-coverage, reliability, frontier).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from eval_router import INK, INK2, _style  # noqa: E402
from neuroroute.core.config import load_app_settings  # noqa: E402
from neuroroute.learning import cascade  # noqa: E402
from neuroroute.learning.confidence_data import QuestionEvidence, test_evidence_once, training_evidence  # noqa: E402
from neuroroute.learning.confidence_model import (ConfidenceBundle, auroc, bootstrap_auroc, reliability,  # noqa: E402
                                                  risk_coverage)
from neuroroute.learning.router_eval import (LAMBDA_GRID, bootstrap_paired, mcnemar_exact,  # noqa: E402
                                             promotion)
from neuroroute.learning.router_model import TIERS, RouterModel  # noqa: E402
from neuroroute.learning.voc import VoCModel  # noqa: E402

OUT_DIR = ROOT / "results" / "cascade-1"
LABELS = {"no_escalation": "no escalation (v1 tier)", "v1_fixed": "v1 fixed escalation (default)",
          "v1_voc": "v1 tier + VoC escalation", "learned_voc": "learned router + VoC (candidate)",
          "learned_only": "learned router, no escalation", "always_escalate": "always escalate one tier",
          "oracle": "oracle (hindsight)", "learned_voc_full": "learned + VoC with verifier + 2nd sample (info)"}
COLORS = {"learned_live": "#257de0", "learned_full": "#00b894", "v1": "#f47230", "v1_voc": "#00b894",
          "learned_voc": "#257de0", "learned_only": "#a06cd5"}


def earlier_test_reads(out: Path) -> list[dict]:
    found = []
    for d in sorted([*(ROOT / "results").glob("router-*"), *(ROOT / "results").glob("cascade-*")]):
        m = d / "test_opened.json"
        if not m.is_file() or d.resolve() == Path(out).resolve():
            continue
        info = json.loads(m.read_text(encoding="utf-8"))
        found.append({"run": d.name, "opened_utc": info.get("opened_utc"), "model_file": info.get("model_file")})
    return found


def v1_score(r) -> float:
    return 0.0 if r.v1_score is None else float(r.v1_score)


# ---------------------------------------------------------------- confidence quality

def confidence_quality(qes: list[QuestionEvidence], bundle: ConfidenceBundle, rows_filter=None) -> dict:
    rows = [r for qe in qes for r in qe.rows.values() if rows_filter is None or rows_filter(r)]
    y = [int(r.correct) for r in rows]
    groups = [r.question_id for r in rows]
    v1 = [v1_score(r) for r in rows]
    out = {"n_rows": len(rows), "n_questions": len(set(groups)), "n_wrong": int(len(y) - sum(y)),
           "v1_heuristic": {"auroc": auroc(v1, y), **{k: v for k, v in reliability(v1, y).items()},
                            "risk_coverage": risk_coverage(v1, y),
                            "note": "heuristic confidence (not a calibrated probability): ECE shown for reference"},
           "variants": {}}
    for name, m in bundle.models.items():
        p = m.predict([r.features for r in rows])
        out["variants"][name] = {"auroc": auroc(p, y), **reliability(p, y), "risk_coverage": risk_coverage(p, y),
                                 "vs_v1": bootstrap_auroc(p, v1, y, groups)}
    return out


# ---------------------------------------------------------------- charts

def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def chart_risk_coverage(path: Path, label: str, cq: dict) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(7.2, 4.8), dpi=130)
    series = [("learned confidence (live evidence)", cq["variants"]["live"], COLORS["learned_live"]),
              ("learned confidence (+ verifier + 2nd sample)", cq["variants"]["full"], COLORS["learned_full"]),
              ("v1 heuristic confidence", cq["v1_heuristic"], COLORS["v1"])]
    for name, d, c in series:
        pts = d["risk_coverage"]["points"]
        ax.step([p["coverage"] * 100 for p in pts], [p["risk"] * 100 for p in pts], where="post", color=c,
                linewidth=2, label=f"{name} · AURC {d['risk_coverage']['aurc'] * 100:.1f}")
    base = cq["v1_heuristic"]["risk_coverage"]["base_risk"] * 100
    ax.axhline(base, color=INK2, linestyle="--", linewidth=1)
    ax.annotate(f"accept everything: {base:.1f}% wrong", (2, base), xytext=(0, 4), textcoords="offset points",
                fontsize=8, color=INK2)
    _style(ax, f"Risk-coverage: accept the most confident answers first - {label}",
           "coverage: share of answers accepted (%)", "risk: share of accepted answers that are wrong (%)")
    ax.set_xlim(0, 101)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=1, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_reliability(path: Path, label: str, cq: dict) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=130)
    ax.plot([0, 100], [0, 100], color=INK2, linestyle="--", linewidth=1, label="perfect calibration")
    for name, key, c in (("learned (live)", "live", COLORS["learned_live"]),
                         ("learned (+ verifier + 2nd sample)", "full", COLORS["learned_full"])):
        d = cq["variants"][key]
        b = [x for x in d["bins"] if x["n"]]
        ax.plot([x["mean_score"] * 100 for x in b], [x["observed"] * 100 for x in b], marker="o", color=c,
                linewidth=2, label=f"{name} · ECE {d['ece']:.3f}")
        for x in b:
            ax.annotate(str(x["n"]), (x["mean_score"] * 100, x["observed"] * 100), xytext=(4, -10),
                        textcoords="offset points", fontsize=7, color=INK2)
    _style(ax, f"Reliability of the learned confidence\n{label} (labels = answers per bin)",
           "predicted P(correct) (%)", "observed correct (%)")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_frontier(path: Path, label: str, points: dict, sweeps: dict, chosen: dict) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=130)
    k = 1e6
    for name, sw in sweeps.items():
        pts = sorted({(r["cost"], r["accuracy"]) for r in sw})
        ax.plot([c * k for c, _ in pts], [a * 100 for _, a in pts], color=COLORS[name], linewidth=2, marker="o",
                markersize=4, label=LABELS[name], zorder=3)
        cp = chosen[name]
        ax.plot([cp["cost"] * k], [cp["accuracy"] * 100], marker="o", markersize=10, color=COLORS[name],
                markeredgecolor="white", markeredgewidth=2, zorder=5)
    ax.plot([], [], marker="o", markersize=10, color=INK2, markeredgecolor="white", linestyle="none",
            label="big dot = the dev-chosen λ")
    for name, mk in (("no_escalation", "s"), ("v1_fixed", "D"), ("always_escalate", "s"), ("oracle", "*")):
        p = points[name]
        ax.plot([p["cost"] * k], [p["accuracy"] * 100], marker=mk, markersize=12 if mk == "*" else 9,
                color=INK if name in ("v1_fixed", "oracle") else INK2, markeredgecolor="white", linestyle="none",
                zorder=6)
        ax.annotate(LABELS[name], (p["cost"] * k, p["accuracy"] * 100), xytext=(7, 6), textcoords="offset points",
                    fontsize=8, color=INK)
    _style(ax, f"Answer, then maybe escalate: accuracy vs estimated cost - {label}",
           "average estimated cost per question (micro-USD, reference prices; billed $0)", "accuracy (%)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------- per-question differences

def outcome_json(o: cascade.Outcome) -> dict:
    d = {"start": o.start, "escalated_to": o.escalated_to, "final": o.final, "correct": o.correct,
         "cost": round(o.cost, 9), "note": o.note}
    if o.voc is not None:
        d["voc"] = o.voc.to_json()
    return d


def differences(qes, v1o, voco, label: str) -> dict:
    """Where VoC and v1's fixed rule decided differently (same starting tier), with the outcome of each."""
    skipped, declined, extra = [], [], []
    for qe, a, b in zip(qes, v1o, voco):
        entry = {"question_id": qe.q.id, "source": qe.q.source, "category": qe.q.category,
                 "v1": outcome_json(a), label: outcome_json(b)}
        if b.escalated_to == "strong" and b.start == "small":
            skipped.append(entry)
        if a.escalated_to and not b.escalated_to:
            declined.append(entry)
        elif b.escalated_to and not a.escalated_to:
            extra.append(entry)

    def tally(lst, key):
        return {"n": len(lst), f"{key}_right": sum(1 for e in lst if e[key]["correct"]),
                "v1_right": sum(1 for e in lst if e["v1"]["correct"])}
    return {"voc_skipped_medium": {**tally(skipped, label), "cases": skipped},
            "voc_declined_where_v1_escalated": {**tally(declined, label), "cases": declined},
            "voc_escalated_where_v1_did_not": {**tally(extra, label), "cases": extra}}


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--rehearse-on-dev", type=Path, default=None, metavar="DIR",
                    help="run the same evaluation on DEV into DIR (debugging; test is not read)")
    args = ap.parse_args()
    args.out = args.out.resolve()

    sel_path = args.out / "selection.json"
    selection = json.loads(sel_path.read_text(encoding="utf-8"))
    bundle = ConfidenceBundle.load(ROOT / selection["model_file"] if not Path(selection["model_file"]).is_absolute()
                                   else selection["model_file"])
    if bundle.data_hash != selection["data_hash"]:
        raise SystemExit("confidence model does not match selection.json; re-run scripts/train_confidence.py")
    router_file = ROOT / load_app_settings().router.model_file
    if router_file.relative_to(ROOT).as_posix() != selection["router_file"]:
        raise SystemExit(f"settings point to {router_file.name}, the selection used {selection['router_file']}")
    router = RouterModel.load(router_file)
    lam = float(selection["lambdas"]["learned_voc"]["normal"])
    lam_v1voc = float(selection["lambdas"]["v1_voc"]["normal"])

    earlier = earlier_test_reads(args.out)
    if args.rehearse_on_dev:
        out, label = args.rehearse_on_dev.resolve(), "DEV REHEARSAL (not test)"
        out.mkdir(parents=True, exist_ok=True)
        qes_all, left_out = training_evidence(router)
        qes = [qe for qe in qes_all if qe.q.split == "dev"]
        earlier = []
    else:
        out, label = args.out, "TEST"
        marker = out / "test_opened.json"
        if marker.exists():
            raise SystemExit(f"{marker} exists: the test split was already read once. Refusing a second read.")
        marker.write_text(json.dumps({
            "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_file": selection["model_file"], "router_file": selection["router_file"],
            "selection_sha256": hashlib.sha256(sel_path.read_bytes()).hexdigest(),
            "earlier_test_reads": earlier, "look": len(earlier) + 1,
            "note": "written BEFORE the test split was read; this folder reads the test split exactly once"},
            indent=1) + "\n", encoding="utf-8", newline="\n")
        qes, left_out = test_evidence_once(router)
    n = len(qes)
    n_cons = sum(1 for qe in qes if not qe.rows["small"].features["consistency_missing"])
    print(f"{label}: {n} questions (left out {left_out}); second samples on {n_cons}; lambda {lam:g}")

    # -- A/B: confidence quality on the same rows
    cq_all = confidence_quality(qes, bundle)
    cq_small = confidence_quality(qes, bundle, lambda r: r.tier == "small")

    # -- D: replays
    voc = VoCModel(router, m=bundle.meta.get("voc_m"))
    rp = cascade.Replayer(router, voc, bundle.live)
    rp_full = cascade.Replayer(router, voc, bundle.models["full"])
    outs = {name: cascade.run(name, qes, rp, lam_v1voc if name == "v1_voc" else lam) for name in cascade.STRATEGIES}
    full = cascade.run("learned_voc", qes, rp_full, lam)
    for qe, o in zip(qes, full):          # the extra evidence is paid for on the answer it was gathered on
        if o.start == "small" and qe.q.category != "high_risk" and not qe.q.bare:
            o.cost += qe.rows["small"].verifier_cost + qe.rows["small"].consistency_cost
    outs["learned_voc_full"] = full
    small_only = [cascade.no_escalation(qe, "small") for qe in qes]
    points = {name: cascade.score(o) for name, o in outs.items()}
    points["always_small"] = cascade.score(small_only)

    a_v1, c_v1 = cascade.arrays(outs["v1_fixed"])
    compare = {}
    for name in ("learned_voc", "v1_voc", "learned_only", "no_escalation", "always_escalate", "learned_voc_full"):
        a, c = cascade.arrays(outs[name])
        compare[name] = {"vs_v1_fixed": bootstrap_paired(a, a_v1, c, c_v1), "mcnemar": mcnemar_exact(a, a_v1)}
    pl, pv = points["learned_voc"], points["v1_fixed"]
    verdict = promotion(compare["learned_voc"]["vs_v1_fixed"], pl["accuracy"], pv["accuracy"], pl["cost"], pv["cost"])

    def gap(name, base):
        lo, hi = points[base]["accuracy"], points["oracle"]["accuracy"]
        return None if hi <= lo else (points[name]["accuracy"] - lo) / (hi - lo)
    gaps = {name: {"from_no_escalation": gap(name, "no_escalation"), "from_always_small": gap(name, "always_small")}
            for name in outs if name != "oracle"}

    sweeps = {name: cascade.sweep(name, qes, rp, LAMBDA_GRID) for name in cascade.LAMBDA_STRATEGIES}
    chosen = {"learned_voc": points["learned_voc"], "v1_voc": points["v1_voc"], "learned_only": points["learned_only"]}
    diffs = {"v1_voc": differences(qes, outs["v1_fixed"], outs["v1_voc"], "voc"),
             "learned_voc": differences(qes, outs["v1_fixed"], outs["learned_voc"], "voc")}

    charts = out / "charts"
    charts.mkdir(parents=True, exist_ok=True)
    chart_risk_coverage(charts / "cascade_risk_coverage.png", label, cq_all)
    chart_reliability(charts / "cascade_reliability.png", label, cq_all)
    chart_frontier(charts / "cascade_frontier.png", label, points, sweeps, chosen)

    metrics = {
        "label": label, "n_questions": n, "left_out": left_out, "second_samples": n_cons,
        "test_reads": earlier, "test_look": (len(earlier) + 1) if not args.rehearse_on_dev else None,
        "lambda": lam, "lambda_v1_voc": lam_v1voc, "router_file": selection["router_file"],
        "model_file": selection["model_file"], "confidence_label": "learned confidence, calibrated on dev",
        "confidence_all_rows": cq_all, "confidence_small_rows": cq_small,
        "strategies": {name: {"label": LABELS.get(name, name), **p} for name, p in points.items()},
        "compare": compare, "oracle_gap_closed": gaps, "promotion": verdict, "differences": diffs,
        "notes": ["Every strategy is replayed from real outcome-matrix rows; costs are estimated at reference prices "
                  "(billed $0, Groq free tier).",
                  "The v1 heuristic is recomputed from the stored answers; verifier and calculator signals cannot be "
                  "rebuilt from the matrix and are left out for every strategy.",
                  "n is small: every CI is wide.",
                  "Third look at the test split (router-1, router-2 before)." if earlier else ""]}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1, default=float) + "\n", encoding="utf-8",
                                      newline="\n")
    frontier = {"label": label, "lambda": lam, "sweeps": sweeps,
                "questions": [{"id": qe.q.id, "source": qe.q.source, "category": qe.q.category,
                               "v1_tier": qe.q.v1_tier,
                               "tiers": {t: {"correct": qe.rows[t].correct, "cost": qe.rows[t].cost,
                                             "q_live": rp.confidence(qe, t), "v1_score": qe.rows[t].v1_score,
                                             "v1_accepted": qe.rows[t].v1_accepted} for t in TIERS},
                               "outcomes": {name: outcome_json(o[i]) for name, o in outs.items()}}
                              for i, qe in enumerate(qes)]}
    (out / "frontier.json").write_text(json.dumps(frontier, indent=1, default=float) + "\n", encoding="utf-8",
                                       newline="\n")

    print(f"confidence (all {cq_all['n_rows']} rows, {cq_all['n_wrong']} wrong): v1 AUROC "
          f"{cq_all['v1_heuristic']['auroc']:.3f}; " + "; ".join(
              f"{k} {v['auroc']:.3f} (diff CI {v['vs_v1']['ci_diff'][0]:+.3f}..{v['vs_v1']['ci_diff'][1]:+.3f}) "
              f"ECE {v['ece']:.3f}" for k, v in cq_all["variants"].items()))
    for name, p in points.items():
        print(f"  {name:<18} acc {p['accuracy']:.3f}  cost ${p['cost']:.7f}  escalated {p['escalation_rate']:.2f}")
    b = compare["learned_voc"]["vs_v1_fixed"]
    print(f"learned+voc - v1: {b['acc_diff_points']:+.1f} pts (CI {b['acc_ci95'][0]:+.1f}..{b['acc_ci95'][1]:+.1f}), "
          f"cost {b['cost_diff_usd']:+.7f}; PROMOTE: {verdict['promote']}")
    print(f"wrote {out / 'metrics.json'}, frontier.json, charts/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
