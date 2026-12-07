"""Final evaluation of the learned router on the frozen TEST split -> results/router-N/. $0, no model calls.

  .\\.venv\\Scripts\\python.exe scripts\\eval_router.py                          # THE final evaluation (reads test ONCE)
  .\\.venv\\Scripts\\python.exe scripts\\eval_router.py --rehearse-on-dev DIR    # same code on DEV, to debug; no test

Test is read exactly once: results/router-1/test_opened.json is written BEFORE the read, and a second run refuses
(delete that file only if you deliberately accept a second look at test, and say so in PROGRESS.md). In-process,
read_test_questions_once() raises on a second call.

Final Prompt 5 (router-2, after matrix batch 2): a NEW output folder may read test again, but only with
--second-look, and the read is recorded: every earlier results/router-*/test_opened.json is listed in the new marker
and in metrics.json ("test_reads", "test_reuse_note"). The questions that earlier runs did NOT see (new in batch 2)
are also scored on their own ("fresh_test"), as extra information; the promotion rule uses the whole test split.

Everything the routers choose comes from train/dev (model, k, m, similarity, lambda: results/router-1/selection.json,
written by scripts/train_router.py). The outcomes are the real matrix rows; costs are estimated at reference prices
(billed $0, Groq free tier).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from neuroroute.core.config import load_app_settings  # noqa: E402
from neuroroute.learning import router_data as rd  # noqa: E402
from neuroroute.learning.router_eval import (  # noqa: E402
    BOOTSTRAP_N, SEED, apgr, bootstrap_paired, calibration, cost_to_reach, learned_tier, mcnemar_exact,
    oracle_tiers, promotion, random_mix, regret, score_choices, sweep)
from neuroroute.learning.router_model import TIERS, RouterModel  # noqa: E402

OUT_DIR = ROOT / "results" / "router-1"
VARIANTS = {"blend": "kNN+prior (learned)", "prior": "prior only", "knn": "kNN only"}
FRACTIONS = (0.25, 0.5, 0.75, 1.0)
CURVE_SEEDS = (1, 2, 3, 4, 5)

# chart colours: validated categorical slots 1-3 (dataviz reference palette) + text inks
C_SERIES = {"blend": "#257de0", "prior": "#f47230", "knn": "#00b894"}
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"


def strip(s: dict) -> dict:
    return {k: v for k, v in s.items() if k not in ("correct", "costs", "tiers")}


def learning_curve(train, test, sel, prices, lam) -> list[dict]:
    rows = []
    for frac in FRACTIONS:
        for seed in CURVE_SEEDS:
            ids = sorted(q.id for q in train)
            random.Random(f"{SEED}:{seed}").shuffle(ids)
            keep = set(ids[:max(5, round(frac * len(ids)))])
            sub = [q for q in train if q.id in keep]
            mdl = RouterModel.fit([q.item() for q in sub], prices, similarity=sel["similarity"], k=sel["k"],
                                  m=sel["m"])
            tiers = [learned_tier(mdl, q, lam) for q in test]
            s = score_choices(test, tiers)
            rows.append({"fraction": frac, "seed": seed, "n_train": len(sub), "regret": regret(test, tiers, lam),
                         "accuracy": s["accuracy"], "cost": s["cost"]})
    return rows


# ---------------------------------------------------------------- charts

def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", color=INK, fontsize=11)
    ax.set_xlabel(xlabel, color=INK2)
    ax.set_ylabel(ylabel, color=INK2)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(INK2)
    ax.tick_params(colors=INK2)


def chart_frontier(path: Path, label: str, points: dict, sweeps: dict, chosen: dict, mix_line: list) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(9, 6.2), dpi=130)
    k = 1e6        # cost axis in micro-dollars per question
    for name, sw in sweeps.items():
        pts = sorted({(r["cost"], r["accuracy"]) for r in sw})
        xs, ys = [c * k for c, _ in pts], [a * 100 for _, a in pts]
        ax.plot(xs, ys, color=C_SERIES[name], linewidth=2, marker="o", markersize=4, label=VARIANTS[name], zorder=3)
        cp = chosen[name]
        ax.plot([cp["cost"] * k], [cp["accuracy"] * 100], marker="o", markersize=10, color=C_SERIES[name],
                markeredgecolor="white", markeredgewidth=2, zorder=5)
    ax.plot([p[0] * k for p in mix_line], [p[1] * 100 for p in mix_line], color=INK2, linestyle="--", linewidth=1.5,
            label="random mix (small ↔ best fixed tier)", zorder=2)
    ax.plot([], [], marker="o", markersize=10, color=INK2, markeredgecolor="white", linestyle="none",
            label="big dot = the dev-chosen λ")
    offsets = {"always-small": (-10, 10), "always-medium": (7, 6), "always-strong": (-20, 10),
               "v1 rules": (8, -14), "oracle": (7, 6)}
    for name, mk in (("always-small", "s"), ("always-medium", "s"), ("always-strong", "s"), ("v1 rules", "D"),
                     ("oracle", "*")):
        p = points[name]
        ax.plot([p["cost"] * k], [p["accuracy"] * 100], marker=mk, markersize=12 if mk == "*" else 9,
                color=INK if name in ("v1 rules", "oracle") else INK2, markeredgecolor="white", markeredgewidth=1.5,
                linestyle="none", zorder=6)
        ax.annotate(name, (p["cost"] * k, p["accuracy"] * 100), xytext=offsets[name], textcoords="offset points",
                    fontsize=9, color=INK, ha="right" if offsets[name][0] < 0 else "left")
    _style(ax, f"Accuracy vs average estimated cost per question - {label}",
           "average estimated cost per question (micro-USD, reference prices; billed $0)", "accuracy (%)")
    lo, hi = ax.get_xlim()
    ax.set_xlim(lo - 0.04 * (hi - lo), hi + 0.04 * (hi - lo))
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.13), ncol=3, frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_learning_curve(path: Path, label: str, rows: list[dict]) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4.3), dpi=130)
    xs, ms, sds = [], [], []
    for frac in FRACTIONS:
        r = [x for x in rows if x["fraction"] == frac]
        xs.append(r[0]["n_train"])
        ms.append(float(np.mean([x["regret"] for x in r])))
        sds.append(float(np.std([x["regret"] for x in r])))
    ax.errorbar(xs, ms, yerr=sds, color=C_SERIES["blend"], linewidth=2, marker="o", markersize=8, capsize=4)
    for x, m in zip(xs, ms):
        ax.annotate(f"{m:.3f}", (x, m), xytext=(6, 6), textcoords="offset points", fontsize=8, color=INK)
    _style(ax, f"Learning curve (kNN+prior, dev-chosen λ)" + chr(10) + f"{label}",
           "training questions (25/50/75/100% of train; mean ± sd over 5 seeds)",
           "regret (utility units, lower is better)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def chart_calibration(path: Path, label: str, cal: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 5.2), dpi=130)
    ax.plot([0, 1], [0, 1], color=INK2, linestyle="--", linewidth=1, label="perfect calibration")
    bins = [b for b in cal["bins"] if b["n"]]
    ax.plot([b["mean_p"] for b in bins], [b["observed"] for b in bins], color=C_SERIES["blend"], linewidth=2,
            marker="o", markersize=8, label="kNN+prior p_t")
    for b in bins:
        ax.annotate(f"n={b['n']}", (b["mean_p"], b["observed"]), xytext=(6, -12), textcoords="offset points",
                    fontsize=8, color=INK)
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    _style(ax, f"Reliability of p_t - {label} (ECE {cal['ece']:.3f})", "predicted p_t (bin mean)",
           "observed share correct")
    ax.legend(loc="upper left", frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def earlier_test_reads(out: Path) -> list[dict]:
    """Every OTHER results/router-*/ folder whose test split was already read: run name, when, and the question
    ids it scored (from its frontier.json; empty if that file is missing)."""
    found = []
    for d in sorted((ROOT / "results").glob("router-*")):
        m = d / "test_opened.json"
        if not m.is_file() or d.resolve() == Path(out).resolve():
            continue
        info = json.loads(m.read_text(encoding="utf-8"))
        ids: set[str] = set()
        fr = d / "frontier.json"
        if fr.is_file():
            ids = {q["id"] for q in json.loads(fr.read_text(encoding="utf-8")).get("questions", [])}
        found.append({"run": d.name, "opened_utc": info.get("opened_utc"), "model_file": info.get("model_file"),
                      "n_questions": len(ids), "question_ids": ids})
    return found


# ---------------------------------------------------------------- main

def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--rehearse-on-dev", type=Path, default=None, metavar="DIR",
                    help="run the same evaluation on DEV into DIR (debugging; test is not read)")
    ap.add_argument("--second-look", action="store_true",
                    help="allow this NEW folder to read test although an earlier router run already did (recorded)")
    args = ap.parse_args()
    args.out = args.out.resolve()

    sel_path = args.out / "selection.json"
    selection = json.loads(sel_path.read_text(encoding="utf-8"))
    model_file = ROOT / load_app_settings().router.model_file
    model = RouterModel.load(model_file)
    if model.data_hash != selection["data_hash"]:
        raise SystemExit(f"model {model_file.name} does not match selection.json; re-run scripts/train_router.py")
    lam = selection["lambdas"]["blend"]["normal"]
    sel = {"similarity": model.similarity, "k": model.k, "m": model.m}

    runs = rd.matrix_run_dirs()
    trdev, _ = rd.training_questions(runs)
    train = [q for q in trdev if q.split == "train"]
    dev = [q for q in trdev if q.split == "dev"]

    earlier = earlier_test_reads(args.out)
    seen_before: set[str] = set()
    if args.rehearse_on_dev:
        out, label, qs, left_out = args.rehearse_on_dev, "DEV REHEARSAL (not test)", dev, {}
        out.mkdir(parents=True, exist_ok=True)
        earlier = []
    else:
        out, label = args.out, "TEST"
        marker = out / "test_opened.json"
        if marker.exists():
            raise SystemExit(f"{marker} exists: the test split was already read once. "
                             "Refusing a second read.")
        if earlier and not args.second_look:
            raise SystemExit(f"an earlier router run already read test ({', '.join(e['run'] for e in earlier)}); "
                             "pass --second-look to read it again in this new folder (it is recorded)")
        for e in earlier:
            seen_before |= e["question_ids"]
        marker.write_text(json.dumps({
            "opened_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "model_file": model_file.relative_to(ROOT).as_posix(),
            "selection_sha256": hashlib.sha256(sel_path.read_bytes()).hexdigest(),
            "earlier_test_reads": [{k: v for k, v in e.items() if k != "question_ids"} for e in earlier],
            "note": "written BEFORE the test split was read; this folder reads the test split exactly once"},
            indent=1) + "\n", encoding="utf-8", newline="\n")
        qs, left_out = rd.read_test_questions_once(runs)
        assert rd.test_reads() == 1, "the test split must be read exactly once"
    n = len(qs)
    print(f"{label}: {n} questions (left out: {left_out})")

    # fixed routers, v1, oracle
    choices = {f"always-{t}": [t] * n for t in TIERS}
    choices["v1 rules"] = [q.v1_tier for q in qs]
    choices["oracle"] = oracle_tiers(qs)
    variants = {"blend": model, "prior": model.with_params(mode="prior"), "knn": model.with_params(mode="knn")}
    lams = {name: selection["lambdas"][name]["normal"] for name in variants}
    for name, mdl in variants.items():
        choices[VARIANTS[name]] = [learned_tier(mdl, q, lams[name]) for q in qs]
    scored = {k: score_choices(qs, v) for k, v in choices.items()}
    points = {k: strip(v) | {"share": {t: v["tiers"].count(t) / n for t in TIERS}} for k, v in scored.items()}

    fixed = {t: points[f"always-{t}"] for t in TIERS}
    cheap = "small"
    best = max(TIERS, key=lambda t: (fixed[t]["accuracy"], -fixed[t]["cost"]))
    sweeps = {name: sweep(mdl, qs) for name, mdl in variants.items()}
    chosen = {name: points[VARIANTS[name]] for name in variants}
    mix = random_mix(fixed, chosen["blend"]["cost"], cheap, best)
    points["random mix @ learned cost"] = mix

    acc_best = fixed[best]["accuracy"]
    frontier_metrics = {}
    for name in variants:
        sw = sweeps[name]
        frontier_metrics[VARIANTS[name]] = {
            "apgr": apgr(sw, fixed[cheap], fixed[best]),
            "cost_to_95pct_of_best": cost_to_reach(sw, 0.95 * acc_best),
            "cost_to_100pct_of_best": cost_to_reach(sw, acc_best)}
    v1p = [points["v1 rules"]]
    frontier_metrics["v1 rules"] = {"apgr": apgr(v1p, fixed[cheap], fixed[best]),
                                    "cost_to_95pct_of_best": cost_to_reach(v1p, 0.95 * acc_best),
                                    "cost_to_100pct_of_best": cost_to_reach(v1p, acc_best)}
    gap = points["oracle"]["accuracy"] - fixed[cheap]["accuracy"]
    gap_closed = {k: (None if gap <= 0 else (points[k]["accuracy"] - fixed[cheap]["accuracy"]) / gap)
                  for k in ("v1 rules", *[VARIANTS[v] for v in variants])}

    L = scored[VARIANTS["blend"]]
    comparisons = {}
    for other in ("v1 rules", "always-small", "always-medium", "always-strong"):
        o = scored[other]
        comparisons[f"learned vs {other}"] = bootstrap_paired(L["correct"], o["correct"], L["costs"], o["costs"])
    for name in ("prior", "knn"):
        a, o = scored[VARIANTS[name]], scored["v1 rules"]
        comparisons[f"{VARIANTS[name]} vs v1 rules"] = bootstrap_paired(a["correct"], o["correct"], a["costs"],
                                                                         o["costs"])
    mcn = mcnemar_exact(L["correct"], scored["v1 rules"]["correct"])
    promo = promotion(comparisons["learned vs v1 rules"], L["accuracy"], scored["v1 rules"]["accuracy"],
                      L["cost"], scored["v1 rules"]["cost"])

    curve = learning_curve(train, qs, sel, model.prices, lam)
    cal = calibration(model, qs)

    preds = {q.id: model.predict(q.text, q.x, q.category) for q in qs}
    frontier_json = {
        "label": label, "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mock": False,
        "cost_note": "estimated cost at reference prices (config/pricing.yaml); real spend $0 (Groq free tier)",
        "p_note": "p_t = model estimate of P(correct | question, tier) from the router trained on TRAIN; heuristic, "
                  "see calibration in metrics.json",
        "model_file": model_file.relative_to(ROOT).as_posix(), "lambda_chosen": lam, "tiers": list(TIERS),
        "routers": points, "sweeps": sweeps,
        "questions": [{"id": q.id, "source": q.source, "category": q.category, "v1_tier": q.v1_tier,
                       "learned_tier": t, "oracle_tier": o,
                       "tiers": {tt: {"correct": bool(q.outcomes[tt]["correct"]), "cost": q.outcomes[tt]["cost"],
                                      "p": round(preds[q.id].p[tt], 4)} for tt in TIERS}}
                      for q, t, o in zip(qs, choices[VARIANTS["blend"]], choices["oracle"])]}
    fresh_idx = [i for i, q in enumerate(qs) if q.id not in seen_before] if earlier else []
    fresh = None
    if earlier:
        fresh = {"n_questions": len(fresh_idx),
                 "note": "test questions that no earlier router run had seen (new in matrix batch 2); extra "
                         "information only, the promotion rule uses the whole test split; very small sample",
                 "routers": {}}
        for k in ("always-small", "always-medium", "always-strong", "v1 rules", VARIANTS["blend"], "oracle"):
            sc = scored[k]
            m_ = len(fresh_idx) or 1
            fresh["routers"][k] = {"accuracy": sum(sc["correct"][i] for i in fresh_idx) / m_,
                                   "cost": sum(sc["costs"][i] for i in fresh_idx) / m_}
    test_reads = [{k: v for k, v in e.items() if k != "question_ids"} for e in earlier]
    reuse_note = None
    if earlier:
        reuse_note = (f"Second look at the test split: {', '.join(e['run'] for e in earlier)} already read it. "
                      f"Nothing was tuned on test (k, m and similarity by cross-validation on train+dev, lambda on "
                      f"dev), but {n - len(fresh_idx)} of these {n} test questions were seen before; "
                      f"{len(fresh_idx)} are new since then.")
    metrics = {
        "label": label, "n_questions": n, "test_reads": test_reads, "test_reuse_note": reuse_note,
        "fresh_test": fresh, "left_out": left_out, "lambda_chosen": lam, "lambdas": lams,
        "selection": sel, "best_fixed_tier": best, "cheapest_fixed_tier": cheap, "routers": points,
        "frontier": frontier_metrics, "oracle_gap_closed": gap_closed, "paired_bootstrap": comparisons,
        "mcnemar_learned_vs_v1": mcn, "calibration": cal, "learning_curve": curve, "promotion": promo,
        "bootstrap": {"resamples": BOOTSTRAP_N, "seed": SEED},
        "apgr_note": "APGR: mean over 101 cost budgets from always-small's to the best fixed tier's cost of "
                     "(best sweep accuracy within the budget - small) / (best fixed - small); the sweep is over "
                     "lambda on this split (hindsight frontier, as in the usual APGR definition)",
    }
    (out / "metrics.json").write_text(json.dumps(metrics, indent=1) + "\n", encoding="utf-8", newline="\n")
    (out / "frontier.json").write_text(json.dumps(frontier_json, indent=1) + "\n", encoding="utf-8", newline="\n")
    charts = out / "charts"
    charts.mkdir(exist_ok=True)
    c0, c1 = fixed[cheap]["cost"], fixed[best]["cost"]
    chart_frontier(charts / "router_frontier.png", label, points, sweeps, chosen,
                   [(c0, fixed[cheap]["accuracy"]), (c1, fixed[best]["accuracy"])])
    chart_learning_curve(charts / "router_learning_curve.png", label, curve)
    chart_calibration(charts / "router_calibration.png", label, cal)

    print(f"{'router':<28} {'accuracy':>8} {'cost/question':>14}  tier share")
    for k, p in points.items():
        share = p.get("share")
        sh = " ".join(f"{t[0]}{share[t]:.0%}" for t in TIERS) if share else f"p(best)={p.get('p_best', 0):.2f}"
        print(f"{k:<28} {p['accuracy']:>8.1%} ${p['cost']:>13.7f}  {sh}")
    c = comparisons["learned vs v1 rules"]
    print(f"learned vs v1: accuracy {c['acc_diff_points']:+.1f} pts (95% CI {c['acc_ci95'][0]:+.1f} .. "
          f"{c['acc_ci95'][1]:+.1f}), cost {c['cost_diff_usd']:+.7f} USD/question; McNemar p={mcn['p_value']:.3f}")
    print(f"ECE {cal['ece']:.3f}; frontier: {json.dumps(frontier_metrics)}")
    if fresh:
        print(f"fresh test questions (not seen by {', '.join(e['run'] for e in earlier)}): {fresh['n_questions']}: "
              + "; ".join(f"{k} {v['accuracy']:.1%} ${v['cost']:.7f}" for k, v in fresh["routers"].items()))
    print(f"PROMOTION: {'PROMOTE learned' if promo['promote'] else 'v1 stays default; learned = experimental'} "
          f"({json.dumps(promo)})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
