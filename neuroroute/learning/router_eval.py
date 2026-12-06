"""Selection (train + dev only) and the final evaluation (test) of the learned router. Final Prompt 2.

Selection, fixed in PROGRESS.md before training:
- similarity (bm25 | char3), k and m: 5-fold CV on train+dev, mean log-loss of p_t over questions x tiers.
- lambda: model trained on TRAIN; on DEV sweep lambda; best = the best dev accuracy over the sweep; chosen = the
  LARGEST lambda whose dev accuracy is within 1 point of best ("normal"); within 3 points = "tight" / "minimal".

Every router here only picks the ANSWERING tier; the outcome of that tier is the real matrix row (forced v1 plan, all
model steps at that tier, no verifier, no escalation). v1 = the tier of the unchanged v1 plan's first model step.
Costs are estimated at reference prices (billed $0 on the free tier).
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass

import numpy as np

from neuroroute.learning.router_data import Question
from neuroroute.learning.router_model import TIERS, RouterModel, choose_tier, guarded_tier

SEED = 2026
LAMBDA_GRID: list[float] = [0.0] + [float(x) for x in np.logspace(0, 5, 51)]   # penalty per US dollar
K_GRID = (1, 3, 5, 10, 20)
M_GRID = (0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0)   # 16-64 added after run 1 hit the edge (8)
NORMAL_WITHIN = 0.01        # 1 accuracy point
TIGHT_WITHIN = 0.03         # 3 accuracy points
BOOTSTRAP_N = 10_000
EPS = 1e-6


# ---------------------------------------------------------------- routing a set of questions

def learned_tier(model: RouterModel, q: Question, lam: float) -> str:
    pred = model.predict(q.text, q.x, q.category)
    t = choose_tier(pred.p, pred.c, lam)
    g, _ = guarded_tier(t, category=q.category, has_image=q.has_image, bare=q.bare, code_task=q.code_task)
    return g if g is not None else q.v1_tier


def score_choices(qs: list[Question], tiers: list[str]) -> dict:
    corr = np.asarray([q.outcomes[t]["correct"] for q, t in zip(qs, tiers)], dtype=float)
    cost = np.asarray([q.outcomes[t]["cost"] for q, t in zip(qs, tiers)], dtype=float)
    return {"accuracy": float(corr.mean()), "cost": float(cost.mean()), "correct": corr, "costs": cost,
            "tiers": list(tiers)}


def oracle_tiers(qs: list[Question]) -> list[str]:
    """Cheapest tier that was right; if no tier was right, the cheapest tier."""
    out = []
    for q in qs:
        right = [t for t in TIERS if q.outcomes[t]["correct"]]
        pool = right or list(TIERS)
        out.append(min(pool, key=lambda t: (q.outcomes[t]["cost"], TIERS.index(t))))
    return out


def sweep(model: RouterModel, qs: list[Question], grid: list[float] = LAMBDA_GRID) -> list[dict]:
    preds = [model.predict(q.text, q.x, q.category) for q in qs]
    rows = []
    for lam in grid:
        tiers = []
        for q, pr in zip(qs, preds):
            g, _ = guarded_tier(choose_tier(pr.p, pr.c, lam), category=q.category, has_image=q.has_image,
                                bare=q.bare, code_task=q.code_task)
            tiers.append(g if g is not None else q.v1_tier)
        s = score_choices(qs, tiers)
        rows.append({"lambda": lam, "accuracy": s["accuracy"], "cost": s["cost"],
                     "share": {t: tiers.count(t) / len(tiers) for t in TIERS}})
    return rows


def pick_lambdas(dev_sweep: list[dict]) -> dict:
    """The pre-registered rule: the largest lambda within 1 point of the best dev accuracy (normal), 3 points (tight)."""
    best = max(r["accuracy"] for r in dev_sweep)
    normal = max(r["lambda"] for r in dev_sweep if r["accuracy"] >= best - NORMAL_WITHIN - 1e-12)
    tight = max(r["lambda"] for r in dev_sweep if r["accuracy"] >= best - TIGHT_WITHIN - 1e-12)
    return {"best_dev_accuracy": best, "normal": normal, "tight": tight, "minimal": tight}


# ---------------------------------------------------------------- CV selection of similarity, k, m

def folds(ids: list[str], n_folds: int = 5, seed: int = SEED) -> list[set[str]]:
    order = sorted(ids)
    random.Random(seed).shuffle(order)
    return [set(order[i::n_folds]) for i in range(n_folds)]


def _logloss(p: float, y: int) -> float:
    p = min(1 - EPS, max(EPS, p))
    return -(y * math.log(p) + (1 - y) * math.log(1 - p))


def cv_select(qs: list[Question], prices: dict, *, sims=("bm25", "char3"), k_grid=K_GRID, m_grid=M_GRID,
              n_folds: int = 5, min_sim: float = 0.1, l2: float = 1.0, seed: int = SEED) -> dict:
    """5-fold CV on train+dev. Returns the table and the best (similarity, k, m) by mean log-loss (ties: fewer
    neighbours, then a stronger prior)."""
    fs = folds([q.id for q in qs], n_folds, seed)
    total: dict[tuple, float] = {}
    count = 0
    prior_only = 0.0
    for f in fs:
        tr = [q for q in qs if q.id not in f]
        te = [q for q in qs if q.id in f]
        base = RouterModel.fit([q.item() for q in tr], prices, l2=l2, min_sim=min_sim)
        priors = [base.prior(q.x) for q in te]
        for q, pr in zip(te, priors):
            prior_only += sum(_logloss(pr[t], q.outcomes[t]["correct"]) for t in TIERS)
        count += len(te) * len(TIERS)
        for sim in sims:
            mdl = base.with_params(similarity=sim)
            simv = [mdl.index.similarities(q.text) for q in te]
            for k in k_grid:
                for q, pr, sv in zip(te, priors, simv):
                    kk = min(k, len(sv))
                    top = np.argpartition(-sv, kk - 1)[:kk]
                    nb = [(int(i), float(sv[i])) for i in top if sv[i] >= min_sim]
                    w = sum(s for _, s in nb)
                    for m in m_grid:
                        loss = 0.0
                        for t in TIERS:
                            hit = sum(s * mdl.items[i].correct[t] for i, s in nb)
                            p = (hit + m * pr[t]) / (w + m)
                            loss += _logloss(p, q.outcomes[t]["correct"])
                        total[(sim, k, m)] = total.get((sim, k, m), 0.0) + loss
    table = [{"similarity": s, "k": k, "m": m, "logloss": v / count} for (s, k, m), v in sorted(total.items())]
    best = min(table, key=lambda r: (round(r["logloss"], 12), r["k"], -r["m"]))
    per_sim = {s: min(r["logloss"] for r in table if r["similarity"] == s) for s in sims}
    return {"table": table, "best": best, "best_per_similarity": per_sim, "prior_only_logloss": prior_only / count,
            "n_questions": len(qs), "n_folds": n_folds, "seed": seed}


# ---------------------------------------------------------------- final metrics

def random_mix(points: dict[str, dict], target_cost: float, cheap: str, best: str) -> dict:
    """Expected accuracy of sending each question to `best` with probability q and to `cheap` otherwise, with q set
    so the expected cost equals target_cost (clipped to [0, 1])."""
    c0, c1 = points[cheap]["cost"], points[best]["cost"]
    a0, a1 = points[cheap]["accuracy"], points[best]["accuracy"]
    q = 0.0 if c1 == c0 else min(1.0, max(0.0, (target_cost - c0) / (c1 - c0)))
    return {"p_best": q, "accuracy": a0 + q * (a1 - a0), "cost": c0 + q * (c1 - c0)}


def acc_at_budget(frontier: list[dict], budget: float, floor: float) -> float:
    ok = [r["accuracy"] for r in frontier if r["cost"] <= budget + 1e-15]
    return max(ok) if ok else floor


def apgr(frontier: list[dict], cheap: dict, best: dict, n: int = 101) -> float | None:
    """Average performance gap recovered between the cheapest fixed tier and the most accurate fixed tier, over
    n cost budgets evenly spaced from the cheap tier's cost to the best tier's cost."""
    gap = best["accuracy"] - cheap["accuracy"]
    if gap <= 0 or best["cost"] <= cheap["cost"]:
        return None
    budgets = np.linspace(cheap["cost"], best["cost"], n)
    return float(np.mean([(acc_at_budget(frontier, b, cheap["accuracy"]) - cheap["accuracy"]) / gap
                          for b in budgets]))


def cost_to_reach(frontier: list[dict], target_acc: float) -> float | None:
    ok = [r["cost"] for r in frontier if r["accuracy"] >= target_acc - 1e-12]
    return min(ok) if ok else None


def bootstrap_paired(a_corr, b_corr, a_cost, b_cost, n: int = BOOTSTRAP_N, seed: int = SEED) -> dict:
    """Paired bootstrap over questions of (A - B): accuracy in points, mean cost in USD. 95% percentile CI."""
    a_corr, b_corr = np.asarray(a_corr, float), np.asarray(b_corr, float)
    a_cost, b_cost = np.asarray(a_cost, float), np.asarray(b_cost, float)
    m = len(a_corr)
    idx = np.random.default_rng(seed).integers(0, m, size=(n, m))
    dacc = (a_corr - b_corr)[idx].mean(axis=1) * 100
    dcost = (a_cost - b_cost)[idx].mean(axis=1)
    return {"acc_diff_points": float((a_corr - b_corr).mean() * 100),
            "acc_ci95": [float(np.percentile(dacc, 2.5)), float(np.percentile(dacc, 97.5))],
            "cost_diff_usd": float((a_cost - b_cost).mean()),
            "cost_ci95": [float(np.percentile(dcost, 2.5)), float(np.percentile(dcost, 97.5))],
            "resamples": n, "seed": seed}


def mcnemar_exact(a_corr, b_corr) -> dict:
    """Exact two-sided McNemar: b = A right & B wrong, c = A wrong & B right; p = 2 * P(X <= min(b, c)),
    X ~ Binomial(b + c, 1/2), capped at 1."""
    a, b_ = np.asarray(a_corr, bool), np.asarray(b_corr, bool)
    b = int(np.sum(a & ~b_))
    c = int(np.sum(~a & b_))
    n = b + c
    if n == 0:
        return {"a_only": b, "b_only": c, "p_value": 1.0}
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return {"a_only": b, "b_only": c, "p_value": min(1.0, 2 * tail)}


def calibration(model: RouterModel, qs: list[Question], n_bins: int = 10) -> dict:
    """Reliability of p_t on these questions, pooled over the 3 tiers. ECE = sum_bins |bin|/N * |mean p - mean y|."""
    ps, ys = [], []
    for q in qs:
        pr = model.predict(q.text, q.x, q.category)
        for t in TIERS:
            ps.append(pr.p[t])
            ys.append(1.0 if q.outcomes[t]["correct"] else 0.0)
    ps_a, ys_a = np.asarray(ps), np.asarray(ys)
    edges = np.linspace(0, 1, n_bins + 1)
    bins = []
    ece = 0.0
    for i in range(n_bins):
        sel = (ps_a >= edges[i]) & ((ps_a < edges[i + 1]) if i < n_bins - 1 else (ps_a <= edges[i + 1]))
        if not sel.any():
            bins.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": 0})
            continue
        mp, my = float(ps_a[sel].mean()), float(ys_a[sel].mean())
        ece += sel.sum() / len(ps_a) * abs(mp - my)
        bins.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(sel.sum()), "mean_p": mp,
                     "observed": my})
    return {"ece": float(ece), "n": len(ps), "bins": bins, "brier": float(np.mean((ps_a - ys_a) ** 2))}


def regret(qs: list[Question], tiers: list[str], lam: float) -> float:
    """Mean over questions of [max_t (correct_t - lam * cost_t)] - (correct_chosen - lam * cost_chosen)."""
    out = []
    for q, ch in zip(qs, tiers):
        u = {t: float(q.outcomes[t]["correct"]) - lam * q.outcomes[t]["cost"] for t in TIERS}
        out.append(max(u.values()) - u[ch])
    return float(np.mean(out))


@dataclass
class Selection:
    similarity: str
    k: int
    m: float
    lambdas: dict
    dev_sweep: list[dict]


def promotion(boot_vs_v1: dict, acc_l: float, acc_v1: float, cost_l: float, cost_v1: float) -> dict:
    """The rule written in PROGRESS.md before training (see there for the exact wording)."""
    a = boot_vs_v1["acc_ci95"][0] >= -2.0 and cost_l < cost_v1
    b = acc_l > acc_v1 and cost_l <= cost_v1
    return {"ci_lower_points": boot_vs_v1["acc_ci95"][0], "cheaper": cost_l < cost_v1,
            "condition_a_ci_and_cheaper": a, "condition_b_more_accurate_same_or_lower_cost": b,
            "promote": bool(a or b)}
