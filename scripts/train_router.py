"""Build the learned router from results/matrix-*/ (train + dev only; never test, never live traffic). $0, no calls.

  .\\.venv\\Scripts\\python.exe scripts\\train_router.py                 # CV, fit, dev lambda, save model + selection
  .\\.venv\\Scripts\\python.exe scripts\\train_router.py --scale-check   # + inference timing with 10K synthetic rows

Steps (fixed in PROGRESS.md before training):
1. similarity (bm25 | char3), k, m: 5-fold CV on train+dev (log-loss of p_t).
2. Fit the prior + kNN on TRAIN with those settings.
3. On DEV, sweep lambda; normal = largest lambda within 1 point of the best dev accuracy; tight/minimal = 3 points.
   The same rule picks a lambda for the prior-only and kNN-only ablations.
4. Save models/router/router-<data hash>.json and results/router-N/selection.json (--out; frozen before test is read).
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from neuroroute.learning.router_data import (  # noqa: E402
    MODELS_DIR, matrix_run_dirs, run_roles, tier_prices, training_questions)
from neuroroute.learning.router_eval import cv_select, pick_lambdas, sweep  # noqa: E402
from neuroroute.learning.router_model import RouterModel, TrainItem, data_hash  # noqa: E402

OUT_DIR = ROOT / "results" / "router-1"


def p95_ms(fn, queries: list, repeat: int = 1) -> float:
    times = []
    for q in queries * repeat:
        t0 = time.perf_counter()
        fn(q)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.percentile(times, 95))


def synthetic_items(base: list[TrainItem], n: int, seed: int = 2026) -> list[TrainItem]:
    """n fake training rows: random word sequences drawn from the real questions' words (seeded)."""
    rng = random.Random(seed)
    words = [w for it in base for w in it.text.split()]
    out = []
    for i in range(n):
        src = base[i % len(base)]
        text = " ".join(rng.choice(words) for _ in range(rng.randint(8, 80)))
        out.append(TrainItem(id=f"syn-{i}", text=text, category=src.category, x=src.x, correct=src.correct,
                             tokens_in=src.tokens_in, tokens_out=src.tokens_out))
    return out


def scale_check(model: RouterModel, queries) -> dict:
    out = {"note": "p95 of one predict() call (prior + kNN + cost), ms, this machine; analyzer/estimator not included"}
    for sim in ("bm25", "char3"):
        real = model.with_params(similarity=sim)
        real.index  # build once
        big = RouterModel(weights=model.weights, items=synthetic_items(model.items, 10_000), prices=model.prices,
                          similarity=sim, k=model.k, m=model.m, min_sim=model.min_sim)
        t0 = time.perf_counter()
        big.index
        build_s = time.perf_counter() - t0
        out[sim] = {
            "real_rows": len(model.items),
            "p95_ms_real": round(p95_ms(lambda q: real.predict(q.text, q.x, q.category), queries, 5), 3),
            "synthetic_rows": 10_000, "index_build_s": round(build_s, 2),
            "p95_ms_10k": round(p95_ms(lambda q: big.predict(q.text, q.x, q.category), queries, 2), 3)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scale-check", action="store_true", help="also time inference with 10K synthetic rows")
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    args = ap.parse_args()
    args.out = args.out.resolve()

    runs = matrix_run_dirs()
    roles = run_roles(runs)
    prices = tier_prices(roles)
    qs, left_out = training_questions(runs)
    train = [q for q in qs if q.split == "train"]
    dev = [q for q in qs if q.split == "dev"]
    print(f"matrix runs: {[r.name for r in runs]}; train {len(train)}, dev {len(dev)} questions "
          f"(left out: {left_out}); test NOT read")

    cv = cv_select(train + dev, prices)
    best = cv["best"]
    print(f"CV (5-fold, train+dev): best {best['similarity']} k={best['k']} m={best['m']} "
          f"log-loss {best['logloss']:.4f} (prior only {cv['prior_only_logloss']:.4f}; "
          f"best per similarity {cv['best_per_similarity']})")

    items = [q.item() for q in train]
    h = data_hash(items)
    meta = {"trained": date.today().isoformat(), "matrix_runs": [r.name for r in runs], "n_train": len(train),
            "n_dev": len(dev), "roles": {t: roles[t] for t in ("small", "medium", "strong")},
            "trained_on": "train split only; similarity/k/m by 5-fold CV on train+dev; lambda on dev",
            "note": f"p_t is a model estimate; see results/{args.out.name} for its calibration on test"}
    model = RouterModel.fit(items, prices, similarity=best["similarity"], k=best["k"], m=best["m"],
                            data_hash=h, meta=meta)

    variants = {"blend": model, "prior": model.with_params(mode="prior"), "knn": model.with_params(mode="knn")}
    dev_sweeps, lambdas = {}, {}
    for name, mdl in variants.items():
        dev_sweeps[name] = sweep(mdl, dev)
        lambdas[name] = pick_lambdas(dev_sweeps[name])
    model.lambda_presets = {k: lambdas["blend"][k] for k in ("normal", "tight", "minimal")}
    lam = lambdas["blend"]["normal"]
    at = next(r for r in dev_sweeps["blend"] if r["lambda"] == lam)
    print(f"dev: best accuracy {lambdas['blend']['best_dev_accuracy']:.3f}; chosen lambda (normal) {lam:.4g} "
          f"-> dev accuracy {at['accuracy']:.3f}, mean cost ${at['cost']:.6f}, tier share {at['share']}")

    path = model.save(MODELS_DIR / f"router-{h[:12]}.json")
    args.out.mkdir(parents=True, exist_ok=True)
    selection = {"model_file": path.relative_to(ROOT).as_posix(), "data_hash": h, "cv": cv, "lambdas": lambdas,
                 "dev_sweeps": dev_sweeps, "left_out": left_out, "frozen": date.today().isoformat(),
                 "rule": "normal = largest lambda within 1 point of the best dev accuracy; tight/minimal = 3 points"}
    (args.out / "selection.json").write_text(json.dumps(selection, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"saved {path.relative_to(ROOT)} and {(args.out / 'selection.json').relative_to(ROOT)}")

    if args.scale_check:
        sc = scale_check(model, dev)
        (args.out / "scale.json").write_text(json.dumps(sc, indent=1) + "\n", encoding="utf-8", newline="\n")
        print("scale check:", json.dumps(sc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
