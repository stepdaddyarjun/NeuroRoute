"""Train the learned confidence and choose lambda for VoC escalation (Final Prompt 6). Train + dev only. $0, no calls.

  .\\.venv\\Scripts\\python.exe scripts\\train_confidence.py                      # -> models/confidence + results/cascade-1/selection.json
  .\\.venv\\Scripts\\python.exe scripts\\train_confidence.py --out DIR            # another selection folder

Steps (fixed in PROGRESS.md before training):
1. Evidence for every train/dev answer (learning/confidence_data.py); train p_t out-of-fold, dev p_t from router-2.
2. One logistic regression per variant (full, live, no_verifier, no_consistency, no_prior) on TRAIN rows (3 tiers),
   l2 = 1.0; Platt scaling on DEV rows.
3. lambda on DEV with the LIVE variant: sweep the Prompt 2 grid for "learned+voc" (router tier + VoC at the same
   lambda); chosen = the largest lambda within 1 point of the best dev accuracy (also for v1+voc, information only).
4. Save models/confidence/confidence-<data hash>.json and <out>/selection.json. TEST is not read.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from neuroroute.core.config import load_app_settings  # noqa: E402
from neuroroute.learning import cascade  # noqa: E402
from neuroroute.learning.confidence_data import training_evidence  # noqa: E402
from neuroroute.learning.confidence_model import (ConfidenceBundle, ConfidenceModel, auroc, data_hash,  # noqa: E402
                                                  reliability)
from neuroroute.learning.evidence import VARIANT_DROP  # noqa: E402
from neuroroute.learning.router_eval import LAMBDA_GRID, pick_lambdas  # noqa: E402
from neuroroute.learning.router_model import RouterModel  # noqa: E402
from neuroroute.learning.voc import VoCModel  # noqa: E402

OUT_DIR = ROOT / "results" / "cascade-1"
MODELS_DIR = ROOT / "models" / "confidence"


def flat(qes, split: str) -> list:
    return [r for qe in qes if qe.q.split == split for r in qe.rows.values()]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT_DIR)
    ap.add_argument("--models-dir", type=Path, default=MODELS_DIR)
    args = ap.parse_args()
    args.out = args.out.resolve()

    app = load_app_settings()
    router_file = ROOT / app.router.model_file
    router = RouterModel.load(router_file)
    qes, left_out = training_evidence(router)
    train_rows, dev_rows = flat(qes, "train"), flat(qes, "dev")
    dev_q = [qe for qe in qes if qe.q.split == "dev"]
    n_cons = sum(1 for qe in qes if not qe.rows["small"].features["consistency_missing"])
    print(f"router {router_file.name}; train {len(train_rows) // 3} questions, dev {len(dev_q)} "
          f"(left out {left_out}); second samples on {n_cons} train/dev questions; test NOT read")

    h = data_hash([(r.question_id, r.tier, r.features, int(r.correct)) for r in train_rows + dev_rows])
    meta = {"trained": date.today().isoformat(), "router_file": router_file.relative_to(ROOT).as_posix(),
            "n_train_rows": len(train_rows), "n_dev_rows": len(dev_rows), "l2": 1.0,
            "trained_on": "TRAIN rows (3 tiers, p_t out-of-fold); Platt scaling on DEV rows",
            "second_samples_train_dev": n_cons}
    models = {}
    dev_metrics = {}
    for variant in VARIANT_DROP:
        m = ConfidenceModel.fit([r.features for r in train_rows], [int(r.correct) for r in train_rows], variant,
                                meta={"variant": variant})
        m.calibrate([r.features for r in dev_rows], [int(r.correct) for r in dev_rows])
        models[variant] = m
        p = m.predict([r.features for r in dev_rows])
        y = [int(r.correct) for r in dev_rows]
        dev_metrics[variant] = {"auroc": auroc(p, y), **{k: v for k, v in reliability(p, y).items() if k != "bins"}}
    v1 = [(-1.0 if r.v1_score is None else r.v1_score) for r in dev_rows]
    dev_metrics["v1_heuristic"] = {"auroc": auroc(v1, [int(r.correct) for r in dev_rows])}
    print("dev (Platt was fitted on dev, so this is NOT a fair test):",
          {k: round(v["auroc"] or 0, 3) for k, v in dev_metrics.items()})

    voc = VoCModel(router)
    rp = cascade.Replayer(router, voc, models["live"])
    sweeps = {name: cascade.sweep(name, dev_q, rp, LAMBDA_GRID) for name in ("learned_voc", "v1_voc")}
    lambdas = {name: pick_lambdas(sw) for name, sw in sweeps.items()}
    fixed = {name: cascade.score(cascade.run(name, dev_q, None, 0.0))
             for name in ("no_escalation", "v1_fixed", "always_escalate", "oracle")}
    lam = lambdas["learned_voc"]["normal"]
    at = next(r for r in sweeps["learned_voc"] if r["lambda"] == lam)
    print(f"dev: learned+voc best accuracy {lambdas['learned_voc']['best_dev_accuracy']:.3f}; chosen lambda {lam:g} -> "
          f"accuracy {at['accuracy']:.3f}, cost ${at['cost']:.6f}, escalation rate {at['escalation_rate']:.2f}; "
          f"v1 fixed {fixed['v1_fixed']['accuracy']:.3f} ${fixed['v1_fixed']['cost']:.6f}")

    bundle = ConfidenceBundle(models=models, data_hash=h, meta={
        **meta, "voc_m": voc.m, "lambda_presets": {k: lambdas["learned_voc"][k] for k in ("normal", "tight", "minimal")},
        "lambda_v1_voc": lambdas["v1_voc"]["normal"]})
    args.models_dir.mkdir(parents=True, exist_ok=True)
    path = bundle.save(args.models_dir / f"confidence-{h[:12]}.json")
    args.out.mkdir(parents=True, exist_ok=True)
    sel = {"model_file": path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else str(path),
           "router_file": meta["router_file"], "data_hash": h, "lambdas": lambdas, "dev_sweeps": sweeps,
           "dev_fixed": fixed, "dev_confidence": dev_metrics, "left_out": left_out,
           "frozen": date.today().isoformat(),
           "rule": "lambda = largest lambda within 1 point of the best dev accuracy of learned+voc (live variant)"}
    (args.out / "selection.json").write_text(json.dumps(sel, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(f"saved {sel['model_file']} and {(args.out / 'selection.json')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
