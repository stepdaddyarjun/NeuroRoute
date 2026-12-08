"""Learned confidence (Final Prompt 6): P(correct | evidence) for an answer from tier t.

- Model: L2 logistic regression (the router's own IRLS, numpy) on the evidence columns of one VARIANT
  (learning/evidence.py: "live" = what the running system has; "full" and the ablations for the evaluation).
- Calibration: Platt scaling fitted on DEV: p = sigmoid(a * z + b), z = the raw model's logit.
- Saved as JSON (never pickle). Wording everywhere: "learned confidence, calibrated on dev".
- Explanation: for each feature group, how much the calibrated probability moves when that group is set to its
  training mean ("verifier agreed +0.21"). The top 3 by size are shown.
Metrics for the evaluation (AUROC with bootstrap CI, ECE, Brier, reliability bins, risk-coverage, AURC) are here too.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from neuroroute.learning import evidence as ev
from neuroroute.learning.router_model import fit_logistic, sigmoid

MODEL_VERSION = 1
L2 = 1.0
PLATT_L2 = 1e-3
LABEL = "learned confidence, calibrated on dev"


def _matrix(rows: list[dict[str, float]], cols: tuple[str, ...]) -> np.ndarray:
    return np.asarray([[float(r[c]) for c in cols] for r in rows], dtype=float)


@dataclass
class ConfidenceModel:
    variant: str
    columns: tuple[str, ...]
    weights: list[float]
    platt: tuple[float, float] = (1.0, 0.0)     # (a, b); identity until calibrated
    means: dict[str, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)

    # ------------------------------------------------------------ fit
    @classmethod
    def fit(cls, feats: list[dict[str, float]], y: list[int], variant: str, l2: float = L2,
            meta: dict | None = None) -> "ConfidenceModel":
        cols = ev.columns(variant)
        if cols[0] != "bias":
            raise ValueError("column 0 must be the bias")
        X = _matrix(feats, cols)
        w = fit_logistic(X, np.asarray(y, dtype=float), l2=l2)
        means = {c: float(X[:, i].mean()) for i, c in enumerate(cols)}
        return cls(variant=variant, columns=cols, weights=w.tolist(), means=means, meta=dict(meta or {}))

    def calibrate(self, feats: list[dict[str, float]], y: list[int]) -> "ConfidenceModel":
        """Platt scaling on held-out rows (DEV): logistic regression of y on [1, z]."""
        z = self.logits(feats)
        X = np.column_stack([np.ones_like(z), z])
        b, a = fit_logistic(X, np.asarray(y, dtype=float), l2=PLATT_L2, l2_bias=PLATT_L2)
        self.platt = (float(a), float(b))
        return self

    # ------------------------------------------------------------ predict
    def logits(self, feats: list[dict[str, float]]) -> np.ndarray:
        return _matrix(feats, self.columns) @ np.asarray(self.weights)

    def predict_raw(self, feats: list[dict[str, float]]) -> np.ndarray:
        return sigmoid(self.logits(feats))

    def predict(self, feats: list[dict[str, float]]) -> np.ndarray:
        a, b = self.platt
        return sigmoid(a * self.logits(feats) + b)

    def predict_one(self, f: dict[str, float]) -> float:
        return float(self.predict([f])[0])

    def explain(self, f: dict[str, float], top: int = 3) -> list[dict]:
        """The groups that move this answer's probability most, vs the same answer with that group at its training
        mean. delta > 0 = this evidence raised the confidence."""
        p = self.predict_one(f)
        out = []
        for group, cols in ev.GROUPS.items():
            used = [c for c in cols if c in self.columns]
            if not used:
                continue
            g = dict(f)
            for c in used:
                g[c] = self.means.get(c, 0.0)
            delta = p - self.predict_one(g)
            out.append({"group": group, "label": ev.describe(group, f), "delta": round(delta, 4)})
        out.sort(key=lambda d: (-abs(d["delta"]), d["group"]))
        return out[:top]

    # ------------------------------------------------------------ JSON (never pickle)
    def to_json(self) -> dict:
        return {"version": MODEL_VERSION, "label": LABEL, "variant": self.variant, "columns": list(self.columns),
                "weights": self.weights, "platt": list(self.platt), "means": self.means, "meta": self.meta}

    @classmethod
    def from_json(cls, d: dict) -> "ConfidenceModel":
        if d.get("version") != MODEL_VERSION:
            raise ValueError(f"confidence model version {d.get('version')!r} != {MODEL_VERSION}")
        cols = tuple(d["columns"])
        if cols != ev.columns(d["variant"]):
            raise ValueError("confidence model columns differ from this code's; retrain with train_confidence.py")
        return cls(variant=d["variant"], columns=cols, weights=[float(w) for w in d["weights"]],
                   platt=(float(d["platt"][0]), float(d["platt"][1])), means={k: float(v) for k, v in d["means"].items()},
                   meta=d.get("meta", {}))


@dataclass
class ConfidenceBundle:
    """All variants trained together (one JSON file). The running system uses `live`."""
    models: dict[str, ConfidenceModel]
    data_hash: str = ""
    meta: dict = field(default_factory=dict)

    @property
    def live(self) -> ConfidenceModel:
        return self.models["live"]

    def to_json(self) -> dict:
        return {"version": MODEL_VERSION, "label": LABEL, "data_hash": self.data_hash, "meta": self.meta,
                "models": {k: m.to_json() for k, m in self.models.items()}}

    @classmethod
    def from_json(cls, d: dict) -> "ConfidenceBundle":
        if d.get("version") != MODEL_VERSION:
            raise ValueError(f"confidence bundle version {d.get('version')!r} != {MODEL_VERSION}")
        return cls(models={k: ConfidenceModel.from_json(v) for k, v in d["models"].items()},
                   data_hash=d.get("data_hash", ""), meta=d.get("meta", {}))

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_json(), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        return p

    @classmethod
    def load(cls, path: Path | str) -> "ConfidenceBundle":
        p = Path(path)
        if p.suffix.lower() != ".json":
            raise ValueError(f"confidence models are JSON only (got {p.name}); pickle is never loaded")
        return cls.from_json(json.loads(p.read_text(encoding="utf-8")))


def data_hash(rows: list[tuple[str, str, dict[str, float], int]]) -> str:
    """SHA-256 of (question id, tier, features, label) rows: names the model file."""
    canon = json.dumps(sorted([[q, t, f, y] for q, t, f, y in rows], key=lambda r: (r[0], r[1])), sort_keys=True,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


_LOADED: dict[tuple[str, float], ConfidenceBundle] = {}


def load_bundle(path: Path | str) -> ConfidenceBundle:
    p = Path(path).resolve()
    key = (str(p), p.stat().st_mtime)
    if key not in _LOADED:
        _LOADED.clear()
        _LOADED[key] = ConfidenceBundle.load(p)
    return _LOADED[key]


# ---------------------------------------------------------------- metrics

def auroc(scores, y) -> float | None:
    """Probability that a random right answer scores higher than a random wrong one (ties count half)."""
    s, yy = np.asarray(scores, float), np.asarray(y, bool)
    pos, neg = s[yy], s[~yy]
    if len(pos) == 0 or len(neg) == 0:
        return None
    greater = (pos[:, None] > neg[None, :]).sum()
    ties = (pos[:, None] == neg[None, :]).sum()
    return float((greater + 0.5 * ties) / (len(pos) * len(neg)))


def reliability(scores, y, n_bins: int = 10) -> dict:
    """ECE = sum_bins |bin|/N * |mean score - observed rate| (10 equal-width bins); Brier; the bins."""
    s, yy = np.asarray(scores, float), np.asarray(y, float)
    edges = np.linspace(0, 1, n_bins + 1)
    bins, ece = [], 0.0
    for i in range(n_bins):
        sel = (s >= edges[i]) & ((s < edges[i + 1]) if i < n_bins - 1 else (s <= edges[i + 1]))
        if not sel.any():
            bins.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": 0})
            continue
        mp, my = float(s[sel].mean()), float(yy[sel].mean())
        ece += sel.sum() / len(s) * abs(mp - my)
        bins.append({"lo": float(edges[i]), "hi": float(edges[i + 1]), "n": int(sel.sum()), "mean_score": mp,
                     "observed": my})
    return {"ece": float(ece), "brier": float(np.mean((s - yy) ** 2)), "n": int(len(s)), "bins": bins}


def risk_coverage(scores, y) -> dict:
    """Accept the most confident answers first. For each coverage (share accepted), risk = error rate among the
    accepted. AURC = mean risk over all coverages (lower is better). Ties are accepted together."""
    s, yy = np.asarray(scores, float), np.asarray(y, float)
    order = np.argsort(-s, kind="stable")
    s_sorted, err = s[order], 1.0 - yy[order]
    points, n = [], len(s)
    cum = np.cumsum(err)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        points.append({"coverage": (j + 1) / n, "risk": float(cum[j] / (j + 1)), "threshold": float(s_sorted[i])})
        i = j + 1
    risks = cum / np.arange(1, n + 1)
    return {"points": points, "aurc": float(risks.mean()) if n else None, "base_risk": float(err.mean()) if n else None}


def bootstrap_auroc(scores_a, scores_b, y, groups, n: int = 10_000, seed: int = 2026) -> dict:
    """Paired bootstrap over QUESTIONS (groups: the question id of each row; the 3 tier rows of a question move
    together). Returns AUROC of A and B with 95% CIs and the CI of A - B."""
    a, b, yy = np.asarray(scores_a, float), np.asarray(scores_b, float), np.asarray(y, bool)
    g = np.asarray(groups)
    uniq = sorted(set(g.tolist()))
    idx_of = {u: np.flatnonzero(g == u) for u in uniq}
    rng = np.random.default_rng(seed)
    va, vb, vd = [], [], []
    for _ in range(n):
        pick = rng.integers(0, len(uniq), size=len(uniq))
        rows = np.concatenate([idx_of[uniq[i]] for i in pick])
        ra, rb = auroc(a[rows], yy[rows]), auroc(b[rows], yy[rows])
        if ra is None or rb is None:
            continue
        va.append(ra)
        vb.append(rb)
        vd.append(ra - rb)

    def ci(v):
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if v else [None, None]
    return {"auroc_a": auroc(a, yy), "auroc_b": auroc(b, yy), "ci_a": ci(va), "ci_b": ci(vb),
            "diff": (auroc(a, yy) or 0) - (auroc(b, yy) or 0), "ci_diff": ci(vd), "resamples": len(vd), "seed": seed}
