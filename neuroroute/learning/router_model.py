"""Learned router (Final Prompt 2): for a question q and each answering tier t in {small, medium, strong}, predict
p_t = P(correct | q, t) and the expected cost c_t, then pick the tier with the largest p_t - lambda * c_t.

In simple words:
- PRIOR: one logistic regression per tier on the rule-based estimator's features (score, category, fired features,
  modality, required tools, log length). Fitted with Newton's method (IRLS), L2-regularised, numpy only.
- kNN: the k most similar TRAIN questions (BM25 over words, or char 3-gram TF-IDF cosine), weighted by similarity.
- BLEND: p_t = (sum_i w_i * correct_i,t + m * prior_t) / (sum_i w_i + m). With no close neighbour, sum w_i = 0 and
  p_t is exactly the prior.
- COST: c_t = predicted tokens x reference price. Tokens = kNN-weighted median per tier; with no neighbour, the
  median of the same estimator category in train; then the overall train median.
- DECISION: argmax_t p_t - lambda * c_t (lambda = penalty per dollar; LOW lambda = HIGH willingness to pay). Ties go
  to the cheaper tier, so a higher lambda never picks a pricier tier.

The model is saved as JSON (never pickle) and named by the hash of the data it was trained on. p_t is a model
estimate, not a calibrated probability unless the calibration check in results/router-1 says so.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from neuroroute.components.retrieval import tokenize

MODEL_VERSION = 1
TIERS: tuple[str, ...] = ("small", "medium", "strong")
CATEGORIES: tuple[str, ...] = ("trivial", "simple", "moderate", "complex", "high_risk")
# Estimator feature names (neuroroute/analysis/estimator.py). Fixed list, so the columns never move.
ESTIMATOR_FEATURES: tuple[str, ...] = (
    "image", "math", "many_numbers", "multi_step", "multi_step_extra", "several_questions", "high_stakes_domain",
    "high_stakes_intent", "code", "generative_task", "ambiguity", "retrieval", "length")
FEATURE_COLUMNS: tuple[str, ...] = (
    "bias", "score", *(f"cat_{c}" for c in CATEGORIES), *(f"feat_{f}" for f in ESTIMATOR_FEATURES),
    "mod_image", "mod_audio", "tool_retrieval", "tool_calculator", "tool_bare_arithmetic", "log_words")
SIMILARITIES: tuple[str, ...] = ("bm25", "char3")


# ---------------------------------------------------------------- features

def feature_vector(est, analysis, bare: bool) -> list[float]:
    """The prior's input, from the estimator (est: ComplexityEstimate) and the analyzer (analysis: InputAnalysis)."""
    fired = {f.name for f in est.features}
    mods = {m.value if hasattr(m, "value") else str(m) for m in est.modalities}
    cat = est.category.value if hasattr(est.category, "value") else str(est.category)
    x = [1.0, float(est.score)]
    x += [1.0 if cat == c else 0.0 for c in CATEGORIES]
    x += [1.0 if f in fired else 0.0 for f in ESTIMATOR_FEATURES]
    x += [1.0 if "image" in mods else 0.0, 1.0 if bool(getattr(analysis, "has_audio", False)) else 0.0,
          1.0 if est.needs_retrieval else 0.0, 1.0 if est.needs_tool else 0.0, 1.0 if bare else 0.0,
          math.log1p(max(0, int(analysis.word_count)))]
    assert len(x) == len(FEATURE_COLUMNS)
    return x


# ---------------------------------------------------------------- logistic regression (IRLS / Newton)

def sigmoid(z: np.ndarray) -> np.ndarray:
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


def fit_logistic(X: np.ndarray, y: np.ndarray, l2: float = 1.0, l2_bias: float = 1e-3,
                 max_iter: int = 100, tol: float = 1e-10) -> np.ndarray:
    """Minimise sum_i logloss(y_i, sigmoid(x_i . w)) + l2/2 * |w[1:]|^2 + l2_bias/2 * w[0]^2 with Newton steps:
    w <- w - H^-1 g, g = X^T (p - y) + P w, H = X^T diag(p(1-p)) X + P. Column 0 must be the bias (all ones).
    A tiny bias penalty keeps the intercept finite when every label in a fold is the same."""
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)
    n, d = X.shape
    pen = np.full(d, float(l2))
    pen[0] = float(l2_bias)
    w = np.zeros(d)
    for _ in range(max_iter):
        p = sigmoid(X @ w)
        g = X.T @ (p - y) + pen * w
        H = X.T @ (X * (p * (1.0 - p))[:, None]) + np.diag(pen) + 1e-12 * np.eye(d)
        step = np.linalg.solve(H, g)
        w = w - step
        if float(np.max(np.abs(step))) < tol:
            break
    return w


# ---------------------------------------------------------------- similarity indexes (inverted index, numpy)

class _Inverted:
    """term -> (doc indices, weights) as numpy arrays; score(query) = sum over query terms of q_w * postings."""

    def __init__(self, n_docs: int) -> None:
        self.n = n_docs
        self.post: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    def build(self, rows: dict[str, tuple[list[int], list[float]]]) -> None:
        self.post = {t: (np.asarray(d, dtype=np.int64), np.asarray(w, dtype=float)) for t, (d, w) in rows.items()}

    def scores(self, qweights: dict[str, float]) -> np.ndarray:
        s = np.zeros(self.n)
        for t, qw in qweights.items():
            p = self.post.get(t)
            if p is not None:
                s[p[0]] += qw * p[1]          # doc ids are unique within one posting list
        return s


class BM25Index:
    """BM25 (k1, b) over the existing retrieval tokeniser. Similarity = BM25(q, d) / BM25(q, q), clipped to [0, 1]:
    1 = the stored question contains the query's words as strongly as the query itself."""
    kind = "bm25"

    def __init__(self, texts: list[str], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        toks = [tokenize(t) for t in texts]
        self.n = len(toks)
        self.avgdl = (sum(len(t) for t in toks) / self.n) if self.n else 1.0
        self.avgdl = self.avgdl or 1.0
        df: Counter[str] = Counter()
        for t in toks:
            df.update(set(t))
        self.df = df
        rows: dict[str, tuple[list[int], list[float]]] = {}
        for i, t in enumerate(toks):
            tf = Counter(t)
            dl = len(t)
            for term, c in tf.items():
                d, w = rows.setdefault(term, ([], []))
                d.append(i)
                w.append(self._tfw(c, dl))
        self.inv = _Inverted(self.n)
        self.inv.build(rows)

    def _tfw(self, c: int, dl: int) -> float:
        return c * (self.k1 + 1) / (c + self.k1 * (1 - self.b + self.b * dl / self.avgdl))

    def idf(self, term: str) -> float:
        d = self.df.get(term, 0)
        return math.log(1.0 + (self.n - d + 0.5) / (d + 0.5))

    def similarities(self, text: str) -> np.ndarray:
        q = tokenize(text)
        if not q or not self.n:
            return np.zeros(self.n)
        tf = Counter(q)
        idf = {t: self.idf(t) for t in tf}
        self_score = sum(idf[t] * self._tfw(c, len(q)) for t, c in tf.items())
        if self_score <= 0:
            return np.zeros(self.n)
        s = self.inv.scores(idf)
        return np.clip(s / self_score, 0.0, 1.0)


_WS = re.compile(r"\s+")


def char3_grams(text: str) -> Counter[str]:
    t = " " + _WS.sub(" ", text.lower()).strip() + " "
    return Counter(t[i:i + 3] for i in range(len(t) - 2))


class Char3Index:
    """Char 3-gram TF-IDF (sublinear tf, smoothed idf, l2-normalised) cosine similarity. 3-grams in more than
    max_df of the stored questions are dropped (they carry almost no weight and make queries slow)."""
    kind = "char3"

    def __init__(self, texts: list[str], max_df: float = 0.5) -> None:
        grams = [char3_grams(t) for t in texts]
        self.n = len(grams)
        df: Counter[str] = Counter()
        for g in grams:
            df.update(g.keys())
        limit = max_df * self.n if self.n >= 20 else self.n + 1   # tiny corpora: keep everything
        self.idf = {g: math.log((self.n + 1) / (c + 1)) + 1.0 for g, c in df.items() if c <= limit}
        self.dropped = {g for g, c in df.items() if c > limit}
        rows: dict[str, tuple[list[int], list[float]]] = {}
        for i, g in enumerate(grams):
            vec = {k: (1.0 + math.log(c)) * self.idf[k] for k, c in g.items() if k in self.idf}
            norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
            for k, v in vec.items():
                d, w = rows.setdefault(k, ([], []))
                d.append(i)
                w.append(v / norm)
        self.inv = _Inverted(self.n)
        self.inv.build(rows)
        self._unseen_idf = math.log(self.n + 1) + 1.0

    def similarities(self, text: str) -> np.ndarray:
        g = char3_grams(text)
        if not g or not self.n:
            return np.zeros(self.n)
        # unseen grams count in the query's norm (an unfamiliar query is less similar), dropped common ones do not
        vec = {k: (1.0 + math.log(c)) * self.idf.get(k, self._unseen_idf) for k, c in g.items()
               if k not in self.dropped}
        norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
        s = self.inv.scores({k: v / norm for k, v in vec.items() if k in self.idf})
        return np.clip(s, 0.0, 1.0)


def make_index(kind: str, texts: list[str]):
    if kind == "bm25":
        return BM25Index(texts)
    if kind == "char3":
        return Char3Index(texts)
    raise ValueError(f"unknown similarity {kind!r}; choose one of {SIMILARITIES}")


# ---------------------------------------------------------------- training items and the model

@dataclass
class TrainItem:
    """One training question: its text, estimator category, features and the real outcome of each tier."""
    id: str
    text: str
    category: str
    x: list[float]
    correct: dict[str, int]
    tokens_in: dict[str, int]
    tokens_out: dict[str, int]

    def to_json(self) -> dict:
        return {"id": self.id, "text": self.text, "category": self.category, "x": self.x, "correct": self.correct,
                "tokens_in": self.tokens_in, "tokens_out": self.tokens_out}


@dataclass
class Prediction:
    p: dict[str, float]
    prior: dict[str, float]
    knn: dict[str, float] | None          # neighbour-only estimate (None = no neighbour)
    c: dict[str, float]                   # estimated cost per tier at reference prices (USD)
    tokens: dict[str, tuple[float, float]]
    neighbours: list[tuple[str, float]]   # (train id, similarity), most similar first (at most k)
    weight_sum: float
    cost_source: str                      # knn | category | global


def weighted_median(values: list[float], weights: list[float]) -> float:
    """Smallest value whose cumulative weight reaches half the total weight."""
    order = sorted(range(len(values)), key=lambda i: values[i])
    total = sum(weights)
    acc = 0.0
    for i in order:
        acc += weights[i]
        if acc >= total / 2 - 1e-12:
            return float(values[i])
    return float(values[order[-1]])


def choose_tier(p: dict[str, float], c: dict[str, float], lam: float) -> str:
    """argmax_t p_t - lam * c_t. Ties (within 1e-12) go to the lower cost, then to the lower tier: this tie rule is
    what makes the choice's cost never go up as lam goes up."""
    if lam < 0:
        raise ValueError("lambda must be >= 0")
    best = None
    for i, t in enumerate(TIERS):
        key = (p[t] - lam * c[t], -c[t], -i)
        if best is None or key[0] > best[0][0] + 1e-12 or (abs(key[0] - best[0][0]) <= 1e-12 and key[1:] > best[0][1:]):
            best = (key, t)
    assert best is not None
    return best[1]


@dataclass
class RouterModel:
    weights: dict[str, list[float]]
    items: list[TrainItem]
    prices: dict[str, dict]               # tier -> {model, input_per_1m, output_per_1m}
    similarity: str = "bm25"
    k: int = 5
    m: float = 1.0
    min_sim: float = 0.1
    l2: float = 1.0
    mode: str = "blend"                   # blend | prior | knn (the last two only for the evaluation's ablations)
    data_hash: str = ""
    lambda_presets: dict[str, float] = field(default_factory=dict)
    meta: dict = field(default_factory=dict)
    _index: object = field(default=None, repr=False, compare=False)
    _cat_tokens: dict = field(default=None, repr=False, compare=False)

    # ------------------------------------------------------------ fit
    @classmethod
    def fit(cls, items: list[TrainItem], prices: dict[str, dict], *, similarity: str = "bm25", k: int = 5,
            m: float = 1.0, min_sim: float = 0.1, l2: float = 1.0, mode: str = "blend", data_hash: str = "",
            meta: dict | None = None) -> "RouterModel":
        if not items:
            raise ValueError("no training items")
        X = np.asarray([it.x for it in items], dtype=float)
        weights = {t: fit_logistic(X, np.asarray([it.correct[t] for it in items], dtype=float), l2=l2).tolist()
                   for t in TIERS}
        return cls(weights=weights, items=list(items), prices=prices, similarity=similarity, k=k, m=m,
                   min_sim=min_sim, l2=l2, mode=mode, data_hash=data_hash, meta=dict(meta or {}))

    def with_params(self, **kw) -> "RouterModel":
        """Same fitted prior and training items, other kNN / blend settings (the index is rebuilt if needed)."""
        d = {f: getattr(self, f) for f in ("weights", "items", "prices", "similarity", "k", "m", "min_sim", "l2",
                                           "mode", "data_hash", "lambda_presets", "meta")}
        d.update(kw)
        out = RouterModel(**d)
        if out.similarity == self.similarity:
            out._index = self._index
        out._cat_tokens = self._cat_tokens
        return out

    # ------------------------------------------------------------ predict
    @property
    def index(self):
        if self._index is None:
            self._index = make_index(self.similarity, [it.text for it in self.items])
        return self._index

    def _fallback_tokens(self) -> dict:
        if self._cat_tokens is None:
            by: dict = {}
            for it in self.items:
                for key in (it.category, "*"):
                    for t in TIERS:
                        by.setdefault((key, t), ([], []))
                        by[(key, t)][0].append(float(it.tokens_in[t]))
                        by[(key, t)][1].append(float(it.tokens_out[t]))
            self._cat_tokens = {kt: (float(np.median(a)), float(np.median(b))) for kt, (a, b) in by.items()}
        return self._cat_tokens

    def prior(self, x: list[float]) -> dict[str, float]:
        xv = np.asarray(x, dtype=float)
        return {t: float(sigmoid(np.asarray([xv @ np.asarray(self.weights[t])]))[0]) for t in TIERS}

    def neighbours(self, text: str) -> list[tuple[int, float]]:
        sims = self.index.similarities(text)
        if not len(sims):
            return []
        k = min(self.k, len(sims))
        top = np.argpartition(-sims, k - 1)[:k]
        top = sorted(top.tolist(), key=lambda i: (-sims[i], i))
        return [(i, float(sims[i])) for i in top if sims[i] >= self.min_sim]

    def cost_of(self, tier: str, tin: float, tout: float) -> float:
        pr = self.prices[tier]
        return (tin * pr["input_per_1m"] + tout * pr["output_per_1m"]) / 1e6

    def predict(self, text: str, x: list[float], category: str) -> Prediction:
        prior = self.prior(x)
        nb = [] if self.mode == "prior" else self.neighbours(text)
        wsum = sum(s for _, s in nb)
        knn = None
        if nb:
            knn = {t: sum(s * self.items[i].correct[t] for i, s in nb) / wsum for t in TIERS}
        if knn is None:
            if self.mode == "knn":          # kNN-only with no neighbour: the overall train success rate
                p = {t: float(np.mean([it.correct[t] for it in self.items])) for t in TIERS}
            else:                           # no close neighbour: exactly the prior
                p = dict(prior)
        elif self.mode == "knn":
            p = dict(knn)
        else:
            p = {t: (wsum * knn[t] + self.m * prior[t]) / (wsum + self.m) for t in TIERS}
        tokens: dict[str, tuple[float, float]] = {}
        if nb:
            src = "knn"
            for t in TIERS:
                tokens[t] = (weighted_median([self.items[i].tokens_in[t] for i, _ in nb], [s for _, s in nb]),
                             weighted_median([self.items[i].tokens_out[t] for i, _ in nb], [s for _, s in nb]))
        else:
            fb = self._fallback_tokens()
            src = "category" if (category, TIERS[0]) in fb else "global"
            key = category if src == "category" else "*"
            tokens = {t: fb[(key, t)] for t in TIERS}
        c = {t: self.cost_of(t, *tokens[t]) for t in TIERS}
        return Prediction(p=p, prior=prior, knn=knn, c=c, tokens=tokens,
                          neighbours=[(self.items[i].id, s) for i, s in nb], weight_sum=wsum, cost_source=src)

    # ------------------------------------------------------------ JSON (never pickle)
    def to_json(self) -> dict:
        return {"version": MODEL_VERSION, "data_hash": self.data_hash, "feature_columns": list(FEATURE_COLUMNS),
                "tiers": list(TIERS), "weights": self.weights, "similarity": self.similarity, "k": self.k,
                "m": self.m, "min_sim": self.min_sim, "l2": self.l2, "mode": self.mode, "prices": self.prices,
                "lambda_presets": self.lambda_presets, "meta": self.meta,
                "items": [it.to_json() for it in self.items]}

    @classmethod
    def from_json(cls, d: dict) -> "RouterModel":
        if d.get("version") != MODEL_VERSION:
            raise ValueError(f"router model version {d.get('version')!r} != {MODEL_VERSION}")
        if list(d["feature_columns"]) != list(FEATURE_COLUMNS):
            raise ValueError("router model feature columns differ from this code's; retrain with train_router.py")
        items = [TrainItem(**it) for it in d["items"]]
        return cls(weights={t: list(map(float, d["weights"][t])) for t in TIERS}, items=items, prices=d["prices"],
                   similarity=d["similarity"], k=int(d["k"]), m=float(d["m"]), min_sim=float(d["min_sim"]),
                   l2=float(d["l2"]), mode=d.get("mode", "blend"), data_hash=d.get("data_hash", ""),
                   lambda_presets={k: float(v) for k, v in d.get("lambda_presets", {}).items()},
                   meta=d.get("meta", {}))

    def save(self, path: Path | str) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_json(), indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
        return p

    @classmethod
    def load(cls, path: Path | str) -> "RouterModel":
        p = Path(path)
        if p.suffix.lower() != ".json":
            raise ValueError(f"router models are JSON only (got {p.name}); pickle is never loaded")
        return cls.from_json(json.loads(p.read_text(encoding="utf-8")))


def guarded_tier(learned: str, *, category: str, has_image: bool, bare: bool, code_task: bool,
                 code_min_tier: str = "medium") -> tuple[str | None, str]:
    """The rules that beat the learned choice. Returns (tier to plan, why); None = the learned layer does not apply
    (the plan stays exactly the rule plan)."""
    if has_image:
        return None, "image input: only VISION_LLM may receive images (rule; learned layer not applied)"
    if bare:
        return None, "bare arithmetic: the calculator answers without a model (rule; learned layer not applied)"
    if category == "high_risk":
        return "strong", "high_risk -> strong + verify (guardrail beats the learned choice)"
    if code_task and TIERS.index(learned) < TIERS.index(code_min_tier):
        return code_min_tier, f"code task: at least {code_min_tier} (rule floor beats the learned choice)"
    return learned, "learned choice"


def data_hash(items: list[TrainItem]) -> str:
    """SHA-256 of the training data (sorted ids, texts, features, outcomes, tokens): names the model file."""
    canon = json.dumps([it.to_json() for it in sorted(items, key=lambda i: i.id)], sort_keys=True,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode("utf-8")).hexdigest()


_LOADED: dict[tuple[str, float], RouterModel] = {}


def load_router(path: Path | str) -> RouterModel:
    """Load a router model once per (file, modification time); the kNN index is built on first use."""
    p = Path(path).resolve()
    key = (str(p), p.stat().st_mtime)
    if key not in _LOADED:
        _LOADED.clear()
        _LOADED[key] = RouterModel.load(p)
    return _LOADED[key]
