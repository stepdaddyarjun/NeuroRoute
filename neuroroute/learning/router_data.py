"""Data for the learned router (Final Prompt 2): one row per question with its features, the v1 rule tier and the
real outcome of each tier, built from results/matrix-*/raw.jsonl. No model is called.

- Training code uses training_questions(): train + dev only, through neuroroute.matrix.splits.training_rows (a test
  row raises, never silently dropped).
- The final evaluation uses read_test_questions_once(): the frozen, hash-checked test split. It can be called ONCE per
  process (a second call raises), and scripts/eval_router.py also keeps an on-disk marker.
- Live user traffic is never read here: only results/matrix-* files.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from neuroroute.core.config import Settings, load_settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import Condition, ExecutionPlan, NodeType, TaskType
from neuroroute.learning.router_model import TIERS, TrainItem, feature_vector
from neuroroute.matrix import splits as splits_mod

ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = ROOT / "results"
MODELS_DIR = ROOT / "models" / "router"
TIER_NODE = {"small": NodeType.llm_small, "medium": NodeType.llm_medium, "strong": NodeType.llm_strong}
NODE_TIER = {v: k for k, v in TIER_NODE.items()}
_ROLE_PREFIX = {"small": "SMALL_LLM", "medium": "MEDIUM_LLM", "strong": "STRONG_LLM", "verifier": "VERIFIER_LLM"}
_PRIMARY_CONDITIONS = (Condition.always, Condition.if_retrieval_relevant, Condition.if_tool_succeeded)


@dataclass
class Question:
    id: str
    source: str
    stratum: str
    split: str
    text: str
    category: str
    x: list[float]
    v1_tier: str
    has_image: bool
    bare: bool
    code_task: bool
    outcomes: dict[str, dict] = field(default_factory=dict)   # tier -> {correct, tokens_in, tokens_out, cost}

    def item(self) -> TrainItem:
        return TrainItem(id=self.id, text=self.text, category=self.category, x=list(self.x),
                         correct={t: int(self.outcomes[t]["correct"]) for t in TIERS},
                         tokens_in={t: int(self.outcomes[t]["tokens_in"]) for t in TIERS},
                         tokens_out={t: int(self.outcomes[t]["tokens_out"]) for t in TIERS})


# ---------------------------------------------------------------- runs, settings, prices

def matrix_run_dirs(results_dir: Path = RESULTS_DIR) -> list[Path]:
    return sorted(p for p in results_dir.glob("matrix-*") if (p / "raw.jsonl").is_file() and (p / "run.json").is_file())


def run_roles(run_dirs: list[Path]) -> dict:
    """The answering models of the matrix runs. All runs must use the same ones (else their outcomes don't mix)."""
    roles = None
    for d in run_dirs:
        r = json.loads((d / "run.json").read_text(encoding="utf-8"))["roles"]
        if roles is None:
            roles = r
        elif {t: roles[t] for t in TIERS} != {t: r[t] for t in TIERS}:
            raise ValueError(f"{d.name}: answering models differ from the first matrix run; train them separately")
    if roles is None:
        raise FileNotFoundError("no results/matrix-*/ run with raw.jsonl + run.json")
    return roles


def matrix_settings(roles: dict) -> Settings:
    """Mock settings with the matrix's models (from run.json), never from .env: features and v1 plans are the same on
    any machine, and no model is ever called."""
    env = {"NEUROROUTE_MOCK": "true", "NEUROROUTE_SKIP_DOTENV": "1", "NEUROROUTE_FALLBACK": "false"}
    for role, prefix in _ROLE_PREFIX.items():
        spec = roles.get(role)
        if not spec:
            continue
        env[f"{prefix}_PROVIDER"] = "groq"
        env[f"{prefix}_MODEL"] = spec["model"]
        if spec.get("reasoning_effort"):
            env[f"{prefix}_REASONING_EFFORT"] = spec["reasoning_effort"]
    return load_settings(env)


def tier_prices(roles: dict, prices: PriceTable | None = None) -> dict[str, dict]:
    prices = prices or PriceTable.load()
    out = {}
    for t in TIERS:
        mp, known = prices.lookup(roles[t]["model"])
        out[t] = {"model": roles[t]["model"], "input_per_1m": mp.input_per_1m, "output_per_1m": mp.output_per_1m,
                  "price_known": bool(known)}
    return out


def primary_tier(plan: ExecutionPlan) -> str | None:
    """The tier of the first model step on the plan's main path (condition always / if relevant / if tool
    succeeded), in run order. None = no model step on the main path (bare arithmetic, image)."""
    by_id = {n.id: n for n in plan.nodes}
    for nid in plan.order():
        n = by_id[nid]
        if n.type in NODE_TIER and n.condition in _PRIMARY_CONDITIONS:
            return NODE_TIER[n.type]
    return None


# ---------------------------------------------------------------- outcomes

def load_outcome_rows(run_dirs: list[Path], allowed_splits: set[str]) -> list[dict]:
    """Every ok row of the given splits. Rows of other splits are skipped by their `split` label BEFORE use."""
    out = []
    for d in run_dirs:
        for line in (d / "raw.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") not in allowed_splits or r.get("status") != "ok" or r.get("mock"):
                continue
            out.append(r)
    return out


def _latest_by_tier(rows: list[dict]) -> dict[str, dict[str, dict]]:
    by: dict[str, dict[str, dict]] = {}
    for r in rows:
        cur = by.setdefault(r["question_id"], {}).get(r["tier"])
        if cur is None or r["timestamp"] >= cur["timestamp"]:
            by[r["question_id"]][r["tier"]] = r
    return by


class _Featurizer:
    def __init__(self, roles: dict) -> None:
        from neuroroute.components.retrieval import Retriever
        from neuroroute.planning.planner import Planner
        self.settings = matrix_settings(roles)
        self.prices = PriceTable.load(self.settings.pricing_path)
        self.retriever = Retriever.from_dir(self.settings.app.retrieval)
        self.planner = Planner(self.settings, self.prices)

    def __call__(self, text: str) -> dict:
        from neuroroute.analysis.analyzer import analyze
        from neuroroute.analysis.estimator import estimate
        from neuroroute.components.calculator import bare_expression
        analysis = analyze(text, None, settings=self.settings.app.analyzer)
        est = estimate(analysis, self.settings.app.estimator, self.retriever)
        plan = self.planner.plan(analysis, est, request_id="router_features", memory=None)
        bare = bare_expression(text) is not None
        v1 = primary_tier(plan) or "small"      # no model on the main path: tier does not matter, cheapest
        return {"category": est.category.value, "x": feature_vector(est, analysis, bare), "v1_tier": v1,
                "bare": bare, "code_task": est.task_type == TaskType.code_tool}


def build_questions(rows: list[dict], roles: dict) -> tuple[list[Question], dict]:
    """Questions with all 3 tiers and no image. Returns (questions, counts of what was left out and why)."""
    from neuroroute.matrix.sources import load_questions
    texts = {q.id: q for q in load_questions()}
    feat = _Featurizer(roles)
    left_out = {"image": 0, "missing_tier": 0}
    out = []
    for qid, tiers in sorted(_latest_by_tier(rows).items()):
        q = texts[qid]
        if q.image:
            left_out["image"] += 1
            continue
        if set(tiers) != set(TIERS):
            left_out["missing_tier"] += 1
            continue
        f = feat(q.input)
        any_row = tiers[TIERS[0]]
        out.append(Question(
            id=qid, source=q.source, stratum=q.stratum, split=any_row["split"], text=q.input,
            category=f["category"], x=f["x"], v1_tier=f["v1_tier"], has_image=False, bare=f["bare"],
            code_task=f["code_task"],
            outcomes={t: {"correct": bool(tiers[t]["correct"]), "tokens_in": int(tiers[t]["input_tokens"]),
                          "tokens_out": int(tiers[t]["output_tokens"]),
                          "cost": float(tiers[t]["estimated_cost_usd"]), "protocol": tiers[t]["protocol"]}
                      for t in TIERS}))
    return out, left_out


# ---------------------------------------------------------------- the two doors: training, and the final test

def training_questions(run_dirs: list[Path] | None = None, splits_dir: Path = splits_mod.SPLITS_DIR,
                       pinned: str | None = None) -> tuple[list[Question], dict]:
    """Train + dev questions. Every row goes through splits.training_rows, which raises on a test row."""
    run_dirs = run_dirs if run_dirs is not None else matrix_run_dirs()
    rows = load_outcome_rows(run_dirs, {"train", "dev"})
    rows = splits_mod.training_rows(rows, splits_dir, pinned)
    train_ids = set(splits_mod.load_split("train", splits_dir))
    dev_ids = set(splits_mod.load_split("dev", splits_dir))
    qs, left_out = build_questions(rows, run_roles(run_dirs))
    for q in qs:                                  # the split label in the row must agree with the split files
        want = "train" if q.id in train_ids else "dev" if q.id in dev_ids else None
        if want != q.split:
            raise splits_mod.TestSplitAccessError(f"{q.id}: row says split {q.split!r}, split files say {want!r}")
    return qs, left_out


class TestSplitAlreadyReadError(RuntimeError):
    """The test split was already read in this process."""


_TEST_READS = {"n": 0}


def test_reads() -> int:
    return _TEST_READS["n"]


def read_test_questions_once(run_dirs: list[Path] | None = None, splits_dir: Path = splits_mod.SPLITS_DIR,
                             pinned: str | None = None) -> tuple[list[Question], dict]:
    """The FINAL evaluation's only door to the test split (hash-checked). A second call in the same process raises."""
    if _TEST_READS["n"] > 0:
        raise TestSplitAlreadyReadError("the test split was already read once in this process")
    _TEST_READS["n"] += 1
    run_dirs = run_dirs if run_dirs is not None else matrix_run_dirs()
    ids = set(splits_mod.evaluate_on_test(splits_dir, pinned))
    rows = [r for r in load_outcome_rows(run_dirs, {"test"}) if r["question_id"] in ids]
    qs, left_out = build_questions(rows, run_roles(run_dirs))
    return qs, left_out
