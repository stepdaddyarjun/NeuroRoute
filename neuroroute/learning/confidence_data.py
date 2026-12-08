"""Evidence rows for the learned confidence (Final Prompt 6), built from results/matrix-*/ (no model call).

One EvidenceRow per (question, tier): the answer's evidence features (learning/evidence.py), the v1 heuristic
confidence recomputed with the UNCHANGED evaluator, the real outcome and the estimated cost.

How the v1 heuristic is rebuilt from a stored answer:
- the plan the answer really came from: forced_tier_v1 rows = the v1 plan with every model step at that tier
  (exactly what the collector ran); final1_baseline rows = the fixed pipeline (retrieve top-k -> one model);
- retrieval is re-run locally (BM25 is deterministic: the same chunks and relevance as when the answer was made);
- the answer node gets the row's `truncated` flag;
- the calculator's result and the verifier verdict are NOT in the matrix (verification was off; the calculator's
  number was not stored), so those signals are left out ("does not apply"), the same for every strategy;
- the threshold is the v1 plan's (by category).

Doors (as for the router): training_evidence() = train + dev only, through splits.training_rows (a test row raises);
test_evidence_once() = the frozen test split, once per process (router_data.read_test_questions_once).
"""
from __future__ import annotations

import json
import random
from dataclasses import dataclass, field
from pathlib import Path

from neuroroute.core.schemas import Condition, LLMTask, NodeResult, NodeStatus, NodeType
from neuroroute.learning import evidence as ev
from neuroroute.learning import router_data as rd
from neuroroute.learning.router_eval import folds
from neuroroute.learning.router_model import TIERS, RouterModel
from neuroroute.matrix import splits as splits_mod

CONSISTENCY_FILE = "consistency.jsonl"
OOF_FOLDS = 5
OOF_SEED = 2026


@dataclass
class EvidenceRow:
    question_id: str
    split: str
    source: str
    tier: str
    protocol: str
    correct: bool
    cost: float
    p_t: float
    features: dict[str, float]
    v1_score: float | None
    v1_accepted: bool
    v1_threshold: float
    v1_failed: list[str]
    verifier_cost: float = 0.0          # the verifier call on this answer (small rows), if one was made
    consistency_cost: float = 0.0       # the second small sample, if one was made


@dataclass
class QuestionEvidence:
    q: rd.Question
    rows: dict[str, EvidenceRow] = field(default_factory=dict)


# ---------------------------------------------------------------- the v1 heuristic from a stored answer

class _Rebuilder:
    """Rebuilds plans, retrieval and the v1 heuristic for stored answers. Mock settings from run.json, never .env."""

    def __init__(self, roles: dict) -> None:
        from neuroroute.components.retrieval import Retriever
        from neuroroute.core.pricing import PriceTable
        from neuroroute.evaluation.confidence import ConfidenceEvaluator
        from neuroroute.planning.planner import Planner
        self.settings = rd.matrix_settings(roles)
        self.prices = PriceTable.load(self.settings.pricing_path)
        self.retriever = Retriever.from_dir(self.settings.app.retrieval)
        self.planner = Planner(self.settings, self.prices)
        self.evaluator = ConfidenceEvaluator(self.settings.app.confidence)
        self.hedges = list(self.settings.app.confidence.hedge_phrases)
        self._cache: dict[str, tuple] = {}
        self._retr: dict[tuple[str, int], object] = {}

    def v1(self, text: str):
        if text not in self._cache:
            from neuroroute.analysis.analyzer import analyze
            from neuroroute.analysis.estimator import estimate
            analysis = analyze(text, None, settings=self.settings.app.analyzer)
            est = estimate(analysis, self.settings.app.estimator, self.retriever)
            plan = self.planner.plan(analysis, est, request_id="confidence_features", memory=None)
            self._cache[text] = (analysis, est, plan)
        return self._cache[text]

    def plan_for(self, text: str, tier: str, protocol: str):
        from neuroroute.matrix.collector import force_tier
        from neuroroute.planning.planner import _Builder, validate_plan
        analysis, _, plan = self.v1(text)
        if protocol == "final1_baseline":
            b = _Builder(analysis)
            rid = b.add(NodeType.retrieve, top_k=self.settings.app.planner.retrieval_top_k["default"])
            ans = b.add(rd.TIER_NODE[tier], [rid], Condition.always, task=LLMTask.answer, use_context_from=rid)
            data = plan.model_dump(mode="json")
            data.update(nodes=[n.model_dump(mode="json") for n in b.nodes], answer_node=ans,
                        verification_required=False)
            return analysis, validate_plan(data), plan.confidence_threshold
        return analysis, force_tier(plan, tier), plan.confidence_threshold

    def retrieval(self, plan, analysis):
        """(node id, NodeOutput) of the plan's retrieve node, or (None, None)."""
        node = next((n for n in plan.nodes if n.type == NodeType.retrieve), None)
        if node is None:
            return None, None
        key = (analysis.text, int(node.params.get("top_k", 3)))
        if key not in self._retr:
            self._retr[key] = self.retriever.component(node, analysis, {})
        return node.id, self._retr[key]

    def heuristic(self, text: str, answer: str | None, tier: str, protocol: str, truncated: bool):
        """(v1 heuristic report, relevant context text or None)."""
        from neuroroute.execution.executor import ExecutionResult
        analysis, plan, threshold = self.plan_for(text, tier, protocol)
        plan = plan.model_copy(update={"confidence_threshold": threshold})
        rid, out = self.retrieval(plan, analysis)
        node_data, results = {}, []
        if rid is not None:
            node_data[rid] = {k: v for k, v in out.data.items() if k != "context"}
            results.append(NodeResult(node_id=rid, type=NodeType.retrieve, status=NodeStatus.executed))
        ans = plan.node(plan.answer_node)
        results.append(NodeResult(node_id=ans.id, type=ans.type, status=NodeStatus.executed, truncated=truncated))
        execution = ExecutionResult(plan_id=plan.plan_id, node_results=results, answer=answer,
                                    answer_node=ans.id, models_invoked=[], node_data=node_data)
        report = self.evaluator.evaluate(plan, execution, text)
        context = (out.data.get("context") or None) if out is not None else None
        return report, context


# ---------------------------------------------------------------- p_t (out-of-fold for train)

def oof_priors(train: list[rd.Question], model: RouterModel, n_folds: int = OOF_FOLDS,
               seed: int = OOF_SEED) -> dict[str, dict[str, float]]:
    """p_t for every TRAIN question from a router fitted WITHOUT that question (5 folds, same similarity/k/m/l2
    as the saved router). Nothing leaks: the fold model never holds the question it predicts."""
    out: dict[str, dict[str, float]] = {}
    for fold in folds([q.id for q in train], n_folds, seed):
        tr = [q for q in train if q.id not in fold]
        mdl = RouterModel.fit([q.item() for q in tr], model.prices, similarity=model.similarity, k=model.k,
                              m=model.m, min_sim=model.min_sim, l2=model.l2)
        held = {it.id for it in mdl.items}
        for q in train:
            if q.id in fold:
                assert q.id not in held, f"OOF leak: {q.id} is in its own fold model"
                out[q.id] = mdl.predict(q.text, q.x, q.category).p
    return out


def model_priors(qs: list[rd.Question], model: RouterModel) -> dict[str, dict[str, float]]:
    """p_t for dev / test questions from the saved router (trained on TRAIN only)."""
    train_ids = {it.id for it in model.items}
    out = {}
    for q in qs:
        if q.id in train_ids:
            raise ValueError(f"{q.id} is a training question of the router: use oof_priors for it")
        out[q.id] = model.predict(q.text, q.x, q.category).p
    return out


# ---------------------------------------------------------------- consistency samples

def load_consistency(run_dirs: list[Path], allowed: set[str]) -> dict[str, dict]:
    """question id -> the latest ok second small sample, for questions of the allowed splits only."""
    out: dict[str, dict] = {}
    for d in run_dirs:
        p = d / CONSISTENCY_FILE
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("split") not in allowed or r.get("status") != "ok" or r.get("mock"):
                continue
            cur = out.get(r["question_id"])
            if cur is None or r["timestamp"] >= cur["timestamp"]:
                out[r["question_id"]] = r
    return out


# ---------------------------------------------------------------- building rows

def _verdict(row: dict) -> tuple[str | None, float]:
    v = row.get("verifier") or {}
    verdict = v.get("verdict") if v.get("status") == "ok" else None
    return verdict, float(v.get("estimated_cost_usd") or 0.0)


def build_evidence(qs: list[rd.Question], rows: list[dict], priors: dict[str, dict[str, float]],
                   consistency: dict[str, dict], roles: dict) -> list[QuestionEvidence]:
    from neuroroute.matrix.sources import load_questions
    texts = {q.id: q.input for q in load_questions()}
    latest = rd._latest_by_tier(rows)
    rb = _Rebuilder(roles)
    out = []
    for q in qs:
        qe = QuestionEvidence(q=q)
        text = texts[q.id]
        for t in TIERS:
            r = latest[q.id][t]
            truncated = bool(r.get("truncated")) or "length" in (r.get("finish_reasons") or [])
            retries = r.get("effort_retries")
            report, context = rb.heuristic(text, r.get("answer"), t, r["protocol"], truncated)
            verdict, vcost = _verdict(r) if t == "small" else (None, 0.0)
            cons, ccost = None, 0.0
            if t == "small" and q.id in consistency:
                c = consistency[q.id]
                cons = ev.answers_agree(text, r.get("answer"), c.get("answer"))
                ccost = float(c.get("estimated_cost_usd") or 0.0)
            feats = ev.features(question=text, answer=r.get("answer"), tier=t, p_t=priors[q.id][t],
                                truncated=truncated, effort_retry=None if retries is None else retries > 0,
                                context=context, verifier=verdict, consistent=cons, hedge_phrases=rb.hedges)
            qe.rows[t] = EvidenceRow(
                question_id=q.id, split=q.split, source=q.source, tier=t, protocol=r["protocol"],
                correct=bool(r["correct"]), cost=float(r["estimated_cost_usd"]), p_t=priors[q.id][t],
                features=feats, v1_score=report.score, v1_accepted=report.accepted, v1_threshold=report.threshold,
                v1_failed=list(report.failed_signals), verifier_cost=vcost, consistency_cost=ccost)
        out.append(qe)
    return out


def training_evidence(model: RouterModel, run_dirs: list[Path] | None = None,
                      splits_dir: Path = splits_mod.SPLITS_DIR, pinned: str | None = None
                      ) -> tuple[list[QuestionEvidence], dict]:
    """Train + dev evidence. Train p_t out-of-fold; dev p_t from the saved router."""
    run_dirs = run_dirs if run_dirs is not None else rd.matrix_run_dirs()
    qs, left_out = rd.training_questions(run_dirs, splits_dir, pinned)
    rows = splits_mod.training_rows(rd.load_outcome_rows(run_dirs, {"train", "dev"}), splits_dir, pinned)
    train = [q for q in qs if q.split == "train"]
    dev = [q for q in qs if q.split == "dev"]
    priors = {**oof_priors(train, model), **model_priors(dev, model)}
    cons = load_consistency(run_dirs, {"train", "dev"})
    return build_evidence(qs, rows, priors, cons, rd.run_roles(run_dirs)), left_out


def test_evidence_once(model: RouterModel, run_dirs: list[Path] | None = None,
                       splits_dir: Path = splits_mod.SPLITS_DIR, pinned: str | None = None
                       ) -> tuple[list[QuestionEvidence], dict]:
    """The frozen TEST split (hash-checked), once per process."""
    run_dirs = run_dirs if run_dirs is not None else rd.matrix_run_dirs()
    qs, left_out = rd.read_test_questions_once(run_dirs, splits_dir, pinned)
    ids = {q.id for q in qs}
    rows = [r for r in rd.load_outcome_rows(run_dirs, {"test"}) if r["question_id"] in ids]
    priors = model_priors(qs, model)
    cons = load_consistency(run_dirs, {"test"})
    return build_evidence(qs, rows, priors, cons, rd.run_roles(run_dirs)), left_out


# ---------------------------------------------------------------- which questions get a second sample

def consistency_targets(split_of: dict[str, str], complete: set[str], n_train_dev: int = 60,
                        seed: int = OOF_SEED) -> list[str]:
    """Every complete TEST question + n_train_dev train/dev questions drawn at random (seeded, sorted ids first).
    Only ids and split labels are used here: no answer or grade is read."""
    test = sorted(q for q in complete if split_of.get(q) == "test")
    pool = sorted(q for q in complete if split_of.get(q) in ("train", "dev"))
    random.Random(seed).shuffle(pool)
    return test + sorted(pool[:n_train_dev])
