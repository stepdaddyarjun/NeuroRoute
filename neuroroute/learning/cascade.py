"""Replay of answer-then-maybe-escalate strategies on the outcome matrix (Final Prompt 6). No model call.

Every strategy is replayed from REAL rows: an answer from tier t is the real tier-t row; escalating to u adds the
real tier-u row (its cost is added, its answer may become the final one). Rules (written in PROGRESS.md before
training):
- v1 fixed escalation: not accepted by the (recomputed) v1 heuristic -> one tier up (high_risk -> strong); final
  answer by v1's rule: accepted first, then the higher heuristic confidence, then the later one.
- VoC: learned confidence q of the answer -> VoCModel.decide; final answer = the higher learned confidence (ties: the
  later one). high_risk keeps the v1 rules.
- Bare arithmetic: the calculator answers; nothing to escalate (every strategy).
- always escalate: one tier up (high_risk -> strong), final = the escalated answer.
- oracle: the cheapest tier that was right (hindsight, no cascade cost).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from neuroroute.learning.confidence_data import QuestionEvidence
from neuroroute.learning.confidence_model import ConfidenceModel
from neuroroute.learning.router_eval import learned_tier
from neuroroute.learning.router_model import TIERS, RouterModel
from neuroroute.learning.voc import VoCDecision, VoCModel


@dataclass
class Outcome:
    question_id: str
    start: str
    escalated_to: str | None
    final: str
    correct: bool
    cost: float
    note: str = ""
    voc: VoCDecision | None = None


def tier_up(t: str) -> str:
    return TIERS[min(TIERS.index(t) + 1, len(TIERS) - 1)]


def _v1_target(qe: QuestionEvidence, t: str) -> str | None:
    if qe.q.bare or t == "strong":
        return None
    return "strong" if qe.q.category == "high_risk" else tier_up(t)


def _done(qe, start, up, final, note="", voc=None) -> Outcome:
    rows = qe.rows
    cost = rows[start].cost + (rows[up].cost if up else 0.0)
    return Outcome(qe.q.id, start, up, final, rows[final].correct, cost, note, voc)


def no_escalation(qe: QuestionEvidence, start: str) -> Outcome:
    return _done(qe, start, None, start)


def v1_fixed(qe: QuestionEvidence, start: str) -> Outcome:
    r = qe.rows[start]
    if r.v1_accepted:
        return _done(qe, start, None, start, "accepted")
    up = _v1_target(qe, start)
    if up is None:
        return _done(qe, start, None, start, "not accepted, nothing to escalate to")
    a, b = qe.rows[start], qe.rows[up]

    def key(row, order):
        return (row.v1_accepted, -1.0 if row.v1_score is None else row.v1_score, order)
    final = up if key(b, 1) > key(a, 0) else start
    return _done(qe, start, up, final, "not accepted -> escalated")


def always_escalate(qe: QuestionEvidence, start: str) -> Outcome:
    up = _v1_target(qe, start)
    return _done(qe, start, up, up or start, "always")


def oracle(qe: QuestionEvidence) -> Outcome:
    right = [t for t in TIERS if qe.rows[t].correct]
    pool = right or list(TIERS)
    t = min(pool, key=lambda x: (qe.rows[x].cost, TIERS.index(x)))
    return _done(qe, t, None, t, "oracle")


class Replayer:
    """Holds the router, the VoC model and a confidence model; caches predictions per question."""

    def __init__(self, router: RouterModel, voc: VoCModel, conf: ConfidenceModel) -> None:
        self.router, self.voc, self.conf = router, voc, conf
        self._pred: dict[str, object] = {}
        self._nb: dict[str, list] = {}
        self._q: dict[tuple[str, str], float] = {}

    def pred(self, qe: QuestionEvidence):
        if qe.q.id not in self._pred:
            self._pred[qe.q.id] = self.router.predict(qe.q.text, qe.q.x, qe.q.category)
            self._nb[qe.q.id] = self.router.neighbours(qe.q.text)
        return self._pred[qe.q.id]

    def confidence(self, qe: QuestionEvidence, t: str) -> float:
        key = (qe.q.id, t)
        if key not in self._q:
            self._q[key] = self.conf.predict_one(qe.rows[t].features)
        return self._q[key]

    def learned_start(self, qe: QuestionEvidence, lam: float) -> str:
        return learned_tier(self.router, qe.q, lam)

    def voc_outcome(self, qe: QuestionEvidence, start: str, lam: float) -> Outcome:
        if qe.q.category == "high_risk":
            o = v1_fixed(qe, start)
            o.note = "high_risk: v1 rules"
            return o
        if qe.q.bare:
            return _done(qe, start, None, start, "bare arithmetic: nothing to escalate")
        q = self.confidence(qe, start)
        pred = self.pred(qe)
        d = self.voc.decide(text=qe.q.text, tier=start, q=q, lam=lam, pred=pred, neighbours=self._nb[qe.q.id])
        if d.choice is None:
            return _done(qe, start, None, start, "voc: stop", d)
        up = d.choice
        final = up if self.confidence(qe, up) >= q else start
        return _done(qe, start, up, final, "voc: escalate", d)


# ---------------------------------------------------------------- strategy runs over a question set

def run(name: str, qes: list[QuestionEvidence], rp: Replayer | None, lam: float) -> list[Outcome]:
    out = []
    for qe in qes:
        v1 = qe.q.v1_tier
        if name == "no_escalation":
            out.append(no_escalation(qe, v1))
        elif name == "v1_fixed":
            out.append(v1_fixed(qe, v1))
        elif name == "always_escalate":
            out.append(always_escalate(qe, v1))
        elif name == "oracle":
            out.append(oracle(qe))
        elif name == "v1_voc":
            out.append(rp.voc_outcome(qe, v1, lam))
        elif name == "learned_voc":
            out.append(rp.voc_outcome(qe, rp.learned_start(qe, lam), lam))
        elif name == "learned_only":
            out.append(no_escalation(qe, rp.learned_start(qe, lam)))
        else:
            raise ValueError(name)
    return out


STRATEGIES = ("no_escalation", "v1_fixed", "v1_voc", "learned_voc", "learned_only", "always_escalate", "oracle")
LAMBDA_STRATEGIES = ("v1_voc", "learned_voc", "learned_only")


def score(outs: list[Outcome]) -> dict:
    corr = np.asarray([o.correct for o in outs], float)
    cost = np.asarray([o.cost for o in outs], float)
    return {"accuracy": float(corr.mean()), "cost": float(cost.mean()), "n": len(outs),
            "escalation_rate": float(np.mean([o.escalated_to is not None for o in outs])),
            "start_share": {t: float(np.mean([o.start == t for o in outs])) for t in TIERS},
            "final_share": {t: float(np.mean([o.final == t for o in outs])) for t in TIERS}}


def arrays(outs: list[Outcome]) -> tuple[np.ndarray, np.ndarray]:
    return (np.asarray([o.correct for o in outs], float), np.asarray([o.cost for o in outs], float))


def sweep(name: str, qes: list[QuestionEvidence], rp: Replayer, grid: list[float]) -> list[dict]:
    rows = []
    for lam in grid:
        s = score(run(name, qes, rp, lam))
        rows.append({"lambda": lam, **s})
    return rows
