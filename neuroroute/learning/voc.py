"""Value-of-computation escalation (Final Prompt 6).

After tier t answered with learned confidence q, for each HIGHER tier u (it may skip medium):

    P_u = q * P(u right | t right) + (1 - q) * P(u right | t wrong)

The two conditional rates come from the outcome matrix's TRAIN questions, weighted by how similar they are to this
question (the learned router's own index, k and min_sim), blended with the global train rates (weight m):

    P(u right | t right) = (sum_i w_i y_i,t y_i,u + m * global) / (sum_i w_i y_i,t + m)       (same for "t wrong")

Escalate to the u with the largest (P_u - q) - lambda * c_u, ONLY if it is > 0 (c_u = the router's predicted cost of
tier u at reference prices, lambda = penalty per USD). At most one escalation (the caller enforces it); high_risk
keeps its rule-based verification and the v1 escalation (the caller decides when VoC applies).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from neuroroute.learning.router_model import TIERS, Prediction, RouterModel

EPS = 1e-12


@dataclass
class Candidate:
    tier: str
    p_right_if_right: float
    p_right_if_wrong: float
    p_u: float
    gain: float
    cost: float
    penalty: float
    net: float

    def to_json(self) -> dict:
        return {k: (round(v, 6) if isinstance(v, float) else v) for k, v in self.__dict__.items()}


@dataclass
class VoCDecision:
    from_tier: str
    q: float
    lam: float
    candidates: list[Candidate] = field(default_factory=list)
    choice: str | None = None           # the tier to escalate to; None = stop here
    sentence: str = ""
    neighbours: int = 0

    @property
    def best(self) -> Candidate | None:
        return max(self.candidates, key=lambda c: (c.net, -c.cost)) if self.candidates else None

    def to_json(self) -> dict:
        return {"from_tier": self.from_tier, "q": round(self.q, 6), "lambda": self.lam, "choice": self.choice,
                "escalate": self.choice is not None, "sentence": self.sentence, "neighbours": self.neighbours,
                "candidates": [c.to_json() for c in self.candidates]}


def higher_tiers(tier: str) -> list[str]:
    return list(TIERS[TIERS.index(tier) + 1:])


class VoCModel:
    def __init__(self, router: RouterModel, m: float | None = None) -> None:
        self.router = router
        self.m = float(router.m if m is None else m)
        self.globals: dict[tuple[str, str], tuple[float, float]] = {}
        items = router.items
        for i, t in enumerate(TIERS):
            for u in TIERS[i + 1:]:
                rr_n = sum(1 for it in items if it.correct[t])
                rr_k = sum(1 for it in items if it.correct[t] and it.correct[u])
                rw_n = sum(1 for it in items if not it.correct[t])
                rw_k = sum(1 for it in items if not it.correct[t] and it.correct[u])
                # Laplace (+1 / +2) keeps both rates inside (0, 1) with few examples
                self.globals[(t, u)] = ((rr_k + 1) / (rr_n + 2), (rw_k + 1) / (rw_n + 2))

    def rates(self, t: str, u: str, neighbours: list[tuple[int, float]]) -> tuple[float, float]:
        g_rr, g_rw = self.globals[(t, u)]
        items = self.router.items
        w_r = sum(s for i, s in neighbours if items[i].correct[t])
        k_r = sum(s for i, s in neighbours if items[i].correct[t] and items[i].correct[u])
        w_w = sum(s for i, s in neighbours if not items[i].correct[t])
        k_w = sum(s for i, s in neighbours if not items[i].correct[t] and items[i].correct[u])
        return (k_r + self.m * g_rr) / (w_r + self.m), (k_w + self.m * g_rw) / (w_w + self.m)

    def decide(self, *, text: str, tier: str, q: float, lam: float, pred: Prediction,
               neighbours: list[tuple[int, float]] | None = None) -> VoCDecision:
        """pred = the router's prediction for this question (its c_u are the costs used)."""
        if lam < 0:
            raise ValueError("lambda must be >= 0")
        if tier not in TIERS:
            raise ValueError(f"unknown tier {tier!r}")
        q = min(1.0, max(0.0, float(q)))
        nb = self.router.neighbours(text) if neighbours is None else neighbours
        d = VoCDecision(from_tier=tier, q=q, lam=float(lam), neighbours=len(nb))
        for u in higher_tiers(tier):
            rr, rw = self.rates(tier, u, nb)
            p_u = q * rr + (1 - q) * rw
            cost = float(pred.c[u])
            d.candidates.append(Candidate(tier=u, p_right_if_right=rr, p_right_if_wrong=rw, p_u=p_u, gain=p_u - q,
                                          cost=cost, penalty=lam * cost, net=(p_u - q) - lam * cost))
        best = d.best
        if best is not None and best.net > EPS:
            d.choice = best.tier
        d.sentence = sentence(d)
        return d


def sentence(d: VoCDecision) -> str:
    """The stop ledger's plain words."""
    best = d.best
    if best is None:
        return f"The {d.from_tier} model answered; there is no higher tier to escalate to."
    head = (f"Escalating to {best.tier} would raise the chance of a correct answer from {d.q:.2f} to "
            f"{best.p_u:.2f} for about ${best.cost:.4f}." if best.gain >= 0 else
            f"Escalating to {best.tier} would not raise the chance of a correct answer ({d.q:.2f} -> "
            f"{best.p_u:.2f}) and would cost about ${best.cost:.4f}.")
    worth = "worth it" if d.choice else "not worth it"
    return (f"{head} At your setting (lambda {d.lam:g} per USD: that cost counts as {best.penalty:.2f} of chance) "
            f"that is {worth}.")
