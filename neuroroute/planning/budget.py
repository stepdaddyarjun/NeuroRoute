"""Per-request budget: model calls, escalations, tokens, cost and a latency deadline.

API:
  can_afford(estimate)  -> Affordability   before running (part of) a plan / an escalation
  charge(actual)        -> float           after every model call (failed calls count too)
  remaining()           -> Remaining       what is left
  exhausted()           -> bool            any limit reached?  (exhausted_reasons() says which)
The escalation controller (P4) refuses to escalate when can_afford(...) is not ok, and the request
then stops with termination_reason="budget_exhausted".
"""
from __future__ import annotations

import time
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import BudgetAllocation, BudgetSnapshot, LLMCallResult, PlanEstimate, TranscriptionResult


class BudgetError(RuntimeError):
    pass


class Affordability(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool
    reasons: list[str]


class Remaining(BaseModel):
    model_config = ConfigDict(extra="forbid")
    model_calls: int
    escalations: int
    tokens: int
    cost_usd: float
    ms: float


class BudgetManager:
    def __init__(self, allocation: BudgetAllocation, prices: PriceTable, *,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.allocation = allocation
        self.prices = prices
        self._clock = clock
        self._start = clock()
        self.model_calls = 0
        self.escalations = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.estimated_cost_usd = 0.0
        self.billed_cost_usd = 0.0

    # ------------------------------------------------------------ recording
    def charge(self, actual: LLMCallResult) -> float:
        """Record a finished model call (failed calls count: they used a request). Returns its reference cost.
        A reasoning-effort retry made two requests: both count as model calls (tokens are already the total).
        A provider fallback: each side is priced at ITS OWN provider and model (the backup can cost differently)."""
        self.model_calls += actual.requests
        self.input_tokens += actual.input_tokens
        self.output_tokens += actual.output_tokens
        parts = [(a.provider or actual.provider, a.model or actual.model, a.input_tokens, a.output_tokens)
                 for a in actual.fallback_attempts]
        if not parts:
            parts = [(actual.provider, actual.model, actual.input_tokens, actual.output_tokens)]
        cost = 0.0
        for provider, model, tin, tout in parts:
            cost += self.prices.reference_cost(model, tin, tout)[0]
            self.billed_cost_usd += self.prices.billed_cost(provider, model, tin, tout)
        self.estimated_cost_usd += cost
        return cost

    def charge_transcription(self, actual: TranscriptionResult) -> float:
        """Session 2: a transcription is 1 model call, priced per billed second of audio (no tokens). A failed
        call counts as a call too, at $0 (nothing was transcribed, so nothing is billed)."""
        self.model_calls += 1
        if actual.status != "ok":
            return 0.0
        cost = self.prices.audio_reference_cost(actual.model, actual.billed_s)[0]
        self.estimated_cost_usd += cost
        self.billed_cost_usd += self.prices.audio_billed_cost(actual.provider, actual.model, actual.billed_s)
        return cost

    def record_escalation(self) -> None:
        if self.escalations >= self.allocation.max_escalations:
            raise BudgetError(f"max escalations ({self.allocation.max_escalations}) already used")
        self.escalations += 1

    # ------------------------------------------------------------ queries
    @property
    def tokens_used(self) -> int:
        return self.input_tokens + self.output_tokens

    def elapsed_ms(self) -> float:
        return (self._clock() - self._start) * 1000

    def deadline_exceeded(self) -> bool:
        return self.elapsed_ms() >= self.allocation.latency_deadline_ms

    def remaining(self) -> Remaining:
        a = self.allocation
        return Remaining(
            model_calls=max(0, a.max_model_calls - self.model_calls),
            escalations=max(0, a.max_escalations - self.escalations),
            tokens=max(0, a.max_total_tokens - self.tokens_used),
            cost_usd=round(max(0.0, a.max_cost_usd - self.estimated_cost_usd), 8),
            ms=round(max(0.0, a.latency_deadline_ms - self.elapsed_ms()), 1),
        )

    def exhausted_reasons(self) -> list[str]:
        a = self.allocation
        reasons = []
        if self.model_calls >= a.max_model_calls:
            reasons.append(f"model calls {self.model_calls}/{a.max_model_calls}")
        if self.tokens_used >= a.max_total_tokens:
            reasons.append(f"tokens {self.tokens_used}/{a.max_total_tokens}")
        if self.estimated_cost_usd >= a.max_cost_usd:
            reasons.append(f"cost ${self.estimated_cost_usd:.6f}/${a.max_cost_usd}")
        if self.deadline_exceeded():
            reasons.append(f"latency {self.elapsed_ms():.0f}ms/{a.latency_deadline_ms}ms")
        return reasons

    def exhausted(self) -> bool:
        return bool(self.exhausted_reasons())

    def can_afford(self, estimate: PlanEstimate) -> Affordability:
        """Would running something with this estimate stay within every remaining limit?"""
        left = self.remaining()
        tokens = estimate.input_tokens + estimate.output_tokens
        reasons = []
        if estimate.model_calls > left.model_calls:
            reasons.append(f"needs {estimate.model_calls} more calls, only {left.model_calls} left")
        if tokens > left.tokens:
            reasons.append(f"needs ~{tokens} more tokens, only {left.tokens} left")
        if estimate.cost_usd > left.cost_usd:
            reasons.append(f"needs ~${estimate.cost_usd:.6f} more, only ${left.cost_usd:.6f} left")
        if self.deadline_exceeded():
            reasons.append("latency deadline already passed")
        return Affordability(ok=not reasons, reasons=reasons)

    def can_escalate(self) -> Affordability:
        if self.escalations >= self.allocation.max_escalations:
            return Affordability(ok=False, reasons=[f"max escalations ({self.allocation.max_escalations}) used"])
        return Affordability(ok=True, reasons=[])

    def snapshot(self) -> BudgetSnapshot:
        """Everything, for the trace."""
        left = self.remaining()
        return BudgetSnapshot(
            allocation=self.allocation, model_calls_used=self.model_calls, escalations_used=self.escalations,
            input_tokens_used=self.input_tokens, output_tokens_used=self.output_tokens,
            estimated_cost_usd=round(self.estimated_cost_usd, 8), billed_cost_usd=round(self.billed_cost_usd, 8),
            elapsed_ms=round(self.elapsed_ms(), 1), remaining_model_calls=left.model_calls,
            remaining_tokens=left.tokens, remaining_cost_usd=left.cost_usd, remaining_ms=left.ms,
            exhausted_reasons=self.exhausted_reasons(),
        )
