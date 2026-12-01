"""Per-request budget: model calls, escalations, tokens, cost and a latency deadline.

The escalation controller (P4) asks `can_afford(...)` before running an amended plan. If the answer
is no, the request stops with termination_reason="budget_exhausted".
"""
from __future__ import annotations

import time
from collections.abc import Callable

from pydantic import BaseModel, ConfigDict

from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import BudgetAllocation, LLMCallResult


class BudgetError(RuntimeError):
    pass


class Affordability(BaseModel):
    model_config = ConfigDict(extra="forbid")
    ok: bool
    reasons: list[str]


class BudgetSnapshot(BaseModel):
    model_config = ConfigDict(extra="forbid")
    allocation: BudgetAllocation
    model_calls_used: int
    escalations_used: int
    input_tokens_used: int
    output_tokens_used: int
    estimated_cost_usd: float      # at reference prices
    billed_cost_usd: float         # 0 on free tiers
    elapsed_ms: float
    remaining_model_calls: int
    remaining_tokens: int
    remaining_cost_usd: float
    remaining_ms: float
    exhausted_reasons: list[str]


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
    def record_call(self, result: LLMCallResult) -> float:
        """Count a model call (failed calls count too: they used a request). Returns its reference cost."""
        self.model_calls += 1
        self.input_tokens += result.input_tokens
        self.output_tokens += result.output_tokens
        cost, _ = self.prices.reference_cost(result.model, result.input_tokens, result.output_tokens)
        self.estimated_cost_usd += cost
        self.billed_cost_usd += self.prices.billed_cost(result.provider, result.model,
                                                        result.input_tokens, result.output_tokens)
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

    def can_afford(self, *, model_calls: int, tokens: int, cost_usd: float) -> Affordability:
        a = self.allocation
        reasons = []
        if self.model_calls + model_calls > a.max_model_calls:
            reasons.append(f"needs {model_calls} more calls, only {a.max_model_calls - self.model_calls} left")
        if self.tokens_used + tokens > a.max_total_tokens:
            reasons.append(f"needs ~{tokens} more tokens, only {a.max_total_tokens - self.tokens_used} left")
        if self.estimated_cost_usd + cost_usd > a.max_cost_usd:
            left = a.max_cost_usd - self.estimated_cost_usd
            reasons.append(f"needs ~${cost_usd:.6f} more, only ${max(left, 0):.6f} left")
        if self.deadline_exceeded():
            reasons.append("latency deadline already passed")
        return Affordability(ok=not reasons, reasons=reasons)

    def can_escalate(self) -> Affordability:
        if self.escalations >= self.allocation.max_escalations:
            return Affordability(ok=False, reasons=[f"max escalations ({self.allocation.max_escalations}) used"])
        return Affordability(ok=True, reasons=[])

    def snapshot(self) -> BudgetSnapshot:
        a = self.allocation
        return BudgetSnapshot(
            allocation=a, model_calls_used=self.model_calls, escalations_used=self.escalations,
            input_tokens_used=self.input_tokens, output_tokens_used=self.output_tokens,
            estimated_cost_usd=round(self.estimated_cost_usd, 8), billed_cost_usd=round(self.billed_cost_usd, 8),
            elapsed_ms=round(self.elapsed_ms(), 1),
            remaining_model_calls=max(0, a.max_model_calls - self.model_calls),
            remaining_tokens=max(0, a.max_total_tokens - self.tokens_used),
            remaining_cost_usd=round(max(0.0, a.max_cost_usd - self.estimated_cost_usd), 8),
            remaining_ms=round(max(0.0, a.latency_deadline_ms - self.elapsed_ms()), 1),
            exhausted_reasons=self.exhausted_reasons(),
        )
