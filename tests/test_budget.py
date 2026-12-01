import pytest

from neuroroute.core.schemas import BudgetAllocation, CallStatus, LLMCallResult, ModelRole
from neuroroute.planning.budget import BudgetError, BudgetManager


def alloc(**kw) -> BudgetAllocation:
    base = dict(preset="test", max_model_calls=3, max_escalations=1, max_total_tokens=1000,
                max_cost_usd=0.001, latency_deadline_ms=1000)
    base.update(kw)
    return BudgetAllocation(**base)


def call(tin=100, tout=50, model="llama-3.3-70b-versatile", provider="groq", status=CallStatus.ok):
    return LLMCallResult(role=ModelRole.strong, provider=provider, model=model, status=status,
                         input_tokens=tin, output_tokens=tout)


def test_records_usage_and_costs(prices):
    bm = BudgetManager(alloc(), prices)
    cost = bm.record_call(call(1000, 500))
    p = prices.models["llama-3.3-70b-versatile"]
    assert cost == pytest.approx((1000 * p.input_per_1m + 500 * p.output_per_1m) / 1e6)
    snap = bm.snapshot()
    assert snap.model_calls_used == 1 and snap.input_tokens_used == 1000 and snap.output_tokens_used == 500
    assert snap.billed_cost_usd == 0.0          # groq free tier
    assert snap.estimated_cost_usd > 0          # reference price estimate


def test_failed_calls_still_count(prices):
    bm = BudgetManager(alloc(), prices)
    bm.record_call(call(0, 0, status=CallStatus.error))
    assert bm.model_calls == 1


def test_can_afford_checks_calls_tokens_cost(prices):
    bm = BudgetManager(alloc(max_model_calls=2), prices)
    assert bm.can_afford(model_calls=2, tokens=500, cost_usd=0.0005).ok
    bm.record_call(call(300, 100))
    r = bm.can_afford(model_calls=2, tokens=800, cost_usd=0.01)
    assert not r.ok and len(r.reasons) == 3


def test_exhaustion_reasons(prices):
    bm = BudgetManager(alloc(max_model_calls=1), prices)
    assert bm.exhausted_reasons() == []
    bm.record_call(call())
    assert any("model calls" in r for r in bm.exhausted_reasons())


def test_escalation_limit(prices):
    bm = BudgetManager(alloc(max_escalations=1), prices)
    assert bm.can_escalate().ok
    bm.record_escalation()
    assert not bm.can_escalate().ok
    with pytest.raises(BudgetError):
        bm.record_escalation()


def test_zero_escalations_allowed(prices):
    bm = BudgetManager(alloc(max_escalations=0), prices)
    assert not bm.can_escalate().ok


def test_deadline_with_fake_clock(prices):
    t = [0.0]
    bm = BudgetManager(alloc(latency_deadline_ms=500), prices, clock=lambda: t[0])
    assert not bm.deadline_exceeded()
    t[0] = 0.6
    assert bm.deadline_exceeded()
    assert not bm.can_afford(model_calls=0, tokens=0, cost_usd=0).ok
    assert bm.snapshot().remaining_ms == 0


def test_more_than_one_escalation_rejected_by_schema():
    with pytest.raises(ValueError):
        alloc(max_escalations=2)
