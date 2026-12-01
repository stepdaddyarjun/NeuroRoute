import pytest

from neuroroute.core.schemas import BudgetAllocation, CallStatus, LLMCallResult, ModelRole, PlanEstimate
from neuroroute.planning.budget import BudgetError, BudgetManager


def alloc(**kw) -> BudgetAllocation:
    base = dict(preset="test", max_model_calls=3, max_escalations=1, max_total_tokens=1000,
                max_cost_usd=0.001, latency_deadline_ms=1000)
    base.update(kw)
    return BudgetAllocation(**base)


def call(tin=100, tout=50, model="openai/gpt-oss-120b", provider="groq", status=CallStatus.ok):
    return LLMCallResult(role=ModelRole.strong, provider=provider, model=model, status=status,
                         input_tokens=tin, output_tokens=tout)


def est(calls=1, tin=100, tout=50, cost=0.0001) -> PlanEstimate:
    return PlanEstimate(model_calls=calls, input_tokens=tin, output_tokens=tout, cost_usd=cost)


def test_presets_load_from_config(settings):
    assert {"normal", "tight"} <= set(settings.app.budgets)
    for preset in settings.app.budgets.values():
        assert preset.max_escalations == 1


def test_charge_records_usage_and_costs(prices):
    bm = BudgetManager(alloc(), prices)
    cost = bm.charge(call(1000, 500))
    p = prices.models["openai/gpt-oss-120b"]
    assert cost == pytest.approx((1000 * p.input_per_1m + 500 * p.output_per_1m) / 1e6)
    snap = bm.snapshot()
    assert snap.model_calls_used == 1 and snap.input_tokens_used == 1000 and snap.output_tokens_used == 500
    assert snap.billed_cost_usd == 0.0          # groq free tier
    assert snap.estimated_cost_usd > 0          # reference price estimate


def test_failed_calls_still_count(prices):
    bm = BudgetManager(alloc(), prices)
    bm.charge(call(0, 0, status=CallStatus.error))
    assert bm.model_calls == 1


def test_remaining_goes_down(prices):
    bm = BudgetManager(alloc(), prices)
    before = bm.remaining()
    assert (before.model_calls, before.escalations, before.tokens) == (3, 1, 1000)
    bm.charge(call(200, 100))
    after = bm.remaining()
    assert after.model_calls == 2 and after.tokens == 700 and after.cost_usd < before.cost_usd


def test_can_afford_estimate(prices):
    bm = BudgetManager(alloc(max_model_calls=2), prices)
    assert bm.can_afford(est(calls=2, tin=300, tout=200, cost=0.0005)).ok
    bm.charge(call(300, 100))
    r = bm.can_afford(est(calls=2, tin=600, tout=200, cost=0.01))
    assert not r.ok and len(r.reasons) == 3       # calls, tokens and cost all too high


def test_exhausted(prices):
    bm = BudgetManager(alloc(max_model_calls=1), prices)
    assert not bm.exhausted() and bm.exhausted_reasons() == []
    bm.charge(call())
    assert bm.exhausted()
    assert any("model calls" in r for r in bm.exhausted_reasons())


def test_escalation_limit(prices):
    bm = BudgetManager(alloc(max_escalations=1), prices)
    assert bm.can_escalate().ok
    bm.record_escalation()
    assert not bm.can_escalate().ok and bm.remaining().escalations == 0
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
    assert bm.deadline_exceeded() and bm.exhausted()
    assert not bm.can_afford(est(calls=0, tin=0, tout=0, cost=0)).ok
    assert bm.remaining().ms == 0


def test_more_than_one_escalation_rejected_by_schema():
    with pytest.raises(ValueError):
        alloc(max_escalations=2)
