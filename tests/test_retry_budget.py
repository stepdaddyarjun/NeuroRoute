"""Session 1 bug fix: the empty-answer retry (adapters/openai_compat.py) was sent WITHOUT a budget check.

Now, right before the retry, the adapter asks a retry_guard (the executor builds it from the request budget):
"can the budget pay for the first request plus one more request with up to max_tokens of output?"
No -> the retry is NOT sent and the node fails as budget_exhausted ("Stopped to stay within the cost limit.").

All offline: fake OpenAI clients, mock settings, no network.
"""
from __future__ import annotations

from neuroroute.adapters.base import build_messages
from neuroroute.core.config import load_settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import (EMPTY_ANSWER_ERROR, BudgetAllocation, CallStatus, Mode, ModelRole, NodeStatus,
                                     RouteRequest)
from neuroroute.execution.executor import Executor
from neuroroute.planning.budget import BudgetManager
from tests.conftest import env
from tests.test_empty_answer_retry import (ScriptedClient, _router, adapter, empty_after_reasoning, resp,
                                           scripted_factory, strong_empty_at_high)


# ---------------------------------------------------------------- the adapter asks before retrying

def test_guard_says_no_then_the_retry_is_not_sent():
    a, client = adapter([empty_after_reasoning(), resp("never sent", "stop", 5)])
    asked = []
    r = a.complete(build_messages("x"), retry_guard=lambda first, mt: asked.append(mt) or "only 0 calls left")
    assert len(client.calls) == 1                              # no second request
    assert asked == [client.calls[0]["max_tokens"]]            # asked with the retry's max_tokens
    assert r.status == CallStatus.error and r.error_type == "budget_exhausted"
    assert r.error.startswith(EMPTY_ANSWER_ERROR) and "retry at medium not sent" in r.error
    assert "only 0 calls left" in r.error
    assert r.text == "" and r.retried_reason is None and r.effort_attempts == []   # nothing invented
    assert r.output_tokens == 4096                             # the first request's tokens are still recorded


def test_guard_says_yes_then_the_retry_runs_as_before():
    a, client = adapter([empty_after_reasoning(), resp("Paris.", "stop", 20)])
    r = a.complete(build_messages("x"), retry_guard=lambda first, mt: None)
    assert len(client.calls) == 2 and r.status == CallStatus.ok and r.text == "Paris."


def test_guard_is_not_asked_when_there_is_nothing_to_retry():
    a, client = adapter([resp("Paris.", "stop", 20)])
    asked = []
    a.complete(build_messages("x"), retry_guard=lambda first, mt: asked.append(1))
    assert asked == [] and len(client.calls) == 1


# ---------------------------------------------------------------- the executor's guard does the budget maths

def _budget(**limits) -> BudgetManager:
    base = dict(preset="test", max_model_calls=6, max_escalations=1, max_total_tokens=12000, max_cost_usd=0.01,
                latency_deadline_ms=60000)
    return BudgetManager(BudgetAllocation(**{**base, **limits}), PriceTable.load())


def _first():
    a, _ = adapter([empty_after_reasoning()], effort="low")    # low: no retry, just get the first result
    return a.complete(build_messages("x"))


def test_guard_counts_the_first_request_plus_a_full_retry():
    first = _first()                                           # 50 in + 4096 out, not charged yet
    need = 2 * 50 + 4096 + 4096                                # 8392 tokens for both requests
    assert Executor._retry_guard(_budget(max_total_tokens=need))(first, 4096) is None
    refused = Executor._retry_guard(_budget(max_total_tokens=need - 1))(first, 4096)
    assert refused and "tokens" in refused


def test_guard_refuses_when_no_model_call_is_left():
    refused = Executor._retry_guard(_budget(max_model_calls=1))(_first(), 4096)
    assert refused and "calls" in refused


def test_guard_refuses_when_the_cost_limit_would_be_passed():
    first = _first()
    prices = PriceTable.load()
    both = (prices.reference_cost(first.model, 50, 4096)[0] * 2)
    assert both > 0
    refused = Executor._retry_guard(_budget(max_cost_usd=both * 0.9))(first, 4096)
    assert refused and "$" in refused


# ---------------------------------------------------------------- end to end: tight budget -> clear message

def test_tight_budget_no_retry_and_a_clear_message(tmp_path):
    clients: list[ScriptedClient] = []
    base = scripted_factory(strong_empty_at_high)

    def factory(role, settings):
        a = base(role, settings)
        clients.append(a.client)
        return a

    router = _router(tmp_path, factory)
    # "minimal" = 1 model call: the first request fits, the retry does not
    t = router.baseline(RouteRequest(text="Why?", budget_preset="minimal"), Mode.baseline_strong)
    (node,) = [r for r in t.node_results if r.type.value == "llm_strong"]
    sent = [c for cl in clients for c in cl.calls]
    assert [c.get("reasoning_effort") for c in sent] == ["high"]        # the retry at medium was never sent
    assert node.status == NodeStatus.failed and node.error_type == "budget_exhausted"
    assert "retry at lower reasoning effort NOT sent" in node.reason
    assert t.final_answer is None and t.budget.model_calls_used == 1
    assert t.error_info is not None and t.error_info.type == "budget_exhausted"
    assert t.error_info.title == "Stopped to stay within the cost limit."


def test_normal_budget_still_retries(tmp_path):
    router = _router(tmp_path, scripted_factory(strong_empty_at_high))
    t = router.baseline(RouteRequest(text="Why?", budget_preset="normal"), Mode.baseline_strong)
    (node,) = [r for r in t.node_results if r.type.value == "llm_strong"]
    assert node.status == NodeStatus.executed and node.retried_reason == "empty_after_reasoning"
    assert t.budget.model_calls_used == 2


def test_dashboard_shows_the_plain_budget_message():
    from dashboard import viewmodel as vm
    info = vm.ERROR_TEXT["budget_exhausted"]
    assert info["title"] == "Stopped to stay within the cost limit."


def test_mock_adapter_accepts_the_guard():
    from neuroroute.adapters.mock import MockAdapter
    r = MockAdapter(ModelRole.strong, "m").complete(build_messages("hi"), retry_guard=lambda f, m: "no")
    assert r.status == CallStatus.ok and r.text.startswith("[MOCK]")


def test_settings_still_load():
    assert load_settings(env()).mock is True
