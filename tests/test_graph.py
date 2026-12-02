import json

import pytest

from neuroroute.core.config import ConfigError, load_settings
from neuroroute.core.schemas import Mode, ModelRole, NodeStatus as S, RouteRequest, TerminationReason as TR
from neuroroute.execution.graph import NeuroRouter
from tests.conftest import env
from tests.test_executor import MATH, Recorder


def make_router(settings, tracer, **kw):
    return NeuroRouter(settings, trace_logger=tracer, **kw)


def with_app(settings, **updates):
    return settings.model_copy(update={"app": settings.app.model_copy(update=updates)})


def test_route_greeting_end_to_end(settings, tracer):
    t = make_router(settings, tracer).route(RouteRequest(text="Hi there"))
    assert t.mock is True and t.mode == Mode.adaptive
    assert t.final_answer.startswith("[MOCK]")
    assert t.termination_reason == TR.confidence_met and t.low_confidence is False
    assert t.confidence == 1.0 and t.confidence_signals["label"].startswith("heuristic confidence")
    assert t.nodes_selected == ["n1"] and t.nodes_executed == ["n1"]
    assert t.models_invoked == ["mock:openai/gpt-oss-20b"]
    assert t.input_tokens > 0 and t.total_latency_ms > 0 and t.escalation_count == 0
    assert t.complexity is not None and t.initial_plan is not None and t.amended_plan is None
    lines = tracer.path_for().read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["request_id"] == t.request_id


def test_trace_has_all_section_4l_fields(settings, tracer):
    make_router(settings, tracer).route(RouteRequest(text="Hi there"))
    rec = tracer.recent(1)[0]
    for field in ["complexity", "initial_plan", "nodes_selected", "nodes_executed", "models_invoked",
                  "input_tokens", "output_tokens", "node_results", "total_latency_ms", "estimated_cost_usd",
                  "confidence", "escalation_count", "final_answer", "termination_reason",
                  "amended_plan", "mode", "mock"]:
        assert field in rec, field
    assert all("latency_ms" in r for r in rec["node_results"])


def test_escalation_disabled_finalizes_with_abstain(settings, tracer):
    s = with_app(settings, escalation=settings.app.escalation.model_copy(update={"enabled": False}))
    router = make_router(s, tracer, adapter_factory=Recorder(fail={ModelRole.small}))
    t = router.route(RouteRequest(text="Hi there"))
    assert t.escalations == [] and t.escalation_count == 0
    assert t.abstained and t.final_answer.startswith("NeuroRoute could not produce an answer")
    assert t.low_confidence and t.final_answer_plan_id is None
    assert t.termination_reason == TR.unrecoverable_error and "upstream HTTP 500" in t.error


def test_failed_small_call_escalates_one_tier(settings, tracer):
    rec = Recorder(fail={ModelRole.small})
    t = make_router(settings, tracer, adapter_factory=rec).route(RouteRequest(text="Hi there"))
    assert settings.app.escalation.enabled is True
    assert t.escalation_count == 1 and t.escalations[0].failed_signals == ["no_answer"]
    assert "llm_small -> llm_medium" in t.escalations[0].action
    assert rec.roles == [ModelRole.small, ModelRole.medium]
    assert t.final_answer.startswith("[MOCK]") and t.termination_reason == TR.confidence_met
    assert t.amended_plan.amends_plan_id == t.initial_plan.plan_id
    assert t.final_answer_plan_id == t.amended_plan.plan_id


def test_after_evaluate_decisions(settings, tracer):
    from neuroroute.core.schemas import ConfidenceReport
    router = make_router(settings, tracer)

    def rep(accepted):
        return ConfidenceReport(plan_id="p", score=0.5, threshold=0.6, accepted=accepted, signals=[],
                                failed_signals=[], blocking_failures=[], reason="test")
    base = {"executions": [type("E", (), {"stopped_reason": None})()],
            "initial_plan": type("P", (), {"budget": type("B", (), {"max_escalations": 1})()})(),
            "escalation_count": 0}
    assert router.after_evaluate({**base, "evaluations": [rep(True)]}) == "finalize"
    assert router.after_evaluate({**base, "evaluations": [rep(False)]}) == "escalate"
    assert router.after_evaluate({**base, "evaluations": [rep(False)], "escalation_count": 1}) == "finalize"
    stopped = {**base, "executions": [type("E", (), {"stopped_reason": "budget exhausted"})()]}
    assert router.after_evaluate({**stopped, "evaluations": [rep(False)]}) == "finalize"
    router.settings = with_app(settings, escalation=settings.app.escalation.model_copy(update={"enabled": False}))
    assert router.after_evaluate({**base, "evaluations": [rep(False)]}) == "finalize"   # flag off


def test_budget_exhausted_termination(settings, tracer):
    budgets = dict(settings.app.budgets)
    budgets["one_call"] = budgets["normal"].model_copy(update={"max_model_calls": 1})
    s = with_app(settings, budgets=budgets)
    t = make_router(s, tracer).route(RouteRequest(text=MATH, budget_preset="one_call"))
    assert t.termination_reason == TR.budget_exhausted
    assert t.overrides == {"budget_preset": "one_call"}
    assert t.budget.model_calls_used == 1


def test_baselines(settings, tracer):
    router = make_router(settings, tracer)
    strong = router.baseline(RouteRequest(text="Hi there"), Mode.baseline_strong)
    small = router.baseline(RouteRequest(text="Hi there"), Mode.baseline_small)
    assert [n.type.value for n in strong.initial_plan.nodes] == ["retrieve", "llm_strong"]
    assert [n.type.value for n in small.initial_plan.nodes] == ["retrieve", "llm_small"]
    assert strong.termination_reason == TR.baseline_complete and strong.complexity is None
    assert strong.models_invoked == ["mock:openai/gpt-oss-120b"]
    assert {r.node_id: r.status for r in strong.node_results} == {"n1": S.executed, "n2": S.executed}   # real BM25
    with pytest.raises(ValueError):
        router.baseline(RouteRequest(text="hi"), Mode.adaptive)


def test_real_mode_missing_key_fails_before_any_call(tracer):
    s = load_settings(env(NEUROROUTE_MOCK="false"))
    rec = Recorder()
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        NeuroRouter(s, trace_logger=tracer, adapter_factory=rec).route(RouteRequest(text="Hi there"))
    assert rec.roles == [] and tracer.recent() == []
