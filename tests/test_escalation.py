"""Escalation controller + LangGraph loop (P4): fixes, budget check, amended plan, max 1 escalation."""
import pytest

from neuroroute.adapters.mock import MockAdapter
from neuroroute.core.schemas import (ComplexityCategory, ConfidenceReport, ExecutionPlan, ModelRole, NodeStatus as S,
                                     NodeType as T, RouteRequest, TerminationReason as TR)
from neuroroute.evaluation.escalation import EscalationController, plan_signature
from neuroroute.execution.executor import ExecutionResult
from neuroroute.execution.graph import NeuroRouter
from neuroroute.planning.budget import BudgetManager
from neuroroute.planning.planner import Planner, dry_run
from tests.conftest import FakeProbe

SPLIT = "What is the Scout's payload capacity and how many requests per minute does the standard API tier allow?"
HIGH_RISK = ("A contractor's laptop with customer data was stolen. What must we do under Kestrel's IT security "
             "policy, and are we legally required to notify customers?")
CAPITAL = "What is the capital of Australia?"


class Scripted:
    """Adapter factory with scripted answers per role (each call takes the next one; the last one repeats).
    None in a script = that call fails (HTTP 500)."""

    def __init__(self, **scripts):
        self.scripts = {ModelRole(k): list(v) for k, v in scripts.items()}
        self.roles: list[ModelRole] = []
        self.messages: list[list[dict]] = []

    def __call__(self, role, settings):
        self.roles.append(role)
        script = self.scripts.get(role)
        if script:
            text = script.pop(0) if len(script) > 1 else script[0]
            adapter = MockAdapter(role, settings.model_for(role), fixed_text=text,
                                  fail_with="upstream HTTP 500" if text is None else None)
        else:
            adapter = MockAdapter(role, settings.model_for(role))
        original = adapter.complete

        def complete(messages, **kw):
            self.messages.append(messages)
            return original(messages, **kw)
        adapter.complete = complete
        return adapter


@pytest.fixture
def router(settings, tracer):
    def make(factory=None, s=None):
        return NeuroRouter(s or settings, trace_logger=tracer, **({"adapter_factory": factory} if factory else {}))
    return make


# ---------------------------------------------------------------- end-to-end through LangGraph

def test_high_confidence_answer_does_not_escalate(router):
    f = Scripted(small=["The capital of Australia is Canberra."])
    t = router(f).route(RouteRequest(text=CAPITAL))
    assert t.escalation_count == 0 and t.escalations == [] and t.amended_plan is None
    assert t.termination_reason == TR.confidence_met and not t.low_confidence
    assert t.confidence >= t.initial_plan.confidence_threshold and f.roles == [ModelRole.small]


def test_low_confidence_small_answer_escalates_one_tier(router):
    f = Scripted(small=["I'm not sure, I don't know that."], medium=["The capital of Australia is Canberra."])
    t = router(f).route(RouteRequest(text=CAPITAL))
    assert f.roles == [ModelRole.small, ModelRole.medium]
    assert t.escalation_count == 1 and "hedging" in t.escalations[0].failed_signals
    assert "llm_small -> llm_medium (one tier up)" in t.escalations[0].action
    assert t.final_answer.endswith("Canberra.") and t.termination_reason == TR.confidence_met


def test_unsupported_verdict_sends_small_answer_straight_to_strong(settings, prices):
    """Serious failure (verifier said 'unsupported') skips the medium tier: only 1 escalation is allowed."""
    plan = dry_run(CAPITAL, settings=settings, probe=FakeProbe()).plan
    nodes = [n.model_dump() for n in plan.nodes] + [
        {"id": "n2", "type": "verify", "depends_on": ["n1"], "condition": "always", "params": {}}]
    checked = ExecutionPlan.model_validate({**plan.model_dump(), "nodes": nodes, "verification_required": True})
    execution = ExecutionResult(plan_id=checked.plan_id, node_results=[], answer="Sydney.", answer_node="n1",
                                models_invoked=[], node_data={"n2": {"verdict": "unsupported", "issues": ["wrong"]}})
    report = ConfidenceReport(plan_id=checked.plan_id, score=0.4, threshold=0.6, accepted=False, signals=[],
                              failed_signals=["verifier"], blocking_failures=["verifier"], reason="test")
    ctl = EscalationController(settings, Planner(settings, prices))
    d = ctl.decide(checked, execution, report, BudgetManager(checked.budget, prices), 0)
    types = [n.type for n in d.amended_plan.nodes]
    assert types == [T.llm_strong, T.verify]                               # small -> strong, verifier kept
    assert "llm_small -> llm_strong (serious failure -> straight to strong)" in d.record.action
    assert d.amended_plan.amends_plan_id == checked.plan_id and d.record.affordable


def test_split_question_widens_retrieval_for_a_real_reason(router):
    """Top-3 BM25 chunks all come from the API doc; the Scout half of the question is missed. That is measured
    without any LLM (sub-question coverage), so the escalation is real in mock AND real mode."""
    f = Scripted()
    t = router(f).route(RouteRequest(text=SPLIT))
    first, second = t.confidence_signals["evaluations"]
    parts = next(s for s in first["signals"] if s["name"] == "retrieval_parts")
    assert parts["passed"] is False and "MISSED" in parts["detail"] and "Scout" in parts["detail"]
    assert t.escalation_count == 1
    assert "widen retrieval: top_k 3 -> 6" in t.escalations[0].action
    assert [n.type for n in t.amended_plan.nodes][:2] == [T.retrieve, T.llm_medium]
    assert t.amended_plan.node("n1").params["top_k"] == 6
    assert second["accepted"] and t.termination_reason == TR.confidence_met
    # the Scout spec now reaches the answering model
    assert "04_product_scout_amr" in f.messages[-1][0]["content"]
    # both plans are in the trace, the original unchanged
    assert t.initial_plan.node("n1").params["top_k"] == 3 and t.amended_plan.amends_plan_id == t.initial_plan.plan_id


def test_tight_budget_prevents_escalation_and_terminates_cleanly(router):
    t = router().route(RouteRequest(text=HIGH_RISK, budget_preset="tight"))
    assert t.initial_plan.complexity.category == ComplexityCategory.high_risk
    assert t.escalation_count == 0 and t.amended_plan is None
    rec = t.escalations[0]
    assert rec.affordable is False and rec.budget_problems and "budget exhausted" in rec.reason
    assert t.termination_reason == TR.budget_exhausted and t.low_confidence is True
    assert t.final_answer.startswith("[MOCK]") and not t.abstained       # best answer, flagged low confidence
    assert t.overrides == {"budget_preset": "tight"}
    assert t.budget.model_calls_used <= t.budget.allocation.max_model_calls


def test_budget_gone_with_no_answer_returns_abstain_message(router, settings):
    budgets = dict(settings.app.budgets)
    budgets["no_tokens"] = budgets["tight"].model_copy(update={"max_total_tokens": 10})
    s = settings.model_copy(update={"app": settings.app.model_copy(update={"budgets": budgets})})
    f = Scripted()
    t = router(f, s).route(RouteRequest(text=CAPITAL, budget_preset="no_tokens"))
    assert f.roles == []                                                    # not even one call was affordable
    assert t.abstained and t.final_answer.startswith("NeuroRoute could not produce an answer")
    assert "budget exhausted" in t.final_answer and t.termination_reason == TR.budget_exhausted
    assert t.low_confidence and t.escalation_count == 0


def test_never_more_than_one_escalation(router):
    f = Scripted(small=[None], medium=[None], strong=[None])               # every call fails
    t = router(f).route(RouteRequest(text=CAPITAL))
    assert f.roles == [ModelRole.small, ModelRole.medium]                  # exactly one escalation
    assert t.escalation_count == 1 and len(t.escalations) == 1
    # no attempt produced an answer -> unrecoverable_error (P7: was reported as max_escalations_reached)
    assert t.termination_reason == TR.unrecoverable_error and t.abstained


def test_every_call_timing_out_is_unrecoverable_not_a_budget_problem(router):
    """P7 real-mode finding: a provider timeout on both attempts said 'max escalations reached ... raise the
    budget'. It must say the calls failed, keep the errors, and invent nothing."""
    f = Scripted(small=[None], medium=[None])
    t = router(f).route(RouteRequest(text=CAPITAL))
    assert t.termination_reason == TR.unrecoverable_error and t.abstained and t.low_confidence
    assert "every model call failed" in t.final_answer and "budget" not in t.final_answer
    assert t.error and t.error.startswith("no answer produced") and "HTTP 500" in t.error
    assert t.final_answer_plan_id is None


def test_loop_guard_when_no_fix_can_change_the_plan(router):
    """Already on the strong model, no retrieval, nothing to widen -> refuse instead of re-running the same plan."""
    text = ("Compare and analyze, step by step, the trade-offs between microservices and monoliths? "
            "And why do teams migrate? And when should they not?")
    f = Scripted(strong=["I don't know."])
    t = router(f).route(RouteRequest(text=text))
    assert [n.type for n in t.initial_plan.nodes][0] == T.llm_strong
    assert t.escalation_count == 0 and t.termination_reason == TR.no_fix_available
    assert "loop guard" in t.escalations[0].reason and t.low_confidence


def test_invalid_verifier_json_is_missing_not_pass(router):
    f = Scripted(strong=["Report it to IT security within 1 hour and follow the incident process."],
                 verifier=["Looks good to me!"])
    t = router(f).route(RouteRequest(text=HIGH_RISK))
    first = t.confidence_signals["evaluations"][0]
    v = next(s for s in first["signals"] if s["name"] == "verifier")
    assert v["passed"] is None and v["value"] == 0.5 and "MISSING" in v["detail"]   # lowers confidence, never a pass
    assert "verifier_missing" in first["blocking_failures"] and not first["accepted"]
    assert t.low_confidence and t.termination_reason != TR.confidence_met
    verify_results = [r for r in t.node_results if r.type == T.verify]
    assert verify_results and all("MISSING" in r.reason for r in verify_results)


def test_verifier_supported_accepts_high_risk(router):
    f = Scripted(strong=["Report the theft to IT security immediately; customer notification needs legal review."],
                 verifier=['{"verdict": "supported", "issues": []}'])
    t = router(f).route(RouteRequest(text=HIGH_RISK))
    assert t.termination_reason == TR.confidence_met and t.escalation_count == 0 and not t.low_confidence


def test_failed_calculator_escalates_extraction_tier(router):
    t = router().route(RouteRequest(text="If I buy 3 notebooks at 4.50 each and pay with 20, how much change do I get?"))
    assert t.escalation_count == 1 and "tool_success" in t.escalations[0].failed_signals
    assert "expression extraction llm_small -> llm_medium" in t.escalations[0].action
    assert t.termination_reason == TR.max_escalations_reached and t.low_confidence
    assert not t.abstained                                              # the fallback model's answer is returned


def test_controller_adds_verifier_for_high_risk_without_one(settings, prices):
    d0 = dry_run(HIGH_RISK, settings=settings, prices=prices, probe=FakeProbe(words=("security",)))
    no_verify = [n for n in d0.plan.nodes if n.type != T.verify]
    plan = ExecutionPlan.model_validate({**d0.plan.model_dump(), "nodes": [n.model_dump() for n in no_verify],
                                         "verification_required": False})
    execution = ExecutionResult(plan_id=plan.plan_id, node_results=[], answer="x", answer_node=plan.answer_node,
                                models_invoked=[], node_data={})
    report = ConfidenceReport(plan_id=plan.plan_id, score=0.5, threshold=0.7, accepted=False, signals=[],
                              failed_signals=["answer_overlap"], blocking_failures=[], reason="test")
    d = EscalationController(settings, Planner(settings, prices)).decide(plan, execution, report,
                                                                         BudgetManager(plan.budget, prices), 0)
    assert T.verify in [n.type for n in d.amended_plan.nodes] and d.amended_plan.verification_required
    assert any("add verifier" in f for f in d.record.fixes)


def test_controller_respects_escalation_cap(settings, prices):
    plan = dry_run(CAPITAL, settings=settings, prices=prices).plan
    ex = ExecutionResult(plan_id=plan.plan_id, node_results=[], answer=None, answer_node=None, models_invoked=[])
    report = ConfidenceReport(plan_id=plan.plan_id, score=None, threshold=0.6, accepted=False, signals=[],
                              failed_signals=["no_answer"], blocking_failures=["no_answer"], reason="test")
    ctl = EscalationController(settings, Planner(settings, prices))
    d = ctl.decide(plan, ex, report, BudgetManager(plan.budget, prices), escalations_used=1)
    assert d.amended_plan is None and d.termination == TR.max_escalations_reached


def test_plan_signature_ignores_ids_but_sees_changes(settings, prices):
    a = dry_run(CAPITAL, settings=settings, prices=prices).plan
    b = dry_run(CAPITAL, settings=settings, prices=prices).plan
    assert a.plan_id != b.plan_id and plan_signature(a) == plan_signature(b)
    h = dry_run(SPLIT, settings=settings, prices=prices, probe=FakeProbe(words=("scout",))).plan
    assert h.nodes[0].type == T.retrieve
    wider = ExecutionPlan.model_validate({**h.model_dump(), "nodes": [
        {**n.model_dump(), "params": {**n.params, "top_k": 6}} if n.type == T.retrieve else n.model_dump()
        for n in h.nodes]})
    assert plan_signature(wider) != plan_signature(h)
