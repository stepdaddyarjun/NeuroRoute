"""Confidence evaluator: weighted heuristic signals, each listed with value and weight."""
from neuroroute.core.schemas import CONFIDENCE_LABEL, NodeResult, NodeStatus as S, NodeType as T
from neuroroute.evaluation.confidence import ConfidenceEvaluator, number_in_text
from neuroroute.execution.executor import ExecutionResult
from neuroroute.planning.planner import dry_run
from tests.conftest import FakeProbe

HANDBOOK = "How many paid vacation days do employees get under the leave policy?"


def plan_for(settings, prices, text):
    return dry_run(text, settings=settings, prices=prices, probe=FakeProbe()).plan


def execution(plan, answer, *, answer_node="n1", node_data=None, results=None, truncated=False):
    res = results or [NodeResult(node_id=answer_node, type=plan.node(answer_node).type, status=S.executed,
                                 truncated=truncated)]
    return ExecutionResult(plan_id=plan.plan_id, node_results=res, answer=answer,
                           answer_node=answer_node if answer else None, models_invoked=[],
                           node_data=node_data or {})


def sig(report, name):
    return next(s for s in report.signals if s.name == name)


def test_every_signal_is_listed_with_value_and_weight(settings, prices):
    plan = plan_for(settings, prices, "Hi there")
    r = ConfidenceEvaluator(settings.app.confidence).evaluate(plan, execution(plan, "Hello! How can I help?"), "Hi there")
    assert r.label == CONFIDENCE_LABEL == "heuristic confidence (not a calibrated probability)"
    names = [s.name for s in r.signals]
    assert names == ["output_validity", "hedging", "answer_overlap", "retrieval_relevance", "retrieval_parts",
                     "tool_success", "tool_result_in_answer", "verifier"]
    assert all(s.weight > 0 for s in r.signals)
    applied = [s for s in r.signals if s.applies]
    assert {s.name for s in applied} == {"output_validity", "hedging"}     # the rest don't apply to a greeting
    assert r.score == 1.0 and r.accepted and r.failed_signals == []


def test_weights_renormalise_over_applicable_signals(settings, prices):
    plan = plan_for(settings, prices, HANDBOOK)        # retrieve -> small (relevant) | medium (fallback)
    data = {"n1": {"relevance": 0.3, "relevant": False, "top_k": 3, "parts": []}}
    ex = execution(plan, "Employees get 25 paid vacation days per year under the leave policy.",
                   answer_node="n3", node_data=data,
                   results=[NodeResult(node_id="n1", type=T.retrieve, status=S.executed),
                            NodeResult(node_id="n3", type=T.llm_medium, status=S.executed)])
    r = ConfidenceEvaluator(settings.app.confidence).evaluate(plan, ex, HANDBOOK)
    applied = [s for s in r.signals if s.applies]
    expected = sum(s.weight * s.value for s in applied) / sum(s.weight for s in applied)
    assert abs(r.score - round(expected, 3)) < 1e-9
    assert sig(r, "retrieval_relevance").value == 0.5          # 0.3 / 0.6 (relevance_full)


def test_hedging_answer_is_blocking(settings, prices):
    plan = plan_for(settings, prices, "What is the capital of Australia?")
    r = ConfidenceEvaluator(settings.app.confidence).evaluate(
        plan, execution(plan, "I'm not sure, the context does not contain that."), "What is the capital of Australia?")
    assert sig(r, "hedging").passed is False and "hedging" in r.blocking_failures and not r.accepted


def test_truncated_answer_lowers_validity(settings, prices):
    plan = plan_for(settings, prices, "Hi there")
    r = ConfidenceEvaluator(settings.app.confidence).evaluate(plan, execution(plan, "Hello and", truncated=True),
                                                              "Hi there")
    assert sig(r, "output_validity").value == 0.3 and sig(r, "output_validity").passed is False


def test_no_answer_is_never_accepted(settings, prices):
    plan = plan_for(settings, prices, "Hi there")
    r = ConfidenceEvaluator(settings.app.confidence).evaluate(plan, execution(plan, None), "Hi there")
    assert r.score is None and not r.accepted and r.failed_signals == ["no_answer"]


def test_tool_result_must_appear_in_answer(settings, prices):
    text = "Please calculate 17 * 23 + 5"   # P9: without "Please" this is the bare-expression fast path
    plan = plan_for(settings, prices, text)       # n1 extract, n2 calculator, n3 phrase, n4 fallback
    results = [NodeResult(node_id="n2", type=T.calculator, status=S.executed, reason="17 * 23 + 5 = 396"),
               NodeResult(node_id="n3", type=T.llm_small, status=S.executed)]
    data = {"n2": {"expression": "17 * 23 + 5", "result": "396"}}
    ev = ConfidenceEvaluator(settings.app.confidence)
    good = ev.evaluate(plan, execution(plan, "The answer is 396.", answer_node="n3", node_data=data, results=results), text)
    bad = ev.evaluate(plan, execution(plan, "The answer is 400.", answer_node="n3", node_data=data, results=results), text)
    assert sig(good, "tool_success").value == 1.0 and sig(good, "tool_result_in_answer").passed and good.accepted
    assert sig(bad, "tool_result_in_answer").passed is False and "tool_result_in_answer" in bad.blocking_failures


def test_number_matching_allows_rounding():
    assert number_in_text("5636.359373", "about 5,636.36 euros")
    assert number_in_text("396", "It is 396.") and not number_in_text("396", "It is 39.6")
    assert number_in_text("6.5", "You get 6.50 in change")


def test_verifier_missing_blocks_high_risk(settings, prices):
    text = "An employee on medical leave was fired. Does Acme's policy and the law allow this, and what should HR do?"
    plan = plan_for(settings, prices, text)                   # retrieve -> strong -> verify
    assert plan.complexity.category.value == "high_risk"
    results = [NodeResult(node_id="n2", type=T.llm_strong, status=S.executed),
               NodeResult(node_id="n3", type=T.verify, status=S.executed)]
    ex = execution(plan, "HR must follow the dismissal policy and local law.", answer_node="n2", results=results,
                   node_data={"n3": {"verdict": None, "issues": [], "parse_error": "verifier reply was not valid JSON"}})
    r = ConfidenceEvaluator(settings.app.confidence).evaluate(plan, ex, text)
    v = sig(r, "verifier")
    # reliability session: a missing verdict now LOWERS confidence (scored like "unsure"), still never a pass
    assert v.applies is True and v.value == 0.5 and v.passed is None
    assert "MISSING" in v.detail and "never counted as a pass" in v.detail
    assert "verifier_missing" in r.blocking_failures and not r.accepted
