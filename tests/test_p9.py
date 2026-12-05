"""P9: frozen held-out set, pathway repair (drop context), fast paths (bare arithmetic), generative_task feature."""
import hashlib
from collections import Counter
from pathlib import Path

import pytest

from neuroroute.analysis.analyzer import analyze
from neuroroute.analysis.estimator import estimate
from neuroroute.benchmark.dataset import DETERMINISTIC, load_cases
from neuroroute.components.calculator import bare_expression
from neuroroute.core.schemas import (ComplexityCategory as C, ConfidenceReport, ExecutionPlan, LLMTask, ModelRole,
                                     NodeStatus as S, NodeType as T, PlanNode, RouteRequest, TerminationReason as TR)
from neuroroute.evaluation.confidence import ConfidenceEvaluator
from neuroroute.evaluation.escalation import EscalationController
from neuroroute.execution import prompts
from neuroroute.execution.executor import ExecutionResult
from neuroroute.execution.graph import NeuroRouter
from neuroroute.planning.budget import BudgetManager
from neuroroute.planning.planner import Planner, dry_run
from tests.conftest import FakeProbe
from tests.test_escalation import Scripted

ROOT = Path(__file__).resolve().parents[1]
HELDOUT = ROOT / "data" / "eval" / "heldout.jsonl"
CASES = ROOT / "data" / "eval" / "cases.jsonl"
# Committed in "P9: freeze held-out set". Hash of the file with LF line endings (git's stored form), so a
# Windows checkout with CRLF gives the same value.
HELDOUT_SHA256 = "8284452a962bb1741b6ef41e4e4300b4ed32e3c18cae7a55d1c846fd6c8d96e6"

# General questions (NOT from cases.jsonl or heldout.jsonl) with measured BM25 relevance against data/docs:
LOW_REL = "When was the first industrial robot installed?"      # 0.46: passes the 0.35 gate, < 0.6 "full"
HIGH_REL = "What is a hybrid car?"                              # 0.72: >= 0.6
CONTEXT_MISS = "The provided context does not contain information about that."


@pytest.fixture
def router(settings, tracer):
    def make(factory=None):
        return NeuroRouter(settings, trace_logger=tracer, **({"adapter_factory": factory} if factory else {}))
    return make


# ---------------------------------------------------------------- 1. frozen held-out set

def test_heldout_file_is_frozen():
    data = HELDOUT.read_bytes().replace(b"\r\n", b"\n")
    assert hashlib.sha256(data).hexdigest() == HELDOUT_SHA256, "data/eval/heldout.jsonl changed: it is frozen"


def test_heldout_has_20_new_deterministic_cases_in_the_required_mix():
    held, dev = load_cases(HELDOUT), load_cases(CASES)
    assert len(held) == 20
    assert Counter(c.category.value for c in held) == {"simple": 3, "factual": 4, "retrieval": 4, "math": 4,
                                                      "vision": 2, "complex": 3}
    assert all(c.grader in DETERMINISTIC for c in held)
    assert not {c.id for c in held} & {c.id for c in dev}
    assert not {c.input.lower() for c in held} & {c.input.lower() for c in dev}
    docs = " ".join(p.read_text(encoding="utf-8") for p in (ROOT / "data" / "docs").glob("0*.md")).replace(",", "")
    for c in held:
        if c.category.value == "retrieval":
            assert f"{c.expected:g}" in docs, c.id
    bare = [c for c in held if c.category.value == "math" and bare_expression(c.input)]
    assert len(bare) == 2                                    # 2 bare expressions, 2 word problems


# ---------------------------------------------------------------- 2. pathway repair

def _retrieval_plan(settings, prices, text, relevance, answer, failed=("hedging",)):
    plan = dry_run(text, settings=settings, prices=prices, probe=FakeProbe(words=("robot", "hybrid"))).plan
    rid = next(n.id for n in plan.nodes if n.type == T.retrieve)
    ans = next(n.id for n in plan.nodes if n.type == T.llm_small)
    ex = ExecutionResult(plan_id=plan.plan_id, node_results=[], answer=answer, answer_node=ans, models_invoked=[],
                         node_data={rid: {"relevance": relevance, "relevant": relevance >= 0.35, "top_k": 3}})
    report = ConfidenceReport(plan_id=plan.plan_id, score=0.5, threshold=0.6, accepted=False, signals=[],
                              failed_signals=list(failed), blocking_failures=list(failed), reason="test")
    ctl = EscalationController(settings, Planner(settings, prices))
    return plan, ctl.decide(plan, ex, report, BudgetManager(plan.budget, prices), 0)


def test_low_relevance_context_miss_drops_context_at_same_tier(settings, prices):
    plan, d = _retrieval_plan(settings, prices, LOW_REL, 0.46, CONTEXT_MISS)
    assert [n.type for n in plan.nodes][0] == T.retrieve
    new = d.amended_plan
    assert [n.type for n in new.nodes] == [T.llm_small]                  # no retrieve, same tier (no bump)
    assert new.node(new.answer_node).params["task"] == LLMTask.answer_general
    assert not new.nodes[0].depends_on and "use_context_from" not in new.nodes[0].params
    assert d.record.fixes and d.record.fixes[0].startswith("drop context: answer from general knowledge")
    repair = next(r for r in new.routing_decisions if r.decision == "pathway_repair")
    assert "0.46 < retrieval_relevance_full 0.6" in repair.reason and "context does not contain" in repair.reason
    assert new.amends_plan_id == plan.plan_id and plan.nodes[0].type == T.retrieve   # original kept


def test_high_relevance_context_miss_keeps_widen_and_tier_up(settings, prices):
    _, d = _retrieval_plan(settings, prices, HIGH_REL, 0.72, CONTEXT_MISS)
    new = d.amended_plan
    assert [n.type for n in new.nodes] == [T.retrieve, T.llm_medium]
    assert new.nodes[0].params["top_k"] == 6
    assert not any(r.decision == "pathway_repair" for r in new.routing_decisions)
    assert not any("drop context" in f for f in d.record.fixes)


def test_drop_context_needs_a_context_hedge_and_no_missed_part(settings, prices):
    # hedge that does not blame the context -> normal fixes
    _, d = _retrieval_plan(settings, prices, LOW_REL, 0.46, "I don't know.")
    assert T.retrieve in [n.type for n in d.amended_plan.nodes]
    # retrieval_parts failed -> the documents DO hold the missed part: widen, never drop
    _, d = _retrieval_plan(settings, prices, LOW_REL, 0.46, CONTEXT_MISS, failed=("hedging", "retrieval_parts"))
    assert T.retrieve in [n.type for n in d.amended_plan.nodes]


def test_drop_context_end_to_end(router):
    f = Scripted(small=[CONTEXT_MISS, "The first industrial robot, Unimate, was installed in 1961."])
    t = router(f).route(RouteRequest(text=LOW_REL))
    rel = next(r for r in t.node_results if r.type == T.retrieve)       # first attempt's retrieve
    assert [n.type for n in t.initial_plan.nodes][0] == T.retrieve and "relevance 0.46" in rel.reason
    assert f.roles == [ModelRole.small, ModelRole.small]                # same tier, 1 extra call
    assert [n.type for n in t.amended_plan.nodes] == [T.llm_small]
    assert t.final_answer.endswith("1961.") and t.termination_reason == TR.confidence_met
    second = f.messages[-1][0]["content"]
    assert second == prompts.GENERAL_KNOWLEDGE_SYSTEM and "CONTEXT" not in second   # no documents sent


def test_high_relevance_end_to_end_still_widens_and_tiers_up(router):
    f = Scripted(small=[CONTEXT_MISS], medium=["A hybrid car combines a petrol engine with an electric motor."])
    t = router(f).route(RouteRequest(text=HIGH_REL))
    assert f.roles == [ModelRole.small, ModelRole.medium]
    assert [n.type for n in t.amended_plan.nodes][:2] == [T.retrieve, T.llm_medium]
    assert "widen retrieval" in t.escalations[0].action


def test_new_hedge_phrases_and_context_miss_classification(settings, prices):
    plan = dry_run(LOW_REL, settings=settings, prices=prices, probe=FakeProbe(words=("robot",))).plan
    ev = ConfidenceEvaluator(settings.app.confidence)

    def hedged(text):
        ex = ExecutionResult(plan_id=plan.plan_id, node_results=[], answer=text, answer_node="n2", models_invoked=[])
        return next(s for s in ev.evaluate(plan, ex, LOW_REL).signals if s.name == "hedging").passed is False

    assert hedged("The documents do not mention the first industrial robot.")
    assert hedged("That is not mentioned in the context.")
    assert not hedged("Based on the provided context, it was installed in 1961.")   # classification-only phrase
    assert "the provided context" in settings.app.confidence.context_miss_phrases


def test_answer_with_context_prompt_allows_general_knowledge_but_not_for_kestrel_facts():
    p = prompts.ANSWER_WITH_CONTEXT_SYSTEM
    assert "different topic" in p and "general knowledge" in p and "did not cover" in p
    assert "Kestrel Robotics" in p and "ONLY the context" in p and "{context}" in p
    assert "Kestrel" in prompts.GENERAL_KNOWLEDGE_SYSTEM and "do not guess" in prompts.GENERAL_KNOWLEDGE_SYSTEM


# ---------------------------------------------------------------- 3. fast paths

@pytest.mark.parametrize("text, expr", [
    ("(1250*1.08)-300", "(1250*1.08)-300"),
    ("What is 4500 / 12 + 7.5?", "4500 / 12 + 7.5"),
    ("calculate 2 ** 10 - 24 =", "2 ** 10 - 24"),
    ("2+2=?", "2+2"),
    ("What is sqrt(144) + max(3, 7)?", "sqrt(144) + max(3, 7)"),
    ("10 / 0", "10 / 0"),
])
def test_bare_expressions_are_detected(text, expr):
    assert bare_expression(text) == expr


@pytest.mark.parametrize("text", [
    "A warehouse has 14 shelves with 36 boxes each; 89 are shipped. How many are left?",   # word problem
    "What is 17% of 2,340?",                    # words + percent sign + thousands comma
    "Please calculate 17 * 23 + 5",             # extra word
    "What is 5000 * (1 + 0.04/12) ** 36? Round to cents.",
    "How much is 3 + 4?",                       # only "what is" / "calculate" are stripped
    "1,200 * 3", "5 x 3", "2^10",               # thousands comma, "x", "^"
    "42", "-5", "(7)",                          # a number alone is not a computation
    "What is (2 + 3", "What is the capital of France?", "", "pi * 2",
])
def test_inputs_that_must_not_take_the_fast_path(text, settings, prices):
    assert bare_expression(text) is None
    if text.strip():
        plan = dry_run(text, settings=settings, prices=prices).plan
        assert not any(d.decision == "fast_path" for d in plan.routing_decisions)
        assert not any(n.type == T.calculator and n.params.get("expression") for n in plan.nodes)


def test_bare_plan_skips_extraction_and_phrasing(settings, prices):
    plan = dry_run("(1250*1.08)-300", settings=settings, prices=prices).plan
    calc, fallback = plan.nodes
    assert calc.type == T.calculator and calc.params == {"expression": "(1250*1.08)-300", "answer_template": True}
    assert plan.answer_node == calc.id and fallback.condition.value == "if_tool_failed"
    assert not any(n.params.get("task") in (LLMTask.extract_expression, LLMTask.phrase_tool_result)
                   for n in plan.nodes)
    assert plan.estimate.model_calls == 0
    fast = [d for d in plan.routing_decisions if d.decision == "fast_path"]
    assert [d.choice for d in fast] == ["skip extract_expression", "template answer"]
    assert "saves the LLM extraction call" in fast[0].reason and "<expression> = <result>" in fast[1].reason


def test_word_problem_keeps_extraction_and_llm_phrasing(settings, prices):
    plan = dry_run("If I buy 3 notebooks at 4.50 each, what do I pay in total?", settings=settings,
                   prices=prices).plan
    tasks = [n.params.get("task") for n in plan.nodes]
    assert LLMTask.extract_expression in tasks and LLMTask.phrase_tool_result in tasks
    assert not any(d.decision == "fast_path" for d in plan.routing_decisions)


def test_bare_expression_end_to_end_makes_no_model_call(router):
    f = Scripted()
    t = router(f).route(RouteRequest(text="What is 4500 / 12 + 7.5?"))
    assert f.roles == []                                              # 0 model calls
    assert t.final_answer == "4500 / 12 + 7.5 = 382.5"
    assert t.termination_reason == TR.confidence_met and not t.low_confidence and t.escalation_count == 0


def test_bare_expression_calculator_failure_uses_fallback_and_does_not_escalate(router):
    f = Scripted(medium=["Division by zero is undefined."])
    t = router(f).route(RouteRequest(text="10 / 0"))
    calc = next(r for r in t.node_results if r.type == T.calculator)
    assert calc.status == S.failed and "division by zero" in (calc.error or "")
    assert f.roles == [ModelRole.medium]                              # fallback only, no extraction retry
    assert t.final_answer.endswith("Division by zero is undefined.")
    assert t.termination_reason == TR.no_fix_available and t.escalation_count == 0
    assert "deterministic" in t.escalations[0].reason


def test_calculator_params_need_exactly_one_source():
    for params in ({}, {"expression": "1+1", "expression_from": "n1"}, {"expression_from": "n1",
                                                                       "answer_template": True}):
        with pytest.raises(Exception):
            PlanNode(id="n2", type=T.calculator, params=params)
    assert PlanNode(id="n1", type=T.calculator, params={"expression": "1+1"}).params == {"expression": "1+1"}


# ---------------------------------------------------------------- 4. generative_task feature

def _est(settings, text):
    return estimate(analyze(text, settings=settings.app.analyzer), settings.app.estimator)


@pytest.mark.parametrize("text", ["Give me a checklist for moving house.", "List the steps to reset a router.",
                                  "Draft a plan for the product launch.", "Write an email to my landlord.",
                                  "Can you put together a to-do list for a trip?"])
def test_generative_requests_are_at_least_simple(text, settings):
    e = _est(settings, text)
    assert e.category != C.trivial
    feat = next(f for f in e.features if f.name == "generative_task")
    assert feat.weight == settings.app.estimator.weights["generative_task"]
    assert any(r.startswith("generative task") for r in e.reasons)


@pytest.mark.parametrize("text", ["Hi there", "What is the capital of France?", "List the planets.",
                                  "Is there a plan B?", "How do I write well?"])
def test_non_generative_requests_do_not_fire_the_feature(text, settings):
    assert not any(f.name == "generative_task" for f in _est(settings, text).features)


def test_generative_floor_holds_even_with_a_zero_weight(settings):
    weights = {**settings.app.estimator.weights, "generative_task": 0.0}
    cfg = settings.app.estimator.model_copy(update={"weights": weights})
    e = estimate(analyze("Write an email to my landlord.", settings=settings.app.analyzer), cfg)
    assert e.category == C.simple and "generative task: raised from trivial to simple (floor)" in e.reasons
