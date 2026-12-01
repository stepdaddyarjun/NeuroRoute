import base64
import io

import pytest
from PIL import Image

import neuroroute.adapters.factory as factory
from neuroroute.core.config import ConfigError
from neuroroute.core.schemas import ComplexityCategory as C, Condition, LLMTask, NodeType as T
from neuroroute.planning.planner import dry_run
from tests.conftest import FakeProbe

GREETING = "Hi there! How are you?"
HANDBOOK = "Explain who is eligible for Acme's parental leave and how long it lasts."
HIGH_RISK = "An employee on medical leave was fired. Does Acme's policy and the law allow this, and what should HR do?"
MATH = "If I buy 3 notebooks at 4.50 each and pay with 20, how much change do I get?"


def png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "red").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def plan(settings, prices):
    def _plan(text, image=None, **kw):
        return dry_run(text, image, settings=settings, prices=prices, probe=FakeProbe(), **kw).plan
    return _plan


def types(p):
    return [node.type for node in p.nodes]


def edges(p):
    return {(d, node.id) for node in p.nodes for d in node.depends_on}


@pytest.fixture(autouse=True)
def no_model_calls(monkeypatch):
    """Planning must never create a model adapter."""
    def boom(*a, **k):
        raise AssertionError("planner tried to create a model adapter")
    monkeypatch.setattr(factory, "create_adapter", boom)


# ------------------------------------------------------------------ brief tiers

def test_greeting_single_small_node(plan):
    p = plan(GREETING)
    assert types(p) == [T.llm_small] and not p.verification_required
    assert p.complexity.category == C.trivial


def test_handbook_is_rag_plus_medium(plan):
    p = plan(HANDBOOK)
    assert p.complexity.category == C.moderate
    assert types(p) == [T.retrieve, T.llm_medium, T.llm_strong]
    assert p.node("n2").condition == Condition.if_retrieval_relevant
    assert p.node("n2").params["use_context_from"] == "n1"
    assert p.node("n3").condition == Condition.if_retrieval_not_relevant
    assert p.answer_node == "n2"


def test_high_risk_strong_plus_verifier(plan):
    p = plan(HIGH_RISK)
    assert p.complexity.category == C.high_risk
    assert types(p) == [T.retrieve, T.llm_strong, T.verify]
    assert p.verification_required and p.confidence_threshold == 0.7
    assert p.node("n3").params["evidence_from"] == "n1"


def test_three_examples_have_different_graphs(plan):
    plans = [plan(GREETING), plan(HANDBOOK), plan(HIGH_RISK)]
    shapes = {(tuple(types(p)), frozenset(edges(p))) for p in plans}
    assert len(shapes) == 3


def test_every_decision_has_a_reason(plan):
    p = plan(HIGH_RISK)
    kinds = {d.decision for d in p.routing_decisions}
    assert {"model", "retrieval", "tool", "verification", "budget"} <= kinds
    assert all(d.reason for d in p.routing_decisions)


# ------------------------------------------------------------------ other shapes

def test_math_plan_uses_calculator_with_fallback(plan):
    p = plan(MATH)
    assert types(p) == [T.llm_small, T.calculator, T.llm_small, T.llm_medium]
    assert p.node("n1").params["task"] == LLMTask.extract_expression
    assert p.node("n2").params["expression_from"] == "n1"
    assert p.node("n3").condition == Condition.if_tool_succeeded
    assert p.node("n4").condition == Condition.if_tool_failed
    assert p.answer_node == "n3"
    assert p.estimate.model_calls == 2  # fallback branch not on the primary path


def test_image_goes_only_to_vision(plan):
    p = plan("What colour is this square?", png_b64())
    assert types(p) == [T.vision]
    text_models = {T.llm_small, T.llm_medium, T.llm_strong, T.verify}
    assert not any(t in text_models for t in types(p))


def test_no_retrieval_for_general_question(plan):
    p = plan("What is the capital of France?")
    assert T.retrieve not in types(p)
    assert next(d for d in p.routing_decisions if d.decision == "retrieval").choice == "skip"


def test_complex_gets_optional_verifier(plan):
    p = plan("Compare and analyze, step by step, the trade-offs between microservices and monoliths? "
             "And why do teams migrate? And when should they not?")
    assert p.complexity.category == C.complex
    assert types(p) == [T.llm_strong, T.verify]


# ------------------------------------------------------------------ budget + overrides

COMPLEX_Q = ("Compare and analyze, step by step, the trade-offs between microservices and monoliths? "
             "And why do teams migrate? And when should they not?")


def test_tight_preset_keeps_verifier_when_affordable(plan):
    p = plan(COMPLEX_Q, budget_preset="tight")
    assert types(p) == [T.llm_strong, T.verify]
    assert p.estimate.cost_usd <= p.budget.max_cost_usd
    assert p.overrides == {"budget_preset": "tight"}


def test_tiny_budget_drops_verifier_then_steps_down(settings, prices):
    budgets = dict(settings.app.budgets)
    budgets["tiny"] = budgets["tight"].model_copy(update={"max_cost_usd": 0.0003})
    s = settings.model_copy(update={"app": settings.app.model_copy(update={"budgets": budgets})})
    p = dry_run(COMPLEX_Q, settings=s, prices=prices, budget_preset="tiny").plan
    assert T.verify not in types(p)
    assert types(p) == [T.llm_small]   # strong (~$0.00039) and medium (~$0.00035) did not fit either
    assert p.estimate.cost_usd <= p.budget.max_cost_usd
    reasons = {d.decision: d.reason for d in p.routing_decisions}
    assert "dropped" in reasons["verification"]
    assert "stepped llm_strong -> llm_medium" in reasons["model"]


def test_high_risk_never_loses_verifier_on_tight_budget(plan):
    p = plan(HIGH_RISK, budget_preset="tight")
    assert T.verify in types(p) and T.llm_strong in types(p)


def test_threshold_override_recorded(plan):
    p = plan(GREETING, confidence_threshold=0.9)
    assert p.confidence_threshold == 0.9 and p.overrides == {"confidence_threshold": 0.9}
    with pytest.raises(ValueError):
        plan(GREETING, confidence_threshold=1.5)


def test_unknown_preset_rejected(plan):
    with pytest.raises(ConfigError):
        plan(GREETING, budget_preset="infinite")


def test_dry_run_reports_zero_calls(settings, prices):
    r = dry_run(GREETING, settings=settings, prices=prices)
    assert r.model_calls_made == 0 and r.plan.request_id.startswith("req_")


# ------------------------------------------------------------------ P1 prompt item 9: 8 inputs -> >= 4 graphs

def test_eight_samples_give_at_least_four_graphs(settings, prices):
    from neuroroute.planning.demo_samples import samples
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "plan_demo", Path(__file__).resolve().parents[1] / "scripts" / "plan_demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)

    items = samples()
    assert len(items) == 8
    sigs = {demo.graph_signature(dry_run(s.text, s.image_b64, settings=settings, prices=prices).plan) for s in items}
    assert len(sigs) >= 4, sigs


def test_validate_plan_accepts_good_and_rejects_bad(plan):
    from neuroroute.planning.planner import PlanValidationError, validate_plan
    good = plan(HIGH_RISK)
    assert validate_plan(good.model_dump()).plan_id == good.plan_id

    bad_type = good.model_dump()
    bad_type["nodes"][0]["type"] = "shell"
    cycle = good.model_dump()
    cycle["nodes"][0]["depends_on"] = ["n3"]
    missing = good.model_dump()
    missing["nodes"][1]["depends_on"] = ["n99"]
    for bad, needle in [(bad_type, "nodes.0.type"), (cycle, "cycle"), (missing, "missing")]:
        with pytest.raises(PlanValidationError) as info:
            validate_plan(bad)
        assert any(needle in p for p in info.value.problems), info.value.problems


def test_plan_demo_script_runs(capsys):
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location(
        "plan_demo", Path(__file__).resolve().parents[1] / "scripts" / "plan_demo.py")
    demo = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(demo)
    assert demo.main([]) == 0
    out = capsys.readouterr().out
    assert "different graphs for 8 requests" in out and "DRY RUN" in out
