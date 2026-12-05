"""P3: vision node, test images, image guard, and planner/router wiring (all mock, offline)."""
import base64
import importlib.util
import json
from pathlib import Path

import pytest

from neuroroute.adapters.base import ImageNotAllowedError, contains_image
from neuroroute.adapters.mock import MockAdapter
from neuroroute.core.schemas import ExecutionPlan, ModelRole, NodeStatus as S, NodeType as T, RouteRequest
from neuroroute.execution.graph import NeuroRouter
from tests.test_executor import Recorder

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = base64.b64encode((ROOT / "data" / "images" / "receipt.png").read_bytes()).decode()


@pytest.fixture
def router(settings, tracer):
    def _make(recorder=None):
        return NeuroRouter(settings, trace_logger=tracer, adapter_factory=recorder or Recorder(capture=True))
    return _make


def statuses(trace):
    return {r.node_id: (r.type, r.status) for r in trace.node_results}


# ------------------------------------------------------------------ test images

def test_make_test_images_writes_images_and_answers(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("mti", ROOT / "scripts" / "make_test_images.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    monkeypatch.setattr(mod, "OUT", tmp_path)
    assert mod.main() == 0
    answers = json.loads((tmp_path / "answers.json").read_text(encoding="utf-8"))
    assert 6 <= len(answers) <= 8
    kinds = {a["kind"] for a in answers}
    assert {"chart", "receipt", "count", "text"} <= kinds
    for a in answers:
        assert (tmp_path / a["file"]).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert a["question"] and a["answer"] and a["accept"]
    receipt = next(a for a in answers if a["kind"] == "receipt")
    assert "14.40" in receipt["answer"]


# ------------------------------------------------------------------ vision path + image guard

def test_image_request_uses_vision_only(router):
    rec = Recorder(capture=True)
    t = router(rec).route(RouteRequest(text="What is the total amount on this receipt?", image_b64=RECEIPT))
    assert [n.type for n in t.initial_plan.nodes] == [T.vision]
    assert rec.roles == [ModelRole.vision]
    assert t.final_answer.startswith("[MOCK]") and t.has_image


def test_image_plus_document_question_sends_image_only_to_vision(router):
    rec = Recorder(capture=True)
    t = router(rec).route(RouteRequest(text="Does this receipt follow Kestrel's per diem for international trips?",
                                       image_b64=RECEIPT))
    assert [n.type for n in t.initial_plan.nodes] == [T.retrieve, T.vision]
    for role, msgs in zip(rec.roles, rec.messages):
        assert contains_image(msgs) == (role == ModelRole.vision)


def test_forged_plan_with_text_node_never_gets_the_image(settings, prices):
    """Even if a plan put a text model on an image request, the executor never attaches the image."""
    from neuroroute.analysis.analyzer import analyze
    from neuroroute.execution.executor import Executor
    from neuroroute.planning.budget import BudgetManager
    from tests.test_executor import chain_plan
    analysis = analyze("what is this?", RECEIPT, settings=settings.app.analyzer)
    plan: ExecutionPlan = chain_plan(1)
    rec = Recorder(capture=True)
    Executor(settings, prices, rec).run(plan, analysis, BudgetManager(plan.budget, prices))
    assert rec.roles == [ModelRole.small] and not contains_image(rec.messages[0])


@pytest.mark.parametrize("role", [r for r in ModelRole if r != ModelRole.vision])
def test_adapter_guard_rejects_images_for_text_roles(role):
    from neuroroute.adapters.base import build_messages
    with pytest.raises(ImageNotAllowedError):
        MockAdapter(role, "m").complete(build_messages("x", image_data_url="data:image/png;base64," + RECEIPT))


def test_vision_node_without_image_fails_cleanly(settings, prices):
    from neuroroute.analysis.analyzer import analyze
    from neuroroute.execution.executor import Executor
    from neuroroute.planning.budget import BudgetManager
    from tests.test_executor import chain_plan
    plan = chain_plan(1)
    plan.nodes[0].type = T.vision
    res = Executor(settings, prices, Recorder()).run(plan, analyze("no image here", settings=settings.app.analyzer),
                                                      BudgetManager(plan.budget, prices))
    assert res.node_results[0].status == S.failed and "no image" in res.node_results[0].error
    assert res.answer is None


# ------------------------------------------------------------------ planner wiring with the real BM25 probe

def test_handbook_question_takes_retrieval_path_with_citations(router):
    rec = Recorder(capture=True)
    t = router(rec).route(RouteRequest(text="How many paid vacation days do Kestrel employees get per year?"))
    st = statuses(t)
    assert st["n1"] == (T.retrieve, S.executed) and st["n2"] == (T.llm_small, S.executed)
    assert st["n3"] == (T.llm_medium, S.skipped)
    system = rec.messages[0][0]["content"]
    assert "[02_leave_and_travel_policy:" in system and "25 paid vacation days" in system
    assert t.complexity.needs_retrieval and t.complexity.retrieval_probe >= 0.35


def test_general_question_skips_retrieval(router):
    t = router().route(RouteRequest(text="What is the capital of France?"))
    assert [n.type for n in t.initial_plan.nodes] == [T.llm_small]


def test_math_takes_calculator_path(router):
    rec = Recorder(capture=True)
    # P9: "Calculate 17 * 23 + 5" alone is now the bare-expression fast path; "Please" keeps the extraction path
    t = router(rec).route(RouteRequest(text="Please calculate 17 * 23 + 5"))
    st = statuses(t)
    assert st["n1"] == (T.llm_small, S.executed) and st["n2"] == (T.calculator, S.executed)
    assert st["n3"] == (T.llm_small, S.executed) and st["n4"][1] == S.skipped
    calc = next(r for r in t.node_results if r.type == T.calculator)
    assert calc.output_summary == "396" and "17 * 23 + 5 = 396" in calc.reason
    assert "396" in rec.messages[1][0]["content"]                    # tool result reaches the phrasing model
    assert T.retrieve not in [n.type for n in t.initial_plan.nodes]


def test_calculator_failure_falls_back_without_invented_result(router):
    """Mock can't extract an expression from a pure word problem -> calculator fails -> fallback model answers."""
    t = router().route(RouteRequest(text="If I buy 3 notebooks at 4.50 each and pay with 20, how much change do I get?"))
    st = statuses(t)
    assert st["n2"] == (T.calculator, S.failed) and st["n3"][1] == S.skipped and st["n4"][1] == S.executed
    calc = next(r for r in t.node_results if r.type == T.calculator)
    assert calc.error and "calculator:" in calc.error


def test_math_with_document_numbers_retrieves_first(router):
    rec = Recorder(capture=True)
    t = router(rec).route(RouteRequest(text="How much do 3 KR-7 arms cost at list price in total?"))
    types = [n.type for n in t.initial_plan.nodes]
    assert types[:3] == [T.retrieve, T.llm_small, T.calculator]
    assert t.initial_plan.node("n2").params["use_context_from"] == "n1"
    assert "EUR 18,900" in rec.messages[0][0]["content"]          # extraction step sees the price


def test_retrieval_decision_always_matches_the_graph(settings, prices):
    """The 'retrieval' routing decision must agree with whether the graph has a retrieve node."""
    from neuroroute.components.retrieval import Retriever
    from neuroroute.planning.demo_samples import samples
    from neuroroute.planning.planner import dry_run
    probe = Retriever.from_dir(settings.app.retrieval)
    extra = ["How much do 3 KR-7 arms cost at list price in total?", "Calculate 17 * 23 + 5",
             "What is the Scout battery runtime?", "Does this receipt follow Kestrel's per diem rules?"]
    items = [(s.text, s.image_b64) for s in samples()] + [(t, None) for t in extra] + [(extra[3], RECEIPT)]
    for text, image in items:
        plan = dry_run(text, image, settings=settings, prices=prices, probe=probe).plan
        decided = next(d for d in plan.routing_decisions if d.decision == "retrieval").choice == "retrieve"
        has_node = any(n.type == T.retrieve for n in plan.nodes)
        assert decided == has_node, (text, decided, has_node)
