"""P12: dashboard memory touches (LEARNED tag, terminal memory line, 'Why did it start here?', use-memory toggle,
Traces memory column) and the per-split accuracy-vs-cost charts. Mock mode, no network."""
from __future__ import annotations

import copy

import pytest

from dashboard import viewmodel as vm
from dashboard.components.flow import build_pathway
from tests.dashboard_fixtures import mock_responses


def _with_memory(res: dict, *, changed: bool, action: str = "step_down", rule: str = "llm_medium",
                 support: tuple[str, ...] = ("req_a", "req_b"), n_neigh: int = 2) -> dict:
    """A mock route response whose first plan carries a routing-memory record (the shape the planner writes).
    For changed=True the plan's answer node is the tier memory picked."""
    r = copy.deepcopy(res)
    plan = r["plan"]
    ans = next(n for n in plan["nodes"] if n["id"] == plan["answer_node"])
    neighbours = [{"memory_id": f"req_{i}", "similarity": 0.8, "first_tier": ans["type"], "first_accepted": True,
                   "first_confidence": 0.95, "escalated": False, "escalation_kind": None,
                   "final_tier": ans["type"], "final_accepted": True} for i in range(n_neigh)]
    plan["memory"] = {"store": "mock", "action": action if changed else "none", "rule_tier": rule,
                      "memory_tier": ans["type"] if changed else None, "planned_tier": ans["type"],
                      "changed_plan": changed, "neighbours": neighbours,
                      "support_ids": list(support) if changed else [],
                      "reason": "learned: test reason" if changed else "consulted memory: test; no change"}
    return r


@pytest.fixture(scope="module")
def data():
    return mock_responses()


# ---------------------------------------------------------------- memory_view / LEARNED node

def test_memory_view_none_when_not_consulted(data):
    r = copy.deepcopy(data["routes"]["greeting"])
    r["plan"]["memory"] = None
    assert vm.memory_view(r) is None
    assert vm.learned_node_ids(r["plan"]) == set()


def test_memory_view_changed_plan_line_and_learned_node(data):
    r = _with_memory(data["routes"]["moderate"], changed=True)
    mv = vm.memory_view(r)
    ans_type = next(n["type"] for n in r["plan"]["nodes"] if n["id"] == r["plan"]["answer_node"])
    assert mv["changed"] and mv["line"] == f"2 similar requests -> start at {ans_type}"
    assert vm.learned_node_ids(r["plan"]) == {r["plan"]["answer_node"]}
    lay = vm.layout_graph(r)
    learned = [n for n in lay["nodes"] if n.get("learned")]
    assert [n["node_id"] for n in learned] == [r["plan"]["answer_node"]]
    html, _ = build_pathway(r, {})
    assert "★ LEARNED" in html


def test_no_learned_tag_when_memory_did_not_change_the_plan(data):
    r = _with_memory(data["routes"]["moderate"], changed=False)
    assert vm.learned_node_ids(r["plan"]) == set()
    assert not any(n.get("learned") for n in vm.layout_graph(r)["nodes"])
    assert "★ LEARNED" not in build_pathway(r, {})[0]
    assert vm.memory_view(r)["line"] == "2 similar requests · not enough evidence · no change"


def test_learned_tag_only_in_the_first_plan_lane(data):
    r = _with_memory(data["routes"]["handbook (2 docs)"], changed=True, rule="llm_medium")
    assert r.get("amended_plan")                     # the mock handbook request escalates
    lanes = {n["lane"] for n in vm.layout_graph(r)["nodes"] if n.get("learned")}
    assert lanes == {0}


# ---------------------------------------------------------------- terminal replay

def test_replay_has_a_memory_line_after_plan(data):
    r = _with_memory(data["routes"]["moderate"], changed=True)
    steps = vm.build_replay(r, vm.layout_graph(r))["steps"]
    names = [s["line"]["name"] for s in steps]
    assert names.index("memory") == names.index("plan") + 1
    line = steps[names.index("memory")]["line"]
    assert "2 similar requests -> start at" in line["text"] and "LEARNED" in line["text"]


def test_replay_has_no_memory_line_when_memory_off(data):
    r = copy.deepcopy(data["routes"]["moderate"])
    r["plan"]["memory"] = None
    steps = vm.build_replay(r, vm.layout_graph(r))["steps"]
    assert "memory" not in [s["line"]["name"] for s in steps]


# ---------------------------------------------------------------- why this path

def test_why_did_it_start_here_learned(data):
    r = _with_memory(data["routes"]["moderate"], changed=True)
    cards = vm.why_cards(r, {})
    model = cards[0]
    assert model["kicker"].endswith("LEARNED")
    item = next(i for i in model["items"] if i["title"] == "Why did it start here?")
    assert item["text"].startswith("LEARNED.") and "req_a, req_b" in item["text"]
    assert item["rule"] == "learned: test reason"


@pytest.mark.parametrize("memory, expected", [
    (None, "switched off"),
    ("nochange0", "no similar past request"),
    ("nochange2", "not enough agreeing evidence"),
])
def test_why_did_it_start_here_without_change(data, memory, expected):
    if memory is None:
        r = copy.deepcopy(data["routes"]["moderate"])
        r["plan"]["memory"] = None
    else:
        r = _with_memory(data["routes"]["moderate"], changed=False, n_neigh=int(memory[-1]))
    q = next(q for q in vm.why_questions(r, {}) if q["q"] == "Why did it start here?")
    assert expected in q["a"]


def test_baseline_has_no_start_question(data):
    q = [q["q"] for q in vm.why_questions(vm.normalize(data["baseline"]), {})]
    assert "Why did it start here?" not in q


# ---------------------------------------------------------------- traces view

def test_trace_rows_show_memory_decision(data):
    t = copy.deepcopy(data["traces"][0])
    t["initial_plan"] = _with_memory({"plan": t["initial_plan"]}, changed=True)["plan"]
    row = vm.trace_rows([t])[0]
    assert row["learned"] and row["memory"].startswith("step-down → ")
    t["initial_plan"]["memory"] = None
    t["mode"] = "adaptive"
    assert vm.trace_rows([t])[0]["memory"] == "off"


# ---------------------------------------------------------------- settings toggle (AppTest)

def test_use_memory_toggle_default_on_and_sent(monkeypatch, data):
    from tests.test_dashboard_app import FakeClient, _app
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    assert at.toggle(key="use_memory").value is True
    at.button(key="chip_0").click().run()
    at.button(key="go_route").click().run()
    assert fake.route_calls[-1]["use_memory"] is True
    at.toggle(key="use_memory").set_value(False).run()
    at.button(key="go_route").click().run()
    assert not at.exception
    assert fake.route_calls[-1]["use_memory"] is False


def test_compare_never_sends_use_memory_to_the_baseline(monkeypatch, data):
    from tests.test_dashboard_app import FakeClient, _app
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    at.button(key="chip_2").click().run()
    at.button(key="go_compare").click().run()
    assert "use_memory" not in fake.baseline_calls[0][0]


# ---------------------------------------------------------------- memory: an empty answer is a real outcome

class _EmptySmall:
    """Adapter factory: the SMALL model's call succeeds but returns no text (real case: gpt-oss-20b spent 510 of
    512 output tokens on hidden reasoning). Other roles answer normally (mock)."""

    def __call__(self, role, settings):
        from neuroroute.adapters.mock import MockAdapter
        from neuroroute.core.schemas import ModelRole
        adapter = MockAdapter(role, settings.model_for(role))
        if role == ModelRole.small:
            original = adapter.complete
            adapter.complete = lambda messages, **kw: original(messages, **kw).model_copy(update={"text": ""})
        return adapter


def test_empty_answer_is_remembered_as_a_tier_only_escalation(tmp_path):
    from neuroroute.core.config import load_settings
    from neuroroute.core.schemas import EMPTY_ANSWER_ERROR, RouteRequest
    from neuroroute.execution.graph import NeuroRouter
    from neuroroute.learning.memory import RoutingMemory
    from neuroroute.observability.tracing import TraceLogger
    from tests.conftest import env
    settings = load_settings(env())
    m = RoutingMemory(tmp_path / "m.jsonl", mock=True, cfg=settings.app.memory)
    router = NeuroRouter(settings, trace_logger=TraceLogger(tmp_path / "t"), adapter_factory=_EmptySmall(), memory=m)
    t = router.route(RouteRequest(text="Who was the 14th Prime Minister of New Zealand?"))
    assert t.node_results[0].error == EMPTY_ANSWER_ERROR and t.escalation_count == 1
    (r,) = m.records()
    assert r.first_tier == "llm_small" and r.escalated and r.escalation_kind == "tier_only"
    assert r.final_tier == "llm_medium" and r.final_accepted and r.first_accepted is False


def test_provider_error_is_still_not_remembered(tmp_path):
    """The P10 rule stays for real provider failures (HTTP 500 here): they say nothing about the tier."""
    from neuroroute.core.config import load_settings
    from neuroroute.core.schemas import ModelRole, RouteRequest
    from neuroroute.execution.graph import NeuroRouter
    from neuroroute.learning.memory import RoutingMemory, not_recordable
    from neuroroute.observability.tracing import TraceLogger
    from tests.conftest import env
    from tests.test_executor import Recorder
    settings = load_settings(env())
    m = RoutingMemory(tmp_path / "m.jsonl", mock=True, cfg=settings.app.memory)
    t = NeuroRouter(settings, trace_logger=TraceLogger(tmp_path / "t"), adapter_factory=Recorder(fail={ModelRole.small}),
                    memory=m).route(RouteRequest(text="Who was the 14th Prime Minister of New Zealand?"))
    assert t.escalation_count == 1 and "a model call failed" in (not_recordable(t) or "")
    assert not m.path.exists()


# ---------------------------------------------------------------- per-split charts

def test_split_charts_and_shared_labels_only_for_equal_accuracy(tmp_path, monkeypatch):
    from neuroroute.benchmark import charts

    def m(acc, cost):
        return {"accuracy": acc, "avg_estimated_cost_usd": cost}
    s = {"metrics": {"adaptive": m(0.9545, 0.000401), "baseline_medium": m(0.9318, 0.000402)},
         "paired_cases": 44, "mock": False}
    texts = []
    real_annotate = charts.plt.Axes.annotate

    def spy(self, text, *a, **k):
        texts.append(text)
        return real_annotate(self, text, *a, **k)
    monkeypatch.setattr(charts.plt.Axes, "annotate", spy)
    charts.accuracy_vs_cost(s, tmp_path / "a.png", "dev")
    final = {t for t in texts}
    # the two points are almost on top of each other but show different accuracies: never one shared label
    assert not any("/" in t for t in final)
    assert any(t.startswith("adaptive  95%") for t in final) and any(t.startswith("baseline_medium  93%")
                                                                      for t in final)

