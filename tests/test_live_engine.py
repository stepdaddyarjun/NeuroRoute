"""Final Prompt 3: run events, /route/stream (SSE), /plan/live, budget knobs, stop ledger. Mock mode, no network."""
from __future__ import annotations

import json
import time

import pytest
from fastapi.testclient import TestClient

from tests.conftest import env
from neuroroute.api.live_plan import PlanLiveRequest, feature_spans, layers, live_plan, load_latency_priors
from neuroroute.api.main import create_app, route_response
from neuroroute.core.config import PublicDemoSettings, load_settings
from neuroroute.core.events import EventEmitter, EventType, RunEvent
from neuroroute.core.redact import redact_obj
from neuroroute.core.schemas import (FeatureHit, Mode, RouteRequest, StopRule, TerminationReason, Trace)
from neuroroute.execution.graph import NeuroRouter, stop_decision
from neuroroute.planning.planner import dry_run, effective_allocation

THREE_NODE = "How many vacation days do employees get per year?"    # retrieve -> llm_small | llm_medium
HIGH_RISK = "An employee on medical leave was fired. Is it legal and what should HR do?"


def parse_sse(text: str) -> list[dict]:
    events = []
    for block in text.split("\n\n"):
        lines = [ln for ln in block.splitlines() if ln and not ln.startswith(":")]
        if not lines:
            continue
        f = dict(ln.split(": ", 1) for ln in lines)
        events.append({"seq": int(f["id"]), "type": f["event"], "data": json.loads(f["data"])})
    return events


def stream(c: TestClient, body: dict, mode: str = "adaptive", headers: dict | None = None):
    with c.stream("POST", f"/route/stream?mode={mode}", json=body, headers=headers or {}) as r:
        raw = "".join(r.iter_text())
        return r, raw


@pytest.fixture
def router(settings, tracer):
    return NeuroRouter(settings, trace_logger=tracer)


# ---------------------------------------------------------------- A. run events

def test_events_in_order_for_a_three_node_plan(settings, router):
    assert len(dry_run(THREE_NODE, settings=settings, probe=router.probe).plan.nodes) == 3
    got: list[RunEvent] = []
    trace = router.route(RouteRequest(text=THREE_NODE, use_memory=False), on_event=got.append)
    types = [e.type.value for e in got]
    assert types[:4] == ["run_started", "analysis", "estimate", "plan"]
    assert types[-1] == "stop"
    assert [e.seq for e in got] == list(range(len(got)))
    assert all(b.t_ms >= a.t_ms for a, b in zip(got, got[1:]))
    first_plan = got[3].data["plan"]
    assert [n["id"] for n in first_plan["nodes"]] == ["n1", "n2", "n3"]
    # every node of the first plan: started+finished (in that order) or skipped, in plan order
    first = [e for e in got if e.type.value.startswith("node_") and e.data["plan_id"] == first_plan["plan_id"]]
    done = [e.data["node_id"] for e in first if e.type != EventType.node_started]
    assert done == ["n1", "n2", "n3"]
    for e in first:
        if e.type == EventType.node_finished:
            starts = [x for x in first if x.type == EventType.node_started and x.data["node_id"] == e.data["node_id"]]
            assert len(starts) == 1 and starts[0].seq < e.seq
            for key in ("model", "status", "latency_ms", "input_tokens", "output_tokens", "reasoning_tokens",
                        "estimated_cost_usd", "output_summary"):
                assert key in e.data
            assert len(e.data["output_summary"]) <= 200
    assert "confidence" in types and types.index("confidence") > types.index("plan")
    assert "escalation_decision" in types
    # the stop event = the trace's stop ledger
    assert got[-1].data == trace.stop_decision.model_dump(mode="json")
    # never the prompt text (output_summary is model OUTPUT: the mock answer echoes the question)
    def without_output(o):
        if isinstance(o, dict):
            return {k: without_output(v) for k, v in o.items() if k != "output_summary"}
        return [without_output(v) for v in o] if isinstance(o, list) else o
    assert THREE_NODE.lower() not in json.dumps([without_output(e.data) for e in got]).lower()


def test_no_callback_changes_nothing(router):
    req = RouteRequest(text=THREE_NODE, use_memory=False)
    a = router.route(req)
    b = router.route(req, on_event=lambda e: None)
    assert [n.model_dump() for n in a.initial_plan.nodes] == [n.model_dump() for n in b.initial_plan.nodes]
    assert (a.termination_reason, a.final_answer, a.nodes_executed) == (b.termination_reason, b.final_answer,
                                                                         b.nodes_executed)


def test_a_broken_callback_never_breaks_the_run(router):
    def boom(_):
        raise RuntimeError("watcher crashed")
    trace = router.route(RouteRequest(text="Hi there", use_memory=False), on_event=boom)
    assert trace.final_answer and not trace.abstained


def test_events_never_carry_keys():
    from neuroroute.core.redact import register_secret
    key = "gsk_" + "A" * 40
    register_secret(key)
    got = []
    EventEmitter(got.append)(EventType.analysis, {"x": f"leaked {key}"})
    assert key not in json.dumps(got[0].data)


def test_baseline_emits_events_and_a_fixed_pipeline_stop(router):
    got: list[RunEvent] = []
    trace = router.baseline(RouteRequest(text="Hi there"), Mode.baseline_strong, on_event=got.append)
    types = [e.type.value for e in got]
    assert types[0] == "run_started" and "plan" in types and types[-1] == "stop"
    assert trace.stop_decision.rule == StopRule.fixed_pipeline


# ---------------------------------------------------------------- B. /route/stream

def test_stream_final_is_exactly_the_route_json(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer, use_cache=False))
    r, raw = stream(c, {"text": THREE_NODE, "use_memory": False, "request_id": "stream_1"})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    events = parse_sse(raw)
    assert events[0]["type"] == "run_started" and events[-1]["type"] == "final"
    assert [e["seq"] for e in events] == list(range(len(events)))
    final = events[-1]["data"]
    rec = tracer.find("stream_1")
    expected = route_response(Trace.model_validate(rec))
    expected["view_token"] = final["view_token"]
    assert final == redact_obj(json.loads(json.dumps(expected)))
    # same keys as a plain /route response
    plain = c.post("/route", json={"text": THREE_NODE, "use_memory": False}).json()
    assert set(final) == set(plain)


def test_stream_cache_hit(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    first = c.post("/route", json={"text": "Hi there", "use_memory": False}).json()
    assert first["cached"] is False
    _, raw = stream(c, {"text": "Hi there", "use_memory": False})
    events = parse_sse(raw)
    assert [e["type"] for e in events] == ["run_started", "final"]
    assert events[0]["data"]["cached"] is True
    assert events[1]["data"]["cached"] is True and events[1]["data"]["metrics"]["model_calls"] == 0
    assert events[1]["data"]["cache"]["original_request_id"] == first["request_id"]


def test_stream_baseline_strong_and_unknown_mode(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer, use_cache=False))
    _, raw = stream(c, {"text": "Hi there"}, mode="baseline_strong")
    final = parse_sse(raw)[-1]
    assert final["type"] == "final" and final["data"]["mode"] == "baseline_strong"
    assert final["data"]["stop_decision"]["rule"] == "fixed_pipeline"
    r = c.post("/route/stream?mode=race", json={"text": "Hi"})
    assert r.status_code == 400


def test_stream_cap_gives_demo_busy(settings, tracer):
    s = settings.model_copy(update={"public_demo": PublicDemoSettings(enabled=True, max_streams=1)})
    app = create_app(s, trace_logger=tracer, use_cache=False)
    c = TestClient(app)
    assert app.state.streams.try_open()         # one stream already open
    r = c.post("/route/stream", json={"text": "Hi there"})
    assert r.status_code == 429 and r.json()["type"] == "demo_busy"
    assert "live streams" in r.json()["detail"]
    app.state.streams.close()
    r, _ = stream(c, {"text": "Hi there"})
    assert r.status_code == 200
    assert app.state.streams.open == 0          # released when the run ended


def test_a_race_counts_two(settings, tracer):
    from neuroroute.api.demo_limits import DemoLimiter
    s = settings.model_copy(update={"public_demo": PublicDemoSettings(enabled=True)})
    c = TestClient(create_app(s, trace_logger=tracer, use_cache=False, limiter=DemoLimiter(2, 100)))
    a, _ = stream(c, {"text": "Hi there"}, "adaptive")
    b, _ = stream(c, {"text": "Hi there"}, "baseline_strong")
    assert a.status_code == b.status_code == 200
    third = c.post("/route/stream", json={"text": "Hi again"})
    assert third.status_code == 429 and third.json()["type"] == "demo_busy"


class SlowRouter(NeuroRouter):
    delay = 0.6

    def route(self, req, **kw):
        time.sleep(self.delay)
        return super().route(req, **kw)


def test_heartbeat_and_timeout_and_trace_still_written(settings, tracer):
    app = create_app(settings, trace_logger=tracer, use_cache=False,
                     router=SlowRouter(settings, trace_logger=tracer))
    app.state.stream_heartbeat_s = 0.1
    c = TestClient(app)
    _, raw = stream(c, {"text": "Hi there", "request_id": "slow_1"})
    assert ": heartbeat" in raw and parse_sse(raw)[-1]["type"] == "final"
    app.state.stream_timeout_s = 0.2
    _, raw = stream(c, {"text": "Hi there", "request_id": "slow_2"})
    last = parse_sse(raw)[-1]
    assert last["type"] == "error" and last["data"]["status_code"] == 504
    for _ in range(50):                         # the run keeps going and writes its trace
        if tracer.find("slow_2"):
            break
        time.sleep(0.1)
    assert tracer.find("slow_2") is not None


def test_stream_bad_input_is_an_error_event_and_refunded(settings, tracer):
    from neuroroute.api.demo_limits import DemoLimiter
    s = settings.model_copy(update={"public_demo": PublicDemoSettings(enabled=True)})
    lim = DemoLimiter(5, 100)
    c = TestClient(create_app(s, trace_logger=tracer, use_cache=False, limiter=lim))
    _, raw = stream(c, {"text": "what is this?", "image_b64": "not-base64!!"})
    last = parse_sse(raw)[-1]
    assert last["type"] == "error" and last["data"]["status_code"] == 400
    assert lim.stats()["used_today"] == 0


# ---------------------------------------------------------------- C. /plan/live

def no_model_router(settings, tracer):
    def refuse(*_a, **_k):
        raise AssertionError("/plan/live must never create a model adapter")
    return NeuroRouter(settings, trace_logger=tracer, adapter_factory=refuse)


def test_plan_live_makes_no_model_calls(settings, tracer, monkeypatch):
    import neuroroute.adapters.factory as factory
    monkeypatch.setattr(factory, "create_adapter", lambda *a, **k: (_ for _ in ()).throw(AssertionError("call")))
    c = TestClient(create_app(settings, trace_logger=tracer, router=no_model_router(settings, tracer)))
    for text in ("Hi there", THREE_NODE, HIGH_RISK, "What is 15% of 240?"):
        r = c.post("/plan/live", json={"text": text})
        assert r.status_code == 200 and r.json()["model_calls_made"] == 0
    assert tracer.recent(10) == []              # a preview writes no trace


def test_plan_live_spans_point_at_the_right_words(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    text = "  Compare TCP and UDP and explain when to use each?"
    out = c.post("/plan/live", json={"text": text}).json()
    feats = {f["name"]: f for f in out["features"]}
    words = {text[s:e].lower() for s, e in feats["multi_step"]["spans"]}
    assert words == {"compare", "explain"}
    assert "?" in {text[s:e] for s, e in feats["several_questions"]["spans"]}
    out = c.post("/plan/live", json={"text": "Should I invest my savings in a loan? Is it legal?"}).json()
    feats = {f["name"]: f for f in out["features"]}
    t = "Should I invest my savings in a loan? Is it legal?"
    assert {t[s:e].lower() for s, e in feats["high_stakes_domain"]["spans"]} >= {"invest", "loan", "legal"}
    assert "should i" in {t[s:e].lower() for s, e in feats["high_stakes_intent"]["spans"]}


def test_feature_hit_spans_default_so_old_traces_load():
    assert FeatureHit(name="x", weight=0.1, evidence="e").spans == []
    hit = feature_spans("a+b", [FeatureHit(name="length", weight=0.05, evidence="")])
    assert hit[0].spans == []


def test_plan_live_shape_matches_the_dry_run(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    out = c.post("/plan/live", json={"text": THREE_NODE}).json()
    dr = c.post("/plan", json={"text": THREE_NODE}).json()
    assert [n["type"] for n in out["plan"]["nodes"]] == [n["type"] for n in dr["plan"]["nodes"]]
    assert out["category"] == dr["estimate"]["category"] and out["score"] == dr["estimate"]["score"]
    assert out["plan"]["layers"] == [["n1"], ["n2", "n3"]]
    assert {"from": "n1", "to": "n2", "condition": "if_retrieval_relevant"} in out["plan"]["edges"]
    est = out["estimate"]
    assert est["plan"]["cost_usd"] == dr["plan"]["estimate"]["cost_usd"]
    assert est["always_strong"]["nodes"] == ["retrieve", "llm_strong"]
    assert est["plan"]["latency_p50_ms"] > 0 and "estimated" in est["label"]


def test_plan_live_tiny_budget_on_high_risk_is_not_feasible(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    out = c.post("/plan/live", json={"text": HIGH_RISK, "max_cost_usd": 0.0001}).json()
    assert out["category"] == "high_risk" and out["budget_feasible"] is False
    assert "verify" in [n["type"] for n in out["plan"]["nodes"]]          # verification is never dropped
    assert "can't cover a safe answer" in out["budget_line"]
    ok = c.post("/plan/live", json={"text": HIGH_RISK}).json()
    assert ok["budget_feasible"] is True


def test_plan_live_image_audio_and_empty(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    assert c.post("/plan/live", json={"text": ""}).json()["empty"] is True
    img = c.post("/plan/live", json={"text": "what is in this picture?", "has_image": True}).json()
    assert [n["type"] for n in img["plan"]["nodes"]] == ["vision"]
    assert img["estimate"]["always_strong"]["nodes"] == ["retrieve", "vision"]
    au = c.post("/plan/live", json={"text": "hello", "has_audio": True}).json()
    assert au["plan"]["nodes"][0]["type"] == "transcribe" and au["audio_note"]


def test_plan_live_learned_panel_uses_training_questions_only(settings, tracer):
    from neuroroute.learning.router_model import load_router
    from neuroroute.matrix import splits
    c = TestClient(create_app(settings, trace_logger=tracer))
    from neuroroute.core.config import ROOT
    m = load_router(ROOT / settings.app.router.model_file)
    question = m.items[0].text
    out = c.post("/plan/live", json={"text": question, "lambda": 500}).json()["learned"]
    assert out["used_for_routing"] is False and out["lambda"] == 500 and out["lambda_source"] == "request"
    assert set(out["p"]) == set(out["c"]) == {"small", "medium", "strong"}
    assert out["chosen_tier"] in out["p"] and 1 <= len(out["neighbours"]) <= 3
    train_ids = set(splits.load_split("train"))
    for nb in out["neighbours"]:
        assert nb["id"] in train_ids and nb["split"] == "train"
        assert set(nb["outcomes"]) == {"small", "medium", "strong"}
        assert all(isinstance(o["correct"], bool) for o in nb["outcomes"].values())


def test_plan_live_validation_and_rate_limit(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    assert c.post("/plan/live", json={"text": "hi", "max_cost_usd": 0.5}).status_code == 422
    assert c.post("/plan/live", json={"text": "hi", "deadline_ms": 10}).status_code == 422
    assert c.post("/plan/live", json={"text": "hi", "lambda": -1}).status_code == 422
    assert c.post("/plan/live", json={"text": "x" * 2001}).status_code == 400       # input_too_long card
    codes = [c.post("/plan/live", json={"text": "hi"}).status_code for _ in range(25)]
    assert 429 in codes and codes.count(200) <= 15 + 2


def test_plan_live_is_fast(settings, router):
    text = ("Compare the warranty policy and explain whether an employee should invest in the KR-7 arm. " * 30)[:2000]
    req = PlanLiveRequest(text=text)
    priors = load_latency_priors()
    from neuroroute.api.live_plan import try_router_model
    model = try_router_model(router.planner)
    times = []
    for _ in range(40):
        t0 = time.perf_counter()
        live_plan(req, settings=router.settings, prices=router.prices, probe=router.probe, planner=router.planner,
                  priors=priors, router_model=model)
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    assert times[int(len(times) * 0.95) - 1] < 30, times


def test_layers_helper():
    from neuroroute.core.schemas import PlanNode
    nodes = [PlanNode(id="n1", type="retrieve"), PlanNode(id="n2", type="llm_strong", depends_on=["n1"]),
             PlanNode(id="n3", type="verify", depends_on=["n2"])]
    assert layers(nodes) == [["n1"], ["n2"], ["n3"]]


def test_latency_priors_file_is_from_real_final1_rows():
    from neuroroute.core.config import ROOT
    import yaml
    data = yaml.safe_load((ROOT / "config" / "latency_priors.yaml").read_text(encoding="utf-8"))
    assert "final-1" in data["source"] and "estimated" in data["label"]
    for t in ("llm_small", "llm_medium", "llm_strong", "vision", "verify", "calculator", "retrieve"):
        assert t in data["node_types"]
    import scripts.latency_priors as lp
    rows = [{"model_calls": 1, "escalated": False, "first_tier": "llm_small", "latency_ms": 100, "status": "ok",
             "mock": False, "planned": "llm_small"},
            {"model_calls": 1, "escalated": False, "first_tier": "llm_small", "latency_ms": 300, "status": "ok",
             "mock": False, "planned": "llm_small"}]
    built = lp.build(rows)
    assert built["node_types"]["llm_small"]["p50_ms"] == 200.0 and built["node_types"]["llm_small"]["n"] == 2


# ---------------------------------------------------------------- D. knobs

def test_knobs_validate_and_only_tighten(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    for bad in ({"max_cost_usd": 0.00001}, {"max_cost_usd": 0.02}, {"deadline_ms": 999}, {"deadline_ms": 60001}):
        r = c.post("/route", json={"text": "Hi", **bad})
        assert r.status_code == 422 and r.json()["error"] == "bad_request"
    plan = c.post("/plan", json={"text": "Hi", "budget_preset": "tight", "max_cost_usd": 0.01,
                                 "deadline_ms": 60000}).json()["plan"]
    assert plan["budget"]["max_cost_usd"] == 0.004 and plan["budget"]["latency_deadline_ms"] == 20000   # not loosened
    plan = c.post("/plan", json={"text": "Hi", "max_cost_usd": 0.002, "deadline_ms": 5000}).json()["plan"]
    assert plan["budget"]["max_cost_usd"] == 0.002 and plan["budget"]["latency_deadline_ms"] == 5000
    assert plan["overrides"]["max_cost_usd"] == 0.002


def test_knobs_cannot_loosen_on_the_public_demo(tracer):
    s = load_settings(env(NEUROROUTE_PUBLIC_API="true"))
    c = TestClient(create_app(s, trace_logger=tracer))
    for path in ("/plan", "/plan/live"):
        out = c.post(path, json={"text": "Hi", "budget_preset": "minimal", "max_cost_usd": 0.01,
                                 "deadline_ms": 60000}).json()
        budget = out["plan"]["budget"] if path == "/plan" else out["budget"]
        assert budget["max_cost_usd"] == 0.004 and budget["latency_deadline_ms"] == 20000


def test_effective_allocation_is_the_minimum(settings):
    from neuroroute.core.schemas import BudgetAllocation
    base = BudgetAllocation(preset="normal", **settings.app.budgets["normal"].model_dump())
    assert effective_allocation(base) is base
    assert effective_allocation(base, 0.02, 90000) == base
    t = effective_allocation(base, 0.001, 2000)
    assert t.max_cost_usd == 0.001 and t.latency_deadline_ms == 2000


def test_lambda_alias_and_cache_key(settings):
    from neuroroute.api.cache import cache_key
    assert RouteRequest.model_validate({"text": "hi", "lambda": 7}).cost_penalty == 7
    a = cache_key(RouteRequest(text="hi"), "adaptive", settings, use_memory=False)
    b = cache_key(RouteRequest(text="hi", max_cost_usd=0.002), "adaptive", settings, use_memory=False)
    d = cache_key(RouteRequest(text="hi", deadline_ms=5000), "adaptive", settings, use_memory=False)
    assert len({a, b, d}) == 3


def test_high_risk_keeps_verification_when_the_budget_is_tiny(router):
    trace = router.route(RouteRequest(text=HIGH_RISK, max_cost_usd=0.0001, use_memory=False))
    assert any(n.type.value == "verify" for n in trace.initial_plan.nodes)
    assert trace.termination_reason == TerminationReason.budget_exhausted
    assert trace.low_confidence is True
    assert trace.stop_decision.rule == StopRule.budget_exhausted
    assert "budget" in trace.stop_decision.sentence


def test_knobs_without_values_change_no_route(router):
    a = router.route(RouteRequest(text=THREE_NODE, use_memory=False))
    assert a.initial_plan.overrides == {"use_memory": "off"}      # no knob keys without knobs


# ---------------------------------------------------------------- E. stop ledger

def test_stop_decision_matches_termination_reason(router):
    cases = [
        (RouteRequest(text="Hi there", use_memory=False), {StopRule.confident_enough, StopRule.verified}),
        # mock verifier says "unsure" -> escalation could not change anything (existing logic)
        (RouteRequest(text=HIGH_RISK, use_memory=False), {StopRule.max_escalations_reached,
                                                          StopRule.no_better_option}),
        (RouteRequest(text=HIGH_RISK, max_cost_usd=0.0001, use_memory=False), {StopRule.budget_exhausted}),
    ]
    for req, rules in cases:
        t = router.route(req)
        assert t.stop_decision is not None
        assert t.stop_decision.termination_reason == t.termination_reason.value
        assert t.stop_decision.rule in rules, (req.text, t.termination_reason, t.stop_decision)
        assert t.stop_decision.sentence.startswith("Stopped:")
    t = router.route(RouteRequest(text="Hi there", use_memory=False))
    s = t.stop_decision.sentence
    assert f"{t.confidence:.2f}" in s and "bar" in s and "1 step" in s


@pytest.mark.parametrize("reason,rule", [
    (TerminationReason.confidence_met, StopRule.confident_enough),
    (TerminationReason.max_escalations_reached, StopRule.max_escalations_reached),
    (TerminationReason.budget_exhausted, StopRule.budget_exhausted),
    (TerminationReason.deadline_exceeded, StopRule.deadline_reached),
    (TerminationReason.no_fix_available, StopRule.no_better_option),
    (TerminationReason.unrecoverable_error, StopRule.error),
    (TerminationReason.empty_transcript, StopRule.error),
    (TerminationReason.audio_too_long, StopRule.error),
    (TerminationReason.baseline_complete, StopRule.fixed_pipeline),
])
def test_every_termination_reason_has_a_rule(reason, rule):
    d = stop_decision(reason, adaptive=reason != TerminationReason.baseline_complete, score=0.86, threshold=0.7,
                      verdict=None, steps=1, escalations=0, max_escalations=1, budget=None, budget_problems=[])
    assert d.rule == rule and d.termination_reason == reason.value and d.sentence.startswith("Stopped:")
    if reason == TerminationReason.confidence_met:
        assert d.sentence == "Stopped: confidence 0.86 is above the 0.70 bar after 1 step."
    v = stop_decision(TerminationReason.confidence_met, adaptive=True, score=0.94, threshold=0.7,
                      verdict="supported", steps=1, escalations=0, max_escalations=1, budget=None,
                      budget_problems=[])
    assert v.rule == StopRule.verified


def test_old_traces_without_new_fields_still_load(router):
    t = router.route(RouteRequest(text="Hi there", use_memory=False))
    data = json.loads(t.model_dump_json())
    for k in ("stop_decision", "view_token_sha256"):
        data.pop(k)
    for f in data["complexity"]["features"]:
        f.pop("spans", None)
    assert Trace.model_validate(data).stop_decision is None


def test_plan_live_does_not_read_routing_memory_and_says_so(settings, tracer, monkeypatch):
    from neuroroute.learning.memory import RoutingMemory
    def boom(*_a, **_k):
        raise AssertionError("the preview must not read routing memory (speed)")
    monkeypatch.setattr(RoutingMemory, "lookup", boom)
    c = TestClient(create_app(settings, trace_logger=tracer))
    out = c.post("/plan/live", json={"text": THREE_NODE}).json()
    assert out["model_calls_made"] == 0 and "routing memory is not read" in out["memory_note"]
