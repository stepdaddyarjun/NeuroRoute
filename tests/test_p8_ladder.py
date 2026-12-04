"""P8: real prices, reasoning effort per role, the cost-ordered ladder, baseline_medium and repricing."""
import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from neuroroute.adapters.base import build_messages
from neuroroute.adapters.factory import create_adapter
from neuroroute.adapters.openai_compat import OpenAICompatAdapter
from neuroroute.adapters.throttle import Throttle
from neuroroute.api.main import create_app
from neuroroute.benchmark.metrics import write_summary
from neuroroute.benchmark.reprice import reprice_run
from neuroroute.core.config import ConfigError, load_settings, model_label
from neuroroute.core.pricing import PriceTable, unverified_models
from neuroroute.core.schemas import Mode, ModelRole, NodeType, RouteRequest
from neuroroute.execution.graph import NeuroRouter
from tests.conftest import env
from tests.test_adapters import FAKE_KEY, FakeClient, ok_response
from tests.test_smoke_script import load_script

# ------------------------------------------------------------------ prices


def test_groq_prices_are_the_checked_ones_and_not_placeholders(prices: PriceTable):
    expected = {"openai/gpt-oss-20b": (0.17, 0.36), "openai/gpt-oss-120b": (0.33, 0.71),
                "qwen/qwen3.8-27b": (0.80, 4.00)}
    for model, (pin, pout) in expected.items():
        p = prices.models[model]
        assert (p.input_per_1m, p.output_per_1m) == (pin, pout)
    todo = unverified_models()
    assert not set(expected) & set(todo)                    # TODO-VERIFY removed for the three checked prices
    assert not any("llama" in m for m in prices.models)    # "Contact Sales": no public price, so no entry
    assert "checked: 2026-12-04" in open("config/pricing.yaml", encoding="utf-8").read()


def test_the_default_text_ladder_is_cost_ordered(settings, prices):
    """Each text tier costs at least as much per token as the one below, and STRONG thinks harder than MEDIUM."""
    small, medium, strong = (settings.roles[r] for r in (ModelRole.small, ModelRole.medium, ModelRole.strong))
    ps, pm, pst = (prices.models[r.model] for r in (small, medium, strong))
    assert ps.output_per_1m < pm.output_per_1m <= pst.output_per_1m
    assert ps.input_per_1m < pm.input_per_1m <= pst.input_per_1m
    effort_rank = {"none": 0, "default": 1, "low": 1, "medium": 2, "high": 3}
    assert effort_rank[strong.reasoning_effort] > effort_rank[medium.reasoning_effort]
    assert settings.app.adapter.max_tokens_for("strong") == 4096


def test_price_snapshot_marks_verified_and_unverified(prices):
    snap = prices.snapshot(["openai/gpt-oss-120b", "gemini-3-flash-preview", "unknown-model"])
    assert snap["openai/gpt-oss-120b"]["verified"] is True
    assert snap["gemini-3-flash-preview"]["verified"] is False          # still TODO-VERIFY
    assert snap["unknown-model"] == {**snap["unknown-model"], "listed": False, "verified": False}


# ------------------------------------------------------------------ config


def test_reasoning_effort_is_read_per_role_and_empty_means_not_sent():
    s = load_settings(env(SMALL_LLM_REASONING_EFFORT="", STRONG_LLM_REASONING_EFFORT="HIGH"))
    assert s.roles[ModelRole.small].reasoning_effort is None
    assert s.roles[ModelRole.strong].reasoning_effort == "high"
    assert s.label_for(ModelRole.strong) == "gpt-oss-120b · high"
    assert s.label_for(ModelRole.small) == "gpt-oss-20b"


def test_unknown_reasoning_effort_is_a_config_error_naming_the_variable():
    with pytest.raises(ConfigError, match="MEDIUM_LLM_REASONING_EFFORT"):
        load_settings(env(MEDIUM_LLM_REASONING_EFFORT="extreme"))


def test_effort_the_model_does_not_accept_is_reported_before_a_real_call():
    s = load_settings(env(NEUROROUTE_MOCK="false", GROQ_API_KEY=FAKE_KEY, STRONG_LLM_REASONING_EFFORT="none"))
    problems = s.role_problems(ModelRole.strong)
    assert problems and "STRONG_LLM_REASONING_EFFORT" in problems[0] and "low, medium, high" in problems[0]
    assert s.role_problems(ModelRole.vision) == []          # qwen accepts "none"


def test_model_label():
    assert model_label("mock:openai/gpt-oss-120b", "high") == "gpt-oss-120b · high"
    assert model_label("qwen/qwen3.8-27b", None) == "qwen3.8-27b"


# ------------------------------------------------------------------ adapter


def _adapter(model: str, effort: str | None, response, settings):
    client = FakeClient([response])
    a = OpenAICompatAdapter(role=ModelRole.strong, provider="groq", model=model, base_url="http://unused",
                            api_key=FAKE_KEY, settings=settings.app.adapter, throttle=Throttle(6000, sleep=lambda s: None),
                            client=client, sleep=lambda s: None, reasoning_effort=effort)
    return a, client


def _with_reasoning(text="391", pin=20, pout=300, reasoning=280):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason="stop")],
        usage=SimpleNamespace(prompt_tokens=pin, completion_tokens=pout,
                              completion_tokens_details=SimpleNamespace(reasoning_tokens=reasoning)))


def test_gpt_oss_gets_effort_and_include_reasoning_false(settings):
    a, client = _adapter("openai/gpt-oss-120b", "high", _with_reasoning(), settings)
    r = a.complete(build_messages("17*23?"))
    sent = client.calls[0]
    assert sent["reasoning_effort"] == "high"
    assert sent["extra_body"] == {"include_reasoning": False}
    # cost stays on billed tokens: output tokens are completion_tokens (reasoning included), reasoning recorded apart
    assert (r.output_tokens, r.reasoning_tokens, r.reasoning_effort) == (300, 280, "high")


def test_effort_is_not_sent_when_unset_and_qwen_gets_no_include_reasoning(settings):
    a, client = _adapter("qwen/qwen3.8-27b", None, ok_response("<think>hmm</think>Red"), settings)
    r = a.complete(build_messages("colour?"))
    sent = client.calls[0]
    assert "reasoning_effort" not in sent and "extra_body" not in sent
    assert r.text == "Red"                                   # <think> stripping kept for Qwen
    assert r.reasoning_tokens is None and r.reasoning_effort is None   # not reported -> None, never 0


def test_qwen_effort_none_is_sent(settings):
    a, client = _adapter("qwen/qwen3.8-27b", "none", ok_response("Red"), settings)
    a.complete(build_messages("colour?"))
    assert client.calls[0]["reasoning_effort"] == "none" and "extra_body" not in client.calls[0]


def test_reasoning_tokens_from_a_dict_usage_detail(settings):
    resp = _with_reasoning()
    resp.usage.completion_tokens_details = {"reasoning_tokens": 12}
    a, _ = _adapter("openai/gpt-oss-20b", "low", resp, settings)
    assert a.complete(build_messages("x")).reasoning_tokens == 12


# ------------------------------------------------------------------ executor / trace


def test_trace_and_node_results_carry_model_plus_effort(settings, tracer):
    t = NeuroRouter(settings, trace_logger=tracer).route(RouteRequest(text="Hi there"))
    n = next(r for r in t.node_results if r.type == NodeType.llm_small)
    assert n.model == "mock:openai/gpt-oss-20b"               # pricing lookup stays by model id
    assert n.model_label == "gpt-oss-20b · low" and n.reasoning_effort == "low"
    assert n.reasoning_tokens is None and t.reasoning_tokens is None   # mock reports none
    assert t.roles_invoked == ["gpt-oss-20b · low"]
    stored = tracer.find(t.request_id)
    assert stored["roles_invoked"] == ["gpt-oss-20b · low"] and "reasoning_tokens" in stored


def test_reasoning_tokens_are_summed_into_the_trace(settings, tracer):
    def factory(role, s):
        a = create_adapter(role, s)
        real = a.complete

        def complete(*args, **kw):
            return real(*args, **kw).model_copy(update={"reasoning_tokens": 7})
        a.complete = complete
        return a
    t = NeuroRouter(settings, trace_logger=tracer, adapter_factory=factory).route(RouteRequest(text="Hi there"))
    assert t.reasoning_tokens == 7 * sum(1 for r in t.node_results if r.model)


# ------------------------------------------------------------------ baseline_medium


def test_baseline_medium_is_the_fixed_pipeline_with_the_medium_model(settings, tracer):
    t = NeuroRouter(settings, trace_logger=tracer).baseline(RouteRequest(text="How many vacation days do I get?"),
                                                           Mode.baseline_medium)
    assert [n.type for n in t.initial_plan.nodes] == [NodeType.retrieve, NodeType.llm_medium]
    assert t.mode == Mode.baseline_medium and t.escalation_count == 0
    assert t.roles_invoked == ["gpt-oss-120b · low"]


def test_baseline_endpoint_accepts_baseline_medium(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    r = c.post("/baseline?mode=baseline_medium", json={"text": "Explain TCP vs UDP."})
    assert r.status_code == 200
    body = r.json()
    assert body["mode"] == "baseline_medium" and body["metrics"]["roles_invoked"] == ["gpt-oss-120b · low"]
    assert [n["type"] for n in body["node_results"]] == ["retrieve", "llm_medium"]
    bad = c.post("/baseline?mode=adaptive", json={"text": "x"})
    assert bad.status_code == 400 and "baseline_medium" in bad.json()["detail"]
    h = c.get("/health").json()["roles"]
    assert h["strong"]["reasoning_effort"] == "high" and h["strong"]["label"] == "gpt-oss-120b · high"


# ------------------------------------------------------------------ repricing


def _row(case, mode, rid, tin, tout, models, cost=0.001):
    return {"case_id": case, "category": "simple", "mode": mode, "mock": False, "status": "ok", "request_id": rid,
            "correct": True, "latency_ms": 100.0, "input_tokens": tin, "output_tokens": tout,
            "estimated_cost_usd": cost, "billed_cost_usd": 0.0, "model_calls": len(models), "models": models}


def _trace(rid, calls):
    return {"request_id": rid, "node_results": [{"model": m, "input_tokens": i, "output_tokens": o} for m, i, o in calls]}


def test_reprice_uses_per_node_tokens_and_never_touches_the_source(tmp_path, prices):
    src, dst, traces = tmp_path / "run", tmp_path / "run-repriced", tmp_path / "traces"
    (src / "raw").mkdir(parents=True)
    traces.mkdir()
    rows = [
        # escalated row: two models, priced per node from its trace
        _row("A", "adaptive", "r1", 1100, 300, ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]),
        _row("A", "baseline_strong", "r2", 500, 100, ["openai/gpt-oss-120b"]),
        # no trace, one model: row tokens x that model's price
        _row("B", "adaptive", "r3", 400, 50, ["openai/gpt-oss-20b"]),
        _row("B", "baseline_strong", "r4", 400, 50, ["openai/gpt-oss-120b"]),
        # no trace, two models: cannot be repriced exactly -> left out, never guessed
        _row("C", "adaptive", "r5", 900, 200, ["openai/gpt-oss-20b", "qwen/qwen3.8-27b"]),
        _row("C", "baseline_strong", "r6", 400, 50, ["openai/gpt-oss-120b"]),
    ]
    raw = "".join(json.dumps(r) + "\n" for r in rows)
    (src / "raw" / "results.jsonl").write_text(raw, encoding="utf-8")
    (src / "run.json").write_text(json.dumps({"run_id": "run", "mock": False}), encoding="utf-8")
    (traces / "2026-12-02.jsonl").write_text(
        json.dumps(_trace("r1", [("openai/gpt-oss-20b", 600, 100), ("qwen/qwen3.8-27b", 500, 200)])) + "\n"
        + json.dumps(_trace("r2", [(None, 0, 0), ("openai/gpt-oss-120b", 500, 100)])) + "\n", encoding="utf-8")

    rep = reprice_run(src, dst, prices, trace_dir=traces)
    assert (src / "raw" / "results.jsonl").read_text(encoding="utf-8") == raw       # source untouched
    assert rep["not_repriced"] == ["C:adaptive"]
    out = {(r["case_id"], r["mode"]): r for r in map(json.loads, (dst / "raw" / "results.jsonl").read_text(
        encoding="utf-8").splitlines())}
    exp_r1 = (600 * 0.17 + 100 * 0.36 + 500 * 0.80 + 200 * 4.00) / 1e6
    assert out[("A", "adaptive")]["estimated_cost_usd"] == pytest.approx(exp_r1)
    assert out[("A", "adaptive")]["estimated_cost_usd_before_reprice"] == 0.001
    assert out[("B", "adaptive")]["estimated_cost_usd"] == pytest.approx((400 * 0.17 + 50 * 0.36) / 1e6)
    assert out[("C", "adaptive")]["estimated_cost_usd"] is None and out[("C", "adaptive")]["status"] == "not_repriced"
    meta = json.loads((dst / "run.json").read_text(encoding="utf-8"))
    assert meta["repriced_from"] == "run" and meta["prices"]["qwen/qwen3.8-27b"]["verified"] is True
    s = write_summary(dst)
    assert s["paired_cases"] == 2 and "C" in s["excluded_cases"]
    with pytest.raises(ValueError):
        reprice_run(src, src, prices, trace_dir=traces)


def test_reprice_without_raw_rows_says_so(tmp_path, prices):
    with pytest.raises(FileNotFoundError, match="no raw rows"):
        reprice_run(tmp_path / "empty", tmp_path / "out", prices, trace_dir=tmp_path)


# ------------------------------------------------------------------ smoke test


def test_smoke_test_reports_effort_reasoning_and_truncation(capsys, monkeypatch):
    for k, v in env().items():
        monkeypatch.setenv(k, v)
    code = load_script().main([])
    out = capsys.readouterr().out
    assert code == 0 and "effort" in out and "reasoning" in out and "TRUNCATED" in out
    line = next(ln for ln in out.splitlines() if ln.startswith("strong"))
    assert "high" in line and "n/a" in line            # mock: effort shown, no reasoning tokens reported
