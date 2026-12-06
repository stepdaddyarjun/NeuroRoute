"""Session 3: survive free-tier limits + protect the public link.

A fallback (budget-checked, never on 400/401/403/404), the answer cache (LRU, never failures), the benchmark forcing
cache + fallback off, the rate-limit / quota messages, the dashboard's timeout / stage line / busy buttons /
countdown, and the public demo (global per-minute + per-day limits, per-visitor cap, input caps, admin off, private
Traces, access code, status strip). All offline: mock settings, scripted adapters, fake clients, no network.
"""
from __future__ import annotations

import base64
import copy
import json
from datetime import datetime, timezone
from html import unescape
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import dashboard.api_client as api_client
from dashboard import viewmodel as vm
from dashboard.components import ui
from neuroroute.adapters.base import build_messages
from neuroroute.adapters.factory import FallbackAdapter
from neuroroute.adapters.openai_compat import OpenAICompatAdapter
from neuroroute.adapters.throttle import Throttle
from neuroroute.api.cache import AnswerCache, cacheable
from neuroroute.api.demo_limits import DemoLimiter, apply_public_caps
from neuroroute.api.main import create_app
from neuroroute.benchmark.dataset import load_cases
from neuroroute.benchmark.runner import run_benchmark
from neuroroute.core.config import AdapterSettings, PublicDemoSettings, load_settings, worst_case_request_s
from neuroroute.core.errors import ErrorType, error_info
from neuroroute.core.schemas import BudgetAllocation, CallStatus, Mode, ModelRole, RouteRequest
from neuroroute.execution.executor import BudgetGuard
from neuroroute.execution.graph import NeuroRouter
from neuroroute.planning.budget import BudgetManager
from tests.conftest import env
from tests.dashboard_fixtures import mock_responses
from tests.test_dashboard_app import FakeClient, _app, _html
from tests.test_reliability import CAPITAL, FAKE_KEY, Client, Factory, Fake, HTTPError, err, ok, resp

BUSY_MSG = "Rate limit reached for model openai/gpt-oss-120b on requests per minute (RPM)"


# ================================================================ A. provider fallback

def backup_adapter(outcomes, model="gemini-3-flash-preview"):
    client = Client(outcomes)
    a = OpenAICompatAdapter(role=ModelRole.strong, provider="gemini", model=model, base_url="http://unused",
                            api_key=FAKE_KEY, settings=AdapterSettings(), throttle=Throttle(6000, sleep=lambda s: None),
                            client=client, reasoning_effort=None, sleep=lambda s: None)
    return a, client


def primary_adapter(outcomes, effort="high"):
    client = Client(outcomes)
    a = OpenAICompatAdapter(role=ModelRole.strong, provider="groq", model="openai/gpt-oss-120b",
                            base_url="http://unused", api_key=FAKE_KEY, settings=AdapterSettings(),
                            throttle=Throttle(6000, sleep=lambda s: None), client=client, reasoning_effort=effort,
                            sleep=lambda s: None)
    return a, client


def test_429_after_retries_then_backup_answers_with_no_reasoning_effort():
    primary, pc = primary_adapter([HTTPError(429, BUSY_MSG, retry_after="2")])
    backup, bc = backup_adapter([resp("Canberra.")])
    r = FallbackAdapter(primary, lambda: backup).complete(build_messages(CAPITAL))
    assert len(pc.calls) == 3                       # the main provider's own 2 retries happened first
    assert r.status == CallStatus.ok and r.text == "Canberra." and len(bc.calls) == 1
    assert (r.fallback_from, r.fallback_to, r.fallback_reason) == (
        "groq:openai/gpt-oss-120b", "gemini:gemini-3-flash-preview", "rate_limited")
    assert "reasoning_effort" in pc.calls[0] and "reasoning_effort" not in bc.calls[0]
    groq, gemini = r.fallback_attempts                # both sides recorded: tokens, latency, status
    assert groq.provider == "groq" and groq.error_type == "rate_limited" and gemini.output_tokens == 20


@pytest.mark.parametrize("status", [400, 401, 403, 404])
def test_no_backup_on_400_401_403_404(status):
    primary, pc = primary_adapter([HTTPError(status, "nope")])
    r = FallbackAdapter(primary, lambda: pytest.fail("the backup must not be built")).complete(build_messages("x"))
    assert r.status == CallStatus.error and r.fallback_to is None and len(pc.calls) == 1


def _budget(prices, settings, preset="normal", **over):
    alloc = BudgetAllocation(preset=preset, **{**settings.app.budgets[preset].model_dump(), **over})
    return BudgetManager(alloc, prices)


def test_backup_is_budget_checked_before_it_is_sent(settings, prices):
    sent = []
    primary = Fake(ModelRole.strong, "groq", "openai/gpt-oss-120b", [err("rate_limited", retry_after_s=23.0)])

    def make():
        b = Fake(ModelRole.strong, "gemini", "gemini-3-flash-preview", [ok("never")])
        b.complete = lambda *a, **k: sent.append(1)
        return b
    guard = BudgetGuard(_budget(prices, settings, max_model_calls=1))     # 1 call: the failed one used it
    r = FallbackAdapter(primary, make).complete(build_messages(CAPITAL), retry_guard=guard)
    assert sent == [] and r.error_type == "rate_limited" and r.retry_after_s == 23.0
    assert "not sent: it would go over the budget" in r.error
    # enough budget -> it is sent
    r2 = FallbackAdapter(Fake(ModelRole.strong, "groq", "m", [err("rate_limited")]),
                         lambda: Fake(ModelRole.strong, "gemini", "gemini-3-flash-preview", [ok("Canberra.")])
                         ).complete(build_messages(CAPITAL), retry_guard=BudgetGuard(_budget(prices, settings)))
    assert r2.status == CallStatus.ok and r2.fallback_to == "gemini:gemini-3-flash-preview"


def test_backup_budget_uses_the_backup_models_price(settings, prices):
    b = _budget(prices, settings, max_cost_usd=0.0001)
    first = Fake(ModelRole.strong, "groq", "m", [err("rate_limited")]).complete([])
    assert BudgetGuard(b).fallback(first, "gemini-3-flash-preview", 1000, 4096)       # ~$0.01 > $0.0001
    assert BudgetGuard(_budget(prices, settings)).fallback(first, "gemini-3-flash-preview", 100, 100) is None


def test_backup_refused_by_the_budget_through_the_router(settings, tracer):
    sent = []

    def factory(role, s):
        primary = Fake(role, "groq", s.model_for(role), [err("rate_limited", retry_after_s=23.0)])

        def make():          # building the backup is free; SENDING it is what the budget check prevents
            b = Fake(role, "gemini", "gemini-3-flash-preview", [ok("never")])
            b.complete = lambda *a, **k: sent.append(role)
            return b
        return FallbackAdapter(primary, make)
    t = NeuroRouter(settings, trace_logger=tracer, adapter_factory=factory).route(
        RouteRequest(text=CAPITAL, budget_preset="minimal", use_memory=False))
    assert sent == [] and t.error_info.type == "rate_limited" and t.error_info.retry_after_s == 23.0


def test_backup_answer_is_tagged_in_plain_words(settings, tracer):
    def factory(role, s):
        primary = Fake(role, "groq", s.model_for(role), [err("rate_limited")])
        return FallbackAdapter(primary, lambda: Fake(role, "gemini", "gemini-3-flash-preview",
                                                     [ok('{"verdict": "supported", "issues": []}')
                                                      if role == ModelRole.verifier else ok("Canberra.")]))
    c = TestClient(create_app(settings, trace_logger=tracer,
                              router=NeuroRouter(settings, trace_logger=tracer, adapter_factory=factory)))
    body = c.post("/route", json={"text": CAPITAL, "use_memory": False}).json()
    node = next(n for n in body["node_results"] if n.get("fallback_to"))
    assert node["fallback_from"].startswith("groq:") and node["fallback_reason"] == "rate_limited"
    assert len(node["fallback_attempts"]) == 2 and all("cost_usd" in a for a in node["fallback_attempts"])
    tags = [t["text"] for t in vm.answer_tags(vm.normalize(body))]
    assert "Answered by backup model (Gemini) because Groq was busy" in tags


def test_audio_has_no_backup():
    from neuroroute.adapters.factory import create_audio_adapter
    from tests.audio_fixtures import audio_env
    s = load_settings(audio_env(NEUROROUTE_MOCK="false", GROQ_API_KEY=FAKE_KEY,
                                SMALL_LLM_FALLBACK_PROVIDER="gemini", SMALL_LLM_FALLBACK_MODEL="g"))
    assert isinstance(create_audio_adapter(s), OpenAICompatAdapter)   # never wrapped in a FallbackAdapter


def test_gemini_backup_is_priced_and_free_tier_billed_zero(prices):
    assert prices.reference_cost("gemini-3-flash-preview", 1_000_000, 0)[0] > 0
    assert prices.billed_cost("gemini", "gemini-3-flash-preview", 1_000_000, 1_000_000) == 0


def test_env_example_documents_the_suggested_backups():
    text = open(".env.example", encoding="utf-8").read()
    for prefix in ("SMALL_LLM", "MEDIUM_LLM", "STRONG_LLM", "VISION_LLM", "VERIFIER_LLM"):
        assert f"#   {prefix}_FALLBACK_PROVIDER=gemini" in text and f"#   {prefix}_FALLBACK_MODEL=gemini-3-flash-preview" in text
    for var in ("NEUROROUTE_PUBLIC_DEMO=false", "DEMO_MAX_REQUESTS_PER_MINUTE=", "DEMO_MAX_REQUESTS_PER_DAY=",
                "DEMO_SESSION_LIMIT=", "DEMO_ACCESS_CODE="):
        assert var in text


def test_compare_says_not_like_for_like_when_a_backup_answered():
    used = {"node_results": [{"status": "executed", "fallback_to": "gemini:g", "model": "g"}], "final_answer": "x"}
    plain = {"node_results": [{"status": "executed", "model": "m"}], "final_answer": "y"}
    assert vm.like_for_like_note(plain, plain) is None
    assert vm.like_for_like_note(plain, used) == ("Not like-for-like this time: the fixed pipeline was answered by "
                                                  "the backup model.")
    assert vm.like_for_like_note(used, plain) == "Not like-for-like this time: NeuroRoute was answered by the backup model."
    assert "NeuroRoute and the fixed pipeline were" in vm.like_for_like_note(used, used)


# ================================================================ D. rate-limit / quota messages

def test_429_with_no_backup_is_rate_limited_with_retry_after_and_plain_words(settings, tracer):
    a, _ = primary_adapter([HTTPError(429, BUSY_MSG, retry_after="23")])
    r = a.complete(build_messages("x"))
    assert r.error_type == "rate_limited" and r.retry_after_s == 23.0       # 23 s > backoff_max: not waited
    c = TestClient(create_app(settings, trace_logger=tracer, router=NeuroRouter(
        settings, trace_logger=tracer, adapter_factory=Factory(**{t: [err("rate_limited", retry_after_s=23.0)] for t in ("small", "medium", "strong")}))))
    info = c.post("/route", json={"text": CAPITAL, "use_memory": False}).json()["error_info"]
    assert info["type"] == "rate_limited" and info["retry_after_s"] == 23.0
    assert (info["title"], info["what_to_try"]) == ("The free AI service is busy.", "Try again in 23 s.")
    fv = vm.info_view(info)
    assert fv["retry_after"] == 23.0 and fv["try"] == "Try again in 23 s."


@pytest.mark.parametrize("msg,retry_after", [("Rate limit reached on tokens per day (TPD)", None),
                                             ("You exceeded your current quota", None),
                                             ("Too many requests", "3600")])
def test_daily_limit_is_quota_exhausted(msg, retry_after):
    a, client = primary_adapter([HTTPError(429, msg, retry_after=retry_after)])
    r = a.complete(build_messages("x"))
    assert r.error_type == "quota_exhausted" and len(client.calls) == 1      # not retried, not waited for
    info = error_info("quota_exhausted")
    assert info.title == "Today's free usage limit has been reached."
    assert info.explanation == "The free AI plan allows a set number of questions per day."
    assert info.what_to_try == ("The Benchmark and Traces pages still work, and the demo video shows everything. "
                                "Try again later.")
    assert vm.error_view("quota_exhausted")["try"] == info.what_to_try


def test_countdown_on_the_try_again_button():
    assert "'Try again in ' + left + ' s'" in ui.COUNTDOWN_JS and "b.disabled = true" in ui.COUNTDOWN_JS
    assert "b.disabled = false" in ui.COUNTDOWN_JS                            # enables at 0


def test_countdown_rendered_for_a_busy_card(monkeypatch):
    info = {"type": "demo_busy", "title": "A few people are using the demo right now.",
            "explanation": "To stay inside the free AI limits, the demo answers a few questions per minute.",
            "what_to_try": "Try again in 23 s.", "retry_after_s": 23.0}
    fake = FakeClient(mock_responses(), fail_route=api_client.ApiError("http", "HTTP 429: demo", 429, info))
    at = _app(monkeypatch, fake).run()
    at.button(key="chip_0").click().run()
    at.button(key="go_route").click().run()
    page = unescape(_html(at))
    assert "A few people are using the demo right now." in page and "Try again in 23 s." in page
    assert ".st-key-retry button" in page and "Try again in ' + left + ' s" in page


def test_worst_case_timeout_is_computed_from_the_config(settings):
    a = settings.app.adapter
    one = (a.max_retries + 1) * (a.max_queue_wait_s + a.timeout_s) + a.max_retries * a.backoff_max_s
    deadline = max(b.latency_deadline_ms for b in settings.app.budgets.values()) / 1000
    assert worst_case_request_s(settings) == one + deadline + 3 * one
    assert vm.route_timeout({"worst_case_request_s": 820.0}) == 850.0
    assert vm.route_timeout(None) == vm.ROUTE_TIMEOUT_MIN_S


def test_dashboard_sets_its_http_timeout_from_health(monkeypatch, settings, tracer):
    data = copy.deepcopy(mock_responses())
    data["health"]["worst_case_request_s"] = worst_case_request_s(settings)
    fake = FakeClient(data)
    _app(monkeypatch, fake).run()
    assert fake.route_timeout == worst_case_request_s(settings) + vm.TIMEOUT_MARGIN_S
    assert TestClient(create_app(settings, trace_logger=tracer)).get("/health").json()["worst_case_request_s"] \
        == worst_case_request_s(settings)


def test_stage_line_names_the_model_about_to_run():
    plan = {"plan": {"nodes": [{"type": "retrieve"}, {"type": "llm_medium"}]}}
    assert vm.stage_text(plan) == "Routing… searching the documents, then calling the medium model"
    assert vm.stage_text({"plan": {"nodes": [{"type": "llm_strong"}, {"type": "verify"}]}}) == \
        "Routing… calling the strong model, then double-checking the answer"
    assert vm.stage_text(None, has_audio=True) == "Routing… transcribing your recording first"
    assert vm.stage_text(None) == "Routing"


def test_stage_line_comes_from_the_dry_run(settings, tracer):
    from dashboard.views import route
    tc = TestClient(create_app(settings, trace_logger=tracer))
    client = SimpleNamespace(plan=lambda p: tc.post("/plan", json=p).json())
    text = route._stage(client, {"payload": {"text": CAPITAL, "use_memory": False, "no_cache": True}})
    assert text.startswith("Routing… calling the small model")


class StopHere(Exception):
    pass


def test_route_and_compare_are_disabled_while_a_request_runs(monkeypatch):
    class Stopping(FakeClient):
        def route(self, payload):
            raise StopHere("the page is drawn up to this point, with the request in flight")
    at = _app(monkeypatch, Stopping(mock_responses())).run()
    at.button(key="chip_0").click().run()
    at.button(key="go_route").click().run()
    assert at.button(key="go_route").disabled and at.button(key="go_compare").disabled


# ================================================================ B. answer cache

def test_cache_hit_miss_expiry_and_lru():
    now = [0.0]
    cache = AnswerCache(ttl_s=3600, max_entries=2, clock=lambda: now[0])
    t = SimpleNamespace()
    assert cache.get("a") is None and cache.misses == 1
    cache.put("a", t)
    cache.put("b", t)
    assert cache.get("a") is not None and cache.hits == 1      # a is now the most recently used
    cache.put("c", t)
    assert cache.get("b") is None and cache.get("a") is not None   # b (least recently used) was dropped, not a
    now[0] = 3601
    assert cache.get("a") is None                              # expired after 1 hour


def test_cache_never_stores_empty_or_abstained_answers(settings, tracer):
    t = NeuroRouter(settings, trace_logger=tracer, adapter_factory=Factory()).route(RouteRequest(text=CAPITAL))
    assert cacheable(t, settings)
    assert not cacheable(t.model_copy(update={"final_answer": "   "}), settings)
    assert not cacheable(t.model_copy(update={"abstained": True}), settings)


def test_cached_request_writes_a_trace_line_and_costs_nothing(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    first = c.post("/route", json={"text": CAPITAL}).json()
    hit = c.post("/route", json={"text": CAPITAL}).json()
    assert hit["cached"] is True and hit["cache"]["age_s"] >= 0 and hit["metrics"]["model_calls"] == 0
    assert tracer.find(hit["request_id"])["cached"] is True
    assert "Instant: cached from a few seconds ago" in [t["text"] for t in vm.answer_tags(vm.normalize(hit))]
    fresh = c.post("/route", json={"text": CAPITAL, "no_cache": True}).json()
    assert fresh["cached"] is False and fresh["request_id"] != first["request_id"]


def test_compare_with_a_cached_side_shows_its_original_numbers(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    c.post("/route", json={"text": CAPITAL})
    hit = vm.normalize(c.post("/route", json={"text": CAPITAL}).json())
    base = vm.normalize(c.post("/baseline?mode=baseline_strong", json={"text": CAPITAL}).json())
    assert hit["cached"] and not base["cached"]
    rows = {r["label"]: r for r in vm.compare_rows(hit, base)}
    assert rows["MODEL CALLS"]["a_text"] == vm.fmt_int(hit["original_metrics"]["model_calls"]) != "0"
    assert rows["LATENCY"]["a_text"] == vm.fmt_ms(hit["original_metrics"]["total_latency_ms"])
    assert vm.run_metrics(hit)["total_latency_ms"] == hit["original_metrics"]["total_latency_ms"]


# ================================================================ C. the benchmark stays honest

def test_benchmark_forces_cache_and_fallback_off_whatever_the_env_says(tracer, tmp_path):
    from tests.test_benchmark import CASES
    s = load_settings(env(NEUROROUTE_FALLBACK="true"))
    assert s.fallback_enabled
    router = NeuroRouter(s, trace_logger=tracer)
    router.answer_cache = AnswerCache()
    said: list[str] = []
    out = tmp_path / "run"
    run_benchmark(router, [c for c in load_cases(CASES) if c.id == "S01"], [Mode.baseline_small], out,
                  cases_path=CASES, log=said.append)
    assert router.answer_cache is None and not router.settings.fallback_enabled
    assert not router.executor.settings.fallback_enabled and not router.escalator.settings.fallback_enabled
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert meta["cache"] is False and meta["fallback"] is False
    assert any("fallback switched OFF" in line for line in said) and any("cache switched OFF" in line for line in said)


# ================================================================ E. public demo protection

def public(settings, **over):
    return settings.model_copy(update={"public_demo": PublicDemoSettings(enabled=True, **over)})


def public_client(settings, tracer, *, clock=None, per_minute=6, per_day=300, factory=None, **kw):
    s = public(settings, max_requests_per_minute=per_minute, max_requests_per_day=per_day)
    limiter = DemoLimiter(per_minute, per_day, clock=clock) if clock else None
    router = NeuroRouter(apply_public_caps(s), trace_logger=tracer, adapter_factory=factory) if factory else None
    app = create_app(s, trace_logger=tracer, limiter=limiter, router=router, **kw)
    return TestClient(app, raise_server_exceptions=False), app


def test_public_demo_env_vars(settings):
    s = load_settings(env(NEUROROUTE_PUBLIC_DEMO="true", DEMO_MAX_REQUESTS_PER_MINUTE="4",
                          DEMO_MAX_REQUESTS_PER_DAY="50"))
    pd = s.public_demo
    assert pd.enabled and (pd.max_requests_per_minute, pd.max_requests_per_day) == (4, 50)
    assert not settings.public_demo.enabled                       # locally (default): off
    assert (settings.public_demo.max_requests_per_minute, settings.public_demo.max_requests_per_day) == (6, 300)


def test_per_minute_limit_is_global_and_cache_hits_are_free(settings, tracer):
    now = [1_000_000.0]
    c, app = public_client(settings, tracer, clock=lambda: now[0], per_minute=2)
    assert c.post("/route", json={"text": "what is 2+2?"}).status_code == 200
    assert c.post("/route", json={"text": "what is 2+2?"}).json()["cached"] is True     # free: not counted
    assert c.post("/route", json={"text": "what is 3+3?"}).status_code == 200
    now[0] += 10
    r = c.post("/route", json={"text": "what is 4+4?"})
    body = r.json()
    assert r.status_code == 429 and body["type"] == "demo_busy" and body["retry_after_s"] == 50.0
    assert body["title"] == "A few people are using the demo right now."
    assert body["explanation"] == "To stay inside the free AI limits, the demo answers a few questions per minute."
    assert body["what_to_try"] == "Try again in 50 s."
    assert c.post("/baseline?mode=baseline_strong", json={"text": "what is 5+5?"}).status_code == 429   # same count
    now[0] += 51
    assert c.post("/route", json={"text": "what is 4+4?"}).status_code == 200
    assert app.state.demo_limiter.stats()["used_today"] == 3


def test_per_day_limit_and_it_resets_the_next_utc_day(settings, tracer):
    now = [datetime(2026, 12, 6, 23, 50, tzinfo=timezone.utc).timestamp()]
    c, _ = public_client(settings, tracer, clock=lambda: now[0], per_day=2)
    for q in ("a?", "b?"):
        assert c.post("/route", json={"text": f"what is {q}"}).status_code == 200
        now[0] += 61
    body = c.post("/route", json={"text": "what is c?"}).json()
    assert body["type"] == "demo_daily_limit" and body["title"] == "Today's demo limit has been reached."
    assert body["explanation"] == "This free demo answers up to 2 questions a day to stay free."
    assert body["what_to_try"] == "The Benchmark and Traces pages still work, and the demo video shows the full flow."
    now[0] += 600                                                   # past midnight UTC
    assert c.post("/route", json={"text": "what is c?"}).status_code == 200


def test_a_request_refused_before_any_model_call_is_not_counted(settings, tracer):
    c, app = public_client(settings, tracer, clock=lambda: 1_000_000.0, per_minute=1)
    bad = base64.b64encode(b"not an image").decode()
    assert c.post("/route", json={"text": "look", "image_b64": bad}).json()["type"] == "image_invalid"
    assert app.state.demo_limiter.stats()["used_last_minute"] == 0
    assert c.post("/route", json={"text": "what is 2+2?"}).status_code == 200


def test_local_mode_has_no_demo_limits(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer, use_cache=False))
    assert all(c.post("/route", json={"text": f"what is {i}+1?"}).status_code == 200 for i in range(8))
    assert c.get("/health").json()["public_demo"] == {"enabled": False, "max_text_chars": 8000}
    assert c.post("/memory/reset?confirm=true").status_code == 200


def test_public_input_caps(settings, tracer):
    capped = apply_public_caps(public(settings))
    assert capped.app.analyzer.max_text_chars == 2000 and capped.app.analyzer.max_image_bytes == 3_000_000
    assert capped.app.audio.max_mb == 5 and capped.app.audio.max_seconds == 60
    small = settings.model_copy(update={"app": settings.app.model_copy(update={
        "analyzer": settings.app.analyzer.model_copy(update={"max_text_chars": 500})})})
    assert apply_public_caps(public(small)).app.analyzer.max_text_chars == 500     # never raised
    c, _ = public_client(settings, tracer)
    r = c.post("/route", json={"text": "x" * 2001})
    assert r.status_code == 400 and r.json()["type"] == "input_too_long"
    assert r.json()["explanation"] == "It is 2001 characters; the limit is 2000."
    assert c.post("/route", json={"text": "what is 2+2? " + "x" * 1980}).status_code == 200
    big = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"\0" * 3_000_000).decode()
    assert c.post("/route", json={"text": "look", "image_b64": big}).json()["type"] == "image_invalid"
    assert c.get("/health").json()["public_demo"]["max_text_chars"] == 2000
    # locally the normal limit (8000) still applies
    assert TestClient(create_app(settings, trace_logger=tracer)).post(
        "/route", json={"text": "what is 2+2? " + "x" * 2500}).status_code == 200


def test_public_audio_caps(tracer):
    from tests.audio_fixtures import LONG_WAV_B64, audio_env
    s = public(load_settings(audio_env()))
    c = TestClient(create_app(s, trace_logger=tracer), raise_server_exceptions=False)
    big = base64.b64encode(b"\0" * 5_000_001).decode()
    assert c.post("/route", json={"audio_b64": big, "audio_format": "mp3"}).json()["type"] == "audio_too_large"
    assert c.post("/route", json={"audio_b64": LONG_WAV_B64, "audio_format": "wav"}).json()["type"] == "audio_too_long"


def test_memory_reset_is_403_in_public_mode(settings, tracer):
    c, _ = public_client(settings, tracer)
    r = c.post("/memory/reset?confirm=true")
    body = r.json()
    assert r.status_code == 403 and body["type"] == "demo_admin_off"
    assert body["title"] == "This action is turned off in the public demo."


def test_traces_api_lists_only_the_ids_asked_for_in_public_mode(settings, tracer):
    c, _ = public_client(settings, tracer)
    a = c.post("/route", json={"text": "what is 2+2?"}).json()["request_id"]
    c.post("/route", json={"text": "what is 3+3?"})
    assert c.get("/traces").json()["traces"] == []                                  # nothing without ids
    mine = c.get("/traces", params={"ids": a}).json()["traces"]
    assert [t["request_id"] for t in mine] == [a]
    local = TestClient(create_app(settings, trace_logger=tracer))
    assert len(local.get("/traces").json()["traces"]) == 2                           # locally: everything


class PublicFake(FakeClient):
    def __init__(self, data, **kw):
        data = copy.deepcopy(data)
        data["health"]["public_demo"] = {"enabled": True, "max_text_chars": 2000, "used_today": 3, "per_day": 300,
                                         "used_last_minute": 1, "per_minute": 6}
        super().__init__(data, **kw)
        self.trace_ids: list = []

    def traces(self, limit=50, ids=None):
        self.trace_ids.append(ids)
        return copy.deepcopy(self.data["traces"][:limit])           # a careless API: the dashboard filters too


def test_traces_view_shows_only_this_sessions_requests_in_public_mode(monkeypatch):
    from tests.test_dashboard_app import _view
    fake = PublicFake(mock_responses())
    mine = fake.data["traces"][0]["request_id"]
    at = _view(monkeypatch, fake, "traces")
    at.session_state["my_ids"] = [mine]
    at.run()
    assert not at.exception
    page = unescape(_html(at))
    assert "Only your own requests are shown. The server forgets everything when it restarts." in page
    assert fake.trace_ids[-1] == [mine]
    others = [t["request_id"] for t in fake.data["traces"][1:]]
    assert mine in page and not any(o in page for o in others)


def test_session_cap_view():
    assert vm.session_limit_view([0.0] * 14, now=10.0, limit=15) is None
    v = vm.session_limit_view([0.0] * 14, now=10.0, limit=15, need=2)             # Compare counts 2
    assert v["kind"] == "session_limit"
    assert v["explain"] == "To keep this free demo fair for everyone, each visitor gets 15 questions per 10 minutes."
    assert v["try"] == "Try again in 10 min."
    assert vm.session_limit_view([0.0] * 15, now=601.0, limit=15) is None          # 10 minutes later


def test_session_cap_in_the_dashboard(monkeypatch):
    monkeypatch.setenv("DEMO_SESSION_LIMIT", "2")
    fake = PublicFake(mock_responses())
    at = _app(monkeypatch, fake).run()
    at.button(key="chip_0").click().run()
    at.button(key="go_route").click().run()
    at.button(key="go_compare").click().run()                         # 1 + 2 = 3 > 2: refused, nothing sent
    assert len(fake.route_calls) == 1 and not fake.baseline_calls
    page = unescape(_html(at))
    assert "each visitor gets 2 questions per 10 minutes" in page and "Try again in 10 min." in page
    at.button(key="go_route").click().run()                           # 1 + 1 = 2: allowed
    assert len(fake.route_calls) == 2


def test_no_session_cap_locally(monkeypatch):
    monkeypatch.setenv("DEMO_SESSION_LIMIT", "1")
    fake = FakeClient(mock_responses())
    at = _app(monkeypatch, fake).run()
    at.button(key="chip_0").click().run()
    for _ in range(3):
        at.button(key="go_route").click().run()
    assert len(fake.route_calls) == 3


def test_access_code_is_asked_once_before_routing(monkeypatch):
    monkeypatch.setenv("DEMO_ACCESS_CODE", "kestrel-42")
    fake = FakeClient(mock_responses())
    at = _app(monkeypatch, fake).run()
    assert not [b for b in at.button if b.key == "go_route"]
    at.text_input(key="access_code_input").input("wrong").run()
    at.button(key="unlock").click().run()
    assert "That access code isn't right." in unescape(_html(at)) and "kestrel-42" not in unescape(_html(at))
    at.text_input(key="access_code_input").input("kestrel-42").run()
    at.button(key="unlock").click().run()
    assert at.button(key="go_route") is not None and not at.exception


def test_benchmark_view_stays_open_with_an_access_code(monkeypatch):
    from tests.test_dashboard_app import _view
    monkeypatch.setenv("DEMO_ACCESS_CODE", "kestrel-42")
    at = _view(monkeypatch, FakeClient(mock_responses()), "benchmark").run()
    assert not at.exception and "access code" not in unescape(_html(at)).lower()


def test_status_strip_public_count_and_groq_requests_left():
    health = {"mock": False, "roles": {"small": {"provider": "groq"}},
              "providers": {"groq": {"key_set": True, "rate_limited_s_ago": None, "requests_left": {"openai/gpt-oss-120b": 13987}}},
              "public_demo": {"enabled": True, "used_today": 42, "per_day": 300}}
    items = {i["label"]: i["value"] for i in vm.status_strip(health)}
    assert items["MODE"] == "REAL" and items["GROQ"] == "OK"
    assert items["DEMO QUESTIONS TODAY"] == "42 / 300" and items["GROQ REQUESTS LEFT TODAY"] == "gpt-oss-120b 13,987"
    health["public_demo"]["enabled"] = False
    assert "DEMO QUESTIONS TODAY" not in {i["label"] for i in vm.status_strip(health)}
    mock = vm.status_strip({**health, "mock": True})
    assert mock[1]["value"].startswith("MOCK") and "GROQ REQUESTS LEFT TODAY" not in str(mock)


def test_groq_remaining_requests_header_is_recorded():
    throttle = Throttle(6000, sleep=lambda s: None)
    raw = SimpleNamespace(headers={"x-ratelimit-remaining-requests": "13987", "authorization": "secret"},
                          parse=lambda: resp("Canberra."))
    client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
        create=lambda **k: pytest.fail("the raw call is used"),
        with_raw_response=SimpleNamespace(create=lambda **k: raw))))
    a = OpenAICompatAdapter(role=ModelRole.small, provider="groq", model="m", base_url="http://unused",
                            api_key=FAKE_KEY, settings=AdapterSettings(), throttle=throttle, client=client)
    assert a.complete(build_messages("x")).text == "Canberra."
    status = throttle.status()
    assert status["requests_left"] == {"m": 13987} and "secret" not in json.dumps(status)
    err429 = HTTPError(429, BUSY_MSG)
    err429.response = SimpleNamespace(headers={"x-ratelimit-remaining-requests": "0"})
    client.chat.completions.with_raw_response.create = lambda **k: (_ for _ in ()).throw(err429)
    a.complete(build_messages("x"))
    assert throttle.status()["requests_left"] == {"m": 0}


def test_groq_requests_left_is_kept_per_model():
    """Real check 2026-12-06: Groq counts each model's daily requests separately; one shared number showed the count
    of whichever model was called last."""
    throttle = Throttle(6000, sleep=lambda s: None)

    def adapter(model, left):
        raw = SimpleNamespace(headers={"x-ratelimit-remaining-requests": str(left)}, parse=lambda: resp("ok"))
        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(
            with_raw_response=SimpleNamespace(create=lambda **k: raw))))
        return OpenAICompatAdapter(role=ModelRole.small, provider="groq", model=model, base_url="http://unused",
                                   api_key=FAKE_KEY, settings=AdapterSettings(), throttle=throttle, client=client)
    adapter("openai/gpt-oss-20b", 998).complete(build_messages("x"))
    adapter("openai/gpt-oss-120b", 995).complete(build_messages("x"))
    adapter("openai/gpt-oss-20b", 997).complete(build_messages("x"))       # the newest count for that model wins
    assert throttle.status()["requests_left"] == {"openai/gpt-oss-20b": 997, "openai/gpt-oss-120b": 995}
    health = {"mock": False, "roles": {"small": {"provider": "groq"}},
              "providers": {"groq": {"key_set": True, **throttle.status()}}}
    item = next(i for i in vm.status_strip(health) if i["label"] == "GROQ REQUESTS LEFT TODAY")
    assert item == {"label": "GROQ REQUESTS LEFT TODAY", "value": "gpt-oss-120b 995 · gpt-oss-20b 997", "tone": "ok"}
    low = {**health, "providers": {"groq": {"key_set": True, "requests_left": {"a/x": 900, "a/y": 12}}}}
    assert next(i for i in vm.status_strip(low) if i["label"].startswith("GROQ REQ"))["tone"] == "warn"


def test_health_public_demo_count(settings, tracer):
    c, _ = public_client(settings, tracer, clock=lambda: 1_000_000.0)
    c.post("/route", json={"text": "what is 2+2?"})
    pd = c.get("/health").json()["public_demo"]
    assert pd["enabled"] and pd["used_today"] == 1 and pd["per_day"] == 300
    assert ErrorType.demo_busy.value == "demo_busy"
