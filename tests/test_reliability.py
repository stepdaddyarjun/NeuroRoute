"""Reliability session, Part A: every failure has a type and plain words; fallback, cache, pacing, benchmark fairness.

All offline: fake OpenAI clients and scripted adapters, mock settings, no network.
"""
from __future__ import annotations

import base64
import json
import threading
import time
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from neuroroute.adapters.base import build_messages
from neuroroute.adapters.factory import FallbackAdapter, create_adapter, provider_throttle
from neuroroute.adapters.mock import MockAdapter
from neuroroute.adapters.openai_compat import OpenAICompatAdapter, classify_exception
from neuroroute.adapters.throttle import Throttle, ThrottleWaitTooLong
from neuroroute.api.cache import AnswerCache, cacheable
from neuroroute.api.main import create_app
from neuroroute.benchmark.dataset import load_cases
from neuroroute.benchmark.runner import (UnfairRunError, assert_fair_conditions, benchmark_settings, run_benchmark)
from neuroroute.core.config import AdapterSettings, load_settings
from neuroroute.core.errors import CATALOGUE, ErrorType, error_info
from neuroroute.core.schemas import (BudgetAllocation, CallStatus, LLMCallResult, Mode, ModelRole, NodeStatus,
                                     NodeType, RouteRequest, TerminationReason)
from neuroroute.execution.executor import NodeOutput
from neuroroute.execution.graph import NeuroRouter, failure_info
from neuroroute.observability.tracing import TraceLogger
from neuroroute.planning.budget import BudgetManager
from tests.conftest import env

FAKE_KEY = "gsk_" + "Z" * 32
CAPITAL = "What is the capital of Australia?"
HIGH_RISK = ("A contractor's laptop with customer data was stolen. What must we do under Kestrel's IT security "
             "policy, and are we legally required to notify customers?")
SUPPORTED = json.dumps({"verdict": "supported", "issues": []})


# ---------------------------------------------------------------- fakes

def resp(text, finish="stop", pout=20, pin=50):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
                           usage=SimpleNamespace(prompt_tokens=pin, completion_tokens=pout,
                                                 completion_tokens_details=None))


class HTTPError(Exception):
    def __init__(self, status: int, msg: str = "error", retry_after: str | None = None):
        super().__init__(msg)
        self.status_code = status
        self.response = SimpleNamespace(headers={"retry-after": retry_after} if retry_after else {})


class Client:
    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        out = self.outcomes.pop(0) if len(self.outcomes) > 1 else self.outcomes[0]
        if isinstance(out, BaseException):
            raise out
        return out


def real_adapter(outcomes, *, model="openai/gpt-oss-120b", effort=None, throttle=None, provider="groq",
                 role=ModelRole.strong):
    client = Client(outcomes)
    a = OpenAICompatAdapter(role=role, provider=provider, model=model, base_url="http://unused", api_key=FAKE_KEY,
                            settings=AdapterSettings(), throttle=throttle or Throttle(6000, sleep=lambda s: None),
                            client=client, reasoning_effort=effort, sleep=lambda s: None)
    return a, client


def ok(text, **kw):
    return {"status": CallStatus.ok, "text": text, "finish_reason": "stop", **kw}


def err(kind, msg="HTTP 429: rate limit reached", **kw):
    return {"status": CallStatus.error, "error": msg, "error_type": kind, **kw}


class Fake:
    """A scripted adapter. `script` is SHARED by every adapter the factory makes for the role (the executor makes
    a new adapter per node), each call takes the next outcome, the last one repeats."""
    mock = False

    def __init__(self, role, provider, model, script):
        self.role, self.provider, self.model, self.script = role, provider, model, script
        self.reasoning_effort = None

    def complete(self, messages, **kw):
        o = self.script.pop(0) if len(self.script) > 1 else self.script[0]
        return LLMCallResult(role=self.role, provider=self.provider, model=self.model,
                             **{"input_tokens": 100, "output_tokens": 40, "latency_ms": 5.0, **o})


class Factory:
    def __init__(self, **scripts):
        self.scripts = {ModelRole(k): list(v) for k, v in scripts.items()}
        self.calls: list[ModelRole] = []

    def __call__(self, role, settings):
        self.calls.append(role)
        default = [ok(SUPPORTED)] if role == ModelRole.verifier else \
            [ok("The capital of Australia is Canberra, and the policy says to report it to IT security.")]
        return Fake(role, "groq", settings.model_for(role), self.scripts.setdefault(role, default))


@pytest.fixture
def router(settings, tracer):
    def make(factory=None, s=None, **kw):
        return NeuroRouter(s or settings, trace_logger=tracer, **({"adapter_factory": factory} if factory else {}),
                           **kw)
    return make


# ---------------------------------------------------------------- A1 empty answer after reasoning

def test_qwen_also_steps_low_to_none():
    a, client = real_adapter([resp("", "length", 512), resp("Fine.")], model="qwen/qwen3.8-27b", effort="low")
    r = a.complete(build_messages("x"))
    assert [c.get("reasoning_effort") for c in client.calls] == ["low", "none"] and r.text == "Fine."


def test_gpt_oss_has_nothing_below_low():
    a, client = real_adapter([resp("", "length", 512)], effort="low")
    a.complete(build_messages("x"))
    assert len(client.calls) == 1


def test_empty_then_retry_empty_fails_as_empty_after_reasoning(router):
    empty = ok("", finish_reason="length", output_tokens=4096)
    t = router(Factory(small=[empty])).baseline(RouteRequest(text=CAPITAL), Mode.baseline_small)
    node = next(r for r in t.node_results if r.type == NodeType.llm_small)
    assert node.status == NodeStatus.failed and node.error_type == "empty_after_reasoning"
    assert t.error_info.type == "empty_after_reasoning"
    assert t.error_info.title == "The AI model ran out of space while thinking."


def test_empty_stop_is_a_bad_response(router):
    t = router(Factory(small=[ok("", finish_reason="stop")])).baseline(RouteRequest(text=CAPITAL), Mode.baseline_small)
    assert t.error_info.type == "bad_response"


# ---------------------------------------------------------------- A2 truncated

def test_truncated_answer_is_kept_marked_and_lowers_confidence(router):
    cut = ok("Canberra is the capital of Australia, and it was chosen as a compromise betw",
             finish_reason="length", truncated=True)
    t = router(Factory(small=[cut], medium=[cut], strong=[cut])).route(RouteRequest(text=CAPITAL))
    assert t.final_answer.startswith("Canberra") and not t.abstained
    assert any(r.truncated for r in t.node_results)
    assert "truncated" in {n.type for n in t.notes}
    assert "cut off because it hit the length limit" in next(n.text for n in t.notes if n.type == "truncated")
    ev = t.confidence_signals["evaluations"][0]
    assert next(s for s in ev["signals"] if s["name"] == "output_validity")["value"] < 1.0


# ---------------------------------------------------------------- A6/A7 error classification in the adapter

@pytest.mark.parametrize("exc,expected", [
    (HTTPError(429, "Rate limit reached for model on requests per minute (RPM)"), "rate_limited"),
    (HTTPError(429, "Rate limit reached for model on tokens per day (TPD)"), "quota_exhausted"),
    (HTTPError(429, "slow down", retry_after="3600"), "quota_exhausted"),
    (HTTPError(429, "slow down"), "rate_limited"),
    (HTTPError(401, "Invalid API Key"), "invalid_key"),
    (HTTPError(403, "forbidden"), "invalid_key"),
    (HTTPError(404, "The model `x` does not exist"), "model_not_found"),
    (HTTPError(400, "The model `x` has been decommissioned"), "model_not_found"),
    (HTTPError(400, "Request blocked by safety settings"), "content_blocked"),
    (HTTPError(400, "messages: field required"), "bad_request"),
    (HTTPError(500, "internal"), "provider_down"),
    (HTTPError(503, "unavailable"), "provider_down"),
    (openai.APITimeoutError(request=httpx.Request("POST", "http://unused")), "timeout"),
    (openai.APIConnectionError(request=httpx.Request("POST", "http://unused")), "provider_down"),
])
def test_every_provider_failure_gets_an_error_type(exc, expected):
    a, client = real_adapter([exc])
    r = a.complete(build_messages("x"))
    assert r.status == CallStatus.error and r.error_type == expected and r.text is None
    assert FAKE_KEY not in (r.error or "")


@pytest.mark.parametrize("status,calls", [(401, 1), (403, 1), (404, 1), (400, 1), (500, 3), (429, 3)])
def test_only_429_and_5xx_are_retried(status, calls):
    a, client = real_adapter([HTTPError(status)])
    a.complete(build_messages("x"))
    assert len(client.calls) == calls


def test_quota_is_not_retried_and_keeps_retry_after():
    a, client = real_adapter([HTTPError(429, "tokens per day (TPD)", retry_after="900")])
    r = a.complete(build_messages("x"))
    assert len(client.calls) == 1 and r.error_type == "quota_exhausted" and r.retry_after_s == 900


def test_safety_block_finish_reason_is_content_blocked_and_not_retried():
    a, client = real_adapter([resp(None, "content_filter")])
    r = a.complete(build_messages("x"))
    assert r.status == CallStatus.error and r.error_type == "content_blocked" and len(client.calls) == 1


@pytest.mark.parametrize("bad", [SimpleNamespace(choices=[], usage=None),
                                 SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=["x"]),
                                                                          finish_reason="stop")], usage=None)])
def test_malformed_reply_is_bad_response(bad):
    a, _ = real_adapter([bad])
    r = a.complete(build_messages("x"))
    assert r.status == CallStatus.error and r.error_type == "bad_response"


def test_classify_unknown_exception():
    assert classify_exception(RuntimeError("??"), None) == ErrorType.unknown


# ---------------------------------------------------------------- A6 pacing

def test_concurrent_requests_queue_instead_of_overlapping():
    t = Throttle(300)          # one slot every 0.2 s
    done: list[float] = []
    lock = threading.Lock()

    def worker():
        t.wait()
        with lock:
            done.append(time.monotonic())
    threads = [threading.Thread(target=worker) for _ in range(3)]
    for th in threads:
        th.start()
    for th in threads:
        th.join()
    done.sort()
    assert all(b - a >= 0.18 for a, b in zip(done, done[1:]))      # each one waited for its own slot


def test_a_long_queue_fails_fast_as_rate_limited():
    throttle = Throttle(1, sleep=lambda s: None)       # one call per minute
    a, client = real_adapter([resp("first")], throttle=throttle)
    assert a.complete(build_messages("x")).status == CallStatus.ok
    r = a.complete(build_messages("x"))                # the next slot is ~60 s away > 20 s
    assert r.error_type == "rate_limited" and 55 <= r.retry_after_s <= 60 and len(client.calls) == 1
    with pytest.raises(ThrottleWaitTooLong):
        throttle.wait(20)


def test_a_429_makes_other_requests_on_that_provider_hold_back():
    throttle = Throttle(6000, sleep=lambda s: None)
    a, _ = real_adapter([HTTPError(429, "busy", retry_after="120")], throttle=throttle)
    assert a.complete(build_messages("x")).error_type == "rate_limited"
    b, client_b = real_adapter([resp("never sent")], throttle=throttle)
    r = b.complete(build_messages("y"))
    assert r.error_type == "rate_limited" and client_b.calls == []          # no second 429, failed fast
    assert throttle.status()["rate_limited_s_ago"] is not None


def test_a_daily_quota_429_makes_later_requests_fail_fast_as_quota_exhausted():
    throttle = Throttle(6000, sleep=lambda s: None)
    a, _ = real_adapter([HTTPError(429, "tokens per day (TPD)", retry_after="900")], throttle=throttle)
    assert a.complete(build_messages("x")).error_type == "quota_exhausted"
    b, client_b = real_adapter([resp("never sent")], throttle=throttle)
    assert b.complete(build_messages("y")).error_type == "quota_exhausted" and client_b.calls == []


def test_roles_on_one_provider_share_one_throttle():
    assert provider_throttle("groq", 25) is provider_throttle("groq", 25)


# ---------------------------------------------------------------- A3 provider fallback

def fallback(primary_script, backup_script):
    primary = Fake(ModelRole.strong, "groq", "openai/gpt-oss-120b", primary_script)
    made: list[Fake] = []

    def make_backup():
        made.append(Fake(ModelRole.strong, "gemini", "gemini-3-flash-preview", backup_script))
        return made[-1]
    return FallbackAdapter(primary, make_backup), made


def test_429_then_fallback_succeeds_and_records_both_sides():
    adapter, made = fallback([err("rate_limited")], [ok("Canberra.")])
    r = adapter.complete(build_messages("x"))
    assert r.status == CallStatus.ok and r.text == "Canberra." and len(made) == 1
    assert (r.fallback_from, r.fallback_to, r.fallback_reason) == (
        "groq:openai/gpt-oss-120b", "gemini:gemini-3-flash-preview", "rate_limited")
    first, second = r.fallback_attempts
    assert (first.provider, first.status, first.error_type) == ("groq", CallStatus.error, "rate_limited")
    assert (second.provider, second.status) == ("gemini", CallStatus.ok)
    assert r.input_tokens == 200 and r.output_tokens == 80 and r.requests == 2


@pytest.mark.parametrize("kind", ["invalid_key", "bad_request", "content_blocked", "model_not_found"])
def test_no_fallback_for_errors_a_new_provider_would_not_fix(kind):
    adapter, made = fallback([err(kind, "HTTP 401: bad key")], [ok("never")])
    r = adapter.complete(build_messages("x"))
    assert made == [] and r.error_type == kind and r.fallback_from is None


@pytest.mark.parametrize("kind", ["rate_limited", "quota_exhausted", "provider_down", "timeout"])
def test_fallback_on_busy_or_down(kind):
    adapter, made = fallback([err(kind)], [ok("ok")])
    assert adapter.complete(build_messages("x")).fallback_reason == kind and len(made) == 1


def test_backup_also_fails_keeps_both_errors():
    adapter, _ = fallback([err("rate_limited")], [err("provider_down", "HTTP 503: down")])
    r = adapter.complete(build_messages("x"))
    assert r.status == CallStatus.error and r.error_type == "provider_down"
    assert "HTTP 429" in r.error and "HTTP 503" in r.error and r.fallback_to.startswith("gemini")


def test_unusable_backup_is_not_used_and_says_why():
    primary = Fake(ModelRole.strong, "groq", "m", [err("rate_limited")])
    adapter = FallbackAdapter(primary, lambda: pytest.fail("must not build the backup"),
                              ["Missing GEMINI_API_KEY (needed by the backup ...)"])
    r = adapter.complete(build_messages("x"))
    assert r.error_type == "rate_limited" and "backup not used: Missing GEMINI_API_KEY" in r.error


def test_budget_prices_each_fallback_side_at_its_own_model(settings, prices):
    adapter, _ = fallback([err("rate_limited")], [ok("ok")])
    r = adapter.complete(build_messages("x"))
    alloc = BudgetAllocation(preset="normal", **settings.app.budgets["normal"].model_dump())
    b = BudgetManager(alloc, prices)
    cost = b.charge(r)
    expected = (prices.reference_cost("openai/gpt-oss-120b", 100, 40)[0]
                + prices.reference_cost("gemini-3-flash-preview", 100, 40)[0])
    assert b.model_calls == 2 and cost == pytest.approx(expected)


def real_env(**kw):
    return load_settings(env(NEUROROUTE_MOCK="false", GROQ_API_KEY=FAKE_KEY, GEMINI_API_KEY="AIza" + "Q" * 30, **kw))


def test_factory_wraps_only_real_roles_with_a_backup():
    s = real_env(STRONG_LLM_FALLBACK_PROVIDER="gemini", STRONG_LLM_FALLBACK_MODEL="gemini-3-flash-preview")
    assert isinstance(create_adapter(ModelRole.strong, s), FallbackAdapter)
    assert isinstance(create_adapter(ModelRole.small, s), OpenAICompatAdapter)              # no backup set
    off = s.model_copy(update={"fallback_enabled": False})
    assert isinstance(create_adapter(ModelRole.strong, off), OpenAICompatAdapter)
    mock = load_settings(env(STRONG_LLM_FALLBACK_PROVIDER="gemini", STRONG_LLM_FALLBACK_MODEL="g"))
    assert isinstance(create_adapter(ModelRole.strong, mock), MockAdapter)                  # never a mock fallback
    assert load_settings(env(NEUROROUTE_FALLBACK="false")).fallback_enabled is False


def test_fallback_problems_name_the_env_var():
    s = load_settings(env(NEUROROUTE_MOCK="false", GROQ_API_KEY=FAKE_KEY,
                          STRONG_LLM_FALLBACK_PROVIDER="gemini", STRONG_LLM_FALLBACK_MODEL="g"))
    assert any("GEMINI_API_KEY" in p for p in s.fallback_problems(ModelRole.strong))
    half = load_settings(env(STRONG_LLM_FALLBACK_PROVIDER="gemini"))
    assert "must both be set" in half.fallback_problems(ModelRole.strong)[0]


def test_fallback_through_the_router_tags_the_node_and_the_answer(router):
    def factory(role, settings):
        primary = Fake(role, "groq", settings.model_for(role), [err("rate_limited")])
        return FallbackAdapter(primary, lambda: Fake(role, "gemini", "gemini-3-flash-preview",
                                                     [ok("The capital of Australia is Canberra.")]))
    t = router(factory).route(RouteRequest(text=CAPITAL))
    node = next(r for r in t.node_results if r.type == NodeType.llm_small)
    assert node.status == NodeStatus.executed and node.fallback_reason == "rate_limited"
    assert len(node.fallback_attempts) == 2 and "backup" in node.reason
    texts = [n.text for n in t.notes if n.type == "fallback_used"]
    assert texts == ["Answered by backup model (Gemini) because Groq was busy"]
    assert t.budget.model_calls_used == 2


# ---------------------------------------------------------------- A7 every error type reaches the trace

@pytest.mark.parametrize("kind", ["rate_limited", "quota_exhausted", "timeout", "provider_down", "invalid_key",
                                  "model_not_found", "content_blocked", "bad_response", "bad_request"])
def test_each_provider_error_becomes_a_plain_error_card(router, kind):
    f = Factory(small=[err(kind, f"raw {kind} detail {FAKE_KEY}", retry_after_s=42.0)],
                medium=[err(kind, f"raw {kind} detail")], strong=[err(kind, f"raw {kind} detail")])
    for t in (router(f).route(RouteRequest(text=CAPITAL)),
              router(f).baseline(RouteRequest(text=CAPITAL), Mode.baseline_small)):
        assert t.error_info is not None and t.error_info.type == kind
        assert t.error_info.title == CATALOGUE[ErrorType(kind)][0] and t.error_info.what_to_try
        assert FAKE_KEY not in t.error_info.detail and f"raw {kind} detail" in t.error_info.detail


def test_rate_limited_card_says_how_long_to_wait():
    info = error_info("rate_limited", "HTTP 429", retry_after_s=42.4)
    assert info.what_to_try == "Try again in about 42 seconds." and info.retry_after_s == 42.4
    assert error_info("rate_limited").what_to_try == "Try again in about 30 seconds."
    assert error_info("no-such-type").type == "unknown"


def test_budget_exhausted_reaches_the_error_card():
    from neuroroute.core.schemas import BudgetSnapshot
    alloc = BudgetAllocation(preset="minimal", max_model_calls=1, max_escalations=1, max_total_tokens=10,
                             max_cost_usd=0.001, latency_deadline_ms=1000)
    snap = BudgetSnapshot(allocation=alloc, model_calls_used=1, escalations_used=0, input_tokens_used=5,
                          output_tokens_used=5, estimated_cost_usd=0.0, billed_cost_usd=0.0, elapsed_ms=1.0,
                          remaining_model_calls=0, remaining_tokens=0, remaining_cost_usd=0.0, remaining_ms=0.0,
                          exhausted_reasons=["model calls 1/1"])
    info = failure_info([], TerminationReason.budget_exhausted, snap, "no answer produced")
    assert info.type == "budget_exhausted" and info.title == "Stopped to stay within the cost limit."
    assert "model calls 1/1" in info.detail


def test_budget_stop_after_an_answer_is_a_note(router):
    f = Factory(small=[ok("I'm not sure, I don't know that.")])
    t = router(f).route(RouteRequest(text=CAPITAL, budget_preset="minimal"))
    assert t.termination_reason == TerminationReason.budget_exhausted and t.final_answer
    assert "budget_exhausted" in {n.type for n in t.notes}


def test_verifier_failed_answer_shown_not_verified_and_confidence_lowered(router):
    good = Factory(verifier=[ok(SUPPORTED)])
    broken = Factory(verifier=[err("provider_down", "HTTP 503: down")])
    t_ok = router(good).route(RouteRequest(text=HIGH_RISK))
    t_bad = router(broken).route(RouteRequest(text=HIGH_RISK))
    assert t_bad.final_answer and not t_bad.abstained
    assert "not_verified" in {n.type for n in t_bad.notes}
    assert "not_verified" not in {n.type for n in t_ok.notes}
    first_ok = t_ok.confidence_signals["evaluations"][0]["score"]
    first_bad = t_bad.confidence_signals["evaluations"][0]["score"]
    assert first_bad < first_ok


def test_escalation_failed_keeps_the_original_answer(router):
    f = Factory(small=[ok("I'm not sure, I don't know that.")], medium=[err("rate_limited")])
    t = router(f).route(RouteRequest(text=CAPITAL))
    assert t.escalation_count == 1 and t.final_answer == "I'm not sure, I don't know that."
    note = next(n for n in t.notes if n.type == "escalation_failed")
    assert note.text == "Tried a stronger model but it failed: The free AI service is busy right now."


def test_retrieval_empty_is_a_note_not_an_error(router):
    r = router(Factory())
    calls = []

    def no_match(node, analysis, outputs):
        calls.append(node.id)
        return NodeOutput(status=NodeStatus.executed, text="", data={"relevant": False, "relevance": 0.05,
                                                                     "reason": "no relevant chunk"})
    r.executor.components[NodeType.retrieve] = no_match
    t = r.baseline(RouteRequest(text=CAPITAL), Mode.baseline_small)       # baselines always retrieve
    assert calls and t.final_answer and t.error_info is None
    assert next(n.text for n in t.notes if n.type == "retrieval_empty") == \
        "No matching company documents found, answered from general knowledge."


def test_calculator_failure_falls_back_to_the_llm_with_a_note(router):
    r = router(Factory(small=[ok("17 times 23 plus 5 is 396.")], medium=[ok("17 times 23 plus 5 is 396.")]))

    def broken(node, analysis, outputs):
        raise ValueError("calculator exploded")
    r.executor.components[NodeType.calculator] = broken
    t = r.route(RouteRequest(text="What is 17 * 23 + 5?"))
    assert t.final_answer and "396" in t.final_answer
    assert "calculator_failed" in {n.type for n in t.notes}


def test_trace_write_failure_never_blocks_the_answer(settings):
    class BrokenTracer(TraceLogger):
        def write(self, trace):
            raise OSError("disk full")
    t = NeuroRouter(settings, trace_logger=BrokenTracer(), adapter_factory=Factory()).route(RouteRequest(text=CAPITAL))
    assert t.final_answer and "trace_write_failed" in {n.type for n in t.notes}


def test_memory_unavailable_never_blocks_the_answer(settings, tracer):
    r = NeuroRouter(settings, trace_logger=tracer, adapter_factory=Factory())

    def broken_lookup(*a, **k):
        raise OSError("memory file locked")
    r.memory.lookup = broken_lookup
    t = r.route(RouteRequest(text=CAPITAL, use_memory=True))
    assert t.final_answer and "memory_unavailable" in {n.type for n in t.notes}
    assert t.initial_plan.memory is None


def test_retried_note_on_a_lower_effort_retry(router):
    from neuroroute.core.schemas import EffortAttempt
    attempts = [EffortAttempt(reasoning_effort="high", status=CallStatus.ok, empty=True),
                EffortAttempt(reasoning_effort="medium", status=CallStatus.ok)]
    f = Factory(small=[ok("Canberra is the capital of Australia.", retried_reason="empty_after_reasoning",
                          effort_attempts=attempts)])
    t = router(f).route(RouteRequest(text=CAPITAL))
    assert next(n for n in t.notes if n.type == "retried_lower_effort").text == "Retried with less thinking"


# ---------------------------------------------------------------- API: input errors, keys, unexpected errors

@pytest.fixture
def client(settings, tracer):
    return TestClient(create_app(settings, trace_logger=tracer))


def test_input_empty_and_too_long_are_400_with_the_limit(client):
    r = client.post("/route", json={"text": "  "})
    assert r.status_code == 400 and r.json()["type"] == "input_empty"
    r = client.post("/route", json={"text": "x" * 8001})
    body = r.json()
    assert r.status_code == 400 and body["type"] == "input_too_long"
    assert body["explanation"] == "It is 8001 characters; the limit is 8000."
    assert body["what_to_try"] == "Shorten it to 8000 characters or fewer."


def test_image_invalid_says_what_is_wrong(client):
    r = client.post("/route", json={"text": "hi", "image_b64": base64.b64encode(b"plain text").decode()})
    body = r.json()
    assert r.status_code == 400 and body["type"] == "image_invalid" and "PNG" in body["explanation"]
    big = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 3_000_001).decode()
    body = client.post("/route", json={"text": "hi", "image_b64": big}).json()
    assert body["type"] == "image_invalid" and "the limit is 3000000" in body["explanation"]


def test_image_without_a_vision_model_is_image_invalid(tracer):
    s = load_settings(env(NEUROROUTE_MOCK="false", GROQ_API_KEY=FAKE_KEY, VISION_LLM_MODEL=""))
    png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"0" * 64).decode()
    r = TestClient(create_app(s, trace_logger=tracer)).post("/route", json={"text": "what is this?", "image_b64": png})
    body = r.json()
    assert r.status_code == 400 and body["type"] == "image_invalid" and "VISION_LLM" in body["detail"]


def test_missing_key_names_the_env_var_never_a_value(tracer):
    s = load_settings(env(NEUROROUTE_MOCK="false"))
    body = TestClient(create_app(s, trace_logger=tracer)).post("/route", json={"text": CAPITAL}).json()
    assert body["type"] == "missing_key" and "GROQ_API_KEY" in body["detail"]
    assert body["title"] == "This model isn't set up correctly."


def test_unexpected_error_is_a_card_not_a_stack_trace(settings, tracer):
    class Boom(NeuroRouter):
        def route(self, req, **kw):
            raise RuntimeError(f"kaboom {FAKE_KEY}")
    app = create_app(settings, trace_logger=tracer, router=Boom(settings, trace_logger=tracer))
    r = TestClient(app, raise_server_exceptions=False).post("/route", json={"text": CAPITAL})
    body = r.json()
    assert r.status_code == 500 and body["type"] == "unknown" and "Traceback" not in r.text and FAKE_KEY not in r.text


def test_route_response_carries_error_info_and_notes(settings, tracer):
    f = Factory(small=[err("rate_limited", retry_after_s=12.0)], medium=[err("rate_limited")],
                strong=[err("rate_limited")])
    app = create_app(settings, trace_logger=tracer, router=NeuroRouter(settings, trace_logger=tracer,
                                                                       adapter_factory=f))
    body = TestClient(app).post("/route", json={"text": CAPITAL}).json()
    assert body["error_info"]["type"] == "rate_limited" and body["notes"] == [] and body["cached"] is False


def test_health_shows_provider_busy_state_and_fallbacks(tracer):
    s = load_settings(env(STRONG_LLM_FALLBACK_PROVIDER="gemini", STRONG_LLM_FALLBACK_MODEL="gemini-3-flash-preview",
                          GROQ_API_KEY=FAKE_KEY))
    provider_throttle("groq", 25).mark_rate_limited()
    body = TestClient(create_app(s, trace_logger=tracer)).get("/health").json()
    assert body["providers"]["groq"]["rate_limited_s_ago"] is not None and body["providers"]["groq"]["key_set"]
    assert body["fallbacks"]["strong"]["provider"] == "gemini" and body["fallback_enabled"] is True
    assert body["cache"]["enabled"] is True and FAKE_KEY not in json.dumps(body)


# ---------------------------------------------------------------- A4 answer cache

def test_cache_miss_then_hit_is_free_and_labelled(client, tracer):
    first = client.post("/route", json={"text": CAPITAL}).json()
    assert first["cached"] is False and first["metrics"]["model_calls"] >= 1
    hit = client.post("/route", json={"text": "  what is THE capital of   australia? "}).json()   # normalised
    assert hit["cached"] is True and hit["final_answer"] == first["final_answer"]
    assert hit["metrics"]["model_calls"] == 0 and hit["metrics"]["estimated_cost_usd"] == 0
    assert hit["original_metrics"] == first["metrics"]
    assert hit["cache"]["original_request_id"] == first["request_id"] != hit["request_id"]
    assert hit["notes"][0]["type"] == "cached"
    assert hit["notes"][0]["text"] == "Instant: same question answered a few seconds ago"
    written = tracer.find(hit["request_id"])
    assert written["cached"] is True and written["cached_from_request_id"] == first["request_id"]
    assert written["node_results"] == [] and written["estimated_cost_usd"] == 0


def test_no_cache_runs_fresh(client):
    client.post("/route", json={"text": CAPITAL})
    fresh = client.post("/route", json={"text": CAPITAL, "no_cache": True}).json()
    assert fresh["cached"] is False and fresh["metrics"]["model_calls"] >= 1


def test_cache_key_includes_mode_budget_and_memory(client):
    client.post("/route", json={"text": CAPITAL})
    assert client.post("/baseline?mode=baseline_small", json={"text": CAPITAL}).json()["cached"] is False
    assert client.post("/route", json={"text": CAPITAL, "budget_preset": "tight"}).json()["cached"] is False
    assert client.post("/route", json={"text": CAPITAL, "use_memory": False}).json()["cached"] is False
    assert client.post("/baseline?mode=baseline_small", json={"text": CAPITAL}).json()["cached"] is True


def test_errors_are_never_cached(settings, tracer):
    f = Factory(small=[err("rate_limited")], medium=[err("rate_limited")], strong=[err("rate_limited")])
    app = create_app(settings, trace_logger=tracer, router=NeuroRouter(settings, trace_logger=tracer,
                                                                       adapter_factory=f))
    c = TestClient(app)
    c.post("/route", json={"text": CAPITAL})
    n = len(f.calls)
    assert c.post("/route", json={"text": CAPITAL}).json()["cached"] is False and len(f.calls) > n
    assert len(app.state.cache) == 0


def test_cache_off_never_caches(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer, use_cache=False))
    c.post("/route", json={"text": CAPITAL})
    assert c.post("/route", json={"text": CAPITAL}).json()["cached"] is False


def test_cache_ttl_and_size_limit():
    now = [0.0]
    cache = AnswerCache(ttl_s=3600, max_entries=2, clock=lambda: now[0])
    trace = SimpleNamespace()
    cache.put("a", trace)
    now[0] = 3599
    assert cache.get("a") is not None
    now[0] = 3601
    assert cache.get("a") is None                                  # expired after 1 hour
    for k in "xyz":
        cache.put(k, trace)
    assert len(cache) == 2 and cache.get("x") is None              # oldest dropped first


def test_mock_result_is_never_cacheable_in_real_mode(settings, router):
    t = router(Factory()).route(RouteRequest(text=CAPITAL))
    assert cacheable(t, settings)
    assert not cacheable(t, real_env())                            # trace.mock=True, server real
    assert not cacheable(t.model_copy(update={"low_confidence": True}), settings)


# ---------------------------------------------------------------- A5 benchmark stays honest

def test_benchmark_refuses_fallback_or_cache(settings, tracer, tmp_path):
    from tests.test_benchmark import CASES
    cases = [c for c in load_cases(CASES) if c.id == "S01"]
    with pytest.raises(UnfairRunError, match="fallback is ON"):
        run_benchmark(NeuroRouter(settings, trace_logger=tracer), cases, [Mode.baseline_small], tmp_path / "r",
                      cases_path=CASES, log=lambda s: None)
    r = NeuroRouter(benchmark_settings(settings), trace_logger=tracer)
    r.answer_cache = AnswerCache()
    with pytest.raises(UnfairRunError, match="cache"):
        assert_fair_conditions(r)


def test_benchmark_records_cache_and_fallback_off(settings, tracer, tmp_path):
    from tests.test_benchmark import CASES
    cases = [c for c in load_cases(CASES) if c.id == "S01"]
    out = tmp_path / "run"
    run_benchmark(NeuroRouter(benchmark_settings(settings), trace_logger=tracer), cases, [Mode.baseline_small], out,
                  cases_path=CASES, log=lambda s: None)
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert meta["cache"] is False and meta["fallback"] is False


def test_benchmark_script_builds_fallback_off_settings():
    src = open("scripts/run_benchmark.py", encoding="utf-8").read()
    assert "benchmark_settings(load_settings())" in src
