"""Session 1 bug sweep (4f): every ERROR_TEXT kind in dashboard/viewmodel.py is REACHABLE (some real code path
produces it) and shows a title, one sentence and a what-to-try line.

Each kind is triggered through the code that really produces it: the adapter's error classifier, the executor's
empty-answer / retry-budget path, the router's failure_info, the API, and the dashboard's client. The test fails
if a kind exists that nothing can produce (dead wording), or a produced kind has no wording. Offline.
"""
from __future__ import annotations

import base64
from types import SimpleNamespace

import httpx
import openai
import pytest
from fastapi.testclient import TestClient

from dashboard import viewmodel as vm
from neuroroute.adapters.openai_compat import classify_exception
from neuroroute.adapters.throttle import ThrottleWaitTooLong
from neuroroute.api.main import config_error_type, create_app
from neuroroute.core.config import load_settings
from neuroroute.core.schemas import NodeResult, NodeStatus, NodeType, TerminationReason
from neuroroute.adapters.mock import MockAdapter
from neuroroute.core.schemas import ModelRole
from neuroroute.execution import graph as graph_mod
from neuroroute.execution.graph import failure_info
from tests.audio_fixtures import LONG_WAV_B64, SILENCE_B64, TONE_B64, audio_env
from tests.conftest import env


class HTTPErr(Exception):
    def __init__(self, status: int, msg: str):
        super().__init__(msg)
        self.status_code = status
        self.response = SimpleNamespace(headers={})


def _api_kinds(settings, tracer) -> dict[str, str]:
    c = TestClient(create_app(settings, trace_logger=tracer), raise_server_exceptions=False)
    big = settings.app.analyzer.max_text_chars + 1
    return {
        "input_empty": c.post("/route", json={}).json()["type"],
        "input_too_long": c.post("/route", json={"text": "x" * big}).json()["type"],
        "image_invalid": c.post("/route", json={"text": "hi", "image_b64": base64.b64encode(b"nope").decode()}
                                ).json()["type"],
        "invalid_request": c.post("/route", content=b"{", headers={"content-type": "application/json"}).json()["type"],
        "not_found": c.get("/traces/req_nope").json()["type"],
    }


def _audio_kinds(settings, tracer, monkeypatch) -> dict[str, str]:
    """Session 2: every audio kind, through the real API (voice input on, and off for audio_not_configured)."""
    s = load_settings(audio_env())
    c = TestClient(create_app(s, trace_logger=tracer, use_cache=False), raise_server_exceptions=False)
    off = TestClient(create_app(settings, trace_logger=tracer), raise_server_exceptions=False)
    wav = {"audio_b64": TONE_B64, "audio_format": "wav", "use_memory": False}
    big = base64.b64encode(b"\0" * 5_000_001).decode()
    out = {
        "audio_invalid": c.post("/route", json={**wav, "audio_format": "aiff"}).json()["type"],
        "audio_too_large": c.post("/route", json={**wav, "audio_b64": big, "audio_format": "mp3"}).json()["type"],
        "audio_too_long": c.post("/route", json={**wav, "audio_b64": LONG_WAV_B64}).json()["type"],
        "empty_transcript": c.post("/route", json={**wav, "audio_b64": SILENCE_B64}).json()["error_info"]["type"],
        "plan_needs_text": c.post("/plan", json=wav).json()["type"],
        "audio_not_configured": off.post("/route", json=wav).json()["type"],
    }
    monkeypatch.setattr(graph_mod, "create_audio_adapter",
                        lambda _s: MockAdapter(ModelRole.audio, "whisper-large-v3-turbo", fail_with="HTTP 503"))
    out["transcription_failed"] = c.post("/route", json=wav).json()["error_info"]["type"]
    return out


def _demo_kinds(settings, tracer) -> dict[str, str]:
    """Session 3: the public demo's limits, through the real API in public mode (1 per minute, 2 per day)."""
    from neuroroute.api.demo_limits import DemoLimiter
    from neuroroute.core.config import PublicDemoSettings
    clock = [1_000_000.0]
    s = settings.model_copy(update={"public_demo": PublicDemoSettings(enabled=True)})
    c = TestClient(create_app(s, trace_logger=tracer, use_cache=False,
                              limiter=DemoLimiter(1, 2, clock=lambda: clock[0])), raise_server_exceptions=False)
    c.post("/route", json={"text": "what is 2+2?", "use_memory": False})
    busy = c.post("/route", json={"text": "what is 3+3?", "use_memory": False}).json()["type"]
    clock[0] += 61
    c.post("/route", json={"text": "what is 4+4?", "use_memory": False})
    clock[0] += 61
    daily = c.post("/route", json={"text": "what is 5+5?", "use_memory": False}).json()["type"]
    admin = c.post("/memory/reset?confirm=true").json()["type"]
    return {"demo_busy": busy, "demo_daily_limit": daily, "demo_admin_off": admin}


def _public_api_kinds(settings, tracer) -> dict[str, str]:
    """Final Prompt 3: per-visitor limits (1 per minute, 2 per day) and the /plan/live rate limit."""
    from neuroroute.api.demo_limits import DemoLimiter
    from neuroroute.api.public import ClientLimiter
    from neuroroute.core.config import PublicDemoSettings
    clock = [1_000_000.0]
    s = settings.model_copy(update={"public_demo": PublicDemoSettings(enabled=True, public_api=True)})
    c = TestClient(create_app(s, trace_logger=tracer, use_cache=False, limiter=DemoLimiter(100, 100),
                              client_limiter=ClientLimiter(1, 2, clock=lambda: clock[0])),
                   raise_server_exceptions=False)
    c.post("/route", json={"text": "what is 2+2?", "use_memory": False})
    busy = c.post("/route", json={"text": "what is 3+3?", "use_memory": False}).json()["type"]
    clock[0] += 61
    c.post("/route", json={"text": "what is 4+4?", "use_memory": False})
    clock[0] += 61
    daily = c.post("/route", json={"text": "what is 5+5?", "use_memory": False}).json()["type"]
    fast = [c.post("/plan/live", json={"text": "hi"}) for _ in range(20)][-1].json()["type"]
    # Final Prompt 4: DEMO_REQUIRE_ACCESS without the X-Demo-Code header
    gated = settings.model_copy(update={"public_demo": PublicDemoSettings(enabled=True, public_api=True,
                                                                          require_code=True)})
    g = TestClient(create_app(gated, trace_logger=tracer, use_cache=False), raise_server_exceptions=False)
    code = g.post("/route", json={"text": "what is 6+6?", "use_memory": False}).json()["type"]
    return {"client_busy": busy, "client_daily_limit": daily, "too_fast": fast, "access_code_required": code}


def _missing_key_kind(tracer, monkeypatch) -> str:
    for var in ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_COMPATIBLE_API_KEY"):
        monkeypatch.delenv(var, raising=False)
    s = load_settings(env(NEUROROUTE_MOCK="false"))
    c = TestClient(create_app(s, trace_logger=tracer), raise_server_exceptions=False)
    return c.post("/route", json={"text": "hello"}).json()["type"]


def _failed(kind: str) -> NodeResult:
    return NodeResult(node_id="n1", type=NodeType.llm_small, status=NodeStatus.failed, reason="x", error="x",
                      error_type=kind)


def produced(settings, tracer, monkeypatch) -> dict[str, str]:
    """{kind: how it was produced} for every kind some real code path emits."""
    out: dict[str, str] = {}
    request = httpx.Request("POST", "http://unused.invalid/v1/chat/completions")
    adapter_cases = {
        "rate_limited": (HTTPErr(429, "Rate limit reached ... requests per minute (RPM)"), None),
        "quota_exhausted": (HTTPErr(429, "Rate limit reached ... tokens per day (TPD)"), None),
        "timeout": (openai.APITimeoutError(request=request), None),
        "provider_down": (openai.APIConnectionError(request=request), None),
        "invalid_key": (HTTPErr(401, "Invalid API Key"), None),
        "model_not_found": (HTTPErr(404, "model does not exist"), None),
        "content_blocked": (HTTPErr(400, "blocked by safety system"), None),
        "bad_request": (HTTPErr(400, "max_tokens too large"), None),
        "bad_response": (ValueError("no choices"), None),
        "unknown": (RuntimeError("odd"), None),
    }
    for kind, (exc, ra) in adapter_cases.items():
        out[classify_exception(exc, ra).value] = "adapter classify_exception"
    out[classify_exception(ThrottleWaitTooLong(9999), None).value] = "throttle (very long wait)"
    out[config_error_type("STRONG_LLM_PROVIDER 'nope' is not a known provider").value] = "API ConfigError"
    out[_missing_key_kind(tracer, monkeypatch)] = "API, real mode without a key"
    for kind in _api_kinds(settings, tracer).values():
        out[kind] = "API input check"
    for kind in _audio_kinds(settings, tracer, monkeypatch).values():
        out[kind] = "API audio check / router audio stop"
    # router: a failed node's own type wins; with no failed node the stop reason decides
    out[failure_info([_failed("empty_after_reasoning")], TerminationReason.unrecoverable_error, None, None).type] = \
        "executor: empty answer after reasoning"
    out[failure_info([], TerminationReason.budget_exhausted, None, "x").type] = "router: budget stop"
    out[failure_info([], TerminationReason.deadline_exceeded, None, "x").type] = "router: deadline stop"
    for kind in _demo_kinds(settings, tracer).values():
        out[kind] = "API public demo limits"
    for kind in _public_api_kinds(settings, tracer).values():
        out[kind] = "API public-API per-visitor limits / preview rate"
    # dashboard: the per-visitor soft cap (Session 3)
    out[vm.session_limit_view([0.0] * 15, now=1.0, limit=15)["kind"]] = "dashboard per-visitor cap"
    # dashboard: the API is not running
    out[vm.api_error_view({"kind": "offline", "message": "No API is answering"})["kind"]] = "dashboard client"
    return out


def test_every_error_kind_is_reachable_and_complete(settings, tracer, monkeypatch):
    made = produced(settings, tracer, monkeypatch)
    assert set(made) == set(vm.ERROR_TEXT), {"never produced": sorted(set(vm.ERROR_TEXT) - set(made)),
                                             "no wording": sorted(set(made) - set(vm.ERROR_TEXT))}
    for kind in made:
        v = vm.error_view(kind)
        assert v["kind"] == kind
        for field in ("title", "explain", "try", "short"):
            text = (v[field] or "").strip()
            assert text and "{" not in text and text not in ("-", "—"), (kind, field, text)
        assert v["title"].endswith((".", "?", "!")) and v["explain"].endswith((".", "?", "!")), kind


@pytest.mark.parametrize("kind", sorted(vm.ERROR_TEXT))
def test_every_kind_renders_as_a_card(kind):
    from html import unescape

    from dashboard.components.ui import failure_html
    page = unescape(failure_html(vm.error_view(kind, "raw detail")))
    v = vm.error_view(kind)
    assert v["title"] in page and v["explain"] in page and v["try"] in page
