"""Final Prompt 7, part B: the OpenAI-compatible endpoint, tested with the official openai SDK over
httpx.ASGITransport (in process: no network). Mock mode."""
from __future__ import annotations

import asyncio
import importlib.util
from pathlib import Path

import httpx
import openai
import pytest
from fastapi.testclient import TestClient
from openai import AsyncOpenAI

from tests.conftest import env
from neuroroute.api import openai_api as oa
from neuroroute.api.demo_limits import DemoLimiter
from neuroroute.api.main import create_app
from neuroroute.api.public import ClientLimiter
from neuroroute.core.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
CODE = "bearer-code-9182"
HEADERS = ("x-neuroroute-route", "x-neuroroute-cost-usd", "x-neuroroute-p-correct", "x-neuroroute-request-id")


def make_app(tracer, public: bool = False, code: str | None = CODE, per_minute: int = 10, global_pm: int = 100):
    extra = {"NEUROROUTE_PUBLIC_API": "true"} if public else {}
    if public and code:
        extra["DEMO_ACCESS_CODE"] = code
    return create_app(load_settings(env(**extra)), trace_logger=tracer, use_cache=False,
                      limiter=DemoLimiter(global_pm, 1000) if public else None,
                      client_limiter=ClientLimiter(per_minute, 100) if public else None)


def run(app, fn, api_key: str = "anything"):
    async def go():
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://neuroroute.test") as hc:
            client = AsyncOpenAI(base_url="http://neuroroute.test/v1", api_key=api_key, http_client=hc, max_retries=0)
            return await fn(client)
    return asyncio.run(go())


def ask(text: str = "Hi there! How are you?", **kw):
    async def fn(client):
        return await client.chat.completions.with_raw_response.create(
            model="neuroroute-auto", messages=[{"role": "user", "content": text}], **kw)
    return fn


def test_sdk_chat_completion_works_with_headers(tracer):
    raw = run(make_app(tracer), ask("Explain who is eligible for parental leave and how long it lasts."))
    comp = raw.parse()
    assert comp.object == "chat.completion" and comp.model == "neuroroute-auto"
    assert comp.choices[0].message.role == "assistant"
    assert comp.choices[0].message.content.startswith("[MOCK]")
    assert comp.usage.total_tokens == comp.usage.prompt_tokens + comp.usage.completion_tokens > 0
    for h in HEADERS:
        assert raw.headers.get(h), h
    assert "llm_" in raw.headers["x-neuroroute-route"]
    assert float(raw.headers["x-neuroroute-cost-usd"]) >= 0
    p = raw.headers["x-neuroroute-p-correct"]
    assert p == "unknown" or 0.0 <= float(p) <= 1.0
    assert raw.headers["x-neuroroute-mock"] == "true"
    assert comp.id == f"chatcmpl-{raw.headers['x-neuroroute-request-id']}"
    extra = comp.model_extra["neuroroute"]
    assert extra["mock"] is True and "estimated" in extra["cost_note"]
    # the security headers every response gets
    assert raw.headers["x-content-type-options"] == "nosniff"


def test_request_is_traced_like_route(tracer):
    raw = run(make_app(tracer), ask("What is 18% of 2,450?"))
    rid = raw.headers["x-neuroroute-request-id"]
    assert tracer.find(rid) is not None


def test_models_list(tracer):
    async def fn(client):
        return [m.id async for m in client.models.list()]
    assert run(make_app(tracer), fn) == ["neuroroute-auto"]


def test_stream_true_is_a_clear_400(tracer):
    with pytest.raises(openai.BadRequestError) as e:
        run(make_app(tracer), ask(stream=True))
    assert e.value.status_code == 400 and "streaming is not supported" in str(e.value)
    assert e.value.body["code"] == "stream_not_supported"


def test_unknown_model_image_and_empty_are_refused(tracer):
    app = make_app(tracer)

    async def wrong_model(client):
        return await client.chat.completions.create(model="gpt-4o", messages=[{"role": "user", "content": "hi"}])
    with pytest.raises(openai.NotFoundError):
        run(app, wrong_model)

    async def image(client):
        return await client.chat.completions.create(model="neuroroute-auto", messages=[{"role": "user", "content": [
            {"type": "text", "text": "what is this?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}]}])
    with pytest.raises(openai.BadRequestError) as e:
        run(app, image)
    assert "only text" in str(e.value)

    async def empty(client):
        return await client.chat.completions.create(model="neuroroute-auto",
                                                    messages=[{"role": "system", "content": "be nice"}])
    with pytest.raises(openai.BadRequestError):
        run(app, empty)


def test_text_parts_and_last_user_message(tracer):
    app = make_app(tracer)

    async def fn(client):
        return await client.chat.completions.create(model="neuroroute-auto", messages=[
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "first question"},
            {"role": "assistant", "content": "first answer"},
            {"role": "user", "content": [{"type": "text", "text": "What is the capital"},
                                         {"type": "text", "text": "of Australia?"}]}])
    comp = run(app, fn)
    assert "capital" in comp.choices[0].message.content and "first question" not in comp.choices[0].message.content


def test_lambda_header(tracer):
    app = make_app(tracer)
    raw = run(app, ask("Compare TCP and UDP", extra_headers={"X-NeuroRoute-Lambda": "500"}))
    assert raw.parse().choices[0].message.content
    with pytest.raises(openai.BadRequestError):
        run(app, ask("hi", extra_headers={"X-NeuroRoute-Lambda": "lots"}))
    with pytest.raises(openai.BadRequestError):
        run(app, ask("hi", extra_headers={"X-NeuroRoute-Lambda": "-1"}))


def test_bearer_is_required_in_public_mode(tracer):
    app = make_app(tracer, public=True)
    with pytest.raises(openai.AuthenticationError) as e:
        run(app, ask(), api_key="wrong")
    assert e.value.status_code == 401 and e.value.body["code"] == "access_code_required"
    raw = run(app, ask(), api_key=CODE)
    assert raw.parse().choices[0].message.content.startswith("[MOCK]")

    async def models(client):
        return [m.id async for m in client.models.list()]
    with pytest.raises(openai.AuthenticationError):
        run(app, models, api_key="wrong")
    assert run(app, models, api_key=CODE) == ["neuroroute-auto"]


def test_public_mode_without_a_configured_code_fails_closed(tracer):
    app = make_app(tracer, public=True, code=None)
    with pytest.raises(openai.AuthenticationError):
        run(app, ask(), api_key="any-guess")


def test_public_mode_keeps_caps_and_limits(tracer):
    app = make_app(tracer, public=True, per_minute=2)
    with pytest.raises(openai.BadRequestError) as e:
        run(app, ask("x" * 2001), api_key=CODE)           # the public 2,000-character cap, as /route
    assert e.value.body["code"] == "input_too_long"
    # wrong tokens use up the visitor's per-minute slots (no fast guessing)
    c = TestClient(app)
    bad = {"Authorization": "Bearer nope"}
    body = {"model": "neuroroute-auto", "messages": [{"role": "user", "content": "hi"}]}
    codes = [c.post("/v1/chat/completions", json=body, headers=bad).status_code for _ in range(3)]
    assert codes == [401, 401, 429]


def test_global_demo_limit_applies(tracer):
    app = make_app(tracer, public=True, global_pm=1)
    run(app, ask("question one"), api_key=CODE)
    with pytest.raises(openai.RateLimitError) as e:
        run(app, ask("question two"), api_key=CODE)
    assert e.value.body["code"] == "demo_busy"


def test_answers_are_redacted(tracer):
    key = "gsk_" + "A1b2C3d4E5f6G7h8I9j0K1l2M3n4O5p6Q7r8S9t0U1v2W3x4"
    raw = run(make_app(tracer), ask(f"my key is {key} what is it?"))
    assert key not in raw.text


def test_bad_json_is_openai_shaped(tracer):
    c = TestClient(make_app(tracer))
    r = c.post("/v1/chat/completions", content=b"{nope", headers={"Content-Type": "application/json"})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_json"
    r = c.post("/v1/chat/completions", json={"model": "neuroroute-auto", "messages": []})
    assert r.status_code == 400 and "messages" in r.json()["error"]["message"]


def test_example_client_is_five_lines_of_change_base_url():
    text = (ROOT / "examples" / "openai_client.py").read_text(encoding="utf-8")
    assert 'base_url="http://127.0.0.1:8000/v1"' in text and 'model="neuroroute-auto"' in text
    code = [ln for ln in text.split('"""')[2].splitlines() if ln.strip()]
    assert len(code) <= 9          # 5 lines of client code + the import and the Windows console fix


def test_example_client_runs_against_the_app(tracer, monkeypatch):
    """examples/openai_client.py, pointed at the in-process app instead of a server."""
    app = make_app(tracer)
    real = openai.OpenAI
    tc = TestClient(app)          # the sync SDK needs a sync client: TestClient is an httpx.Client

    def patched(**kw):
        return real(**{**kw, "http_client": tc, "max_retries": 0})
    monkeypatch.setattr(openai, "OpenAI", patched)
    lines = []
    monkeypatch.setattr("builtins.print", lambda *a, **k: lines.append(" ".join(map(str, a))))
    spec = importlib.util.spec_from_file_location("openai_client_example", ROOT / "examples" / "openai_client.py")
    spec.loader.exec_module(importlib.util.module_from_spec(spec))
    assert lines[0].startswith("[MOCK]") and "x-neuroroute-route" in lines[1]


def test_helpers():
    assert oa.bearer("Bearer abc") == "abc" and oa.bearer("Basic abc") is None and oa.bearer(None) is None
    assert oa.bearer("Bearer ") is None
    assert oa.bearer_ok("abc", "abc") and not oa.bearer_ok("abd", "abc") and not oa.bearer_ok(None, "abc")
    assert oa.parse_lambda(None) is None and oa.parse_lambda("12.5") == 12.5
    with pytest.raises(oa.ChatInputError):
        oa.parse_lambda("nan")
