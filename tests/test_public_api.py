"""Final Prompt 3, section F: the public-safe API (NEUROROUTE_PUBLIC_API=true). Mock mode, no network."""
from __future__ import annotations

import json

from fastapi.testclient import TestClient

from tests.conftest import env
from neuroroute.api.demo_limits import DemoLimiter
from neuroroute.api.main import create_app
from neuroroute.api.public import CSP, ClientLimiter, token_hash
from neuroroute.core.config import load_settings
from neuroroute.core.redact import redact

CODE = "open-sesame-4711"


def public_app(tracer, *, trust_proxy: bool = False, per_minute: int = 2, per_day: int = 40, global_pm: int = 100,
               clock=None, **kw):
    s = load_settings(env(NEUROROUTE_PUBLIC_API="true", DEMO_ACCESS_CODE=CODE,
                          NEUROROUTE_TRUST_PROXY="true" if trust_proxy else "false"))
    lim = ClientLimiter(per_minute, per_day, **({"clock": clock} if clock else {}))
    return create_app(s, trace_logger=tracer, use_cache=False, limiter=DemoLimiter(global_pm, 1000),
                      client_limiter=lim, **kw)


def q(i: int) -> dict:
    return {"text": f"what is {i}+1?", "use_memory": False}


def test_public_api_turns_on_every_public_demo_protection(tracer):
    s = load_settings(env(NEUROROUTE_PUBLIC_API="true"))
    assert s.public_demo.enabled and s.public_demo.public_api
    c = TestClient(create_app(s, trace_logger=tracer))
    r = c.post("/route", json={"text": "x" * 2001})
    assert r.status_code == 400 and r.json()["type"] == "input_too_long"
    h = c.get("/health").json()["public_demo"]
    assert h["public_api"] and h["client_per_minute"] == 4 and h["client_per_day"] == 40 and h["max_streams"] == 4


def test_per_client_limit_ignores_forwarded_for_without_proxy_trust(tracer):
    c = TestClient(public_app(tracer, per_minute=2))
    codes = [c.post("/route", json=q(i), headers={"X-Forwarded-For": f"10.0.0.{i}"}).status_code for i in range(3)]
    assert codes == [200, 200, 429]           # a faked header does not make a new visitor
    r = c.post("/route", json=q(9), headers={"X-Forwarded-For": "10.9.9.9"})
    assert r.status_code == 429 and r.json()["type"] == "client_busy" and r.json()["retry_after_s"] >= 1


def test_per_client_limit_uses_first_forwarded_for_with_proxy_trust(tracer):
    c = TestClient(public_app(tracer, trust_proxy=True, per_minute=2))
    a = {"X-Forwarded-For": "203.0.113.1, 10.0.0.1"}
    b = {"X-Forwarded-For": "203.0.113.2, 10.0.0.1"}
    assert [c.post("/route", json=q(i), headers=a).status_code for i in range(3)] == [200, 200, 429]
    assert c.post("/route", json=q(5), headers=b).status_code == 200     # another visitor


def test_per_client_daily_limit(tracer):
    t = [1_000_000.0]
    c = TestClient(public_app(tracer, per_minute=10, per_day=2, clock=lambda: t[0]))
    assert c.post("/route", json=q(1)).status_code == 200
    assert c.post("/route", json=q(2)).status_code == 200
    r = c.post("/route", json=q(3))
    assert r.status_code == 429 and r.json()["type"] == "client_daily_limit"


def test_access_code_lifts_only_the_per_client_limit(tracer):
    c = TestClient(public_app(tracer, per_minute=1, global_pm=3))
    good = {"X-Demo-Code": CODE}
    assert c.post("/route", json=q(1)).status_code == 200
    assert c.post("/route", json=q(2)).json()["type"] == "client_busy"
    assert c.post("/route", json=q(3), headers={"X-Demo-Code": "wrong"}).json()["type"] == "client_busy"
    assert c.post("/route", json=q(4), headers=good).status_code == 200
    assert c.post("/route", json=q(5), headers=good).status_code == 200
    r = c.post("/route", json=q(6), headers=good)               # the GLOBAL limit (3/min) still applies
    assert r.status_code == 429 and r.json()["type"] == "demo_busy"


def test_access_code_is_a_redacted_secret(tracer):
    from neuroroute.core.redact import redact_obj
    public_app(tracer)
    assert CODE not in redact(f"the code is {CODE}")
    assert redact_obj({"access_token": "abc"})["access_token"] != "abc"        # other token keys stay redacted
    assert redact_obj({"view_token": "abc"})["view_token"] == "abc"


def test_refused_input_does_not_count_for_the_client(tracer):
    c = TestClient(public_app(tracer, per_minute=1))
    bad = c.post("/route", json={"text": "what is this?", "image_b64": "not-base64!!"})
    assert bad.status_code == 400
    assert c.post("/route", json=q(1)).status_code == 200


def test_cache_hit_is_free_for_the_client(tracer):
    s = load_settings(env(NEUROROUTE_PUBLIC_API="true"))
    c = TestClient(create_app(s, trace_logger=tracer, client_limiter=ClientLimiter(1, 40)))
    assert c.post("/route", json=q(1)).status_code == 200
    again = c.post("/route", json=q(1))
    assert again.status_code == 200 and again.json()["cached"] is True


def test_trace_needs_its_view_token_publicly(tracer):
    c = TestClient(public_app(tracer))
    body = c.post("/route", json={**q(1), "request_id": "pub_1"}).json()
    token = body["view_token"]
    assert len(token) >= 20
    assert c.get("/traces/pub_1").status_code == 404
    assert c.get("/traces/pub_1?token=wrong-token").status_code == 404
    ok = c.get(f"/traces/pub_1?token={token}")
    assert ok.status_code == 200 and ok.json()["trace"]["request_id"] == "pub_1"
    assert "view_token_sha256" not in ok.json()["trace"]
    rec = tracer.find("pub_1")
    assert rec["view_token_sha256"] == token_hash(token) and token not in json.dumps(rec)   # only the hash stored
    assert c.get("/traces/nope?token=" + token).status_code == 404


def test_local_traces_still_open_without_token(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer, use_cache=False))
    body = c.post("/route", json={**q(1), "request_id": "loc_1"}).json()
    assert body["view_token"]
    assert c.get("/traces/loc_1").status_code == 200
    assert c.get("/traces").status_code == 200


def test_admin_list_and_docs_are_off_publicly(tracer):
    c = TestClient(public_app(tracer))
    c.post("/route", json=q(1))
    assert c.get("/traces").status_code == 404
    assert c.get("/traces?ids=a,b").status_code == 404
    assert c.post("/memory/reset?confirm=true").status_code == 404
    assert c.get("/docs").status_code == 404 and c.get("/openapi.json").status_code == 404
    stats = c.get("/memory/stats").json()
    assert "path" not in stats and "ignored_lines" not in stats and "records" in stats


def test_docs_stay_on_locally(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    assert c.get("/openapi.json").status_code == 200


def test_security_headers_on_every_response_and_no_cors(tracer, settings):
    for app in (public_app(tracer), create_app(settings, trace_logger=tracer)):
        c = TestClient(app)
        for r in (c.get("/health", headers={"Origin": "https://evil.example"}), c.get("/traces/none"),
                  c.post("/plan/live", json={"text": "hi"}), c.post("/route", json={"text": ""})):
            assert r.headers["content-security-policy"] == CSP
            assert r.headers["x-content-type-options"] == "nosniff"
            assert r.headers["referrer-policy"] == "no-referrer"
            assert "access-control-allow-origin" not in r.headers
        with c.stream("POST", "/route/stream", json={"text": "Hi there", "use_memory": False}) as r:
            "".join(r.iter_text())
            assert r.headers["content-security-policy"] == CSP
    assert "data: blob:" in CSP and "default-src 'self'" in CSP


def test_ops_live_has_no_prompt_text(tracer):
    secret_q = "Zebra marmalade quantum 8812: what is 2+2?"
    c = TestClient(public_app(tracer, per_minute=10))
    for body in ({"text": secret_q, "use_memory": False}, {"text": "Hi there", "use_memory": False}):
        assert c.post("/route", json=body).status_code == 200
    c.post("/baseline?mode=baseline_strong", json={"text": "Hi there"})
    ops = c.get("/ops/live").json()
    dump = json.dumps(ops).lower()
    assert "zebra" not in dump and "marmalade" not in dump and "hi there" not in dump
    assert ops["requests"] == 3 and sum(ops["by_category"].values()) == 3
    assert ops["by_category"].get("fixed_pipeline") == 1
    assert 1 <= len(ops["last_decisions"]) <= 20
    d = ops["last_decisions"][0]
    assert set(d) == {"time", "mode", "category", "tier", "node_types", "ms", "estimated_cost_usd", "mock",
                      "cached", "stop_rule"}
    assert ops["latency_ms"]["p50"] is not None and ops["latency_ms"]["p95"] is not None
    assert "estimated" in ops["cost"]["note"] and ops["cost"]["estimated_always_strong_usd"] > 0
    assert "providers" in ops


def test_ops_live_counts_cache_hits(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    c.post("/route", json=q(1))
    c.post("/route", json=q(1))
    ops = c.get("/ops/live").json()
    assert ops["requests"] == 2 and ops["cache_hits"] == 1 and ops["cost"]["requests_priced"] == 1


def test_client_limiter_unit():
    t = [0.0]
    lim = ClientLimiter(2, 3, clock=lambda: t[0])
    assert lim.try_acquire("a") is None and lim.try_acquire("a") is None
    kind, wait, limit = lim.try_acquire("a")
    assert kind.value == "client_busy" and limit == 2 and 1 <= wait <= 60
    assert lim.try_acquire("b") is None
    lim.refund("a")
    assert lim.try_acquire("a") is None
    t[0] += 61
    assert lim.try_acquire("a") is None             # 3rd of the day for "a" (the refunded one did not count)
    kind, wait, limit = lim.try_acquire("a")
    assert kind.value == "client_daily_limit" and wait is None and limit == 3
