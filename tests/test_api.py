import base64

import pytest
from fastapi.testclient import TestClient

from neuroroute.api.main import create_app
from neuroroute.core.config import load_settings
from tests.conftest import env

FAKE_KEY = "gsk_" + "Q" * 40


@pytest.fixture
def client(settings, tracer):
    return TestClient(create_app(settings, trace_logger=tracer))


def test_health_never_shows_keys(tracer):
    s = load_settings(env(GROQ_API_KEY=FAKE_KEY))
    r = TestClient(create_app(s, trace_logger=tracer)).get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["mock"] is True and body["status"] == "ok"
    assert body["providers"]["groq"]["key_set"] is True and body["providers"]["gemini"]["key_set"] is False
    # Session 2: a 6th, OPTIONAL role (voice input). Not set up here, and the status is still "ok".
    assert set(body["roles"]) == {"small", "medium", "strong", "vision", "verifier", "audio"}
    assert body["roles"]["audio"]["optional"] is True and body["roles"]["audio"]["ready"] is False
    assert body["audio"]["enabled"] is False
    assert FAKE_KEY not in r.text


def test_health_real_mode_reports_missing_key(tracer):
    s = load_settings(env(NEUROROUTE_MOCK="false"))
    body = TestClient(create_app(s, trace_logger=tracer)).get("/health").json()
    assert body["status"] == "degraded" and body["mode"] == "real"
    assert "GROQ_API_KEY" in body["roles"]["small"]["problems"][0]


def test_plan_is_dry_run(client, tracer):
    r = client.post("/plan", json={"text": "Hi there"})
    assert r.status_code == 200
    body = r.json()
    assert body["model_calls_made"] == 0 and body["plan"]["nodes"][0]["type"] == "llm_small"
    assert tracer.recent() == []                                  # dry run writes no trace


def test_route_returns_answer_plan_nodes_metrics_trace(client):
    r = client.post("/route", json={"text": "Hi there"})
    assert r.status_code == 200
    b = r.json()
    assert b["final_answer"].startswith("[MOCK]") and b["mock"] is True
    assert b["trace_id"] == b["request_id"]
    assert [n["type"] for n in b["plan"]["nodes"]] == ["llm_small"]
    assert b["node_results"][0]["status"] == "executed"
    m = b["metrics"]
    assert m["model_calls"] == 1 and m["input_tokens"] > 0 and m["total_latency_ms"] > 0
    assert m["billed_cost_usd"] == 0 and "reference prices" in m["cost_note"]
    traces = client.get("/traces?limit=5").json()["traces"]
    assert traces[0]["request_id"] == b["trace_id"]
    assert b["confidence"] == 1.0 and b["confidence_label"] == "heuristic confidence (not a calibrated probability)"
    assert b["termination_reason"] == "confidence_met" and b["low_confidence"] is False and b["abstained"] is False
    assert b["evaluation"]["accepted"] is True and len(b["evaluations"]) == 1 and b["escalation_count"] == 0
    assert {s["name"] for s in b["evaluation"]["signals"]} >= {"output_validity", "hedging", "verifier"}


def test_route_with_overrides(client):
    b = client.post("/route", json={"text": "Hi there", "budget_preset": "tight", "confidence_threshold": 0.8}).json()
    assert b["plan"]["overrides"] == {"budget_preset": "tight", "confidence_threshold": 0.8}


def test_baseline_endpoint(client):
    b = client.post("/baseline?mode=baseline_small", json={"text": "Hi there"}).json()
    assert b["mode"] == "baseline_small" and [n["type"] for n in b["plan"]["nodes"]] == ["retrieve", "llm_small"]
    assert client.post("/baseline?mode=adaptive", json={"text": "hi"}).status_code == 400
    assert client.post("/baseline?mode=nonsense", json={"text": "hi"}).status_code == 422


@pytest.mark.parametrize("payload,code", [
    ({"text": ""}, 400),                                        # nothing to answer (input_empty)
    ({"text": "hi", "surprise": 1}, 422),                       # extra field
    ({"text": "hi", "confidence_threshold": 3}, 422),           # out of range
    ({"text": "hi", "image_b64": "not-an-image!!"}, 400),       # bad image
    ({"text": "hi", "image_b64": base64.b64encode(b"text").decode()}, 400),
    ({"text": "hi", "budget_preset": "unlimited"}, 400),        # unknown preset: the caller's mistake (Session 1: was 503)
])
def test_bad_requests(client, payload, code):
    assert client.post("/route", json=payload).status_code == code


@pytest.mark.parametrize("payload,code,error", [
    ({"text": f"my key is {FAKE_KEY}", "surprise": 1}, 422, "bad_request"),       # extra field
    ({"text": f"{FAKE_KEY} " + "x" * 8100}, 400, "bad_input"),                   # too long (input_too_long)
    ({"text": f"{FAKE_KEY}", "confidence_threshold": 3}, 422, "bad_request"),     # out of range
])
def test_validation_errors_never_echo_the_request(client, payload, code, error):
    """P7 bug: FastAPI's default 422 echoed the request body back without redaction."""
    r = client.post("/route", json=payload)
    assert r.status_code == code and FAKE_KEY not in r.text
    body = r.json()
    assert body["error"] == error and isinstance(body["detail"], str) and body["detail"]
    assert all(set(e) == {"loc", "msg"} for e in body["errors"])   # no "input" echo


def test_empty_input_is_a_readable_400(client):
    """Reliability session: empty input is a clear 400 input_empty (was a generic 422)."""
    r = client.post("/route", json={"text": "   "})
    body = r.json()
    assert r.status_code == 400 and body["type"] == "input_empty" and body["title"] == "There is nothing to answer."
    assert "request needs text, an image, audio, or a combination" in body["detail"]   # Session 2 wording


def test_real_mode_missing_key_is_503(tracer):
    s = load_settings(env(NEUROROUTE_MOCK="false"))
    r = TestClient(create_app(s, trace_logger=tracer)).post("/route", json={"text": "Hi there"})
    assert r.status_code == 503 and "GROQ_API_KEY" in r.json()["detail"]


def test_keys_in_user_text_are_redacted_everywhere(client, tracer):
    r = client.post("/route", json={"text": f"my key is {FAKE_KEY} please help"})
    assert FAKE_KEY not in r.text
    assert FAKE_KEY not in tracer.path_for().read_text(encoding="utf-8")


def test_traces_limit_validation(client):
    assert client.get("/traces?limit=0").status_code == 422
    assert client.get("/traces?limit=500").status_code == 422


def test_health_reports_confidence_thresholds(tracer):
    s = load_settings(env())
    body = TestClient(create_app(s, trace_logger=tracer)).get("/health").json()
    assert body["confidence_thresholds"]["default"] == s.app.confidence.threshold["default"]
    assert body["confidence_thresholds"]["high_risk"] == s.app.confidence.threshold["high_risk"]


def test_one_trace_by_request_id(client):
    rid = client.post("/route", json={"text": "What is 2 + 2?"}).json()["request_id"]
    client.post("/route", json={"text": "Hello"})
    got = client.get(f"/traces/{rid}")
    assert got.status_code == 200
    rec = got.json()["trace"]
    assert rec["request_id"] == rid and rec["input_text"] == "What is 2 + 2?" and rec["mock"] is True
    missing = client.get("/traces/does_not_exist")
    assert missing.status_code == 404 and missing.json()["error"] == "not_found"
