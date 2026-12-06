"""Session 1 bug sweep, API side: every bad request gets a clear 4xx JSON card (type, title, explanation,
what_to_try), never a 500 or a stack trace.

Bugs fixed here:
- an unknown budget_preset came back as 503 "This model isn't set up correctly" (blamed the server) -> 400;
- validation errors said "The AI service rejected this request" although no AI service was called -> the new
  invalid_request card ("This request isn't valid.");
- /baseline with an adaptive mode and an unknown /traces/{id} returned a bare {"error", "detail"} with no card.
Offline, mock settings.
"""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from neuroroute.api.main import create_app

JSON = {"content-type": "application/json"}


@pytest.fixture
def client(settings, tracer):
    return TestClient(create_app(settings, trace_logger=tracer), raise_server_exceptions=False)


def card(r, status: int, kind: str) -> dict:
    assert r.status_code == status, (r.status_code, r.text[:300])
    body = r.json()
    assert body["type"] == kind and body["title"] and body["explanation"] and body["what_to_try"]
    text = r.text
    assert "Traceback" not in text and 'File "' not in text
    return body


@pytest.mark.parametrize("path", ["/route", "/baseline", "/plan"])
def test_invalid_json_is_a_plain_422(client, path):
    body = card(client.post(path, content=b"{not json", headers=JSON), 422, "invalid_request")
    assert body["detail"] == "the request body is not valid JSON"
    assert body["title"] == "This request isn't valid." and "AI service" not in body["title"]


@pytest.mark.parametrize("payload,field", [(None, "body"), ({"text": 5}, "text"), ({"text": "hi", "bogus": 1}, "bogus"),
                                           (["hi"], "body"), ({"text": "hi", "confidence_threshold": 5}, "threshold")])
def test_missing_or_wrong_fields_name_the_field(client, payload, field):
    r = client.post("/route", json=payload) if payload is not None else client.post("/route")
    body = card(r, 422, "invalid_request")
    assert field in body["detail"]
    assert "no AI model was called" in body["explanation"]


def test_empty_request_is_input_empty(client):
    card(client.post("/route", json={}), 400, "input_empty")


@pytest.mark.parametrize("mode,status", [("adaptive", 400), ("adaptive_memory", 400), ("nonsense", 422)])
def test_wrong_mode_on_baseline(client, mode, status):
    body = card(client.post(f"/baseline?mode={mode}", json={"text": "hi"}), status, "invalid_request")
    assert "baseline_strong" in body["detail"]


@pytest.mark.parametrize("path", ["/route", "/baseline", "/plan"])
def test_unknown_budget_preset_is_400_not_503(client, path):
    body = card(client.post(path, json={"text": "hi", "budget_preset": "huge"}), 400, "invalid_request")
    assert "huge" in body["detail"] and "normal" in body["detail"]


@pytest.mark.parametrize("image", ["!!!notbase64", "%%%", "data:image/png;base64,@@@", "aGVsbG8gd29ybGQ="])
@pytest.mark.parametrize("path", ["/route", "/baseline"])
def test_bad_base64_image(client, path, image):
    card(client.post(path, json={"text": "hi", "image_b64": image}), 400, "image_invalid")


def test_unknown_trace_id_is_a_plain_404(client):
    body = card(client.get("/traces/req_doesnotexist"), 404, "not_found")
    assert body["error"] == "not_found" and "req_doesnotexist" in body["detail"]   # old keys kept for old clients


@pytest.mark.parametrize("q", ["abc", "-5", "100000"])
def test_bad_traces_limit(client, q):
    card(client.get(f"/traces?limit={q}"), 422, "invalid_request")


def test_dashboard_shows_the_new_cards(settings, tracer):
    from dashboard import viewmodel as vm
    for kind in ("invalid_request", "not_found"):
        v = vm.error_view(kind)
        assert v["kind"] == kind and v["title"] and v["explain"] and v["try"] and v["short"]
