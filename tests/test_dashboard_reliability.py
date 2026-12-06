"""Reliability session, dashboard side: every error type in plain words (never a dash or "No answer"), Compare with
one side failed, cached and backup-model tags, the status strip, the API-unreachable message, empty benchmark folder.

Offline: real API responses built in-process (mock settings, scripted adapters), AppTest with a fake client.
"""
from __future__ import annotations

import copy
from html import unescape

import httpx
import pytest
from fastapi.testclient import TestClient

import dashboard.api_client as api_client
from dashboard import viewmodel as vm
from dashboard.components.ui import failure_html
from neuroroute.adapters.factory import FallbackAdapter
from neuroroute.api.main import create_app
from neuroroute.core.errors import CATALOGUE, ErrorType
from neuroroute.execution.graph import NeuroRouter
from tests.dashboard_fixtures import mock_responses
from tests.test_dashboard_app import FakeClient, _app, _html
from tests.test_reliability import CAPITAL, Factory, Fake, err, ok

BANNED = ("No answer.", "Answered by -", "Answered by –", ">None<", " None ", "nan", ">-<", ">–<", ">—<")
PROVIDER_ERRORS = ["empty_after_reasoning", "rate_limited", "quota_exhausted", "timeout", "provider_down",
                   "invalid_key", "model_not_found", "content_blocked", "bad_request", "bad_response"]


def api(settings, tracer, factory=None):
    router = NeuroRouter(settings, trace_logger=tracer, **({"adapter_factory": factory} if factory else {}))
    return TestClient(create_app(settings, trace_logger=tracer, router=router))


def failing(kind):
    out = ok("", finish_reason="length") if kind == "empty_after_reasoning" else err(kind, f"raw {kind}",
                                                                                     retry_after_s=17.0)
    return Factory(small=[out], medium=[out], strong=[out])


def assert_clean(text: str) -> None:
    for bad in BANNED:
        assert bad not in text, (bad, text[:300])


# ---------------------------------------------------------------- catalogue

def test_catalogue_matches_the_engine_and_has_api_unreachable():
    for etype, (title, explain, what) in CATALOGUE.items():
        if etype.value in ("input_too_long", "image_invalid"):
            continue                                   # the API sends these with the exact limit filled in
        mine = vm.error_view(etype.value, retry_after=30, retried=True)
        # Session 3: the demo's daily limit is configurable; the API fills it in (dashboard copy: the default 300)
        assert (mine["title"], mine["explain"], mine["try"]) == (title, explain.format(limit=300),
                                                                 what.format(n=30)), etype
    unreachable = vm.error_view("api_unreachable")
    assert unreachable["title"] == "NeuroRoute's server isn't running or can't be reached."
    assert vm.error_view("no-such-kind")["title"] == "Something unexpected went wrong."


def test_card_layout_has_what_you_can_do_and_collapsed_details():
    page = unescape(failure_html(vm.error_view("timeout", "APITimeoutError: Request timed out.")))
    assert "The AI took too long to answer." in page and "What you can do" in page
    assert "<details" in page and "<summary>Technical details</summary>" in page and "open" not in page


# ---------------------------------------------------------------- every error type, every viewmodel place

@pytest.mark.parametrize("kind", PROVIDER_ERRORS)
def test_each_error_type_renders_its_title_everywhere(settings, tracer, kind):
    c = api(settings, tracer, failing(kind))
    for res in (c.post("/route", json={"text": CAPITAL}).json(),
                c.post("/baseline?mode=baseline_small", json={"text": CAPITAL}).json()):
        res = vm.normalize(res | {"input_text": CAPITAL})
        title = CATALOGUE[ErrorType(kind)][0]
        fv = vm.failure_view(res)
        assert fv["kind"] == kind and fv["title"] == title
        assert vm.answer_headline(res) == {"lead": "Not answered: ", "emph": title, "tail": ""}
        layout = vm.layout_graph(res)
        assert any(n["sub"].startswith("✗ ") for n in layout["nodes"] if n["status"] == "failed")
        lines = [s["line"]["text"] for s in vm.build_replay(res, layout)["steps"]]
        assert any(f"not answered · {title}" in ln for ln in lines)
        assert any(r["note"] == title for r in vm.node_rows(res) if r["status"] == "failed")
        assert_clean(" ".join(lines) + str(vm.metric_strip(res)) + str(vm.node_rows(res)))
        if kind == "rate_limited":
            assert fv["retry_after"] == 17.0 and fv["try"] == "Try again in 17 s."
    traces = c.get("/traces?limit=1").json()["traces"]
    assert vm.trace_rows(traces)[0]["failure"] == CATALOGUE[ErrorType(kind)][0]


def test_budget_and_api_error_cards(settings, tracer):
    r = {"abstained": True, "final_answer": "x", "termination_reason": "budget_exhausted", "node_results": [],
         "error_info": {"type": "budget_exhausted", "title": "Stopped to stay within the cost limit.",
                        "explanation": "e", "what_to_try": "Pick a larger budget, or ask a simpler question.",
                        "detail": "model calls 1/1"}}
    assert vm.failure_view(r)["title"] == "Stopped to stay within the cost limit."
    body = api(settings, tracer).post("/route", json={"text": "x" * 8001}).json()
    fv = vm.api_error_view({"kind": "http", "message": "HTTP 400", "info": body})
    assert fv["kind"] == "input_too_long" and "the limit is 8000" in fv["explain"]


# ---------------------------------------------------------------- compare with one side failed

def test_compare_with_one_side_failed_says_which_and_is_not_comparable(settings, tracer):
    good = vm.normalize(api(settings, tracer).post("/route", json={"text": CAPITAL}).json())
    bad = vm.normalize(api(settings, tracer, failing("rate_limited")).post(
        "/baseline?mode=baseline_strong", json={"text": CAPITAL}).json())
    h = vm.compare_headline(good, bad)
    assert h["emph"] == "the fixed pipeline did not" and "service is busy" in h["tail"]
    rows = vm.compare_rows(good, bad)
    assert all(r["delta"] == "NOT COMPARABLE: FIXED PIPELINE FAILED" and r["better"] is None for r in rows)
    assert vm.compare_rows(bad, good)[0]["delta"] == "NOT COMPARABLE: NEUROROUTE FAILED"


# ---------------------------------------------------------------- cached and backup-model tags

def test_cached_answer_tag_and_original_numbers(settings, tracer):
    c = api(settings, tracer)
    first = vm.normalize(c.post("/route", json={"text": CAPITAL}).json())
    hit = vm.normalize(c.post("/route", json={"text": CAPITAL}).json())
    assert hit["cached"] and hit["metrics"]["model_calls"] == 0
    tags = [t["text"] for t in vm.answer_tags(hit)]
    assert tags[0] == "Instant: cached from a few seconds ago"
    assert vm.run_metrics(hit) == first["metrics"]                     # the ORIGINAL run's numbers
    strip = {m["label"]: m for m in vm.metric_strip(hit)}
    assert strip["EST. COST"]["value"] == first["metrics"]["estimated_cost_usd"]
    assert "now $0, 0 calls" in strip["EST. COST"]["sub"]
    # Compare: a cached side never looks faster or cheaper than a fresh run
    rows = {r["label"]: r for r in vm.compare_rows(hit, first)}
    assert rows["EST. COST"]["delta"] == "SAME" and rows["MODEL CALLS"]["delta"] == "SAME"
    assert any(n["sub"].endswith("· cached") for n in vm.layout_graph(hit)["nodes"])
    lines = [s["line"]["text"] for s in vm.build_replay(hit, vm.layout_graph(hit))["steps"]]
    assert any("answered instantly from the cache" in ln for ln in lines)
    # a cached TRACE (Traces view) is labelled too
    traces = c.get("/traces?limit=1").json()["traces"]
    assert vm.trace_rows(traces)[0]["cached"] is True and vm.normalize(traces[0])["cached"] is True


def test_backup_model_tag_on_answer_node_and_terminal(settings, tracer):
    def factory(role, s):
        primary = Fake(role, "groq", s.model_for(role), [err("rate_limited")])
        return FallbackAdapter(primary, lambda: Fake(role, "gemini", "gemini-3-flash-preview",
                                                     [ok("The capital of Australia is Canberra.")]))
    res = vm.normalize(api(settings, tracer, factory).post("/route", json={"text": CAPITAL}).json())
    tags = [t["text"] for t in vm.answer_tags(res)]
    assert "Answered by backup model (Gemini) because Groq was busy" in tags
    layout = vm.layout_graph(res)
    assert any("· backup" in n["sub"] for n in layout["nodes"] if n["status"] == "executed")
    lines = [s["line"]["text"] for s in vm.build_replay(res, layout)["steps"]]
    assert any("Groq was busy → answered by backup (Gemini)" in ln for ln in lines)
    assert any(r["note"].startswith("Answered by backup model (Gemini)") for r in vm.node_rows(res))


@pytest.mark.parametrize("note_type,text", [
    ("not_verified", "Not verified"),
    ("retrieval_empty", "No matching documents, answered from general knowledge"),
    ("truncated", "Answer was cut off"),
])
def test_success_tags_are_small_and_neutral(note_type, text):
    res = {"final_answer": "Canberra.", "notes": [{"type": note_type, "text": "x", "detail": ""}], "node_results": []}
    assert [t["text"] for t in vm.answer_tags(res)] == [text]
    av = vm.answer_view(res)
    if note_type == "truncated":
        assert av["notes"] == ["This answer was cut off because it hit the length limit."]
    else:
        assert [t["text"] for t in av["tags"]] == [text]


# ---------------------------------------------------------------- api unreachable + status strip

def test_api_unreachable_when_the_client_cannot_connect(monkeypatch):
    def refuse(*a, **k):
        raise httpx.ConnectError("connection refused")
    monkeypatch.setattr(httpx, "request", refuse)
    with pytest.raises(api_client.ApiError) as e:
        api_client.ApiClient("http://127.0.0.1:9").route({"text": "hi"})
    fv = vm.api_error_view(e.value.as_dict())
    assert fv["kind"] == "api_unreachable" and fv["title"] == "NeuroRoute's server isn't running or can't be reached."


def test_api_error_card_is_carried_by_the_client(monkeypatch):
    body = {"error": "bad_input", "type": "input_empty", "title": "There is nothing to answer.",
            "explanation": "The question is empty and no image was attached.", "what_to_try": "Type a question.",
            "retry_after_s": None, "detail": "request needs text"}
    monkeypatch.setattr(httpx, "request", lambda *a, **k: httpx.Response(400, json=body))
    with pytest.raises(api_client.ApiError) as e:
        api_client.ApiClient("http://127.0.0.1:9").route({"text": ""})
    assert vm.api_error_view(e.value.as_dict())["title"] == "There is nothing to answer."


def test_status_strip():
    assert vm.status_strip(None) == [{"label": "API", "value": "not reachable", "tone": "bad"}]
    health = {"mock": False, "roles": {"small": {"provider": "groq"}}, "fallbacks": {"strong": {"provider": "gemini"}},
              "providers": {"groq": {"key_set": True, "rate_limited_s_ago": 12.4, "blocked_for_s": 0},
                            "gemini": {"key_set": False}}}
    items = {i["label"]: i["value"] for i in vm.status_strip(health)}
    assert items == {"API": "reachable", "MODE": "REAL", "GROQ": "busy 12 s ago",
                     "GEMINI": "not configured"}
    health["providers"]["groq"] = {"key_set": True, "rate_limited_s_ago": None}
    assert {i["label"]: i["value"] for i in vm.status_strip(health)}["GROQ"] == "OK"
    mock = vm.status_strip({**health, "mock": True})
    assert mock[1]["value"].startswith("MOCK") and "key" not in str(mock).lower()


# ---------------------------------------------------------------- the dashboard itself (AppTest)

def test_route_page_status_strip_cached_tag_and_run_fresh(monkeypatch, settings, tracer):
    c = api(settings, tracer)
    first = c.post("/route", json={"text": CAPITAL}).json()
    hit = c.post("/route", json={"text": CAPITAL}).json()
    data = copy.deepcopy(mock_responses())
    for k in data["routes"]:
        data["routes"][k] = copy.deepcopy(hit) | {"input_text": data["routes"][k]["input_text"],
                                                  "plan": data["routes"][k]["plan"]}
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    page = _html(at)
    assert "API <b class=\"ok\">reachable</b>" in page and "MOCK (simulated, no real calls)" in page
    at.button(key="chip_0").click().run()
    at.button(key="go_route").click().run()
    assert not at.exception
    page = unescape(_html(at))
    assert "Instant: cached from a few seconds ago" in page and first["request_id"]
    assert not at.button(key="go_route").disabled and not at.button(key="go_compare").disabled
    at.button(key="run_fresh").click().run()
    assert fake.route_calls[-1]["no_cache"] is True and fake.route_calls[-1]["text"] == fake.route_calls[0]["text"]


def test_compare_one_side_failed_has_its_own_try_again(monkeypatch, settings, tracer):
    data = copy.deepcopy(mock_responses())
    data["baseline"] = api(settings, tracer, failing("rate_limited")).post(
        "/baseline?mode=baseline_strong", json={"text": CAPITAL}).json()
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    at.button(key="chip_0").click().run()
    at.button(key="go_compare").click().run()
    assert not at.exception
    page = unescape(_html(at))
    assert "The fixed pipeline did not answer" in page and "The free AI service is busy." in page
    assert "NOT COMPARABLE: FIXED PIPELINE FAILED" in page and "Try again in 17 s." in page
    assert "Try again in" in page                                    # live countdown script on the button
    routes, baselines = len(fake.route_calls), len(fake.baseline_calls)
    at.button(key="retry_cmp_them").click().run()                     # only that side runs again
    assert len(fake.route_calls) == routes and len(fake.baseline_calls) == baselines + 1


def test_offline_api_page_uses_the_catalogue(monkeypatch):
    from tests.test_dashboard_app import OfflineClient
    at = _app(monkeypatch, OfflineClient()).run()
    page = unescape(_html(at))
    assert "NeuroRoute's server isn't running or can't be reached." in page and 'API <b class="bad">not reachable</b>' in page


def _bench_page(results_dir: str) -> None:
    from pathlib import Path

    import dashboard.views.benchmark as bench
    bench.RESULTS = Path(results_dir)
    bench.render({"health": None, "client": None})


def test_benchmark_view_with_no_results_says_so(tmp_path, monkeypatch):
    from streamlit.testing.v1 import AppTest

    import dashboard.views.benchmark as bench
    monkeypatch.setattr(bench, "RESULTS", bench.RESULTS)   # _bench_page changes it: put it back afterwards
    at =AppTest.from_function(_bench_page, args=(str(tmp_path / "results"),), default_timeout=30).run()
    assert not at.exception
    page = _html(at)
    assert "No benchmark results found" in page and "in results/." in page


def test_backup_notice_says_gemini_was_used_and_why(settings, tracer):
    def factory(role, s):
        primary = Fake(role, "groq", s.model_for(role), [err("rate_limited")])
        return FallbackAdapter(primary, lambda: Fake(role, "gemini", "gemini-3-flash-preview",
                                                     [ok("The capital of Australia is Canberra.")]))
    res = vm.normalize(api(settings, tracer, factory).post("/route", json={"text": CAPITAL}).json())
    msg = "Backup used: Groq was busy, so Gemini (gemini-3-flash-preview) answered instead."
    assert vm.backup_notice(res) == msg
    av = vm.answer_view(res)
    assert av["notes"][0] == msg and "fallback_used" not in [t["type"] for t in av["tags"]]
    plain = vm.normalize(api(settings, tracer).post("/route", json={"text": CAPITAL}).json())
    assert vm.backup_notice(plain) is None


def test_backup_notice_counts_steps_and_reasons():
    res = {"node_results": [
        {"status": "executed", "model": "x", "fallback_from": "groq:a", "fallback_to": "gemini:g",
         "fallback_reason": "quota_exhausted"},
        {"status": "executed", "model": "y"}]}
    assert vm.backup_notice(res) == ("Backup used: Groq was out of free quota, so Gemini (g) answered for 1 of 2 "
                                     "steps instead.")
