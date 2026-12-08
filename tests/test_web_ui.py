"""Final Prompt 4 redesign: the web console drawn in the dashboard's own design. /ui/* format data the browser
already has (a finished run, a run in progress, its own traces) or the read-only results/ files, using the
dashboard's HTML (dashboard/web_render.py). Mock mode, no network."""
from __future__ import annotations

import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dashboard import web_render as wr
from neuroroute.api.main import create_app
from neuroroute.api.webui import MAX_BODY_BYTES, UI_PER_SECOND
from neuroroute.core.config import load_settings
from tests.conftest import env
from tests.test_web_console import gated_app, q

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "neuroroute" / "web"
CHAPTERS = ("request", "pathway", "answer", "why", "confidence", "compare", "details")


@pytest.fixture
def client(settings, tracer):
    return TestClient(create_app(settings, trace_logger=tracer))


def csp_clean(html: str) -> None:
    assert "<script" not in html.lower()
    assert re.search(r"\sstyle=", html) is None, "inline style= is blocked by the CSP: data-style only"
    tags = re.findall(r"<[a-zA-Z][^>]*>", html)         # real tags only: escaped user text is &lt;...
    assert not [t for t in tags if re.search(r"\son[a-z]+=", t)]


# ---------------------------------------------------------------- live preview (chapter 00)

def test_preview_is_the_dashboard_design_and_costs_nothing(client):
    r = client.post("/ui/preview", json={"text": "What is 5000 * (1 + 0.04/12) ** 36?"})
    assert r.status_code == 200
    body = r.json()
    csp_clean(body["html"])
    assert "LIVE PREVIEW" in body["html"] and 'class="nr-flow"' in body["html"]
    assert "$0" in body["html"] and "nr-learned-body" in body["html"]
    assert body["inspect"] and body["category"]
    assert client.post("/ui/preview", json={"text": "   "}).json() == {"empty": True}


def test_preview_marks_trigger_words_with_escaped_text(client):
    html = client.post("/ui/preview", json={"text": "<b>legal</b> risk: are we legally required to notify?"}).json()["html"]
    assert "<b>legal</b>" not in html and "&lt;b&gt;" in html
    assert 'class="nr-trig"' in html


# ---------------------------------------------------------------- a finished run: chapters 01-07

def test_result_view_has_every_chapter(client):
    res = client.post("/route", json=q()).json()
    view = client.post("/ui/result", json={"result": {**res, "input_text": "what is 1+1?"}}).json()
    for k in CHAPTERS:
        assert k in view["chapters"]
        csp_clean(view["chapters"][k])
    assert view["chapters"]["compare"] == ""
    assert "what is 1+1?" in view["chapters"]["request"]
    assert view["mock"] is True and view["request_id"] == res["request_id"]
    assert view["pathway"]["steps"] and "s:output" in view["pathway"]["inspect"]


def test_result_view_with_the_fixed_pipeline_draws_chapter_06(client):
    res = client.post("/route", json=q(2)).json()
    base = client.post("/baseline", json={"text": "what is 2+1?"}).json()
    view = client.post("/ui/result", json={"result": res, "baseline": base}).json()
    assert "VERSUS THE FIXED PIPELINE" in view["chapters"]["compare"]
    failed = client.post("/ui/result", json={"result": res, "baseline_error": {"type": "rate_limited",
                                                                                 "title": "x"}}).json()
    assert failed["chapters"]["compare"]


def test_bad_input_is_one_plain_400_and_unknown_fields_are_refused(client):
    r = client.post("/ui/result", json={"result": {"plan": 5, "node_results": "x"}})
    assert r.status_code == 400
    assert r.json()["title"] and "Traceback" not in r.text
    assert client.post("/ui/result", json={"result": {}, "extra": 1}).status_code == 422
    assert client.post("/ui/pathway", json={"partial": {"plan": "nope"}}).status_code == 400


def test_body_size_is_capped(client):
    big = "x" * (MAX_BODY_BYTES + 10)
    r = client.post("/ui/result", json={"result": {"input_text": big}})
    assert r.status_code == 413


def test_ui_is_rate_limited_per_visitor(client):
    codes = [client.post("/ui/traces", json={"traces": []}).status_code for _ in range(UI_PER_SECOND + 5)]
    assert 429 in codes and codes[0] == 200


def test_ui_never_writes_a_trace_or_calls_a_model(client, tracer):
    res = client.post("/route", json=q(3)).json()
    after_route = list(tracer.recent(1000))
    client.post("/ui/result", json={"result": res})
    client.post("/ui/pathway", json={"partial": {"mode": "adaptive", "input_text": "x", "plan": res["plan"],
                                                 "node_results": []}})
    client.post("/ui/preview", json={"text": "hello there"})
    client.get("/ui/benchmark")
    assert list(tracer.recent(1000)) == after_route


# ---------------------------------------------------------------- a run in progress

def test_live_pathway_lays_out_a_partial_run(client):
    res = client.post("/route", json=q(4)).json()
    partial = {"mode": "adaptive", "input_text": "what is 4+1?", "plan": res["plan"], "node_results": [],
               "evaluations": [], "escalations": [], "complexity": res["complexity"]}
    body = client.post("/ui/pathway", json={"partial": partial}).json()
    csp_clean(body["html"])
    assert "s:input" in body["keys"] and any(k.startswith("a0:") for k in body["keys"])
    assert "RUNNING" in body["html"]


# ---------------------------------------------------------------- traces + benchmark + scenarios + status

def test_traces_table_filters_and_escapes(client):
    client.post("/route", json={"text": "<img src=x onerror=alert(1)> what is 9+1?", "use_memory": False})
    client.post("/route", json=q(5))
    traces = client.get("/traces?limit=10").json()["traces"]
    out = client.post("/ui/traces", json={"traces": traces}).json()
    csp_clean(out["html"])
    assert "&lt;img" in out["html"] and len(out["ids"]) == 2
    only = client.post("/ui/traces", json={"traces": traces, "query": "5+1"}).json()
    assert len(only["ids"]) == 1


def test_benchmark_is_read_only_and_ignores_unknown_runs(client):
    v = client.get("/ui/benchmark").json()
    assert v["run_id"] == "final-1" and not v["mock"]
    assert {"acc", "cat", "lat", "esc"} <= set(v["charts"])
    csp_clean(v["html"])
    odd = client.get("/ui/benchmark", params={"run": "../../config"}).json()
    assert odd["run_id"] == "final-1"
    cases = client.get("/ui/benchmark/cases", params={"run": "final-1", "outcome": "incorrect"}).json()
    assert cases["ids"] == ["C04", "C05", "HC02"]
    assert 'data-act="open-pathway"' in cases["detail"]


def test_scenarios_are_the_demo_list_and_their_images_ship(client):
    from scripts.demo_scenarios import SCENARIOS
    got = client.get("/ui/scenarios").json()["scenarios"]
    assert [s["name"] for s in got] == [s[0] for s in SCENARIOS]
    assert all(s["text"] for s in got)
    for s in got:
        if s["image"]:
            assert (WEB / "samples" / s["image"]).read_bytes() == (ROOT / "data" / "images" / s["image"]).read_bytes()


def test_status_strip_shows_mode_and_no_key(client):
    html = client.get("/ui/status").json()["html"]
    assert "MOCK" in html and "nr-status" in html
    assert "gsk_" not in html and "AIza" not in html


# ---------------------------------------------------------------- public demo: same protections

def test_ui_works_on_the_public_api_and_the_gate_still_holds(tracer):
    pub = TestClient(create_app(load_settings(env(NEUROROUTE_PUBLIC_API="true")), trace_logger=tracer))
    assert pub.post("/ui/preview", json={"text": "hi"}).status_code == 200
    assert pub.get("/ui/benchmark").status_code == 200
    assert pub.get("/traces").status_code == 404                # the list stays off
    g = gated_app(tracer)
    assert g.post("/ui/preview", json={"text": "what is 2+2?"}).status_code == 200
    assert g.get("/ui/status").status_code == 200
    assert g.post("/route", json=q()).status_code in (401, 403)  # running a question still needs the code


# ---------------------------------------------------------------- the dashboard's HTML, shared

def test_markdown_is_escaped_and_links_are_text():
    html = wr.md_html("**bold** <script>alert(1)</script> [site](https://example.com) `x<y`")
    assert "<script" not in html and "&lt;script&gt;" in html
    assert "<strong>bold</strong>" in html and "<a " not in html and "https://example.com" in html
    assert "<code>x&lt;y</code>" in html


def test_csp_safe_moves_inline_styles_to_data_style():
    out = wr.csp_safe('<div style="width:10%;background:var(--accent)">x</div>')
    assert out == '<div data-style="width:10%;background:var(--accent)">x</div>'


def test_dashboard_pathway_uses_the_shared_parts():
    from dashboard import viewmodel as vm
    from dashboard.components.flow import build_pathway
    from dashboard.components.pathway import pathway_parts
    from tests.dashboard_fixtures import mock_responses
    res = vm.normalize(mock_responses()["routes"]["high-risk"])
    doc, height = build_pathway(res, {}, "light")
    parts = pathway_parts(res, {})
    assert parts["svg"] in doc and parts["height"] == height
    uid = pathway_parts(res, {}, uid="x")["svg"]
    assert 'id="graphx"' in uid and 'id="graph"' not in uid


def test_mode_colours_match_the_dashboard_charts_and_brand_css():
    from dashboard.components import charts
    assert wr.MODE_COLORS == charts.MODE_COLORS
    css = (WEB / "brand.css").read_text(encoding="utf-8")
    for mode, colour in charts.MODE_COLORS["light"].items():
        assert f"--m-{mode}: {colour};" in css


def test_markdown_tables_rules_and_br_like_the_dashboard():
    md = ("| Feature | Use |\n|---|:---:|\n| **TCP** | web <br> email |\n| <b>x</b> | short |\n\n---\n\nPick TCP.")
    html = wr.md_html(md)
    assert '<div class="nr-mdtable"><table><thead><tr><th>Feature</th><th>Use</th></tr></thead>' in html
    assert "<td><strong>TCP</strong></td><td>web <br> email</td>" in html
    assert "&lt;b&gt;x&lt;/b&gt;" in html and "<b>" not in html
    assert "<hr>" in html and html.endswith("<p>Pick TCP.</p>")
    assert wr.md_html("a | b") == "<p>a | b</p>"                # a lone pipe is not a table
    assert "<br" not in wr.md_html("<br onclick=x>")             # only the bare tag comes back
