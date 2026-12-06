"""Dashboard smoke tests with streamlit.testing (AppTest) and a fake API client. Offline, mock responses."""
from __future__ import annotations

import copy
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

import dashboard.api_client as api_client
from tests.dashboard_fixtures import mock_responses

APP = str(Path(__file__).resolve().parents[1] / "dashboard" / "app.py")


class FakeClient:
    def __init__(self, data, *, fail_route: api_client.ApiError | None = None):
        self.data, self.fail_route = data, fail_route
        self.route_calls, self.baseline_calls = [], []

    def health(self):
        return copy.deepcopy(self.data["health"])

    def route(self, payload):
        self.route_calls.append(payload)
        if self.fail_route:
            raise self.fail_route
        for r in self.data["routes"].values():
            if r["input_text"] == payload["text"] and bool(payload.get("budget_preset") == "minimal") == \
                    (r["plan"]["budget"]["preset"] == "minimal"):
                return copy.deepcopy(r)
        return copy.deepcopy(self.data["routes"]["greeting"])

    def baseline(self, payload, mode="baseline_strong"):
        self.baseline_calls.append((payload, mode))
        return copy.deepcopy(self.data["baseline"])

    def traces(self, limit=50):
        return copy.deepcopy(self.data["traces"][:limit])

    def trace(self, request_id):
        self.trace_calls = getattr(self, "trace_calls", []) + [request_id]
        for t in self.data["traces"]:
            if t["request_id"] == request_id:
                return copy.deepcopy(t)
        raise api_client.ApiError("http", f"HTTP 404: no trace with request_id {request_id!r}", status=404)


class OfflineClient:
    def health(self):
        raise api_client.ApiError("offline", "No API is answering at http://127.0.0.1:8000.")


@pytest.fixture(scope="module")
def data():
    return mock_responses()


def _app(monkeypatch, client) -> AppTest:
    monkeypatch.setattr(api_client, "get_client", lambda: client)
    return AppTest.from_file(APP, default_timeout=60)


def _html(at: AppTest) -> str:
    return "\n".join(str(h.proto.body) for h in at.get("html"))


def test_route_view_renders_before_any_result(monkeypatch, data):
    at = _app(monkeypatch, FakeClient(data)).run()
    assert not at.exception
    page = _html(at)
    assert "its own pathway." in page and "API ONLINE" in page
    chips = [b for b in at.button if (b.key or "").startswith("chip_")]
    assert len(chips) == len(mock_responses()["routes"])     # one chip per demo scenario, read from the script


@pytest.mark.parametrize("chip", range(7))
def test_every_demo_scenario_routes_and_renders(monkeypatch, data, chip):
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    at.button(key=f"chip_{chip}").click().run()
    assert at.text_area(key="prompt").value                    # the chip fills the input, it does not submit
    assert not fake.route_calls
    at.button(key="go_route").click().run()
    assert not at.exception
    assert len(fake.route_calls) == 1
    page = _html(at)
    for label in ('<span class="k">REQUEST</span>', '<span class="k">PATHWAY</span>', '<span class="k">ANSWER</span>'):
        assert label in page
    assert at.get("iframe")                                    # the pathway block
    # widget changes never refetch
    at.text_area(key="prompt").input("something else").run()
    assert len(fake.route_calls) == 1


def test_image_scenario_sends_the_image(monkeypatch, data):
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    names = [k for k in mock_responses()["routes"]]
    at.button(key=f"chip_{names.index('image')}").click().run()
    at.button(key="go_route").click().run()
    assert fake.route_calls[0].get("image_b64")


def test_compare_calls_the_baseline_endpoint(monkeypatch, data):
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    at.button(key="chip_2").click().run()
    at.button(key="go_compare").click().run()
    assert not at.exception
    assert len(fake.route_calls) == 1 and len(fake.baseline_calls) == 1
    assert fake.baseline_calls[0][1] == "baseline_strong"
    assert "VERSUS THE FIXED PIPELINE" in _html(at)


def test_empty_input_shows_a_hint_and_sends_nothing(monkeypatch, data):
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    at.button(key="go_route").click().run()
    assert not fake.route_calls and "Type a question" in _html(at)


def test_api_offline_state(monkeypatch):
    at = _app(monkeypatch, OfflineClient()).run()
    assert not at.exception
    page = _html(at)
    assert "API OFFLINE" in page and "uvicorn neuroroute.api.main:app" in page
    assert not [b for b in at.button if b.key == "go_route"]


def test_failed_request_keeps_previous_result_and_offers_retry(monkeypatch, data):
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    at.button(key="chip_0").click().run()
    at.button(key="go_route").click().run()
    fake.fail_route = api_client.ApiError("http", "HTTP 503: Missing GROQ_API_KEY")
    at.button(key="go_route").click().run()
    assert not at.exception
    page = _html(at)
    # plain-English title first (bug fix after P12), the raw error still shown underneath
    assert "The AI service key is missing or was refused" in page and "HTTP 503: Missing GROQ_API_KEY" in page
    assert '<span class="k">REQUEST</span>' in page                         # previous result still shown
    assert at.button(key="retry")


def test_mock_banner_for_mock_results(monkeypatch, data):
    at = _app(monkeypatch, FakeClient(data)).run()
    at.button(key="chip_0").click().run()
    at.button(key="go_route").click().run()
    assert "MOCK MODE: simulated outputs" in _html(at)


def test_no_mock_banner_for_real_health_and_real_result(monkeypatch, data):
    real = copy.deepcopy(data)
    real["health"]["mock"], real["health"]["mode"] = False, "real"
    for r in real["routes"].values():
        r["mock"] = False
    at = _app(monkeypatch, FakeClient(real)).run()
    at.button(key="chip_0").click().run()
    at.button(key="go_route").click().run()
    page = _html(at)
    assert "MOCK MODE" not in page and "REAL" in page


def test_night_mode_toggle_switches_the_palette(monkeypatch, data):
    from dashboard.components.brand import PALETTES
    at = _app(monkeypatch, FakeClient(data)).run()
    assert at.session_state["theme"] == "light" and PALETTES["light"]["bg"] in _html(at)
    at.button(key="theme_toggle").click().run()
    assert not at.exception
    assert at.session_state["theme"] == "dark"
    page = _html(at)
    assert f"--bg:{PALETTES['dark']['bg']};" in page and f"--bg:{PALETTES['light']['bg']};" not in page


def test_theme_css_survives_the_html_sanitiser():
    """Streamlit's sanitiser drops a whole <style> tag whose text contains '<' followed by a letter, '/' or '!'."""
    import re
    from dashboard.components import ui
    for theme in ui.THEMES:
        css = ui.theme_css(theme)
        assert not re.search(r"<[/\w!?]", css), theme
        assert ".nr-heroblock" in css and "@font-face" in css


def test_result_chapters_render_cards_table_and_compare(monkeypatch, data):
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    names = list(mock_responses()["routes"])
    at.button(key=f"chip_{names.index('handbook (2 docs)')}").click().run()
    at.button(key="go_compare").click().run()
    assert not at.exception
    page = _html(at)
    assert page.count('class="nr-card"') == 3                    # why-this-path: three statement cards
    assert "Why this model?" not in page                          # no question/answer format any more
    assert '<table class="nr-table">' in page                    # node details shown without expanding
    assert "nr-contender us" in page and "nr-row" in page          # versus chapter
    assert "Heuristic confidence, not a calibrated probability." in page
    assert at.get("iframe")


@pytest.mark.parametrize("theme", ["light", "dark"])
def test_pathway_iframe_has_a_fixed_height_from_the_layout(data, theme):
    from dashboard import viewmodel as vm
    from dashboard.components import flow
    from dashboard.components.brand import PALETTES
    for r in data["routes"].values():
        r = vm.normalize(copy.deepcopy(r))
        doc, h = flow.build_pathway(r, {}, theme)
        lay_h = vm.layout_graph(r)["height"]
        assert h == max(int(lay_h) + 2, flow.MIN_GRAPH_H) + flow.FOOT_H
        assert f"--bg:{PALETTES[theme]['bg']};" in doc and 'id="insp"' in doc and "LEGEND" in doc


# ================================================================ Step B: Benchmark + Traces views

def _view_script(view: str) -> None:
    """Runs one view the way app.py does (theme + ctx), so it can be tested on its own."""
    from dashboard import api_client as ac, viewmodel as vmod
    from dashboard.components import ui as u
    from dashboard.views import benchmark as b, traces as t
    u.inject_theme()
    client = ac.get_client()
    try:
        health = client.health()
    except ac.ApiError:
        health = None
    ctx = {"client": client, "health": health, "models": vmod.role_models(health), "mock_banner": False}
    (b if view == "benchmark" else t).render(ctx)


def _view(monkeypatch, client, view: str) -> AppTest:
    monkeypatch.setattr(api_client, "get_client", lambda: client)
    return AppTest.from_function(_view_script, args=(view,), default_timeout=60)


@pytest.fixture
def results(tmp_path, monkeypatch, data):
    from dashboard.views import benchmark
    from tests.dashboard_fixtures import bench_row, write_run
    rid = data["traces"][0]["request_id"]                 # a trace the fake API can return
    rows = [bench_row("S01", "adaptive", rid=rid), bench_row("S01", "baseline_strong"),
            bench_row("S01", "baseline_small", correct=False)]
    write_run(tmp_path, "real-old", created="2026-11-01T00:00:00+00:00", rows=rows)
    write_run(tmp_path, "real-new", created="2026-12-01T00:00:00+00:00", rows=rows,
              audit="## Result\n\n- Agree: 10 / 10\n- LLM-judge rows agree: 3 / 3\n")
    write_run(tmp_path, "mock-newest", mock=True, created="2026-12-09T00:00:00+00:00", rows=rows)
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path)
    return tmp_path


def test_benchmark_defaults_to_newest_real_run(monkeypatch, data, results):
    at = _view(monkeypatch, FakeClient(data), "benchmark").run()
    assert not at.exception
    assert at.selectbox(key="bench_run").value == "real-new"
    page = _html(at)
    assert "Across 10 cases, NeuroRoute " in page and "MOCK RUN" not in page
    assert len(at.get("vega_lite_chart")) == 4                               # the four charts
    assert "10/10 sampled grades agree" in page and "nr-table cases" in page
    labels = at.selectbox(key="bench_run").options
    assert any("MOCK" in o for o in labels)                                   # mock runs are listed, labelled


def test_benchmark_mock_run_is_flagged(monkeypatch, data, results):
    at = _view(monkeypatch, FakeClient(data), "benchmark").run()
    at.selectbox(key="bench_run").select("mock-newest").run()
    assert not at.exception
    page = _html(at)
    assert "MOCK RUN: simulated outputs" in page and "These numbers are not benchmark results" in page


def test_benchmark_case_opens_its_recorded_pathway(monkeypatch, data, results):
    fake = FakeClient(data)
    at = _view(monkeypatch, fake, "benchmark").run()
    at.segmented_control(key="bench_outcome").set_value("incorrect").run()
    at.segmented_control(key="bench_mode").set_value("baseline_small").run()
    assert at.selectbox(key="bench_case").value == "S01"
    at.button(key="open_adaptive").click().run()
    assert not at.exception
    assert fake.trace_calls == [data["traces"][0]["request_id"]]
    assert at.get("iframe") and "REPLAYED FROM THE TRACE FILE, NOT RE-RUN" in _html(at)


def test_benchmark_with_no_results(monkeypatch, data, tmp_path):
    from dashboard.views import benchmark
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path / "none")
    at = _view(monkeypatch, FakeClient(data), "benchmark").run()
    assert not at.exception and "No benchmark results" in _html(at)


def test_traces_list_and_open_reuses_route_chapters(monkeypatch, data):
    at = _view(monkeypatch, FakeClient(data), "traces").run()
    assert not at.exception
    page = _html(at)
    assert f"The last {len(data['traces'])} " in page and 'class="tag mock"' in page
    for label in ("REQUEST", "PATHWAY", "ANSWER", "NODE DETAILS"):    # newest trace: a baseline, no confidence
        assert f'<span class="k">{label}</span>' in page
    assert "MOCK TRACE" in page and at.get("iframe")
    assert 'class="k">COMPARE' not in page                                    # no live compare on a recorded trace
    other = at.selectbox(key="trace_sel").options[-1]
    at.selectbox(key="trace_sel").select_index(len(at.selectbox(key="trace_sel").options) - 1).run()
    assert not at.exception and other


def test_traces_search_and_offline(monkeypatch, data):
    at = _view(monkeypatch, FakeClient(data), "traces").run()
    at.text_input(key="trace_q").input("no-such-text-anywhere").run()
    assert not at.exception and "No trace matches this search." in _html(at)
    off = _view(monkeypatch, OfflineClient(), "traces").run()
    assert not off.exception and "not answering" in _html(off)
