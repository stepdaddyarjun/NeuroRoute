"""Session 1 bug sweep: drive every dashboard view against a LIVE in-process API (mock mode, no network).

The dashboard's real ApiClient is used; only its network call (httpx.request) is pointed at FastAPI's TestClient,
so the API, the client's error handling and the views are all real. For every input (greeting, Kestrel document
question, high-risk, math, image, empty, 9000 characters) Route and Compare are clicked, then the Benchmark and
Traces views are walked. Fails on any exception, or any VISIBLE "None", "nan", "null", "undefined", a bare "-" /
"—" as a value, "No answer", or "{...}" template leftovers.
"""
from __future__ import annotations

import base64
import re
from html import unescape
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import dashboard.api_client as api_client
from neuroroute.api.main import create_app
from neuroroute.execution.graph import NeuroRouter
from tests.test_dashboard_app import APP, _view_script

ROOT = Path(__file__).resolve().parents[1]
RECEIPT = (ROOT / "data" / "images" / "receipt.png").read_bytes()

INPUTS = {
    "greeting": ("Hello! How are you today?", None),
    "kestrel_doc": ("What is the Scout's payload capacity and how many requests per minute does the standard API "
                    "tier allow?", None),
    "high_risk": ("A contractor's laptop with customer data was stolen. What must we do under Kestrel's IT security "
                  "policy, and are we legally required to notify customers?", None),
    "math": ("What is 5000 * (1 + 0.04/12) ** 36? Round to cents.", None),
    "image": ("What is the total amount on this receipt?", RECEIPT),
    "long_9000": ("Please summarise this. " + "x" * 8977, None),
}

WORDS = re.compile(r"\b(None|nan|NaN|null|undefined)\b")
TEMPLATE = re.compile(r"\{[A-Za-z_][A-Za-z0-9_]*(?:[:!][^{}]*)?\}")   # {reason}, {x:.2f} ... left unfilled


# ---------------------------------------------------------------- live API + visible-text audit

@pytest.fixture
def live(monkeypatch, settings, tracer):
    """The real API app (mock settings) behind the dashboard's real ApiClient."""
    router = NeuroRouter(settings, trace_logger=tracer)
    tc = TestClient(create_app(settings, trace_logger=tracer, router=router), raise_server_exceptions=False)
    base = api_client.ApiClient().base_url

    def request(method, url, timeout=None, **kw):
        return tc.request(method, url[len(base):], **kw)

    monkeypatch.setattr(api_client.httpx, "request", request)
    return tc


def _texts(at: AppTest) -> list[str]:
    """Every piece of visible text: HTML text nodes (no <script>/<style>), markdown, captions, metrics, alerts,
    buttons, expander labels and table cells."""
    out: list[str] = []
    for h in at.get("html"):
        body = re.sub(r"(?is)<(script|style)\b[^>]*>.*?</\1>", " ", str(h.proto.body))
        body = re.sub(r"(?s)<!--.*?-->", " ", body)
        # the "Raw plan JSON" expander is deliberately raw technical data: JSON null / {} are correct there
        body = re.sub(r'(?is)<pre class="nr-json">.*?</pre>', " ", body)
        out += [unescape(t).strip() for t in re.split(r"<[^>]+>", body)]
        out += [unescape(t) for t in re.findall(r'(?:title|aria-label)="([^"]*)"', body)]   # hover text
    for kind in ("markdown", "caption", "info", "warning", "error", "success", "text", "subheader", "header",
                 "title"):
        out += [str(e.value) for e in getattr(at, kind)]
    out += [f"{m.label} {m.value}" for m in at.metric]
    out += [str(b.label) for b in at.button]
    out += [str(e.label) for e in at.expander]
    for df in list(at.dataframe) + list(at.table):
        frame = df.value
        out += [str(v) for v in frame.astype(object).where(frame.notna(), "nan").to_numpy().ravel()]
        out += [str(c) for c in frame.columns]
    return [t for t in out if t]


def audit(at: AppTest, where: str) -> None:
    assert not at.exception, f"{where}: exception {at.exception}"
    problems = []
    for t in _texts(at):
        s = t.strip()
        if s in ("-", "—", "–"):
            problems.append(f"bare dash {s!r}")
        if WORDS.search(s):
            problems.append(f"word {WORDS.search(s).group(0)!r} in {s[:120]!r}")
        if "No answer" in s:
            problems.append(f"'No answer' in {s[:120]!r}")
        if TEMPLATE.search(s):
            problems.append(f"template leftover {TEMPLATE.search(s).group(0)!r} in {s[:120]!r}")
    assert not problems, f"{where}: " + "; ".join(sorted(set(problems)))[:3000]


# ---------------------------------------------------------------- Route view: every input, Route + Compare

def _route_app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=90)


@pytest.mark.parametrize("name", list(INPUTS))
@pytest.mark.parametrize("button", ["go_route", "go_compare"])
def test_route_view_every_input(live, name, button):
    text, image = INPUTS[name]
    at = _route_app().run()
    audit(at, "start")
    at.text_area(key="prompt").input(text)
    if image is not None:
        at.session_state["image"] = {"name": "receipt.png", "bytes": image}
    at.button(key=button).click().run()
    audit(at, f"{name} {button}")
    page = unescape("\n".join(_texts(at)))
    if name == "long_9000":
        assert "too long" in page.lower()                       # a plain card, not a traceback
    else:
        assert "[MOCK]" in page                                 # an answer was shown, marked as mock
    if button == "go_route" and name != "long_9000":
        under = [b for b in at.button if b.key == "go_compare_under"]
        if under:                                               # Compare after a route
            under[0].click().run()
            audit(at, f"{name} compare-after-route")


def test_route_view_empty_input_sends_nothing(live):
    at = _route_app().run()
    for button in ("go_route", "go_compare"):
        at.text_area(key="prompt").input("")
        at.button(key=button).click().run()
        audit(at, f"empty {button}")
        assert "Type a question, attach an image or record a question first." in "\n".join(_texts(at))


def test_route_view_image_reaches_the_api_as_base64(live, monkeypatch):
    sent = []
    real = api_client.httpx.request

    def spy(method, url, timeout=None, **kw):
        sent.append(kw.get("json") or {})
        return real(method, url, timeout=timeout, **kw)

    monkeypatch.setattr(api_client.httpx, "request", spy)
    at = _route_app().run()
    at.text_area(key="prompt").input(INPUTS["image"][0])
    at.session_state["image"] = {"name": "receipt.png", "bytes": RECEIPT}
    at.button(key="go_route").click().run()
    audit(at, "image")
    assert any(base64.b64decode(p.get("image_b64", "") or b"") == RECEIPT for p in sent)


# ---------------------------------------------------------------- Traces + Benchmark views

def _fill_traces(tc: TestClient) -> None:
    for text, image in INPUTS.values():
        body = {"text": text} | ({"image_b64": base64.b64encode(image).decode()} if image else {})
        tc.post("/route", json=body)
        tc.post("/baseline?mode=baseline_strong", json=body)


@pytest.fixture(params=["refused", "connect_timeout"])
def api_stopped(monkeypatch, request):
    """The real ApiClient with the API stopped. httpx raises ConnectError for a refused port (Linux) and
    ConnectTimeout on Windows (a closed localhost port does not refuse at once). The tests' no-network guard
    would raise a RuntimeError instead, which a real stopped API never does, so the httpx error is raised here."""
    def stopped(method, url, timeout=None, **kw):
        if request.param == "refused":
            raise httpx.ConnectError("[Errno 111] Connection refused")
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr(api_client.httpx, "request", stopped)
    monkeypatch.setattr(api_client, "get_client", lambda: api_client.ApiClient())


def test_api_stopped_route_view_is_the_plain_offline_screen(api_stopped):
    at = _route_app().run()
    audit(at, "offline route")
    page = "\n".join(_texts(at))
    assert "API OFFLINE" in page
    assert "NeuroRoute's server isn't running or can't be reached." in page      # both refused and timeout
    retry = [b for b in at.button if b.key == "retry_health"]
    assert retry
    retry[0].click().run()                                            # Try again while still offline
    audit(at, "offline route, try again")


@pytest.mark.parametrize("view", ["traces", "benchmark"])
def test_api_stopped_other_views_have_no_traceback(api_stopped, view):
    at = AppTest.from_function(_view_script, args=(view,), default_timeout=90).run()
    audit(at, f"offline {view}")


def test_benchmark_view_with_no_runs_is_clean(live, monkeypatch, tmp_path):
    from dashboard.views import benchmark
    monkeypatch.setattr(benchmark, "RESULTS", tmp_path / "none")
    monkeypatch.setattr(api_client, "get_client", lambda: api_client.ApiClient())
    at = AppTest.from_function(_view_script, args=("benchmark",), default_timeout=90).run()
    audit(at, "benchmark, no runs")                                   # was: "... None were found ..."
    assert "No runs were found" in "\n".join(_texts(at))


def test_traces_view_every_trace(live, monkeypatch):
    _fill_traces(live)
    monkeypatch.setattr(api_client, "get_client", lambda: api_client.ApiClient())
    at = AppTest.from_function(_view_script, args=("traces",), default_timeout=90).run()
    audit(at, "traces list")
    sel = at.selectbox(key="trace_sel")
    assert len(sel.options) >= 10
    for i in range(len(sel.options)):
        at.selectbox(key="trace_sel").select_index(i).run()
        audit(at, f"trace #{i}")
    at.text_input(key="trace_q").input("no-such-text-anywhere").run()
    audit(at, "trace search miss")


def test_benchmark_view_every_run_split_and_case(live, monkeypatch):
    from dashboard.views import benchmark
    monkeypatch.setattr(benchmark, "RESULTS", ROOT / "results")      # the real, committed benchmark runs
    monkeypatch.setattr(api_client, "get_client", lambda: api_client.ApiClient())
    at = AppTest.from_function(_view_script, args=("benchmark",), default_timeout=90).run()
    audit(at, "benchmark")
    runs = at.selectbox(key="bench_run").options
    assert len(runs) >= 2
    opened = 0
    for r in range(len(runs)):
        at.selectbox(key="bench_run").select_index(r).run()
        audit(at, f"run {runs[r]}")
        splits = [s for s in at.get("button_group") if getattr(s, "key", None) == "bench_split"]
        for opt in (splits[0].options if splits else []):
            at.get("button_group")  # noqa: B018 - re-read after each run
            [s for s in at.get("button_group") if s.key == "bench_split"][0].set_value(opt).run()
            audit(at, f"run {runs[r]} split {opt}")
        cases = [s for s in at.selectbox if s.key == "bench_case"]
        if cases:
            n = len(cases[0].options)
            for i in sorted({0, n // 2, n - 1}):          # first, middle, last case of each run
                at.selectbox(key="bench_case").select_index(i).run()
                audit(at, f"run {runs[r]} case #{i}")
                for key in [b.key for b in at.button if (b.key or "").startswith("open_")][:2]:
                    at.button(key=key).click().run()       # the trace is not in this API: plain "not found"
                    audit(at, f"run {runs[r]} case #{i} {key}")
                    opened += 1
    assert opened >= 1
