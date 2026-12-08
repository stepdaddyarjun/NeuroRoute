"""Final Prompt 4: the web console (neuroroute/web), GET /proof, the access-code gate, brand sync, baseline
streaming and the one-process start mode. Mock mode, no network. The browser logic tests run the page's own ES
modules under Node (skipped when Node is not installed)."""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neuroroute.api.demo_limits import DemoLimiter
from neuroroute.api.main import create_app
from neuroroute.api.proof import load_proof
from neuroroute.api.public import CSP, ClientLimiter
from neuroroute.core.config import load_settings
from scripts import build_web_brand
from scripts import start_hosted as sh
from tests.conftest import env

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "neuroroute" / "web"
CODE = "kestrel-access-9931"
PROOF_FILES = [ROOT / "results/final-1/summary.json", ROOT / "results/router-1/metrics.json",
               ROOT / "results/router-1/frontier.json"]


@pytest.fixture
def client(settings, tracer):
    return TestClient(create_app(settings, trace_logger=tracer))


def gated_app(tracer, *, code: str | None = CODE, per_minute: int = 4, **extra):
    vars_ = {"NEUROROUTE_PUBLIC_API": "true", "DEMO_REQUIRE_ACCESS": "true", **extra}
    if code is not None:
        vars_["DEMO_ACCESS_CODE"] = code
    s = load_settings(env(**vars_))
    return TestClient(create_app(s, trace_logger=tracer, limiter=DemoLimiter(100, 1000),
                                 client_limiter=ClientLimiter(per_minute, 100)))


def q(i: int = 1) -> dict:
    return {"text": f"what is {i}+1?", "use_memory": False}


def sse_events(raw: str) -> list[dict]:
    out = []
    for block in raw.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.split("\n") if ": " in line and not line.startswith(":"))
        if "event" in fields:
            out.append({"type": fields["event"], "data": json.loads(fields["data"])})
    return out


# ---------------------------------------------------------------- static files: types and security headers

@pytest.mark.parametrize("path,ctype", [
    ("/", "text/html"), ("/index.html", "text/html"), ("/web.css", "text/css"), ("/brand.css", "text/css"),
    ("/theme.css", "text/css"), ("/flow.css", "text/css"), ("/hero-light.svg", "image/svg+xml"),
    ("/js/app.js", "text/javascript"), ("/js/route.js", "text/javascript"), ("/js/proof.js", "text/javascript"),
    ("/js/pathway.js", "text/javascript"), ("/samples/receipt.png", "image/png"),
    ("/favicon.svg", "image/svg+xml"), ("/samples/bar_chart.png", "image/png"),
    ("/fonts/JetBrainsMono-Regular.woff2", "font/woff2"), ("/fonts/InstrumentSerif-Regular.woff2", "font/woff2"),
])
def test_static_files_have_the_right_type_and_security_headers(client, path, ctype):
    r = client.get(path)
    assert r.status_code == 200, path
    assert r.headers["content-type"].split(";")[0] == ctype
    assert r.headers["content-security-policy"] == CSP
    assert r.headers["x-content-type-options"] == "nosniff"
    assert r.headers["referrer-policy"] == "no-referrer"
    assert r.headers["cache-control"] == "no-cache"      # revalidate: never mix old and new modules after a deploy


def test_unchanged_static_files_answer_304(client):
    first = client.get("/js/app.js")
    again = client.get("/js/app.js", headers={"If-None-Match": first.headers["etag"]})
    assert again.status_code == 304


def test_every_web_file_is_served(client):
    for path in WEB.rglob("*"):
        if path.is_file():
            rel = path.relative_to(WEB).as_posix()
            assert client.get("/" + rel).status_code == 200, rel


def test_api_routes_keep_priority_over_the_static_mount(client):
    assert client.get("/health").json()["mock"] is True
    assert "plan" in client.post("/plan/live", json={"text": "hi"}).json()
    assert client.get("/ops/live").headers["content-type"].startswith("application/json")
    assert client.get("/no-such-file.js").status_code == 404
    assert client.post("/", json={}).status_code == 405       # the static mount only serves reads


def test_public_api_still_hides_docs_with_the_console_mounted(tracer):
    c = TestClient(create_app(load_settings(env(NEUROROUTE_PUBLIC_API="true")), trace_logger=tracer))
    for path in ("/docs", "/openapi.json", "/redoc"):
        assert c.get(path).status_code == 404
    assert c.get("/").status_code == 200
    assert c.get("/traces").status_code == 404


def test_pages_obey_the_self_only_csp_and_never_build_html_from_strings():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert re.search(r"<script(?![^>]*\bsrc=)", html) is None, "inline <script> is blocked by the CSP"
    assert "<style" not in html and " style=" not in html, "inline styles are blocked by the CSP"
    assert re.search(r"\son[a-z]+=", html) is None, "inline event handlers are blocked by the CSP"
    texts = {p.name: p.read_text(encoding="utf-8") for p in [*WEB.rglob("*.js"), *WEB.rglob("*.css"), WEB / "index.html"]}
    for name, text in texts.items():
        # no CDN / external resources: every src, href to a script or style, url() and fetch is our own origin
        assert not re.search(r"""(src=|url\(|import\s.*from\s|fetch\()\s*["']?(https?:)?//""", text), name
        # Final Prompt 4 redesign: the server's HTML (dashboard/web_render.py, escaped there) goes in through ONE
        # helper, dom.js insertHTML, which also drops any <script>; nothing else may set HTML
        allowed = 1 if name == "dom.js" else 0
        assert text.count("innerHTML") == allowed, name
        assert "outerHTML" not in text and "insertAdjacentHTML" not in text and "document.write" not in text, name
        assert "eval(" not in text and "new Function" not in text, name
        assert 'setAttribute("style"' not in text, name
    external = re.findall(r'href="(https?://[^"]+)"', html)
    # Prompt 4b: the STORY page's research timeline also links the papers' arXiv abstract pages (plain links)
    assert external and all(u.startswith("https://github.com/stepdaddyarjun/NeuroRoute")
                            or re.fullmatch(r"https://arxiv\.org/abs/\d{4}\.\d{5}", u) for u in external)


def test_local_storage_is_used_only_by_store_js_and_only_for_runs_and_theme():
    users = [p.name for p in (WEB / "js").glob("*.js") if "localStorage." in p.read_text(encoding="utf-8")]
    assert users == ["store.js"]
    store = (WEB / "js" / "store.js").read_text(encoding="utf-8")
    assert set(re.findall(r'const (\w+_KEY) = "([^"]+)"', store)) == {("THEME_KEY", "neuroroute.theme"),
                                                                       ("RUNS_KEY", "neuroroute.runs")}
    for fn in ("getTheme", "setTheme", "getRuns", "addRun", "removeRun", "clearRuns"):
        body = store.split(f"export function {fn}(")[1].split("\nexport ")[0]
        assert "try {" in body and "catch" in body, fn


def test_page_has_reduced_motion_dark_mode_phone_layout_and_aria_live():
    css = (WEB / "web.css").read_text(encoding="utf-8")
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert "@media (prefers-reduced-motion: reduce)" in css
    assert "@media (max-width: 760px)" in css and "grid-template-columns: minmax(0, 1fr);" in css
    assert 'aria-live="polite"' in html and 'id="mockbar"' in html
    assert '<a class="nr-skip" href="#main">' in html
    assert 'maxlength="2000"' in html
    # the dashboard's design: same hero, same nav, same chips
    for label in ("Every input gets <em>its own pathway.</em>", ">ROUTE<", ">BENCHMARK<", ">TRACES<", ">OPS<",
                  "Ask anything…", "Compare with fixed pipeline", "Route →", "■ MOCK MODE"):
        assert label in html, label
    route = (WEB / "js" / "route.js").read_text(encoding="utf-8")
    assert "How much is accuracy worth to you?" in route


# ---------------------------------------------------------------- brand sync

def test_brand_css_is_generated_from_brand_py_and_not_drifted():
    assert (WEB / "brand.css").read_text(encoding="utf-8") == build_web_brand.brand_css(), \
        "run scripts/build_web_brand.py"
    assert build_web_brand.main(["--check"]) == 0


def test_brand_css_has_every_colour_for_both_themes():
    from dashboard.components.brand import PALETTES
    css = build_web_brand.brand_css()
    light = css.split(":root {", 1)[1].split("}", 1)[0]
    dark = css.split(':root[data-theme="dark"] {', 1)[1].split("}", 1)[0]
    for key, value in PALETTES["light"].items():
        assert f"--{key}: {value};" in light
    for key, value in PALETTES["dark"].items():
        assert f"--{key}: {value};" in dark
    assert "prefers-color-scheme: dark" in css and ':root[data-theme="dark"]' in css


def test_brand_drift_is_detected(monkeypatch):
    from dashboard.components import brand
    monkeypatch.setitem(brand.PALETTES["light"], "accent", "#123456")
    monkeypatch.setattr(build_web_brand, "PALETTES", brand.PALETTES)
    assert build_web_brand.main(["--check"]) == 1


def test_fonts_in_web_css_exist():
    css = (WEB / "web.css").read_text(encoding="utf-8")
    fonts = re.findall(r'url\("/fonts/([^"]+)"\)', css)
    assert len(fonts) == 5
    for f in fonts:
        assert (ROOT / "dashboard" / "assets" / "fonts" / f).is_file(), f


# ---------------------------------------------------------------- /proof (read only)

def _hashes() -> list[str]:
    return [hashlib.sha256(p.read_bytes()).hexdigest() for p in PROOF_FILES]


def test_proof_serves_the_saved_results_read_only(client):
    before = _hashes()
    r = client.get("/proof")
    assert r.status_code == 200 and r.headers["content-security-policy"] == CSP
    data = r.json()
    summary = json.loads(PROOF_FILES[0].read_text(encoding="utf-8"))
    frontier = json.loads(PROOF_FILES[2].read_text(encoding="utf-8"))
    assert data["read_only"] is True
    assert data["final_1"]["metrics"]["adaptive"]["accuracy"] == summary["metrics"]["adaptive"]["accuracy"]
    assert data["final_1"]["total_cases"] == summary["total_cases"] and data["final_1"]["mock"] is False
    old = client.get("/proof?router=router-1").json()["router"]          # router-1 stays available (Prompt 5)
    assert old["name"] == "router-1"
    assert old["frontier"]["routers"] == frontier["routers"]
    assert len(old["frontier"]["questions"]) == len(frontier["questions"])
    for method in ("post", "put", "delete"):
        assert getattr(client, method)("/proof").status_code == 405
    client.get("/proof")
    assert _hashes() == before, "results files must never change"


def test_proof_has_no_question_text_and_missing_files_are_none(tmp_path):
    data = load_proof()
    for name in data["routers_available"]:
        for q in load_proof(router=name)["router"]["frontier"]["questions"]:
            assert set(q) == {"id", "source", "category", "v1_tier", "learned_tier", "oracle_tier", "tiers"}
    empty = load_proof(tmp_path)
    assert empty["final_1"] is None and empty["router"] is None and empty["routers_available"] == []


def test_proof_works_on_the_public_api(tracer):
    c = TestClient(create_app(load_settings(env(NEUROROUTE_PUBLIC_API="true")), trace_logger=tracer))
    assert c.get("/proof").json()["router"] is not None


# ---------------------------------------------------------------- access code (DEMO_REQUIRE_ACCESS, public API)

def test_require_access_refuses_model_calls_without_the_code(tracer):
    c = gated_app(tracer)
    r = c.post("/route", json=q())
    assert r.status_code == 403 and r.json()["type"] == "access_code_required"
    assert r.json()["title"] == "This demo needs an access code to run questions."
    assert c.post("/baseline", json=q()).json()["type"] == "access_code_required"
    assert c.post("/route/stream", json=q()).json()["type"] == "access_code_required"
    assert c.post("/route", json=q(), headers={"X-Demo-Code": CODE}).status_code == 200
    raw = c.post("/route/stream?mode=baseline_strong", json=q(2), headers={"X-Demo-Code": CODE}).text
    assert sse_events(raw)[-1]["type"] == "final"


def test_require_access_gates_even_a_cache_hit(tracer):
    c = gated_app(tracer)
    assert c.post("/route", json=q(5), headers={"X-Demo-Code": CODE}).status_code == 200
    r = c.post("/route", json=q(5))
    assert r.status_code == 403 and r.json()["type"] == "access_code_required"


def test_free_pages_stay_open_without_the_code(tracer):
    c = gated_app(tracer)
    assert c.post("/plan/live", json={"text": "hi"}).status_code == 200
    assert c.get("/proof").status_code == 200 and c.get("/ops/live").status_code == 200
    assert c.get("/").status_code == 200
    h = c.get("/health").json()["public_demo"]
    assert h["access_code_required"] is True and h["max_image_mb"] == 3.0


def test_wrong_codes_use_up_the_visitors_slots(tracer):
    c = gated_app(tracer, per_minute=2)
    bad = {"X-Demo-Code": "guess"}
    assert [c.post("/route", json=q(i), headers=bad).json()["type"] for i in range(3)] == \
        ["access_code_required", "access_code_required", "client_busy"]


def test_require_access_without_a_configured_code_fails_closed(tracer):
    c = gated_app(tracer, code=None)
    assert c.post("/route", json=q(), headers={"X-Demo-Code": "anything"}).status_code in (403, 429)
    assert c.post("/route", json=q()).json()["type"] == "access_code_required"


def test_require_access_needs_the_public_api(tracer):
    s = load_settings(env(DEMO_REQUIRE_ACCESS="true", DEMO_ACCESS_CODE=CODE))
    assert s.public_demo.require_code is False
    c = TestClient(create_app(s, trace_logger=tracer))
    assert c.post("/route", json=q()).status_code == 200
    assert "access_code_required" not in c.get("/health").json()["public_demo"]     # local /health unchanged


def test_the_code_never_appears_in_responses(tracer):
    c = gated_app(tracer)
    for r in (c.post("/route", json=q(7), headers={"X-Demo-Code": CODE}), c.get("/health"), c.get("/ops/live")):
        assert CODE not in r.text


# ---------------------------------------------------------------- baseline streaming (the race page's second lane)

def test_baseline_stream_events_for_the_race(client):
    events = sse_events(client.post("/route/stream?mode=baseline_strong", json={"text": "hi", "no_cache": True}).text)
    types = [e["type"] for e in events]
    assert types[0] == "run_started" and events[0]["data"]["mode"] == "baseline_strong"
    assert "plan" in types and "node_finished" in types and types[-1] == "final"
    final = events[-1]["data"]
    assert final["mode"] == "baseline_strong" and final["mock"] is True and final["view_token"]
    assert final["stop_decision"]["rule"] == "fixed_pipeline"
    assert any(e["data"].get("type") == "llm_strong" for e in events if e["type"] == "node_finished")
    assert client.post("/route/stream?mode=baseline_medium", json={"text": "hi"}).status_code == 400


def test_a_race_is_two_streams_and_both_finish(client):
    a = sse_events(client.post("/route/stream", json={"text": "what is 18% of 2,450?", "no_cache": True}).text)
    b = sse_events(client.post("/route/stream?mode=baseline_strong",
                               json={"text": "what is 18% of 2,450?", "no_cache": True}).text)
    assert a[-1]["data"]["mode"] == "adaptive" and b[-1]["data"]["mode"] == "baseline_strong"
    assert client.get("/ops/live").json()["by_mode"] == {"adaptive": 1, "baseline_strong": 1}


# ---------------------------------------------------------------- one-process start (NEUROROUTE_UI=console)

class FakeProc:
    def __init__(self, cmd, exit_after=None, code=0, **kw):
        self.cmd, self.kw, self.code, self.polls, self.exit_after = cmd, kw, code, 0, exit_after
        self.returncode, self.terminated = None, False

    def poll(self):
        self.polls += 1
        if self.returncode is None and self.exit_after is not None and self.polls > self.exit_after:
            self.returncode = self.code
        return self.returncode

    def terminate(self):
        self.terminated, self.returncode = True, -15

    def kill(self):
        self.returncode = -9

    def wait(self, timeout=None):
        return self.returncode


def test_ui_mode_values():
    assert sh.ui_mode({}) == "streamlit" and sh.ui_mode({"NEUROROUTE_UI": ""}) == "streamlit"
    assert sh.ui_mode({"NEUROROUTE_UI": " Console "}) == "console"
    with pytest.raises(SystemExit):
        sh.ui_mode({"NEUROROUTE_UI": "react"})


def test_console_command_is_one_public_uvicorn_without_streamlit():
    cmd = sh.console_command(10000)
    assert cmd[1:4] == ["-m", "uvicorn", "neuroroute.api.main:app"]
    assert cmd[cmd.index("--host") + 1] == "0.0.0.0" and cmd[cmd.index("--port") + 1] == "10000"
    assert cmd[cmd.index("--workers") + 1] == "1" and "--reload" not in cmd
    assert not any("streamlit" in part for part in cmd)


def test_console_mode_starts_exactly_one_process(monkeypatch, capsys):
    made: list[FakeProc] = []

    def popen(cmd, **kw):
        p = FakeProc(cmd, exit_after=2, code=0, **kw)
        made.append(p)
        return p

    monkeypatch.setenv("NEUROROUTE_UI", "console")
    monkeypatch.setenv("PORT", "10000")
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value_never_printed_123456")
    monkeypatch.setattr(sh.subprocess, "Popen", popen)
    monkeypatch.setattr(sh.signal, "signal", lambda *a: None)
    monkeypatch.setattr(sh, "api_ready", lambda url: pytest.fail("console mode must not wait for a private API"))
    monkeypatch.setattr(sh.time, "sleep", lambda s: None)
    monkeypatch.setattr(sh, "make_dirs", lambda root=sh.ROOT: None)
    monkeypatch.chdir(ROOT)
    assert sh.main() == 1                     # the server stopping on its own is a failure for the host
    assert len(made) == 1 and made[0].cmd == sh.console_command(10000)
    out = capsys.readouterr().out
    assert "0.0.0.0:10000" in out and "no Streamlit" in out and "gsk_secret" not in out


def test_unset_ui_keeps_the_two_process_start(monkeypatch):
    made: list[FakeProc] = []

    def popen(cmd, **kw):
        p = FakeProc(cmd, exit_after=(2 if made else None), **kw)
        made.append(p)
        return p

    monkeypatch.delenv("NEUROROUTE_UI", raising=False)
    monkeypatch.setattr(sh.subprocess, "Popen", popen)
    monkeypatch.setattr(sh.signal, "signal", lambda *a: None)
    monkeypatch.setattr(sh, "api_ready", lambda url: True)
    monkeypatch.setattr(sh.time, "sleep", lambda s: None)
    monkeypatch.setattr(sh, "make_dirs", lambda root=sh.ROOT: None)
    monkeypatch.chdir(ROOT)
    sh.main()
    assert len(made) == 2
    assert made[0].cmd == sh.api_command() and "streamlit" in made[1].cmd


def test_render_yaml_runs_the_console_on_branch_final():
    import yaml
    svc = yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))["services"][0]
    by_key = {v["key"]: v.get("value") for v in svc["envVars"]}
    assert (svc["name"], svc["branch"], svc["healthCheckPath"]) == ("neuroroute-final", "final", "/health")
    assert by_key["NEUROROUTE_UI"] == "console" and by_key["NEUROROUTE_PUBLIC_API"] == "true"
    # open demo (2026-12-08): no access code on neuroroute-final, so Render doesn't ask for one
    assert by_key["NEUROROUTE_TRUST_PROXY"] == "true" and by_key["DEMO_REQUIRE_ACCESS"] == "false"
    assert "DEMO_ACCESS_CODE" not in by_key
    for secret in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        assert by_key[secret] is None
    s = load_settings({**{k: v for k, v in by_key.items() if v is not None}, "GROQ_API_KEY": "gsk_x",
                       "GEMINI_API_KEY": "g_x"})
    assert s.public_demo.public_api and not s.public_demo.require_code and s.public_demo.trust_proxy
    c = TestClient(create_app(load_settings({**{k: v for k, v in by_key.items() if v is not None},
                                             "NEUROROUTE_MOCK": "true", "NEUROROUTE_SKIP_DOTENV": "1"})))
    assert c.get("/health").json()["public_demo"]["access_code_required"] is False
    assert c.post("/route", json=q()).status_code == 200          # questions run without a code


# ---------------------------------------------------------------- the page's own logic, run under Node

NODE = shutil.which("node")
NODE_SCRIPT = r"""
import { pathToFileURL } from "node:url";
import { readFileSync } from "node:fs";
const [base, frontierPath, casesPath] = process.argv.slice(2);
const live = await import(pathToFileURL(base + "/route.js").href);
const proof = await import(pathToFileURL(base + "/proof.js").href);
const dom = await import(pathToFileURL(base + "/dom.js").href);
const F = JSON.parse(readFileSync(frontierPath, "utf8"));
const cases = JSON.parse(readFileSync(casesPath, "utf8"));
const out = {
  choose: cases.choose.map((c) => live.chooseTier(c.p, c.c, c.lam)),
  recompute: proof.recompute(F),
  flips: proof.flips(F).length,
  caveats: proof.caveats(cases.final1, { frontier: F, metrics: cases.metrics }).map(proof.pointText),
  lambdaEnds: [live.lambdaFromSlider(0), live.lambdaFromSlider(100)],
  fmt: [dom.fmt.usd(0), dom.fmt.usd(0.00065), dom.fmt.usd(0.0123), dom.fmt.ms(0.4), dom.fmt.ms(512.3), dom.fmt.ms(2974.7),
        dom.fmt.usd(-0.000887)],
};
console.log(JSON.stringify(out));
"""


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed: the browser-logic checks need it")
@pytest.mark.parametrize("run", ["router-1", "router-2"])
def test_browser_logic_matches_python_and_the_files(tmp_path, settings, tracer, run):
    frontier_path = ROOT / "results" / run / "frontier.json"
    from neuroroute.learning.router_model import choose_tier
    preview = TestClient(create_app(settings, trace_logger=tracer)).post(
        "/plan/live", json={"text": "How many vacation days do employees get per year?"}).json()["learned"]
    choose = [{"p": preview["p"], "c": preview["c"], "lam": lam} for lam in (0, 1, 10, 100, 500, 1000, 3000, 1e4, 1e5)]
    choose += [{"p": {"small": 0.5, "medium": 0.5, "strong": 0.5}, "c": {"small": 1e-4, "medium": 1e-4, "strong": 2e-4},
                "lam": 0}]                                       # a tie: the cheaper, then lower tier wins
    proof_data = load_proof(router=run)
    metrics = proof_data["router"]["metrics"]
    final1 = proof_data["final_1"]
    cases = {"choose": choose, "final1": final1, "metrics": metrics}
    (tmp_path / "cases.json").write_text(json.dumps(cases), encoding="utf-8")
    script = tmp_path / "check.mjs"
    script.write_text(NODE_SCRIPT, encoding="utf-8")
    proc = subprocess.run([NODE, str(script), (WEB / "js").as_posix(), frontier_path.as_posix(),
                           (tmp_path / "cases.json").as_posix()], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])

    assert out["choose"] == [choose_tier(c["p"], c["c"], c["lam"]) for c in choose]
    assert out["choose"][-1] == "small"
    routers = json.loads(frontier_path.read_text(encoding="utf-8"))["routers"]
    for name, got in out["recompute"].items():
        assert got["accuracy"] == pytest.approx(routers[name]["accuracy"], abs=1e-12), name
        assert got["cost"] == pytest.approx(routers[name]["cost"], rel=1e-9), name
    assert out["flips"] == sum(q["learned_tier"] != q["v1_tier"]
                               for q in json.loads(frontier_path.read_text(encoding="utf-8"))["questions"])
    cav = " ".join(out["caveats"])
    # Point format changed (figure first, then the explanation) when "Where it helped" was added next to it.
    assert "cheaper than always-medium: no real saving" in cav
    assert "average time: slower than always-strong" in cav
    assert f"64 / {metrics['n_questions']} test questions: too few to be sure" in cav
    assert ("not promoted" in cav) == (not metrics["promotion"]["promote"])
    assert (run == "router-1") or ("test questions already seen before" in cav)     # router-2 says test was read before
    assert out["lambdaEnds"] == [100000, 1]
    assert out["fmt"] == ["$0", "$0.000650", "$0.0123", "<1 ms", "512 ms", "2.97 s", "−$0.000887"]


# ---------------------------------------------------------------- Final Prompt 5: router-2 by default, router-1 kept

def test_proof_shows_router_2_by_default_and_router_1_on_request(client):
    data = client.get("/proof").json()
    assert data["routers_available"] == ["router-2", "router-1"]
    assert data["router_name"] == "router-2" and data["router"]["source"] == "results/router-2"
    r2 = json.loads((ROOT / "results/router-2/frontier.json").read_text(encoding="utf-8"))
    assert data["router"]["frontier"]["routers"] == r2["routers"]
    one = client.get("/proof?router=router-1").json()
    assert one["router_name"] == "router-1" and one["router"]["metrics"]["n_questions"] == 45


@pytest.mark.parametrize("bad", ["router-3", "../final-1", "results/router-1", "", "ROUTER-1"])
def test_proof_refuses_unknown_router_names(client, bad):
    r = client.get("/proof", params={"router": bad})
    assert r.status_code == 400 and "router must be one of" in r.json()["detail"]
    with pytest.raises(ValueError):
        load_proof(router=bad)


def test_proof_falls_back_to_router_1_when_router_2_is_missing(tmp_path):
    (tmp_path / "results" / "router-1").mkdir(parents=True)
    for f in ("metrics.json", "frontier.json"):
        shutil.copy(ROOT / "results" / "router-1" / f, tmp_path / "results" / "router-1" / f)
    data = load_proof(tmp_path)
    assert data["router_name"] == "router-1" and data["routers_available"] == ["router-1"]
    assert load_proof(tmp_path, router="router-2")["router"] is None      # asked for, not there: None, no guess


def test_proof_router_files_stay_unchanged(client):
    files = [ROOT / f"results/{r}/{f}" for r in ("router-1", "router-2") for f in ("metrics.json", "frontier.json")]
    before = [hashlib.sha256(p.read_bytes()).hexdigest() for p in files]
    client.get("/proof")
    client.get("/proof?router=router-1")
    assert [hashlib.sha256(p.read_bytes()).hexdigest() for p in files] == before


def test_proof_page_has_the_router_switch():
    js = (WEB / "js" / "proof.js").read_text(encoding="utf-8")
    assert "routers_available" in js and "/proof?router=" in js and "encodeURIComponent(router)" in js
    assert "data.router_1" not in js
