"""Prompt 4b: the STORY page (neuroroute/web/story + the #page-story section of index.html) and
scripts/build_story_facts.py. Mock mode, no network. The number rule is the heart of it: no number is typed into
the page; every .stat names a fact in facts.json, every fact names its source file and says real / estimated / mock,
and a missing source file hides the fact instead of inventing one."""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from neuroroute.api.main import create_app
from neuroroute.api.public import CSP
from scripts import build_story_facts as bsf

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "neuroroute" / "web"
STORY = WEB / "story"
FACTS = STORY / "facts.json"
CHAPTERS = ["hero", "problem", "hard", "built", "think", "decides", "proof", "ideas", "engineering", "impact"]
ARXIV = ["2305.05176", "2310.12963", "2403.12031", "2404.14618", "2406.18665", "2410.10347", "2505.12601",
         "2601.07206", "2606.07587"]
GLOSSARY = ["token", "model", "router", "RAG", "verifier", "escalation", "λ", "oracle", "frontier",
            "confidence interval"]
KINDS = {"real", "estimated", "mock"}
# sources that are not files: the test count and the $0 preview
NON_FILE_SOURCES = ("pytest --collect-only", "POST /plan/live")


def story_html() -> str:
    html = (WEB / "index.html").read_text(encoding="utf-8")
    start = html.index('<section id="page-story"')
    end = html.index("<!-- ============================================================ ROUTE -->")
    return html[start:end]


def committed() -> dict:
    return json.loads(FACTS.read_text(encoding="utf-8"))


@pytest.fixture
def client(settings, tracer):
    return TestClient(create_app(settings, trace_logger=tracer))


# ---------------------------------------------------------------- served: tab, deep links, files

def test_story_tab_is_first_and_route_stays_the_landing_page(client):
    html = client.get("/").text
    nav = html[html.index('<nav class="nr-nav"'):html.index("</nav>", html.index('<nav class="nr-nav"'))]
    pages = re.findall(r'data-page="(\w+)"', nav)
    assert pages[0] == "story" and pages[1] == "route"
    assert '<a href="#story" data-page="story">STORY</a>' in nav
    assert 'id="page-story" data-page="story" hidden' in html        # hidden until #story is opened
    assert 'href="#story">New here? Read the story →</a>' in html    # the small link on ROUTE
    app_js = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    assert 'import * as story from "../story/story.js";' in app_js
    assert "const PAGES = { story, route," in app_js
    assert 'Object.prototype.hasOwnProperty.call(PAGES, first) ? first : "route"' in app_js   # default unchanged


def test_every_chapter_has_a_deep_link_and_an_anchor():
    html = story_html()
    for ch in CHAPTERS:
        assert f'href="#story/{ch}" data-ch="{ch}"' in html, ch
        assert f'id="story-{ch}" data-ch="{ch}"' in html, ch
    js = (STORY / "story.js").read_text(encoding="utf-8")
    assert all(f'"{ch}"' in js for ch in CHAPTERS)                   # show(arg) knows every chapter


@pytest.mark.parametrize("path,ctype", [("/story/story.js", "javascript"), ("/story/exhibits.js", "javascript"),
                                        ("/story/xray.js", "javascript"), ("/story/story.css", "text/css"),
                                        ("/story/noscript.css", "text/css"), ("/story/facts.json", "json")])
def test_story_files_are_served_with_the_security_headers(client, path, ctype):
    r = client.get(path)
    assert r.status_code == 200
    assert ctype in r.headers["content-type"]
    assert r.headers["content-security-policy"] == CSP
    assert r.headers["cache-control"] == "no-cache"


def test_stylesheets_are_linked_and_the_page_reads_without_javascript():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert '<link rel="stylesheet" href="/story/story.css">' in html
    assert '<noscript><link rel="stylesheet" href="/story/noscript.css"></noscript>' in html
    assert "#page-story { display: block !important; }" in (STORY / "noscript.css").read_text(encoding="utf-8")
    # the scroll-reveal hides things ONLY when the script has run (class st-js), so no-JS shows everything
    css = (STORY / "story.css").read_text(encoding="utf-8")
    assert ".st-js .st-reveal { opacity: 0;" in css and "\n.st-reveal {" not in css
    assert "@media (prefers-reduced-motion: reduce)" in css
    # all ten chapters' words are in the HTML itself (not built by JavaScript)
    text = re.sub(r"<[^>]+>", " ", story_html())
    assert len(text.split()) > 1500


def test_page_size_limits():
    js = sum(p.stat().st_size for p in STORY.glob("*.js"))
    assert js < 80_000, f"story JS is {js} bytes"
    for p in STORY.rglob("*"):
        if p.suffix.lower() in {".png", ".jpg", ".jpeg", ".webp", ".gif", ".svg"}:
            assert p.stat().st_size < 200_000, p


# ---------------------------------------------------------------- the number rule

def test_no_number_is_typed_into_a_stat():
    html = story_html()
    stats = re.findall(r'<span class="stat"([^>]*)>(.*?)</span>', html)
    assert len(stats) > 40
    for attrs, inner in stats:
        assert inner == "", f"a stat must be empty in the HTML (filled from facts.json): {attrs}"


def test_every_stat_has_a_fact_and_its_source():
    facts = committed()["facts"]
    for el in re.findall(r"<[^>]*class=\"stat\"[^>]*>", story_html()):
        key = re.search(r'data-fact="([^"]+)"', el)
        src = re.search(r'data-source="([^"]+)"', el)
        fmt = re.search(r'data-fmt="([^"]+)"', el)
        assert key and src and fmt, el
        if key.group(1) in facts:                                       # a missing fact is hidden on the page
            assert src.group(1) == facts[key.group(1)]["source"], el
    # stats made in JS (exhibits.js -> statEl) carry their source too
    assert '"data-source": f.source' in (STORY / "story.js").read_text(encoding="utf-8")


def test_committed_facts_have_value_unit_label_source_and_kind():
    data = committed()
    assert data["facts"] and data["series"]
    for key, f in data["facts"].items():
        assert set(f) >= {"value", "unit", "label", "source", "kind"}, key
        assert f["kind"] in KINDS and f["value"] is not None and f["label"], key
        if f["source"] not in NON_FILE_SOURCES:
            assert (ROOT / f["source"]).is_file(), (key, f["source"])
    for key, s in data["series"].items():
        assert s["kind"] in KINDS and s["data"], key
        assert s["source"].startswith(NON_FILE_SOURCES) or (ROOT / s["source"]).is_file(), key


def test_committed_facts_match_a_fresh_build_from_the_real_files():
    """facts.json is not stale: rebuilding from results/ gives the same values (the test count and the live
    lambda preview are rebuilt separately)."""
    fresh = bsf.build(ROOT, count_tests=False, with_lambda=False)
    old = committed()
    for key, f in fresh["facts"].items():
        assert key in old["facts"], f"rebuild facts.json: {key} is new"
        assert old["facts"][key]["value"] == f["value"], key
        assert old["facts"][key]["kind"] == f["kind"], key
    for key in ("cards", "pathways", "frontier", "learning_curve"):
        assert old["series"][key]["data"] == fresh["series"][key]["data"], key
    assert "code.tests" in old["facts"] and old["facts"]["code.tests"]["value"] > 1000


def test_facts_equal_the_numbers_in_the_result_files():
    data = bsf.build(ROOT, count_tests=False, with_lambda=False)["facts"]
    s = json.loads((ROOT / "results/final-1/summary.json").read_text(encoding="utf-8"))
    m = s["metrics"]
    assert data["f1.acc.adaptive"]["value"] == round(100 * m["adaptive"]["accuracy"], 1)
    assert data["f1.saving_vs_strong"]["value"] == round(m["adaptive"]["cost_reduction_pct_vs_baseline_strong"], 1)
    assert data["f1.per1000.strong"]["value"] == round(1000 * m["baseline_strong"]["avg_estimated_cost_usd"], 4)
    assert data["f1.saving_vs_strong"]["kind"] == "estimated" and data["f1.acc.adaptive"]["kind"] == "real"
    r = json.loads((ROOT / "results/router-2/metrics.json").read_text(encoding="utf-8"))
    assert data["r.promoted"]["value"] is r["promotion"]["promote"]
    assert data["r.ci_lo"]["value"] == round(r["paired_bootstrap"]["learned vs v1 rules"]["acc_ci95"][0], 1)
    load = json.loads((ROOT / "results/load-1/summary.json").read_text(encoding="utf-8"))
    assert load["mock"] is True
    assert all(f["kind"] == "mock" for k, f in data.items() if k.startswith("load."))   # simulated models stay MOCK
    from neuroroute.core.schemas import NodeType
    assert data["code.node_types"]["value"] == len(list(NodeType))


def test_missing_result_files_hide_facts_instead_of_inventing_them(tmp_path):
    empty = bsf.build(tmp_path, count_tests=False, with_lambda=False)
    assert empty["facts"] == {} and empty["series"] == {}
    assert {"f1", "r", "c", "mx", "oh", "load", "cfg"} <= set(empty["missing"])

    # only final-1 present: its facts appear, the learned router's and the load test's do not
    (tmp_path / "results/final-1").mkdir(parents=True)
    shutil.copy(ROOT / "results/final-1/summary.json", tmp_path / "results/final-1/summary.json")
    part = bsf.build(tmp_path, count_tests=False, with_lambda=False)
    assert "f1.acc.adaptive" in part["facts"]
    assert not any(k.startswith(("r.", "load.", "c.", "mx.")) for k in part["facts"])
    assert "load" in part["missing"] and "r" in part["missing"]


def test_a_field_missing_from_a_file_is_left_out(tmp_path):
    (tmp_path / "results/load-1").mkdir(parents=True)
    (tmp_path / "results/load-1/summary.json").write_text(json.dumps({"mock": True, "levels": []}), encoding="utf-8")
    out = bsf.build(tmp_path, count_tests=False, with_lambda=False)
    assert not any(k.startswith("load.") for k in out["facts"])
    assert any(k.startswith("load.") for k in out["missing"])


def test_the_page_hides_a_missing_fact():
    js = (STORY / "story.js").read_text(encoding="utf-8")
    assert "if (!fillStat(el)) hideUnit(el);" in js
    assert 'el.closest(".st-unit") || el.closest("li, p, .st-tile, figcaption")' in js
    ex = (STORY / "exhibits.js").read_text(encoding="utf-8")
    assert "if (ok === false) fig.hidden = true;" in ex                 # an exhibit with no data is hidden


def test_lambda_example_uses_real_router_values_and_no_model_call():
    out = bsf.Facts()
    bsf.router(ROOT, out)
    bsf.lambda_example(ROOT, out)
    ser = out.series["lambda_example"]
    L = ser["data"]
    assert ser["kind"] == "estimated" and L["question"] in bsf.LAMBDA_CANDIDATES
    from neuroroute.learning.router_model import choose_tier
    assert len({choose_tier(L["p"], L["c"], lam) for lam in L["grid"]}) >= 2   # the slider really moves it


# ---------------------------------------------------------------- links, papers, glossary

def test_no_external_urls_except_arxiv_and_github():
    texts = [story_html()] + [p.read_text(encoding="utf-8") for p in STORY.glob("*.js")] + \
            [p.read_text(encoding="utf-8") for p in STORY.glob("*.css")]
    urls = [u for t in texts for u in re.findall(r"https?://[^\s\"'<>)]+", t)]
    assert urls
    for u in urls:
        assert re.match(r"https://(arxiv\.org/abs/\d{4}\.\d{5}|github\.com/stepdaddyarjun/NeuroRoute)$", u), u
    assert not any(re.search(r"url\(\s*['\"]?(https?:)?//", t) for t in texts)   # no remote fonts or images
    html = story_html()
    for a in re.findall(r'<a [^>]*href="https://[^"]+"[^>]*>', html):
        assert 'rel="noopener"' in a


def test_all_nine_papers_are_linked():
    html = story_html()
    for aid in ARXIV:
        assert f'href="https://arxiv.org/abs/{aid}"' in html, aid
    assert html.count('class="st-took"') == len(ARXIV)


def test_glossary_terms_have_one_line_definitions():
    html = story_html()
    terms = re.findall(r'<dfn class="st-term" tabindex="0" data-def="([^"]+)">([^<]+)</dfn>', html)
    found = {t for _, t in terms}
    for term in GLOSSARY:
        assert term in found, term
    for d, t in terms:
        assert 10 < len(d) < 200 and "\n" not in d, t


def test_no_hype_words():
    text = re.sub(r"<[^>]+>", " ", story_html()).lower()
    for w in ("revolutionary", "game-changing", "game changing", "groundbreaking", "cutting-edge", "seamless"):
        assert w not in text, w


# ---------------------------------------------------------------- the mini X-ray: $0 only

def test_xray_only_calls_the_zero_dollar_preview():
    js = (STORY / "xray.js").read_text(encoding="utf-8")
    assert 'export const XRAY_ENDPOINT = "/plan/live";' in js
    calls = re.findall(r"\b(postJSON|getJSON|stream|postText|fetch)\(", js)
    assert calls == ["postJSON"]
    assert "postJSON(XRAY_ENDPOINT," in js
    for other in ("story.js", "exhibits.js"):
        src = (STORY / other).read_text(encoding="utf-8")
        assert re.findall(r"\b(postJSON|getJSON|stream|postText|fetch)\(([^,)]*)", src) in ([], [("getJSON", '"/story/facts.json"')])
        assert "/route" not in src.replace("../js/route.js", "")


def test_xray_samples_plan_with_no_model_call(settings, tracer, monkeypatch):
    import neuroroute.adapters.factory as factory
    import neuroroute.adapters.mock as mock

    def boom(*a, **k):
        raise AssertionError("the X-ray must never call a model")
    monkeypatch.setattr(mock.MockAdapter, "complete", boom)
    monkeypatch.setattr(factory, "make_adapter", boom, raising=False)
    c = TestClient(create_app(settings, trace_logger=tracer))
    js = (STORY / "xray.js").read_text(encoding="utf-8")
    samples = re.findall(r'^  "([^"]+)",$', js[js.index("export const SAMPLES"):js.index("];")], re.M)
    assert len(samples) == 3
    cats = []
    for text in samples:
        r = c.post("/plan/live", json={"text": text})
        assert r.status_code == 200 and r.json()["model_calls_made"] == 0
        cats.append(r.json()["category"])
        assert r.json()["plan"]["layers"] and r.json()["features"] is not None
    assert cats[-1] == "high_risk"                                     # the third sample shows the verifier path


# ---------------------------------------------------------------- the page's own logic, run under Node

NODE = shutil.which("node")
NODE_SCRIPT = r"""
import { pathToFileURL } from "node:url";
const story = await import(pathToFileURL(process.argv[2] + "/story.js").href);
const f = story.formatFact;
console.log(JSON.stringify([f(30.619, "pct"), f(25, "pct0"), f(1262, "int"), f(1.2031, "dec2"), f(10.567, "dec1"),
  f(1.7, "pts"), f(-3.39, "pts"), f(1.7283, "ms"), f(77.9, "ms"), f(0.404, "usd"), f(0.00040401, "usd"),
  f(0.012547, "usd"), f(0, "usd"), f(false, "int"), f("router-2", "")]));
"""


@pytest.mark.skipif(NODE is None, reason="Node.js is not installed: the browser-logic checks need it")
def test_number_formatting_in_the_browser(tmp_path):
    script = tmp_path / "check.mjs"
    script.write_text(NODE_SCRIPT, encoding="utf-8")
    proc = subprocess.run([NODE, str(script), STORY.as_posix()], capture_output=True, text=True, encoding="utf-8",
                          timeout=60)
    assert proc.returncode == 0, proc.stderr
    assert json.loads(proc.stdout.strip().splitlines()[-1]) == [
        "30.6%", "25%", "1,262", "1.20", "10.6", "+1.7", "−3.4", "1.73 ms", "77.9 ms", "$0.404", "$0.000404",
        "$0.013", "$0", "no", "router-2"]
