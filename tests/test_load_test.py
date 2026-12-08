"""Final Prompt 7, part C: the load test's ~5-second smoke version (in process, mock, no network) and the optional
mock latency. Also the YOUR TRAFFIC page wiring (part A's website)."""
from __future__ import annotations

import importlib.util
import os
import re
import time
from pathlib import Path

import pytest

from neuroroute.adapters import mock

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "neuroroute" / "web"


def load_script():
    spec = importlib.util.spec_from_file_location("load_test_script", ROOT / "scripts" / "load_test.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_mock_latency_is_off_by_default_and_parsed_strictly(monkeypatch):
    monkeypatch.delenv(mock.MOCK_LATENCY_ENV, raising=False)
    assert mock.mock_latency_s() == 0.0
    monkeypatch.setenv(mock.MOCK_LATENCY_ENV, "300,100")
    assert all(0.2 <= mock.mock_latency_s() <= 0.4 for _ in range(50))
    monkeypatch.setenv(mock.MOCK_LATENCY_ENV, "50")
    assert mock.mock_latency_s() == pytest.approx(0.05)
    for bad in ("fast", "100,200", "-5", "1,2,3"):
        monkeypatch.setenv(mock.MOCK_LATENCY_ENV, bad)
        with pytest.raises(ValueError):
            mock.mock_latency_s()


def test_mock_call_sleeps_and_reports_the_time(monkeypatch):
    from neuroroute.core.schemas import ModelRole
    monkeypatch.setenv(mock.MOCK_LATENCY_ENV, "40,0")
    a = mock.MockAdapter(ModelRole.small, "m")
    t = time.perf_counter()
    r = a.complete([{"role": "user", "content": "hi"}])
    assert time.perf_counter() - t >= 0.035 and r.latency_ms >= 35 and r.text.startswith("[MOCK]")


def test_smoke_load_test_runs_in_about_five_seconds_and_writes_nothing(tmp_path):
    lt = load_script()
    before = {p for p in (ROOT / "results").rglob("*")}
    t = time.perf_counter()
    out = lt.smoke(duration_s=1.5, levels=(1, 3), mock_latency="20,5")
    took = time.perf_counter() - t
    assert took < 20
    assert {p for p in (ROOT / "results").rglob("*")} == before
    assert os.environ.get(mock.MOCK_LATENCY_ENV) is None           # restored
    assert [lv["clients"] for lv in out["levels"]] == [1, 3]
    for lv in out["levels"]:
        assert lv["ok"] > 0 and lv["errors"] == 0 and lv["all_mock"] is True
        assert lv["in_providers"]["p50_ms"] >= 15                    # the mock's sleep is counted as provider time
        o = lv["router_overhead"]
        assert o["p50_ms"] is not None and o["p50_ms"] >= 0 and o["p99_ms"] >= o["p50_ms"]
        assert lv["end_to_end"]["p50_ms"] >= lv["in_providers"]["p50_ms"]
    assert any("Provider quotas are the bottleneck" in x for x in out["conclusion"])


def test_report_numbers_and_conclusion_follow_the_data():
    lt = load_script()

    def level(c, rps, over, prov):
        d = {"n": 1, "p50_ms": over, "p95_ms": over, "p99_ms": over, "mean_ms": over, "max_ms": over}
        return {"clients": c, "throughput_rps": rps, "model_calls_per_request": 2.0, "requests": 10, "errors": 0,
                "router_overhead": d, "in_providers": {**d, "p50_ms": prov}, "end_to_end": d}
    calm = lt.conclusion([level(1, 1.0, 50, 600), level(10, 9.0, 60, 600)], None)
    assert not any("saturated" in x for x in calm)
    busy = lt.conclusion([level(1, 1.0, 50, 600), level(10, 9.0, 100, 600), level(50, 9.5, 4000, 600)], None)
    assert any("saturated" in x and "LONGER" in x for x in busy)
    assert lt.percentile([1, 2, 3, 4], 50) == 2.5 and lt.percentile([], 50) is None


def test_provider_time_counts_only_executed_model_calls():
    lt = load_script()
    body = {"node_results": [{"model": None, "status": "executed", "latency_ms": 5},
                             {"model": "m", "status": "executed", "latency_ms": 300},
                             {"model": "m", "status": "skipped", "latency_ms": 0},
                             {"model": "v", "status": "executed", "latency_ms": 200}]}
    assert lt.provider_ms(body) == (500.0, 2)


def test_your_traffic_page_is_wired_and_labels_samples_synthetic():
    html = (WEB / "index.html").read_text(encoding="utf-8")
    assert '>YOUR TRAFFIC<' in html and 'id="page-traffic"' in html and 'id="traffic-body"' in html
    app = (WEB / "js" / "app.js").read_text(encoding="utf-8")
    assert 'import * as traffic from "./traffic.js"' in app and "traffic }" in app
    js = (WEB / "js" / "traffic.js").read_text(encoding="utf-8")
    assert "/replay/estimate" in js and "synthetic example" in js.lower() and "SYNTHETIC EXAMPLES" in js
    assert "Download CSV" in js and "Download JSON" in js and "dragover" in js
    # the built-in example: shown when the page opens, labelled, with the per-question table and the scaled-up line
    assert '"/replay/example"' in js and "loadExample()" in js and "EXAMPLE · SYNTHETIC" in js
    assert "How each question " in js and "Scaled up: " in js
    assert "innerHTML" not in js and "localStorage" not in js
    assert re.search(r'csvCell', js) and "^[=+\\-@" in js         # spreadsheet formula injection guarded
    for name in ("support_desk_synthetic.csv", "tutoring_app_synthetic.jsonl"):
        assert (WEB / "samples" / name).is_file()
