"""P11: dev / held-out split, learning curve, confidence quality, router overhead script, dashboard additions.
All offline, mock mode, no network."""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from neuroroute.benchmark.curves import auroc, confidence_quality, learning_curve
from neuroroute.benchmark.dataset import load_sources, source_name
from neuroroute.benchmark.metrics import summarize, write_summary
from neuroroute.benchmark.runner import read_rows, run_benchmark
from neuroroute.core.schemas import Mode
from neuroroute.execution.graph import NeuroRouter

ROOT = Path(__file__).resolve().parents[1]
DEV = ROOT / "data" / "eval" / "cases.jsonl"
HELD = ROOT / "data" / "eval" / "heldout.jsonl"


# ---------------------------------------------------------------- sources

def test_sources_are_named_and_duplicate_ids_refused(tmp_path):
    assert source_name(DEV) == "dev" and source_name(HELD) == "heldout" and source_name("x/extra.jsonl") == "extra"
    cases, src = load_sources([DEV, HELD])
    assert len(cases) == 64 and list(src.values()).count("dev") == 44 and list(src.values()).count("heldout") == 20
    assert [c.id for c in cases[:44]] == [c.id for c in load_sources([DEV])[0]]          # file by file, in order
    dupe = tmp_path / "other.jsonl"
    dupe.write_text(DEV.read_text(encoding="utf-8").splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="S01"):
        load_sources([DEV, dupe])
    with pytest.raises(ValueError, match="same source name"):
        load_sources([DEV, DEV])


@pytest.fixture
def settings(settings):
    """Benchmarks always run with provider fallback OFF (reliability session; asserted by run_benchmark)."""
    from neuroroute.benchmark.runner import benchmark_settings
    return benchmark_settings(settings)


@pytest.fixture
def mock_run(settings, tracer, tmp_path):
    router = NeuroRouter(settings, trace_logger=tracer)
    cases, src = load_sources([DEV, HELD])
    picked = [c for c in cases if c.id in {"S01", "R07", "M01", "HS01", "HR02", "HM01"}]
    out = tmp_path / "run"
    run_benchmark(router, picked, [Mode.adaptive, Mode.adaptive_memory, Mode.baseline_strong], out,
                  cases_path=[DEV, HELD], sources=src, log=lambda s: None)
    return out


def test_rows_are_tagged_and_summary_reports_every_split(mock_run):
    rows = read_rows(mock_run)
    assert {r["source"] for r in rows if r["case_id"].startswith("H")} == {"heldout"}
    assert {r["source"] for r in rows if not r["case_id"].startswith("H")} == {"dev"}
    meta = json.loads((mock_run / "run.json").read_text(encoding="utf-8"))
    assert meta["sources"] == ["dev", "heldout"] and len(meta["cases_files"]) == 2
    s = write_summary(mock_run)
    assert list(s["splits"]) == ["combined", "dev", "heldout"] and s["sources"] == ["dev", "heldout"]
    assert s["splits"]["dev"]["paired_cases"] == 3 and s["splits"]["heldout"]["paired_cases"] == 3
    assert s["paired_cases"] == 6 and s["metrics"] == s["splits"]["combined"]["metrics"]
    for sp in s["splits"].values():
        assert sp["learning_curve"]["n"] == sp["paired_cases"]
        assert set(sp["confidence_quality"]) == {"adaptive", "adaptive_memory"}
    csv_lines = (mock_run / "summary.csv").read_text(encoding="utf-8").splitlines()
    assert csv_lines[0].startswith("mode,n,accuracy") and csv_lines[0].endswith(",split")
    assert {ln.rsplit(",", 1)[1] for ln in csv_lines[1:]} == {"combined", "dev", "heldout"}


def test_first_pass_fields_are_stored(mock_run):
    rows = [r for r in read_rows(mock_run) if r["mode"] == "adaptive"]
    for r in rows:
        assert r["first_confidence"] is not None and r["first_accepted"] in (True, False)
        expect = r["pre_escalation_correct"] if r["escalated"] else r["correct"]
        assert r["first_correct"] == expect
    base = [r for r in read_rows(mock_run) if r["mode"] == "baseline_strong"]
    assert all(r["first_accepted"] is None for r in base)          # fixed pipelines never check confidence


def test_rows_without_source_belong_to_the_runs_cases_file(tmp_path):
    (tmp_path / "raw").mkdir()
    (tmp_path / "run.json").write_text(json.dumps({"run_id": "old", "cases_file": "data\\eval\\cases.jsonl"}),
                                       encoding="utf-8")
    row = {"case_id": "A", "category": "simple", "mode": "adaptive", "mock": False, "status": "ok", "correct": True,
           "estimated_cost_usd": 0.001, "latency_ms": 10, "input_tokens": 1, "output_tokens": 1, "model_calls": 1,
           "confidence": 0.9, "escalated": False}
    (tmp_path / "raw" / "results.jsonl").write_text(json.dumps(row) + "\n", encoding="utf-8")
    s = summarize(tmp_path)
    assert s["sources"] == ["dev"] and list(s["splits"]) == ["combined", "dev"]
    cq = s["confidence_quality"]["adaptive"]
    assert cq["n"] == 1 and cq["derived_from_final"] == 1            # pre-P11 row: first pass = final answer


# ---------------------------------------------------------------- learning curve

def _r(case, mode, cost, calls, correct, changed=None, action=None, source="dev"):
    return {"case_id": case, "mode": mode, "estimated_cost_usd": cost, "model_calls": calls, "correct": correct,
            "memory_changed_plan": changed, "memory_influence": {"action": action} if action else None,
            "source": source, "status": "ok"}


def test_learning_curve_cumulates_in_run_order_and_shows_what_got_worse():
    ok = {}
    for r in [_r("A", "adaptive", 0.004, 2, True), _r("A", "adaptive_memory", 0.004, 2, True, False),
              _r("B", "adaptive", 0.004, 2, True), _r("B", "adaptive_memory", 0.001, 1, True, True, "step_down"),
              _r("C", "adaptive", 0.004, 1, True), _r("C", "adaptive_memory", 0.002, 1, False, True, "step_down"),
              _r("D", "adaptive", 0.001, 1, False), _r("D", "adaptive_memory", 0.001, 1, True, False)]:
        ok[(r["case_id"], r["mode"])] = r
    pos = {("C", "adaptive_memory"): 1, ("A", "adaptive_memory"): 2, ("B", "adaptive_memory"): 3,
           ("D", "adaptive_memory"): 4}
    lc = learning_curve(ok, ["A", "B", "C", "D"], pos)
    assert [p["case_id"] for p in lc["points"]] == ["C", "A", "B", "D"]          # the memory run's order
    p2 = lc["points"][1]
    assert p2["cum_avg_cost_adaptive"] == pytest.approx(0.004) and p2["cum_avg_cost_memory"] == pytest.approx(0.003)
    assert p2["cum_calls_per_request_memory"] == pytest.approx(1.5) and p2["cum_share_changed"] == pytest.approx(0.5)
    assert p2["cum_accuracy_memory"] == pytest.approx(0.5) and p2["cum_accuracy_adaptive"] == pytest.approx(1.0)
    assert lc["worse_when_changed"] == [{"i": 1, "case_id": "C", "action": "step_down",
                                         "problems": ["answer became wrong"]}]
    assert lc["unchanged_but_grade_differs"] == 1                                   # D: same plan, model noise
    f = lc["final"]
    assert f["plans_changed"] == 2 and f["step_downs"] == 2 and f["share_changed"] == pytest.approx(0.5)
    assert f["cost_change_pct"] == pytest.approx(100 * (0.002 - 0.00325) / 0.00325)


def test_learning_curve_flags_higher_cost_and_more_calls():
    ok = {("A", "adaptive"): _r("A", "adaptive", 0.001, 1, True),
          ("A", "adaptive_memory"): _r("A", "adaptive_memory", 0.003, 2, True, True, "skip_ahead")}
    lc = learning_curve(ok, ["A"], {})
    assert lc["worse_when_changed"][0]["problems"] == ["cost more ($0.003000 vs $0.001000)",
                                                       "more model calls (2 vs 1)"]
    assert learning_curve({("A", "adaptive"): ok[("A", "adaptive")]}, ["A"], {}) is None


# ---------------------------------------------------------------- confidence quality

def test_auroc_matches_hand_computed_values():
    assert auroc([0.9, 0.8, 0.3, 0.1], [True, True, False, False]) == 1.0
    assert auroc([0.1, 0.2, 0.8, 0.9], [True, True, False, False]) == 0.0
    assert auroc([0.5, 0.5], [True, False]) == 0.5                                   # a tie counts 1/2
    # 3 correct (0.9, 0.6, 0.4) vs 2 wrong (0.7, 0.4): pairs won 0.9>0.7, 0.9>0.4, 0.6>0.4, tie 0.4=0.4 -> 3.5 / 6
    assert auroc([0.9, 0.6, 0.4, 0.7, 0.4], [True, True, True, False, False]) == pytest.approx(3.5 / 6)
    assert auroc([0.9], [True]) is None


def test_confidence_quality_groups_and_bins():
    def row(conf, correct, accepted, escalated=False, final=None):
        return {"first_confidence": conf, "first_correct": correct, "first_accepted": accepted,
                "escalated": escalated, "correct": final if final is not None else correct}
    rows = [row(0.95, True, True), row(0.85, True, True), row(0.81, False, True),
            row(0.5, False, False, escalated=True, final=True), row(0.1, False, False, escalated=True, final=False),
            row(1.0, True, True), row(0.3, None, False)]
    cq = confidence_quality(rows)
    assert cq["n"] == 6 and cq["left_out"]["ungraded"] == 1 and "not a calibration" in cq["label"]
    assert cq["accepted"] == {"n": 4, "accuracy": 0.75}
    assert cq["escalated"]["n"] == 2 and cq["escalated"]["accuracy"] == 0.0
    assert cq["escalated"]["accuracy_after_escalation"] == 0.5
    bins = {b["range"]: (b["n"], b["accuracy"]) for b in cq["bins"]}
    assert bins["0.8-1.0"] == (4, 0.75) and bins["0.0-0.2"] == (1, 0.0) and bins["0.2-0.4"] == (0, None)
    assert cq["auroc"] == pytest.approx(auroc([0.95, 0.85, 0.81, 0.5, 0.1, 1.0],
                                              [True, True, False, False, False, True]))


# ---------------------------------------------------------------- charts

def test_learning_curve_chart_is_written(mock_run):
    spec = importlib.util.spec_from_file_location("make_charts", ROOT / "scripts" / "make_charts.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main([str(mock_run)]) == 0
    p = mock_run / "charts" / "learning_curve.png"
    assert p.is_file() and p.stat().st_size > 5000


# ---------------------------------------------------------------- overhead script

def test_bench_overhead_runs_offline_and_writes_json(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("bench_overhead", ROOT / "scripts" / "bench_overhead.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    import socket
    monkeypatch.setattr(mod, "STORE_SIZES", (0, 50))
    monkeypatch.setenv("NEUROROUTE_MOCK", "true")                          # main() sets these; restored after
    monkeypatch.setenv("NEUROROUTE_MEMORY_DIR", str(tmp_path / "mem"))
    monkeypatch.setattr(socket.socket, "connect", socket.socket.connect)       # restored after the test
    monkeypatch.setattr(socket, "create_connection", socket.create_connection)
    out = tmp_path / "overhead.json"
    assert mod.main(["--repeats", "1", "--out", str(out)]) == 0
    res = json.loads(out.read_text(encoding="utf-8"))
    assert res["mock"] is True and res["network"] == "blocked" and res["inputs"] == 64
    assert set(res["stages"]) == {"analyzer", "estimator", "planner (no memory)"}
    assert res["memory"]["50"]["memory_lookup"]["n"] == 64 and res["memory"]["50"]["decisions_per_second_one_core"] > 0
    with pytest.raises(RuntimeError, match="network is blocked"):
        socket.create_connection(("127.0.0.1", 9))


def test_synthetic_records_are_deterministic():
    spec = importlib.util.spec_from_file_location("bench_overhead", ROOT / "scripts" / "bench_overhead.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    a = mod.synthetic_records(20, ["What is the refund policy?", "How many robots"])
    b = mod.synthetic_records(20, ["What is the refund policy?", "How many robots"])
    assert [r.query for r in a] == [r.query for r in b] and all(r.mock for r in a)


# ---------------------------------------------------------------- dashboard

def test_viewmodel_splits_curve_and_confidence(mock_run):
    from dashboard import viewmodel as vm
    s = write_summary(mock_run)
    run = json.loads((mock_run / "run.json").read_text(encoding="utf-8"))
    assert vm.split_options(s) == ["combined", "dev", "heldout"]
    held = vm.split_summary(s, "heldout")
    assert held["paired_cases"] == 3 and held["metrics"] == s["splits"]["heldout"]["metrics"]
    rows = read_rows(mock_run)
    assert {r["case_id"] for r in vm.split_rows(rows, "heldout", run)} == {"HS01", "HR02", "HM01"}
    assert vm.split_rows(rows, "combined", run) == rows
    pts = vm.learning_points(s["learning_curve"])
    assert len(pts) == 2 * s["learning_curve"]["n"] and {p["series"] for p in pts} == {"Memory off", "Memory on"}
    assert "no change made a case worse" in vm.learning_headline(s["learning_curve"])["tail"]
    cq = s["confidence_quality"]["adaptive"]
    assert len(vm.confidence_rows(cq)) == 8
    assert "not a calibration" in "".join(vm.confidence_quality_headline(cq).values()) or cq["auroc"] is None
    one = {"splits": {"combined": {}, "dev": {}}}
    assert vm.split_options(one) == []                     # one source: no selector


def test_learning_headline_names_a_change_that_made_things_worse():
    from dashboard import viewmodel as vm
    lc = {"n": 4, "final": {"plans_changed": 2, "avg_cost_memory": 0.002, "avg_cost_adaptive": 0.003,
                            "calls_per_request_memory": 1.0, "calls_per_request_adaptive": 1.5},
          "worse_when_changed": [{"i": 1, "case_id": "C", "problems": ["answer became wrong"]}], "points": []}
    h = vm.learning_headline(lc)
    assert "1 change made a case worse" in h["tail"] and "lower" in h["emph"]


def test_dashboard_benchmark_view_has_split_selector_curve_and_table(mock_run, monkeypatch):
    import shutil

    from dashboard.views import benchmark
    from tests.test_dashboard_app import FakeClient, _html, _view
    from tests.dashboard_fixtures import mock_responses
    write_summary(mock_run)
    root = mock_run.parent / "results"
    shutil.copytree(mock_run, root / "p11-mock")
    monkeypatch.setattr(benchmark, "RESULTS", root)
    at = _view(monkeypatch, FakeClient(mock_responses()), "benchmark").run()
    at.selectbox(key="bench_run").select("run").run()
    assert not at.exception
    ctl = at.segmented_control(key="bench_split")
    assert list(ctl.options) == ["Dev + held-out", "Dev", "Held-out"] and ctl.value == "combined"
    page = _html(at)
    assert "Memory changed" in page and "FIRST-PASS CONFIDENCE" in page and "not a calibration" in page
    assert "Across 6 cases" in page
    ctl.set_value("heldout").run()
    assert not at.exception and "Across 3 cases" in _html(at)
