"""Dataset, runner (mock, offline), resume, mock/real separation, metrics and the oracle row."""
import importlib.util
import json
from collections import Counter
from pathlib import Path

import pytest

from neuroroute.adapters.mock import MockAdapter
from neuroroute.benchmark.dataset import DETERMINISTIC, Case, load_cases
from neuroroute.benchmark.metrics import percentile, summarize, write_summary
from neuroroute.benchmark.runner import (ALL_MODES, MixedRunError, check_run_dir, estimate_calls, make_judge, read_rows,
                                         run_benchmark)
from neuroroute.core.schemas import ModelRole, Mode
from neuroroute.execution.graph import NeuroRouter

ROOT = Path(__file__).resolve().parents[1]
CASES = ROOT / "data" / "eval" / "cases.jsonl"


# ---------------------------------------------------------------- dataset

def test_dataset_has_44_cases_in_the_required_mix():
    cases = load_cases(CASES)
    assert len(cases) == 44
    assert Counter(c.category.value for c in cases) == {"simple": 8, "factual": 8, "retrieval": 8, "math": 8,
                                                       "vision": 6, "complex": 6}
    judged = [c for c in cases if c.grader.value == "llm_judge"]
    assert len(judged) <= 3 and all("OPEN-ENDED" in c.notes for c in judged)          # labelled, open-ended only
    assert sum(c.grader in DETERMINISTIC for c in cases) >= 40
    assert all(c.image for c in cases if c.category.value == "vision")


def test_retrieval_expected_answers_are_in_the_documents():
    docs = " ".join(p.read_text(encoding="utf-8") for p in (ROOT / "data" / "docs").glob("0*.md")).replace(",", "")
    for c in load_cases(CASES):
        if c.category.value == "retrieval" and c.grader.value == "exact_number":
            assert f"{c.expected:g}" in docs, c.id


def test_invalid_cases_are_rejected(tmp_path):
    bad = [{"id": "X", "category": "simple", "input": "q", "expected": "seven", "grader": "exact_number"},
           {"id": "X", "category": "vision", "input": "q", "expected": ["a"], "grader": "contains_all"},
           {"id": "X", "category": "simple", "input": "q", "expected": [], "grader": "contains_any"},
           {"id": "X", "category": "simple", "input": "q", "expected": "(", "grader": "regex"},
           {"id": "X", "category": "simple", "input": "q", "expected": ["a"], "grader": "nope"},
           {"id": "X", "category": "simple", "input": "q", "expected": ["a"], "grader": "contains_all", "extra": 1}]
    for b in bad:
        with pytest.raises(Exception):
            Case.model_validate(b)
    p = tmp_path / "dupe.jsonl"
    row = json.dumps({"id": "A", "category": "simple", "input": "q", "expected": ["a"], "grader": "contains_all"})
    p.write_text(row + "\n" + row + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate"):
        load_cases(p)


# ---------------------------------------------------------------- runner (mock)

@pytest.fixture
def settings(settings):
    """Benchmarks always run with provider fallback OFF (reliability session; asserted by run_benchmark)."""
    from neuroroute.benchmark.runner import benchmark_settings
    return benchmark_settings(settings)


@pytest.fixture
def router(settings, tracer):
    return NeuroRouter(settings, trace_logger=tracer)


def some_cases(*ids):
    cases = load_cases(CASES)
    return [c for c in cases if c.id in ids] if ids else cases


def test_mock_run_writes_rows_summary_and_resumes(router, settings, tmp_path):
    out = tmp_path / "run"
    cases = some_cases("S01", "R07", "M01", "V02", "C01")
    res = run_benchmark(router, cases, ALL_MODES, out, cases_path=CASES, judge=make_judge(settings), log=lambda s: None)
    assert res["counts"]["ok"] == 20 and res["stopped"] is None      # 5 cases x 4 modes (P8: + baseline_medium)
    rows = read_rows(out)
    assert len(rows) == 20 and all(r["mock"] is True and r["status"] == "ok" for r in rows)
    meta = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert meta["mock"] is True and "estimated cost at reference prices" in meta["labels"]["cost"]
    # the 2-document question escalates in mock mode; the pre-escalation answer is stored AND graded
    r07 = next(r for r in rows if r["case_id"] == "R07" and r["mode"] == "adaptive")
    assert r07["escalated"] and r07["pre_escalation_answer"] and r07["pre_escalation_correct"] is not None
    # baselines never escalate and have no pre-escalation grade
    assert all(not r["escalated"] and r["pre_escalation_correct"] is None for r in rows if r["mode"] != "adaptive")
    # resume: nothing left to run
    res2 = run_benchmark(router, cases, ALL_MODES, out, cases_path=CASES, log=lambda s: None)
    assert res2["ran"] == 0 and len(read_rows(out)) == 20
    s = write_summary(out)
    assert s["mock"] is True and s["paired_cases"] == 5 and set(s["metrics"]) == {*[m.value for m in ALL_MODES], "oracle"}
    assert (out / "summary.csv").read_text(encoding="utf-8").splitlines()[0].startswith("mode,n,accuracy")
    assert s["metrics"]["baseline_strong"]["cost_reduction_pct_vs_baseline_strong"] == 0
    assert s["metrics"]["baseline_medium"]["cost_reduction_pct_vs_baseline_medium"] == 0
    assert "cost_reduction_pct_vs_baseline_medium" in s["metrics"]["adaptive"]
    # P8: every row says which model + effort ran; mock has no reasoning tokens (None, never invented)
    med = next(r for r in rows if r["case_id"] == "S01" and r["mode"] == "baseline_medium")
    assert med["models"] == ["mock:qwen/qwen3.8-27b"] or med["models"][0].startswith("mock:")
    assert all(r["reasoning_tokens"] is None for r in rows)
    assert "baseline_medium" in meta["modes"] and "reasoning_effort" in meta


def test_mock_and_real_rows_are_never_mixed(router, settings, tmp_path):
    out = tmp_path / "run"
    run_benchmark(router, some_cases("S01"), [Mode.baseline_small], out, cases_path=CASES, log=lambda s: None)
    check_run_dir(out, mock=True)                       # same mode: fine
    with pytest.raises(MixedRunError):
        check_run_dir(out, mock=False)
    (out / "run.json").unlink()                         # even without run.json, the rows themselves are checked
    with pytest.raises(MixedRunError):
        check_run_dir(out, mock=False)


def test_rate_limit_stops_the_run_and_resume_retries(settings, tracer, tmp_path):
    def limited(role, s):
        return MockAdapter(role, s.model_for(role), fail_with="HTTP 429 Too Many Requests (daily quota)")
    out = tmp_path / "run"
    r = NeuroRouter(settings, trace_logger=tracer, adapter_factory=limited)
    res = run_benchmark(r, some_cases("S01", "S03"), [Mode.baseline_small], out, cases_path=CASES,
                        log=lambda s: None)
    assert res["stopped"] and res["counts"]["rate_limited"] == 1 and len(read_rows(out)) == 1   # stopped at once
    assert read_rows(out)[0]["correct"] is None                                                 # never graded
    ok = NeuroRouter(settings, trace_logger=tracer)
    res = run_benchmark(ok, some_cases("S01", "S03"), [Mode.baseline_small], out, cases_path=CASES,
                        log=lambda s: None)
    assert res["ran"] == 2 and res["counts"]["ok"] == 2               # the failed pair is retried
    assert summarize(out)["paired_cases"] == 2                         # latest row per pair wins


def test_other_model_failure_is_an_error_row_excluded_from_metrics(settings, tracer, tmp_path):
    def broken(role, s):
        return MockAdapter(role, s.model_for(role), fail_with="upstream HTTP 500" if role == ModelRole.small else None)
    out = tmp_path / "run"
    r = NeuroRouter(settings, trace_logger=tracer, adapter_factory=broken)
    res = run_benchmark(r, some_cases("S01"), [Mode.baseline_small, Mode.baseline_strong], out, cases_path=CASES,
                        log=lambda s: None)
    assert res["counts"] == {"ok": 1, "error": 1, "rate_limited": 0} and res["stopped"] is None
    s = summarize(out)
    assert s["paired_cases"] == 0 and s["excluded_cases"] == {"S01": ["baseline_small"]}


def test_empty_model_answer_is_graded_wrong_not_excluded(settings, tracer, tmp_path):
    class Empty(MockAdapter):
        def complete(self, messages, **kw):
            return super().complete(messages, **kw).model_copy(update={"text": ""})

    def empty_small(role, s):
        return (Empty if role == ModelRole.small else MockAdapter)(role, s.model_for(role))
    out = tmp_path / "run"
    r = NeuroRouter(settings, trace_logger=tracer, adapter_factory=empty_small)
    res = run_benchmark(r, some_cases("S01"), [Mode.baseline_small], out, cases_path=CASES, log=lambda s: None)
    row = read_rows(out)[0]
    assert res["counts"]["ok"] == 1 and row["status"] == "ok" and row["correct"] is False   # a model failure


def test_estimate_calls_is_a_dry_run(router):
    est = estimate_calls(router, some_cases("S01", "C06"), ALL_MODES)
    assert 0 < est["min_calls"] <= est["max_calls"]


def test_run_benchmark_script_mock(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NEUROROUTE_TRACE_DIR", str(tmp_path / "traces"))
    spec = importlib.util.spec_from_file_location("run_benchmark", ROOT / "scripts" / "run_benchmark.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "run"
    assert mod.main(["--mock", "--limit", "2", "--modes", "adaptive", "baseline_small", "--out", str(out)]) == 0
    text = capsys.readouterr().out
    assert "Estimated model calls" in text and "mock=yes" in text and (out / "summary.json").is_file()


# ---------------------------------------------------------------- metrics on hand-made rows

def row(case_id, mode, correct, cost, latency, *, cat="retrieval", escalated=False, pre=None, verdicts=()):
    return {"case_id": case_id, "category": cat, "mode": mode, "mock": False, "status": "ok", "correct": correct,
            "estimated_cost_usd": cost, "billed_cost_usd": 0.0, "latency_ms": latency, "input_tokens": 100,
            "output_tokens": 50, "model_calls": 1, "escalated": escalated, "pre_escalation_correct": pre,
            "verifier_verdicts": list(verdicts), "judge_used": False, "confidence": 0.9 if mode == "adaptive" else None}


def write_rows(out, rows):
    (out / "raw").mkdir(parents=True)
    (out / "raw" / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def test_metrics_cost_reduction_escalation_and_oracle(tmp_path):
    rows = [
        row("A", "adaptive", True, 0.001, 1000), row("A", "baseline_strong", True, 0.004, 3000),
        row("A", "baseline_small", True, 0.0005, 800),
        row("B", "adaptive", True, 0.002, 2000, escalated=True, pre=False, verdicts=["supported"]),
        row("B", "baseline_strong", True, 0.004, 3000), row("B", "baseline_small", False, 0.0005, 900),
        row("C", "adaptive", False, 0.003, 4000, escalated=True, pre=True, verdicts=["unsure", "missing"]),
        row("C", "baseline_strong", False, 0.004, 5000), row("C", "baseline_small", False, 0.0006, 700),
    ]
    write_rows(tmp_path, rows)
    s = summarize(tmp_path)
    a, st, orc = s["metrics"]["adaptive"], s["metrics"]["baseline_strong"], s["metrics"]["oracle"]
    assert a["accuracy"] == pytest.approx(2 / 3) and st["accuracy"] == pytest.approx(2 / 3)
    assert a["avg_estimated_cost_usd"] == pytest.approx(0.002)
    assert a["cost_reduction_pct_vs_baseline_strong"] == pytest.approx(50.0)
    assert a["escalation_rate"] == pytest.approx(2 / 3) and a["unnecessary_escalations"] == 1
    assert a["unnecessary_escalation_rate"] == pytest.approx(0.5) and a["escalation_fixed_answer"] == 1
    assert a["verifier_outcomes"] == {"supported": 1, "unsupported": 0, "unsure": 1, "missing": 1}
    # oracle: A -> small (cheapest correct), B -> adaptive (cheapest correct), C -> none correct -> cheapest row
    assert orc["picks"] == {"baseline_small": 2, "adaptive": 1} and orc["accuracy"] == pytest.approx(2 / 3)
    assert "escalation_rate" not in st


def test_mixed_rows_refuse_to_summarise(tmp_path):
    rows = [row("A", "adaptive", True, 0.001, 1), {**row("A", "baseline_small", True, 0.001, 1), "mock": True}]
    write_rows(tmp_path, rows)
    with pytest.raises(ValueError, match="mixed"):
        summarize(tmp_path)


def test_percentile_matches_linear_interpolation():
    assert percentile([], 50) is None
    assert percentile([5], 95) == 5
    assert percentile([1, 2, 3, 4], 50) == 2.5
    assert percentile(list(range(1, 101)), 95) == pytest.approx(95.05)



# ---------------------------------------------------------------- charts + audit (mock run, offline)

def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_charts_and_audit_from_a_mock_run(router, settings, tmp_path, capsys):
    out = tmp_path / "run"
    run_benchmark(router, some_cases("S01", "S08", "R07", "M01", "V02", "C06"), ALL_MODES, out, cases_path=CASES,
                  judge=make_judge(settings), log=lambda s: None)
    assert _load_script("make_charts").main([str(out)]) == 0
    names = sorted(p.name for p in (out / "charts").glob("*.png"))
    assert names == ["accuracy_vs_cost.png", "cost_by_category.png", "escalation_breakdown.png",
                     "latency_by_mode.png"]
    assert all((out / "charts" / n).stat().st_size > 5000 for n in names)
    assert _load_script("audit_sample").main([str(out), "--n", "10"]) == 0
    text = capsys.readouterr().out
    assert "MOCK RUN" in text and "(LLM JUDGE)" in text
    audit = (out / "AUDIT.md").read_text(encoding="utf-8")
    rows = [line for line in audit.splitlines() if line.startswith("| ") and line[2].isdigit()]
    assert len(rows) == 10 and "Agree? (y/n)" in audit
    assert 1 <= sum("LLM judge" in r for r in rows) <= 3


def test_regrade_uses_current_graders_without_model_calls(router, tmp_path):
    out = tmp_path / "run"
    run_benchmark(router, some_cases("F08"), [Mode.baseline_small], out, cases_path=CASES, log=lambda s: None)
    rows = read_rows(out)
    rows[0]["answer"] = "about 300 000 km per second"          # the real full-run answer shape
    rows[0]["correct"] = False
    (out / "raw" / "results.jsonl").write_text(json.dumps(rows[0]) + "\n", encoding="utf-8")
    from neuroroute.benchmark.runner import regrade
    assert regrade(out, load_cases(CASES)) == {"rows": 1, "changed": 1}
    r = read_rows(out)[0]
    assert r["correct"] is True and r["regraded_from"] is False
