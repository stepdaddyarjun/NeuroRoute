"""Final Prompt 8: the live end-to-end check (neuroroute/benchmark/live_check.py, scripts/live_check.py).
Mock only, no network."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuroroute.benchmark import live_check as lc
from neuroroute.benchmark.runner import MixedRunError
from neuroroute.execution.graph import NeuroRouter
from neuroroute.matrix.quota import QuotaGuard
from neuroroute.matrix.sources import MatrixQuestion, load_questions
from neuroroute.matrix.splits import evaluate_on_test

ROOT = Path(__file__).resolve().parents[1]


def _router_factory(tracer):
    return lambda s, f: NeuroRouter(s, adapter_factory=f, trace_logger=tracer)


def _picked() -> list[MatrixQuestion]:
    return lc.load_picked(ROOT)


def _few(ids=("f1-S01", "mmlu-econometrics-030")) -> list[MatrixQuestion]:
    by = {q.id: q for q in _picked()}
    return [by[i] for i in ids]


def _failing_factory(error: str, error_type: str, fail_roles: set[str] | None = None):
    """A mock adapter whose calls fail like a provider error (no answer text, never a fake answer)."""
    from neuroroute.adapters.factory import create_adapter
    from neuroroute.core.schemas import CallStatus

    def factory(role, settings):
        inner = create_adapter(role, settings)

        class _Fail:
            def __init__(self):
                self.role, self.model, self.mock = inner.role, inner.model, True

            def complete(self, messages, **kw):
                r = inner.complete(messages, **kw)
                if fail_roles is not None and role.value not in fail_roles:
                    return r
                return r.model_copy(update={"status": CallStatus.error, "text": None, "error": error,
                                            "error_type": error_type})
        return _Fail()
    return factory


def _check(settings, tracer, tmp_path, **kw) -> lc.LiveCheck:
    quota = kw.pop("quota", None) or QuotaGuard(tmp_path, log=lambda m: None, sleep=lambda s: None)
    return lc.LiveCheck(_router_factory(tracer), settings, out_dir=tmp_path / "out", quota=quota,
                        log=lambda m: None, sleep=lambda s: None, **kw)


# ---------------------------------------------------------------- the pick

def test_pick_is_20_text_test_questions_stratified_and_deterministic():
    a, b = _picked(), _picked()
    assert [q.id for q in a] == [q.id for q in b] and len(a) == 20
    test = set(evaluate_on_test())
    assert all(q.id in test and not q.image for q in a)
    assert len({q.id for q in a}) == 20
    counts = {}
    for q in a:
        counts[q.source] = counts.get(q.source, 0) + 1
    # 59 text questions: final1 27, gsm8k 8, mmlu 8, product 6, truthfulqa 6, arc 4 -> proportional, >= 1 each
    assert counts == {"arc": 1, "final1": 9, "gsm8k": 3, "mmlu": 3, "product": 2, "truthfulqa": 2}


def test_pick_skips_questions_without_a_replay_and_image_questions():
    qs = load_questions()
    test = evaluate_on_test()
    replay = {i for i in test if not i.startswith("tqa-")}           # pretend truthfulqa has no replay
    picked = lc.pick_cases(qs, test, replay)
    assert len(picked) == 20 and not any(q.source == "truthfulqa" for q in picked)
    images = {q.id for q in qs if q.image}
    assert not images & {q.id for q in picked}


def test_pick_quota_always_sums_to_n_with_many_small_sources():
    qs = [MatrixQuestion(id=f"s{k}-{i}", source=f"s{k}", stratum="x", input="q?", expected=["a"],
                         grader="contains_any") for k in range(8) for i in range(1 + (k == 0) * 40)]
    ids = [q.id for q in qs]
    picked = lc.pick_cases(qs, ids, set(ids), n=10)
    assert len(picked) == 10 and len({q.source for q in picked}) == 8
    with pytest.raises(ValueError):
        lc.pick_cases(qs, ids[:3], set(ids), n=10)


def test_final1_questions_use_their_original_final1_grader():
    cases = lc.load_final1_cases(ROOT)
    by = {q.id: q for q in _picked()}
    c = lc.final1_case(by["f1-S01"], cases)
    assert c is not None and c.id == "S01" and c.grader.value == "contains_any"
    assert lc.final1_case(by["mmlu-econometrics-030"], cases) is None
    ok, grader, _ = lc.grade_answer(by["mmlu-econometrics-030"], None, "Reasoning...\nAnswer: Z", False, None)
    assert grader == "letter" and ok is False


# ---------------------------------------------------------------- the run

def test_mock_run_writes_rows_for_both_modes_and_resume_skips_done_pairs(settings, tracer, tmp_path):
    check = _check(settings, tracer, tmp_path)
    r = check.run(_few(), lc.load_final1_cases(ROOT))
    rows = lc.read_rows(tmp_path / "out")
    assert r["stopped"] is None and len(rows) == 4
    assert {(x["question_id"], x["mode"]) for x in rows} == {(q, m) for q in ("f1-S01", "mmlu-econometrics-030")
                                                           for m in ("adaptive", "baseline_strong")}
    assert all(x["mock"] is True and x["status"] == "ok" for x in rows)
    assert all(x["policy"] == "v1" for x in rows if x["mode"] == "adaptive")
    assert r["calls_this_session"] >= 4 and r["failed_calls_this_session"] == 0
    # resume: nothing left to run, no new call
    check2 = _check(settings, tracer, tmp_path)
    r2 = check2.run(_few(), lc.load_final1_cases(ROOT))
    assert r2["ran"] == 0 and r2["calls_this_session"] == 0 and len(lc.read_rows(tmp_path / "out")) == 4


def test_benchmark_conditions_cache_and_fallback_off(settings, tracer, tmp_path):
    s = settings.model_copy(update={"fallback_enabled": True})
    check = _check(s, tracer, tmp_path)
    assert check.router.settings.fallback_enabled is False and getattr(check.router, "answer_cache", None) is None


def test_mock_and_real_rows_are_never_mixed(settings, tracer, tmp_path):
    out = tmp_path / "out"
    out.mkdir()
    (out / "rows.jsonl").write_text(json.dumps({"question_id": "x", "mode": "adaptive", "mock": False,
                                                "status": "ok"}) + "\n", encoding="utf-8")
    with pytest.raises(MixedRunError):
        _check(settings, tracer, tmp_path).run(_few(), {})


def test_run_aborts_when_more_than_20_percent_of_calls_fail(settings, tracer, tmp_path):
    check = _check(settings, tracer, tmp_path, base_factory=_failing_factory("HTTP 503 provider down", "provider_down"))
    r = check.run(_picked(), lc.load_final1_cases(ROOT))
    assert r["stopped"] and r["stopped"].startswith("ABORTED")
    failed, total = check.fail_share()
    assert total >= lc.MIN_CALLS_FOR_ABORT and failed / total > lc.MAX_FAIL_SHARE
    assert r["ran"] < 40
    rows = lc.read_rows(tmp_path / "out")
    assert rows and all(x["status"] == "error" and x["correct"] is None for x in rows)   # never graded


def test_abort_rule_needs_5_calls_and_more_than_20_percent(settings, tracer, tmp_path):
    check = _check(settings, tracer, tmp_path)
    check.recorder.calls[:] = [{"status": "error"}] * 4
    check.check_abort()                                           # 4 calls: too few to judge
    check.recorder.calls[:] = [{"status": "error"}] + [{"status": "ok"}] * 4
    check.check_abort()                                           # 1 of 5 = 20%: not MORE than 20%
    check.recorder.calls.append({"status": "error"})
    with pytest.raises(lc.AbortRun):
        check.check_abort()                                       # 2 of 6 = 33%


def test_quota_guard_stops_cleanly_before_the_daily_cap(settings, tracer, tmp_path):
    quota = QuotaGuard(tmp_path, daily_limits={"openai/gpt-oss-20b": 10, "openai/gpt-oss-120b": 10},
                       log=lambda m: None, sleep=lambda s: None)
    quota.record("openai/gpt-oss-120b", 9)          # 90% of a 10-token day: over the 60% stop line
    check = _check(settings, tracer, tmp_path, quota=quota)
    r = check.run(_few(), {})
    assert r["stopped"].startswith("quota guard") and r["ran"] == 0 and r["calls_this_session"] == 0


def test_a_real_per_day_429_stops_the_run(settings, tracer, tmp_path):
    check = _check(settings, tracer, tmp_path,
                   base_factory=_failing_factory("HTTP 429 rate limit: tokens per day (TPD)", "quota_exhausted"))
    r = check.run(_few(), {})
    assert r["stopped"].startswith("quota guard") and "daily limit" in r["stopped"]


def test_per_minute_429_waits_then_tries_again(settings, tracer, tmp_path):
    waits = []
    quota = QuotaGuard(tmp_path, log=lambda m: None, sleep=waits.append)
    check = _check(settings, tracer, tmp_path, quota=quota,
                   base_factory=_failing_factory("HTTP 429 rate limit (per minute)", "rate_limited"))
    q = _few(("f1-S01",))
    check.run(q, {})
    assert waits.count(lc.RATE_WAIT_S) >= lc.RATE_RETRIES       # waited 60 s before each retry


# ---------------------------------------------------------------- comparison with the replay

def _row(qid, mode, correct, cost, lat=1000):
    return {"question_id": qid, "source": "x", "mode": mode, "status": "ok", "correct": correct,
            "estimated_cost_usd": cost, "latency_ms": lat, "planned": "llm_small", "escalated": False,
            "model_calls": 1}


def _replay(ids, correct, cost):
    cascade = {"questions": [{"id": i, "outcomes": {"v1_fixed": {"start": "small", "escalated_to": None,
                                                                 "correct": c, "cost": cost}}}
                             for i, c in zip(ids, correct)]}
    router2 = {"questions": [{"id": i, "v1_tier": "small", "tiers": {"small": {"correct": c, "cost": cost}}}
                             for i, c in zip(ids, correct)]}
    matrix = {(i, t): {"correct": True, "estimated_cost_usd": cost * 3, "latency_ms": 900}
              for i in ids for t in ("small", "strong")}
    return cascade, router2, matrix


def test_compare_counts_agreement_and_flags_big_disagreements():
    ids = [f"q{i}" for i in range(5)]
    cascade, router2, matrix = _replay(ids, [True] * 5, 0.0001)
    rows = [_row(i, "adaptive", True, 0.0001) for i in ids] + [_row(i, "baseline_strong", True, 0.0003) for i in ids]
    c = lc.compare(rows, ids, cascade=cascade, router2=router2, matrix=matrix)
    assert c["n"] == 5 and c["summary"]["live"]["accuracy"] == 1.0
    d = c["disagreement_default_policy"]
    assert d["n_cases"] == 0 and not d["flag_cases"] and not d["flag_cost"]
    # 3 cases differ and the live cost is 50% higher -> both flags
    rows = [_row(i, "adaptive", k >= 3, 0.00015) for k, i in enumerate(ids)] + \
           [_row(i, "baseline_strong", True, 0.0003) for i in ids]
    d = lc.compare(rows, ids, cascade=cascade, router2=router2, matrix=matrix)["disagreement_default_policy"]
    assert d["n_cases"] == 3 and d["flag_cases"] and d["flag_cost"] and d["cost_relative_difference"] == 0.5
    md = lc.compare_markdown(lc.compare(rows, ids, cascade=cascade, router2=router2, matrix=matrix), mock=True)
    assert "MOCK RUN" in md and "FLAGGED" in md


def test_compare_counts_each_mode_only_on_its_own_ok_rows():
    # changed in the strong-only re-run (stated reason: a one-mode run must compare too): a failed row is left out
    # of ITS mode's block only, not of the other mode's block
    ids = ["a", "b"]
    cascade, router2, matrix = _replay(ids, [True, True], 0.0001)
    rows = [_row("a", "adaptive", True, 0.0001), _row("a", "baseline_strong", True, 0.0003),
            _row("b", "adaptive", True, 0.0001), dict(_row("b", "baseline_strong", None, None), status="error")]
    c = lc.compare(rows, ids, cascade=cascade, router2=router2, matrix=matrix)
    assert c["n"] == 2 and c["picked"] == 2
    assert c["summary"]["live"]["n"] == 2 and c["summary"]["live_strong"]["n"] == 1
    assert c["summary"]["replay_strong"]["n"] == 1          # the replay is compared on the same questions only


def test_audit_markdown_lists_every_answer_with_its_grade():
    rows = [dict(_row("a", "adaptive", False, 0.0001), input="Q?", answer="A.", grader="letter", expected="B",
                 grade_detail="chose A", termination="confidence_met")]
    md = lc.audit_markdown(rows, ["a"], mock=False)
    assert "## a · adaptive · WRONG" in md and "> A." in md and "Grader-fix log" in md and "MOCK" not in md


# ---------------------------------------------------------------- the script

def test_script_plan_makes_no_call_and_refuses_a_non_default_policy(monkeypatch, capsys, tmp_path):
    import scripts.live_check as script
    assert script.main(["--plan", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert "MOCK live check, policy v1" in out and "43 planned" in out
    assert not (tmp_path / "o").exists()                   # --plan writes nothing
    monkeypatch.setenv("NEUROROUTE_POLICY", "learned")
    from neuroroute.matrix import routing_diff
    real = routing_diff.final1_settings
    monkeypatch.setattr(routing_diff, "final1_settings",
                        lambda *a, **k: real(*a, **k).model_copy(update={"policy": "learned"}))
    assert script.main(["--plan", "--out", str(tmp_path / "o")]) == 2
    assert "REFUSED" in capsys.readouterr().out


def test_script_refuses_an_existing_folder_without_resume(capsys, tmp_path):
    import scripts.live_check as script
    out = tmp_path / "o"
    out.mkdir()
    (out / "rows.jsonl").write_text(json.dumps({"question_id": "x", "mode": "adaptive", "mock": True,
                                                "status": "ok"}) + "\n", encoding="utf-8")
    assert script.main(["--out", str(out)]) == 3
    assert "--resume" in capsys.readouterr().out


# ---------------------------------------------------------------- strong-only re-run (Prompt 8, at effort high)

def test_strong_only_run_makes_only_always_strong_rows(settings, tracer, tmp_path):
    from neuroroute.core.schemas import Mode
    check = _check(settings, tracer, tmp_path, modes=(Mode.baseline_strong,))
    r = check.run(_few(), lc.load_final1_cases(ROOT))
    rows = lc.read_rows(tmp_path / "out")
    assert r["stopped"] is None and len(rows) == 2 and {x["mode"] for x in rows} == {"baseline_strong"}
    assert r["calls_this_session"] == 2
    est = lc.planned_calls(check.router, _few(), (Mode.baseline_strong,))
    assert est["min_calls"] == est["max_calls"] == 2


def test_compare_with_only_strong_rows_reports_strong_and_leaves_live_empty():
    ids = ["a", "b"]
    cascade, router2, matrix = _replay(ids, [True, True], 0.0001)
    rows = [_row("a", "baseline_strong", True, 0.0003), _row("b", "baseline_strong", False, 0.0003)]
    c = lc.compare(rows, ids, cascade=cascade, router2=router2, matrix=matrix)
    assert c["n"] == 2
    assert c["summary"]["live_strong"]["correct"] == 1 and c["summary"]["live_strong"]["n"] == 2
    assert c["summary"]["live"]["n"] == 0 and c["summary"]["live"]["accuracy"] is None
    assert c["disagreement_always_strong"]["cases_graded_differently"] == ["b"]
    assert c["disagreement_default_policy"]["n_cases"] == 0
    assert "| b |" in lc.compare_markdown(c, mock=False)


def test_script_strong_effort_sets_the_env_for_this_run_only(monkeypatch, capsys, tmp_path):
    import os
    import scripts.live_check as script
    monkeypatch.delenv("STRONG_LLM_REASONING_EFFORT", raising=False)
    assert script.main(["--plan", "--strong-only", "--strong-effort", "high", "--out", str(tmp_path / "o")]) == 0
    out = capsys.readouterr().out
    assert os.environ["STRONG_LLM_REASONING_EFFORT"] == "high"
    assert "1 mode(s) (baseline_strong)" in out and "20 planned" in out
    monkeypatch.delenv("STRONG_LLM_REASONING_EFFORT", raising=False)


# ---------------------------------------------------------------- Prompt 8 grader fix: Unicode dashes in regex graders

def test_regex_graders_read_unicode_dashes_as_a_hyphen():
    from neuroroute.benchmark.graders import grade
    cases = lc.load_final1_cases(ROOT)
    hc01 = cases["HC01"]                       # expects "not/non-refundable" and "15 %"
    answer = "Docking charger: 15 % restocking fee. Software licences are non‑refundable once activated."
    assert grade(hc01, answer).correct is True
    assert grade(hc01, "Docking charger: 15 % fee. The licence is refundable.").correct is False
    from neuroroute.matrix.graders import grade_regex
    assert grade_regex(r"non-refundable", "non‑refundable").correct is True


def test_regrade_fixes_grades_without_touching_answers_or_calling_a_model(tmp_path):
    out = tmp_path / "o"
    out.mkdir()
    answer = "Docking charger: 15 % restocking fee. Licences are non‑refundable once activated."
    row = {"question_id": "f1-HC01", "source": "final1", "mode": "baseline_strong", "mock": False, "status": "ok",
           "answer": answer, "correct": False, "grade_detail": "no match", "abstained": False}
    other = dict(row, question_id="f1-S01", answer="Hello!", correct=True)
    (out / "rows.jsonl").write_text(json.dumps(row) + "\n" + json.dumps(other) + "\n", encoding="utf-8")
    r = lc.regrade(out, _picked(), lc.load_final1_cases(ROOT))
    rows = lc.read_rows(out)
    assert r["changed"] == ["f1-HC01 baseline_strong: False -> True"]
    assert rows[0]["correct"] is True and rows[0]["regraded_from"] is False and rows[0]["answer"] == answer
    assert rows[1]["correct"] is True and "regraded_from" not in rows[1]
