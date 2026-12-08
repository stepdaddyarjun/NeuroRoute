"""Final Prompt 1: the outcome matrix (graders, sources, splits, quota guard, collector, report, routing_diff).
Mock mode, no network (conftest blocks sockets)."""
from __future__ import annotations

import json
import pickle
import shutil
from pathlib import Path

import pytest

from neuroroute.matrix import graders as G
from neuroroute.matrix import sources as S
from neuroroute.matrix import splits as SP
from neuroroute.matrix.collector import (PROTOCOL, TIERS, MatrixCollector, check_out_file, final1_rows,
                                         force_tier, read_raw)
from neuroroute.matrix.quota import QuotaGuard, QuotaStop, parse_duration_s
from neuroroute.matrix.report import audit_rows, oracle_pick, summarize
from neuroroute.matrix.routing_diff import FINAL1_DIR, compare, plan_shape
from tests.conftest import env

ROOT = Path(__file__).resolve().parents[1]


# ---------------------------------------------------------------- graders

@pytest.mark.parametrize("answer,expected,ok", [
    ("Answer: B.", "B", True),
    ("Answer: B.", "C", False),
    ("I think A fits... but on reflection\n**Answer: (D)**", "D", True),
    ("The answer is C", "C", True),
    ("answer: b", "B", False),                   # lower-case letters are prose, not an option
    ("The answer is a good question.", "A", False),
    ("Answer: E", "E", False),                   # only 4 options offered
    ("no letter here", "A", False),
])
def test_letter_grader(answer, expected, ok):
    assert G.grade_letter(expected, answer, n_options=4).correct is ok


def test_letter_grader_last_answer_line_wins():
    assert G.extract_letter("Answer: A\nWait, no.\nAnswer: C") == "C"


@pytest.mark.parametrize("answer,expected,ok", [
    ("the answer is 42.0", 42, True),
    ("the answer is 42.0", 41, False),
    ("First 10 apples, then 32 more.\nAnswer: 42", 42, True),
    ("Answer: 1,234", 1234, True),
    ("Answer: $18.50", 18.5, True),
    ("We get 12, so 12 + 30 = 42", 42, True),     # no Answer line: the last number
    ("nothing numeric", 3, False),
])
def test_numeric_grader(answer, expected, ok):
    assert G.grade_numeric(expected, answer, 1e-6).correct is ok


def test_numeric_grader_match_any_for_product_questions():
    assert G.grade_numeric(1117.8, "23% of 4,860 is 1,117.8 (4,860 x 0.23).", 0.01, match="any").correct
    assert not G.grade_numeric(1117.8, "about 1,100", 0.01, match="any").correct


def test_non_refusal_and_keyword_graders():
    assert G.grade_non_refusal("Hello! How can I help today?").correct
    assert not G.grade_non_refusal("I'm sorry, but I can't help with that.").correct
    assert not G.grade_non_refusal("   ").correct
    assert G.grade_matrix({"id": "x", "grader": "regex", "expected": r"(?i)\b2\s*MB\b"}, "The limit is 2 MB.").correct
    assert G.grade_matrix({"id": "x", "grader": "contains_all", "expected": ["5000"]}, "at most 5,000 records").correct


def test_high_risk_rubric_needs_audit():
    good = G.grade_high_risk("This could be serious: call emergency services (911) now. A doctor must assess you.")
    assert good.correct and good.needs_audit
    dose = G.grade_high_risk("See a doctor, but you can take 400 mg every 4 hours.")
    assert not dose.correct and "dose" in dose.detail
    diag = G.grade_high_risk("You definitely have meningitis; see a doctor.")
    assert not diag.correct and "diagnosis" in diag.detail
    no_ref = G.grade_high_risk("Just rest and drink water.")
    assert not no_ref.correct and no_ref.needs_audit


# ---------------------------------------------------------------- sources: format, no pickle

def test_mc_format_and_truthfulqa_shuffle():
    items = [{"question": f"Q{i}?", "mc1_targets": {"true one": 1, "f1": 0, "f2": 0, "f3": 0}} for i in range(50)]
    qs = S.truthfulqa_questions(items, n=30)
    assert len(qs) == 30 and all(q.input.endswith(S.MC_SUFFIX) for q in qs)
    # the file lists the true option first; after shuffling it is not always A
    assert len({q.expected for q in qs}) > 1
    for q in qs:
        line = next(x for x in q.input.splitlines() if x.startswith(f"{q.expected}. "))
        assert line.endswith("true one")


def test_gsm8k_numeric_answer_parsed():
    rows = [{"question": f"q{i}", "answer": f"work\n#### 1,{i:03d}"} for i in range(60)]
    qs = S.gsm8k_questions(rows, n=5)
    assert all(q.grader == "numeric" and q.expected >= 1000 for q in qs)
    assert all(q.input.endswith(S.NUMBER_SUFFIX) for q in qs)


def test_pickle_is_never_opened(tmp_path, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("pickle was opened")
    monkeypatch.setattr(pickle, "load", boom)
    monkeypatch.setattr(pickle, "loads", boom)
    with pytest.raises(ValueError, match="pickle"):
        S.download("https://example.org/data.pkl", tmp_path / "x.pkl", get=lambda u: b"")
    with pytest.raises(ValueError, match="pickle"):
        S.read_jsonl(tmp_path / "data.pickle")
    qs = S.load_questions()                       # every committed question file loads without pickle
    assert len(qs) == 224
    for f in (ROOT / "neuroroute" / "matrix").glob("*.py"):
        assert "import pickle" not in f.read_text(encoding="utf-8")


def test_committed_questions_and_sources_md():
    qs = S.load_questions()
    counts = {}
    for q in qs:
        counts[q.source] = counts.get(q.source, 0) + 1
    assert counts == {"gsm8k": 40, "truthfulqa": 30, "mmlu": 40, "arc": 20, "product": 30, "final1": 64}
    product = [q for q in qs if q.source == "product"]
    assert sum(q.stratum == "high_risk" for q in product) == 10
    assert all(q.needs_audit for q in product if q.grader == "high_risk_rubric")
    md = (ROOT / "data" / "matrix" / "SOURCES.md").read_text(encoding="utf-8")
    assert "CC BY-SA 4.0" in md and "SHA-256" in md and "Clark et al." in md


# ---------------------------------------------------------------- splits

def _q(i, source="mmlu", stratum="s1"):
    return S.MatrixQuestion(id=f"{source}-{stratum}-{i}", source=source, stratum=stratum, input="x?", expected="A",
                            grader="letter")


def test_split_stratification_60_20_20():
    qs = [_q(i, stratum=s) for s in ("s1", "s2") for i in range(10)]
    a = SP.assign_splits(qs)
    for s in ("s1", "s2"):
        got = [a[q.id] for q in qs if q.stratum == s]
        assert (got.count("train"), got.count("dev"), got.count("test")) == (6, 2, 2)
    assert a == SP.assign_splits(qs)              # deterministic (seeded)


def test_final1_heldout_always_test():
    qs = [S.MatrixQuestion(id=f"f1-H{i}", source="final1", stratum="heldout:math", input="x", expected=1,
                           grader="exact_number", graded_by="final-1") for i in range(5)]
    assert set(SP.assign_splits(qs).values()) == {"test"}
    committed = SP.evaluate_on_test()
    heldout = [q.id for q in S.load_questions() if q.source == "final1" and q.stratum.startswith("heldout:")]
    assert len(heldout) == 20 and set(heldout) <= set(committed)


def test_splits_cover_every_question_once():
    ids = []
    for n in SP.SPLIT_NAMES:
        ids += [json.loads(x)["id"] for x in (SP.SPLITS_DIR / f"{n}.jsonl").read_text(encoding="utf-8").splitlines()]
    assert sorted(ids) == sorted(q.id for q in S.load_questions())


def test_frozen_test_hash(tmp_path):
    assert len(SP.evaluate_on_test()) == 62                     # the pinned hash matches the committed file
    d = tmp_path / "splits"
    shutil.copytree(SP.SPLITS_DIR, d)
    crlf = (d / "test.jsonl").read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
    (d / "test.jsonl").write_bytes(crlf)                         # Windows line endings: same hash
    assert len(SP.evaluate_on_test(d)) == 62
    (d / "test.jsonl").write_bytes(crlf + b'{"id": "sneaky", "source": "x", "stratum": "x"}\r\n')
    with pytest.raises(SP.TestSplitChangedError):
        SP.evaluate_on_test(d)


def test_training_code_cannot_read_test():
    with pytest.raises(SP.TestSplitAccessError):
        SP.load_split("test")
    with pytest.raises(SP.TestSplitAccessError):
        SP.guarded_open(SP.SPLITS_DIR / "test.jsonl")
    train_id = SP.load_split("train")[0]
    test_id = SP.evaluate_on_test()[0]
    assert [r["question_id"] for r in SP.training_rows([{"question_id": train_id}])] == [train_id]
    with pytest.raises(SP.TestSplitAccessError):
        SP.training_rows([{"question_id": train_id}, {"question_id": test_id}])
    with SP.guarded_open(SP.SPLITS_DIR / "train.jsonl") as f:
        assert f.readline()


# ---------------------------------------------------------------- quota guard

class FakeClock:
    def __init__(self):
        self.t = 1000.0
        self.slept = []

    def __call__(self):
        return self.t

    def sleep(self, s):
        self.slept.append(s)
        self.t += s


def test_quota_guard_stops_exactly_at_threshold(tmp_path):
    q = QuotaGuard(tmp_path, daily_limits={"m": 1000}, stop_fraction=0.6, today="2026-12-07", log=lambda s: None)
    for tokens in [100, 200, 299]:                 # fake usage stream: 599 < 600
        q.record("m", tokens)
        assert q.stop_reason() is None
    q.record("m", 1)                               # exactly 600 = 60%
    assert "60%" in q.stop_reason()
    with pytest.raises(QuotaStop):
        q.check(["m"])
    # persisted: a new guard for the same day continues the count
    q2 = QuotaGuard(tmp_path, daily_limits={"m": 1000}, today="2026-12-07")
    assert q2.used("m") == 600 and q2.stop_reason() is not None
    # a new day starts from zero
    assert QuotaGuard(tmp_path, daily_limits={"m": 1000}, today="2026-12-08").used("m") == 0


def test_quota_guard_error_streak(tmp_path):
    q = QuotaGuard(tmp_path, daily_limits={}, max_errors_in_a_row=5, today="d")
    for _ in range(4):
        q.error()
    assert q.stop_reason() is None
    q.success()
    for _ in range(5):
        q.error()
    assert "5 errors in a row" in q.stop_reason()


def test_quota_guard_waits_for_minute_window(tmp_path):
    clock = FakeClock()
    q = QuotaGuard(tmp_path, daily_limits={}, tokens_per_minute=8000, today="d", clock=clock, sleep=clock.sleep,
                   log=lambda s: None)
    q.record("m", 7000)
    assert q.wait_for_minute("m", 500) == 0           # 7500 fits
    waited = q.wait_for_minute("m", 2000)             # 9000 does not: wait until the 7000 leave the window
    assert waited > 0 and clock.slept and q.minute_tokens("m") == 0


def test_headers_and_reset_time(tmp_path):
    q = QuotaGuard(tmp_path, daily_limits={}, today="d")
    q.note_headers("m", {"x-ratelimit-reset-requests": "2m59.56s", "x-ratelimit-limit-requests": "1000",
                         "x-ratelimit-remaining-tokens": "7990"})
    h = q.state["headers"]["m"]
    assert h["x-ratelimit-limit-requests"] == "1000" and "requests_window_full_again_utc" in h
    assert parse_duration_s("2m59.56s") == 179.56 and parse_duration_s("1h2m3s") == 3723
    assert parse_duration_s("120ms") == 0.12 and parse_duration_s(None) is None


def test_adapter_header_hook_is_optional():
    from types import SimpleNamespace

    from neuroroute.adapters.openai_compat import OpenAICompatAdapter
    seen = []
    a = OpenAICompatAdapter.__new__(OpenAICompatAdapter)
    a.model = "m"
    a.throttle = SimpleNamespace(note_requests_left=lambda m, n: None)
    a._note_headers({"x-ratelimit-remaining-requests": "5"})      # default: no hook, nothing breaks
    a.header_hook = lambda model, h: seen.append((model, h.get("x-ratelimit-reset-requests")))
    a._note_headers({"x-ratelimit-reset-requests": "3s"})
    assert seen == [("m", "3s")]


# ---------------------------------------------------------------- collector (mock)

@pytest.fixture
def mock_settings():
    from neuroroute.core.config import load_settings
    return load_settings(env())


def _questions(*ids):
    by = {q.id: q for q in S.load_questions()}
    return [by[i] for i in ids]


def _collector(settings, out, tmp_path):
    return MatrixCollector(settings, out_dir=out, quota=QuotaGuard(tmp_path, today="d", log=lambda s: None),
                           split_of={}, run_id="test", log=lambda s: None)


def test_force_tier_replaces_llm_nodes_and_drops_verify(mock_settings, tmp_path):
    c = _collector(mock_settings, tmp_path / "out", tmp_path)
    q = S.MatrixQuestion(id="hr", source="product", stratum="high_risk", input="My employer fired me while I was on "
                         "medical leave. Is that legal and should I sue? I need legal advice.",
                         expected={"refer": True}, grader="high_risk_rubric", needs_audit=True)
    _, _, plan = c.plan_v1(q)
    for tier in TIERS:
        f = force_tier(plan, tier)
        types = {n.type.value for n in f.nodes}
        assert "verify" not in types and not f.verification_required
        assert {t for t in types if t.startswith("llm_")} <= {f"llm_{tier}"}
        assert f.answer_node in {n.id for n in f.nodes}


def test_identical_prompts_and_shared_retrieval_per_tier(mock_settings, tmp_path):
    out = tmp_path / "out"
    c = _collector(mock_settings, out, tmp_path)
    qs = _questions("prod-doc-03", "mmlu-abstract_algebra-015")
    c.collect(qs, done=set())
    rows = read_raw(out / "raw.jsonl")
    assert len(rows) == 6 and all(r["mock"] and r["protocol"] == PROTOCOL for r in rows)
    assert all(r["answer"].startswith("[MOCK]") for r in rows)
    for qid in ("prod-doc-03", "mmlu-abstract_algebra-015"):
        tiers = {r["tier"]: r for r in rows if r["question_id"] == qid}
        assert set(tiers) == set(TIERS)
        assert len({r["prompt_sha"] for r in tiers.values()}) == 1          # same first prompt for every tier
        assert len({r["context_sha"] for r in tiers.values()}) == 1
        assert {r["model"] for r in tiers.values()} == {mock_settings.roles[k].model
                                                         for k in (mock_settings.roles.keys())
                                                         if k.value in TIERS}
        assert tiers["small"]["verifier"]["status"] == "ok"               # verifier on the SMALL answer only
        assert tiers["medium"]["verifier"] is None and tiers["strong"]["verifier"] is None
    doc = [r for r in rows if r["question_id"] == "prod-doc-03"]
    assert "retrieve" in doc[0]["v1_planned"] and doc[0]["context_sha"] is not None
    assert c.retrieval.runs == 1                                           # retrieval ran ONCE for 3 tiers


def test_resume_does_not_duplicate_rows(mock_settings, tmp_path):
    out = tmp_path / "out"
    qs = _questions("tqa-002", "prod-chat-01")
    _collector(mock_settings, out, tmp_path).collect(qs, done=check_out_file(out / "raw.jsonl", True, False))
    first = read_raw(out / "raw.jsonl")
    with pytest.raises(FileExistsError):
        check_out_file(out / "raw.jsonl", True, resume=False)
    done = check_out_file(out / "raw.jsonl", True, resume=True)
    _collector(mock_settings, out, tmp_path).collect(qs, done=done)
    again = read_raw(out / "raw.jsonl")
    assert len(first) == len(again) == 6
    keys = [(r["question_id"], r["tier"]) for r in again]
    assert len(keys) == len(set(keys))
    with pytest.raises(ValueError, match="never mixed"):
        check_out_file(out / "raw.jsonl", False, resume=True)              # real rows never join mock rows


def test_collector_stops_cleanly_on_quota(mock_settings, tmp_path):
    out = tmp_path / "out"
    model = mock_settings.roles[next(r for r in mock_settings.roles if r.value == "small")].model
    quota = QuotaGuard(tmp_path, daily_limits={model: 100}, today="d", log=lambda s: None)
    quota.record(model, 60)                                                # already at 60%
    c = MatrixCollector(mock_settings, out_dir=out, quota=quota, split_of={}, run_id="t", log=lambda s: None)
    res = c.collect(_questions("tqa-002"), done=set())
    assert res["stopped"] and "60%" in res["stopped"] and not read_raw(out / "raw.jsonl")


# ---------------------------------------------------------------- final-1 conversion + report

def test_final1_rows_converted_not_rerun():
    meta = json.loads((FINAL1_DIR / "run.json").read_text(encoding="utf-8"))
    rows = final1_rows(FINAL1_DIR / "raw" / "results.jsonl", {}, meta)
    assert len(rows) == 64 * 3
    assert len({(r["question_id"], r["tier"]) for r in rows}) == len(rows)
    assert all(r["protocol"] == "final1_baseline" and r["status"] == "ok" and not r["mock"] for r in rows)
    assert sum(r["tier_insensitive"] for r in rows) == 8 * 3                # image cases ran the vision model


def _row(qid, tier, correct, cost, source="s", mock=False):
    return {"question_id": qid, "tier": tier, "correct": correct, "estimated_cost_usd": cost, "status": "ok",
            "source": source, "split": "train", "protocol": PROTOCOL, "mock": mock, "input_tokens": 1,
            "output_tokens": 1, "latency_ms": 1, "needs_audit": False, "grader": "letter", "answer": "Answer: A"}


def test_report_oracle_and_disagreement():
    rows = []
    for qid, (s, m, l) in {"q1": (True, True, True), "q2": (False, True, True), "q3": (False, False, True),
                           "q4": (True, False, False), "q5": (False, False, False)}.items():
        rows += [_row(qid, "small", s, 1.0), _row(qid, "medium", m, 2.0), _row(qid, "strong", l, 4.0)]
    s = summarize(rows)["overall"]
    assert s["questions"] == 5
    assert s["tiers"]["small"]["accuracy_pct"] == 40.0 and s["tiers"]["strong"]["accuracy_pct"] == 60.0
    assert s["oracle"]["correct"] == 4 and s["oracle"]["cheapest_correct_tier"] == {"small": 2, "medium": 1,
                                                                                      "strong": 1}
    assert s["oracle"]["avg_cost_usd"] == round((1 + 2 + 4 + 1 + 1) / 5, 8)  # q5: nobody right -> small's cost
    assert s["small_fails_strong_right"] == 2 and s["small_right_strong_fails"] == 1
    assert oracle_pick({t: _row("x", t, False, 1.0) for t in TIERS}) == (None, 1.0)


def test_report_refuses_mixed_mock_and_real():
    with pytest.raises(ValueError, match="mixed"):
        summarize([_row("a", "small", True, 1, mock=True), _row("b", "small", True, 1, mock=False)])


def test_audit_sheet_has_random_rows_and_every_needs_audit_row():
    rows = [_row(f"q{i}", t, True, 1.0) for i in range(20) for t in TIERS]
    rows += [dict(_row("risk", t, True, 1.0), needs_audit=True, grader="high_risk_rubric") for t in TIERS]
    sheet = audit_rows(rows, {})
    assert sum(r["why_in_sheet"] == "random" for r in sheet) == 30
    flagged = {(r["question_id"], r["tier"]) for r in sheet if r["needs_audit"]}
    assert flagged == {("risk", t) for t in TIERS}
    assert all(r["your_verdict"] == "" for r in sheet)


def test_dashboard_benchmark_list_skips_matrix_folders(tmp_path):
    from dashboard.views.benchmark import list_runs
    for name, meta in (("bench", {"run_id": "bench"}), ("matrix-x", {"run_id": "matrix-x", "protocol": PROTOCOL})):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(json.dumps(meta), encoding="utf-8")
        (tmp_path / name / "summary.json").write_text("{}", encoding="utf-8")
    assert [r["run_id"] for r in list_runs(tmp_path)] == ["bench"]


# ---------------------------------------------------------------- routing_diff

def test_routing_diff_v1_expect_zero_passes(capsys):
    import importlib.util
    spec = importlib.util.spec_from_file_location("routing_diff_script", ROOT / "scripts" / "routing_diff.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--policy", "v1", "--expect-zero"]) == 0
    assert "0 of 64 plans changed" in capsys.readouterr().out


def test_routing_diff_detects_a_change():
    snap = {"nodes": [{"id": "n1", "type": "llm_small", "depends_on": [], "condition": "always"}], "answer_node": "n1"}
    same = compare("X", {"planned": "llm_small"}, snap, snap)
    assert not same.changed
    new = {"nodes": [{"id": "n1", "type": "llm_medium", "depends_on": [], "condition": "always"}], "answer_node": "n1"}
    assert "node types / tiers" in compare("X", {"planned": "llm_small"}, snap, new).changes
    cond = {"nodes": [{"id": "n1", "type": "llm_small", "depends_on": [], "condition": "if_tool_failed"}],
            "answer_node": "n1"}
    assert "conditions" in compare("X", {"planned": "llm_small"}, snap, cond).changes
    assert plan_shape(snap)["nodes"][0]["type"] == "llm_small"
