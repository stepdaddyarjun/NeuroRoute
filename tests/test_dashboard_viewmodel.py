"""Dashboard view-model: DAG layout, replay order/timing, deltas, why-this-path. Offline, mock responses only."""
from __future__ import annotations

import copy

import pytest

from dashboard import viewmodel as vm
from tests.dashboard_fixtures import mock_responses


@pytest.fixture(scope="module")
def data():
    return mock_responses()


def route(data, name):
    return vm.normalize(copy.deepcopy(data["routes"][name]))


# ---------------------------------------------------------------- layout

def test_layers_are_longest_path_from_sources(data):
    r = route(data, "calculation")
    layers = vm.node_layers(r["plan"]["nodes"])
    assert layers == {"n1": 0, "n2": 1, "n3": 2, "n4": 2}
    diamond = [{"id": "a"}, {"id": "b", "depends_on": ["a"]}, {"id": "c", "depends_on": ["a"]},
               {"id": "d", "depends_on": ["b", "c"]}, {"id": "e", "depends_on": ["a", "d"]}]
    assert vm.node_layers(diamond) == {"a": 0, "b": 1, "c": 1, "d": 2, "e": 3}


def test_layers_reject_cycles():
    with pytest.raises(ValueError):
        vm.node_layers([{"id": "a", "depends_on": ["b"]}, {"id": "b", "depends_on": ["a"]}])


@pytest.mark.parametrize("name", [n for n, *_ in __import__("scripts.demo_scenarios", fromlist=["S"]).SCENARIOS])
def test_layout_has_no_overlaps_and_flows_top_to_bottom(data, name):
    lay = vm.layout_graph(route(data, name))
    nodes = lay["nodes"]
    for i, a in enumerate(nodes):
        assert 0 <= a["x"] and a["x"] + a["w"] <= lay["width"]
        assert 0 <= a["y"] and a["y"] + a["h"] <= lay["height"]
        for b in nodes[i + 1:]:
            assert not vm.rects_overlap(a, b, margin=4), (a["key"], b["key"])
    by = {n["key"]: n for n in nodes}
    for e in lay["edges"]:
        assert by[e["src"]]["y"] + by[e["src"]]["h"] < by[e["dst"]]["y"]       # every edge points down
    keys = [n["key"] for n in nodes if n["kind"] == "stage"]
    assert keys[:2] == ["s:input", "s:analyze"] and keys[-1] == "s:output"
    for n in nodes:                       # the legend box (top-left) and the replay button (top-right) stay free
        assert not vm.rects_overlap(n, {"x": 0, "y": 0, "w": 166, "h": 190})
        assert not vm.rects_overlap(n, {"x": lay["width"] - 120, "y": 0, "w": 120, "h": 40})


def test_escalation_lane_sits_below_the_plan(data):
    r = route(data, "handbook (2 docs)")
    assert r["escalation_count"] == 1
    lay = vm.layout_graph(r)
    main = [n for n in lay["nodes"] if n["kind"] == "node" and n["lane"] == 0]
    esc = [n for n in lay["nodes"] if n["kind"] == "node" and n["lane"] == 1]
    assert len(main) == len(r["plan"]["nodes"]) and len(esc) == len(r["amended_plan"]["nodes"])
    assert min(n["y"] for n in esc) > max(n["y"] + n["h"] for n in main)
    assert [l["label"] for l in lay["lanes"]] == ["PLAN", "ESCALATION"]
    conn = [e for e in lay["edges"] if e["kind"] == "escalation"]
    assert conn and all(e["dst"].startswith("a1:") and e["src"] == "s:check0" for e in conn)
    check0 = next(n for n in lay["nodes"] if n["key"] == "s:check0")
    assert check0["status"] == "warn" and "not accepted" in check0["sub"]


def test_escalation_trigger_is_the_verifier_when_its_verdict_failed(data):
    r = route(data, "high-risk")
    triggers = [n["key"] for n in vm.layout_graph(r)["nodes"] if n["trigger"]]
    assert triggers == ["a0:n3"]          # the verify node gets the amber ring


def test_no_escalation_lane_without_amended_plan(data):
    r = route(data, "handbook (1-call budget)")       # escalation refused by the budget
    lay = vm.layout_graph(r)
    assert {n["lane"] for n in lay["nodes"] if n["kind"] == "node"} == {0}
    assert not [e for e in lay["edges"] if e["kind"] == "escalation"]
    check0 = next(n for n in lay["nodes"] if n["key"] == "s:check0")
    assert check0["sub"].endswith("budget stop") and check0["status"] == "warn"


def test_node_statuses_come_from_node_results(data):
    r = route(data, "calculation")
    lay = vm.layout_graph(r, {"llm_medium": "qwen3.8-27b"})
    st = {n["node_id"]: n["status"] for n in lay["nodes"] if n["kind"] == "node"}
    assert st == {"n1": "executed", "n2": "executed", "n3": "executed", "n4": "skipped"}
    skipped = next(n for n in lay["nodes"] if n["node_id"] == "n4")
    assert skipped["condition"] == "if tool failed" and skipped["sub"] == "qwen3.8-27b"
    verify = vm.layout_graph(route(data, "high-risk"))["nodes"]
    assert {n["shape"] for n in verify if n["type"] == "verify"} == {"diamond"}


# ---------------------------------------------------------------- replay

def _node_steps(rep):
    return [s for s in rep["steps"] if s["kind"] == "node"]


@pytest.mark.parametrize("name", ["greeting", "handbook (2 docs)", "calculation", "high-risk",
                                  "handbook (1-call budget)"])
def test_replay_follows_real_execution_order_and_fits_the_window(data, name):
    r = route(data, name)
    rep = vm.build_replay(r, vm.layout_graph(r))
    order = [s["node"] for s in _node_steps(rep)]
    expected = [f"a{a['index']}:{x['node_id']}" for a in vm.attempts(r) for x in a["results"]]
    assert order == expected
    assert vm.REPLAY_MIN_MS <= rep["total_ms"] <= vm.REPLAY_MAX_MS + 1
    ts = [s["t"] for s in rep["steps"]]
    assert ts == sorted(ts)
    assert rep["steps"][0]["stage"] == "analyze" and rep["steps"][-1]["stage"] == "done"
    assert ("escalate" in rep["stages"]) == bool(r["escalation_count"])


def _synthetic(latencies):
    nodes = [{"id": f"n{i}", "type": "llm_small", "depends_on": [f"n{i-1}"] if i else [], "condition": "always",
              "params": {}} for i in range(len(latencies))]
    res = [{"node_id": f"n{i}", "type": "llm_small", "status": "executed", "model": "groq:openai/gpt-oss-20b",
            "latency_ms": lat, "input_tokens": 10, "output_tokens": 5, "reason": ""} for i, lat in enumerate(latencies)]
    return vm.normalize({"request_id": "req_x", "mode": "adaptive", "mock": False, "complexity": None,
                         "plan": {"plan_id": "p1", "nodes": nodes, "answer_node": nodes[-1]["id"],
                                  "budget": {"preset": "normal"}, "verification_required": False},
                         "amended_plan": None, "node_results": res, "metrics": {"total_latency_ms": sum(latencies)},
                         "evaluations": [], "termination_reason": "confidence_met", "confidence": 0.9})


@pytest.mark.parametrize("lats", [[0.05, 0.07], [20000, 15000, 30000, 9000, 12000, 25000, 40000, 18000],
                                  [100, 9000], [3000]])
def test_replay_scaling_keeps_real_values(lats):
    r = _synthetic(lats)
    rep = vm.build_replay(r, vm.layout_graph(r))
    assert vm.REPLAY_MIN_MS <= rep["total_ms"] <= vm.REPLAY_MAX_MS + 1
    steps = _node_steps(rep)
    assert [s["real_ms"] for s in steps] == lats                  # displayed values stay real
    assert [s["line"]["right"] for s in steps] == [vm.fmt_ms(x) for x in lats]
    if len(lats) == 2 and lats[1] > lats[0] * 10:
        assert steps[1]["dur"] > steps[0]["dur"]                  # proportional to the real latency


def test_terminal_lines_mark_skips_checks_and_budget_stop(data):
    r = route(data, "handbook (1-call budget)")
    lines = [s["line"] for s in vm.build_replay(r, vm.layout_graph(r))["steps"]]
    assert any(l["g"] == "○" and "skipped" in l["text"] for l in lines)
    assert any(l["name"] == "budget" and "refused" in l["text"] for l in lines)
    assert lines[-1]["name"] == "done" and "budget exhausted" in lines[-1]["text"]


# ---------------------------------------------------------------- deltas

def test_delta_basic_and_zero_cases():
    d = vm.delta(38.0, 100.0)
    assert d["pct"] == pytest.approx(-62.0) and d["better"] is True
    assert vm.delta_text(d, "cost") == "−62% COST"
    w = vm.delta(150.0, 100.0)
    assert w["better"] is False and vm.delta_text(w, "tokens") == "+50% TOKENS"
    z = vm.delta(0.0, 0.0)
    assert z["pct"] == 0.0 and z["better"] is None and vm.delta_text(z, "cost") == "SAME"
    nb = vm.delta(5.0, 0.0)
    assert nb["pct"] is None and nb["better"] is False and vm.delta_text(nb, "tokens") == "+5 TOK"
    assert vm.delta(None, 3.0)["diff"] is None and vm.delta_text(vm.delta(None, 3.0), "cost") == "NOT RECORDED"


def test_delta_text_units():
    assert vm.delta_text(vm.delta(1200.0, 2000.0), "latency") == "−0.80 s"
    assert vm.delta_text(vm.delta(3, 2), "calls") == "+1 CALL"
    assert vm.delta_text(vm.delta(1, 3), "nodes") == "−2 NODES"
    assert vm.delta(-2.0, -4.0)["pct"] == pytest.approx(50.0)   # negative base: sign follows the direction


def test_compare_rows_use_real_metrics(data):
    a, b = route(data, "handbook (2 docs)"), vm.normalize(copy.deepcopy(data["baseline"]))
    rows = {r["label"]: r for r in vm.compare_rows(a, b)}
    assert rows["EST. COST"]["a"] == a["metrics"]["estimated_cost_usd"]
    assert rows["MODEL CALLS"]["b"] == b["metrics"]["model_calls"]
    assert rows["NODES RUN"]["a"] == vm.nodes_run(a)
    for r in rows.values():
        assert 0 <= r["a_frac"] <= 1 and 0 <= r["b_frac"] <= 1


# ---------------------------------------------------------------- why this path

def test_why_questions_only_where_they_apply(data):
    qs = lambda n: [q["q"] for q in vm.why_questions(route(data, n))]  # noqa: E731
    # P12 added "Why did it start here?" (routing memory) for every adaptive request
    assert qs("greeting") == ["Why this model?", "Why did it start here?", "Why no retrieval?", "Why stop here?"]
    assert "Why the calculator?" in qs("calculation") and "Why verify?" not in qs("calculation")
    hr = qs("high-risk")
    assert "Why verify?" in hr and "Why retrieval?" in hr and "Why escalate?" in hr
    assert "Why escalate?" in qs("handbook (2 docs)")


def test_why_answers_quote_the_real_reasons(data):
    r = route(data, "handbook (1-call budget)")
    qs = {q["q"]: q for q in vm.why_questions(r)}
    assert "budget" in qs["Why stop here?"]["a"]
    assert qs["Why stop here?"]["rule"] == r["escalations"][0]["reason"]
    model = qs["Why this model?"]
    assert f"{r['complexity']['score']:.2f}" in model["a"]
    assert model["rule"] == next(d["reason"] for d in r["plan"]["routing_decisions"] if d["decision"] == "model")


# ---------------------------------------------------------------- misc

def test_trace_lines_normalise_to_the_route_shape(data):
    t = next(t for t in data["traces"] if t["escalation_count"])
    n = vm.normalize(t)
    assert n["plan"] == t["initial_plan"] and n["amended_plan"] == t["amended_plan"]
    assert n["evaluations"] == t["confidence_signals"]["evaluations"]
    assert n["metrics"]["total_latency_ms"] == t["total_latency_ms"]
    assert vm.layout_graph(n)["nodes"] and vm.build_replay(n, vm.layout_graph(n))["steps"]


def test_answer_view_never_hides_low_confidence(data):
    av = vm.answer_view(route(data, "high-risk"))
    assert av["warning"].startswith("LOW CONFIDENCE")
    assert vm.answer_view(route(data, "greeting"))["warning"] is None
    cited = vm.answer_view({"final_answer": "25 days [01_employee_handbook:3].", "node_results": []})
    assert "`[01_employee_handbook:3]`" in cited["text"]


def test_metric_strip_and_title(data):
    r = route(data, "handbook (1-call budget)")
    m = {x["label"]: x for x in vm.metric_strip(r)}
    assert m["COMPLEXITY"]["value"] == r["complexity"]["score"]
    assert m["EST. COST"]["value"] == r["metrics"]["estimated_cost_usd"]
    assert m["ESCALATIONS"]["sub"] == "budget exhausted"
    t = vm.title_view("word " * 60 + "?")
    assert t["truncated"] and t["text"].endswith("…") and len(t["text"]) <= 161 and t["question"]
    assert vm.short_model("mock:openai/gpt-oss-20b") == "gpt-oss-20b"


# ---------------------------------------------------------------- stage pills, cards, headlines

def test_replay_lights_every_stage_pill_in_order(data):
    r = route(data, "handbook (2 docs)")
    lay = vm.layout_graph(r)
    rep = vm.build_replay(r, lay)
    stages = [s["node"] for s in rep["steps"] if s["kind"] == "stage"]
    assert stages == ["s:analyze", "s:plan", "s:check0", "s:check1", "s:output"]
    keys = {e["key"] for e in lay["edges"]}
    for s in rep["steps"]:
        assert set(s["edges"]) <= keys
    # every edge into a lit node is travelled by the step that lights it
    into = {}
    for e in lay["edges"]:
        into.setdefault(e["dst"], set()).add(e["key"])
    for s in rep["steps"]:
        if s["node"] and s["node"] in into:
            assert set(s["edges"]) == into[s["node"]]


@pytest.mark.parametrize("name,outcome", [("greeting", "Accepted first time"), ("handbook (2 docs)", "Escalated once"),
                                          ("handbook (1-call budget)", "Stopped by the budget"),
                                          ("high-risk", "Escalated once")])
def test_why_cards_are_three_statements_from_the_real_reasons(data, name, outcome):
    r = route(data, name)
    cards = vm.why_cards(r)
    assert [c["kicker"] for c in cards][1:] == ["CONTEXT & TOOLS", "OUTCOME"]
    assert cards[0]["kicker"] == ("MODEL · FIRST CHOICE" if r["escalation_count"] else "MODEL")
    assert cards[2]["headline"] == outcome
    qs = {q["q"]: q for q in vm.why_questions(r)}
    assert cards[0]["rule"] == qs["Why this model?"]["rule"]
    assert not any(c["headline"].endswith("?") for c in cards)          # statements, not questions
    texts = {i["title"] for i in cards[1]["items"]}
    if "Why retrieval?" in qs:
        assert "Retrieval" in texts
    if "Why verify?" in qs:
        assert "Verifier" in texts and "verifier" in cards[1]["headline"]


def test_headlines_use_real_values(data):
    hb = route(data, "handbook (2 docs)")
    assert vm.pathway_headline(hb) == {"lead": "4 nodes ran, 1 skipped · ", "emph": "escalated once", "tail": ""}
    assert vm.pathway_headline(route(data, "greeting"))["emph"] == "accepted first time"
    assert vm.pathway_headline(route(data, "handbook (1-call budget)"))["emph"] == "stopped by the budget"
    cv = vm.confidence_view(hb)
    assert vm.confidence_headline(cv)["emph"] == f"{cv['score']:.2f}"
    base = vm.normalize(copy.deepcopy(data["baseline"]))
    h = vm.compare_headline(hb, base)
    c = vm.delta(hb["metrics"]["estimated_cost_usd"], base["metrics"]["estimated_cost_usd"])
    word = "cheaper" if c["better"] else "dearer"
    assert h["emph"] == f"{abs(c['pct']):.0f}% {word}" and h["tail"].endswith("than the fixed pipeline")
    same = vm.compare_headline(base, base)
    assert same["emph"] == "the same cost" and "the same speed" in same["tail"]


def test_answer_model_is_the_node_that_answered(data):
    assert vm.answer_model(route(data, "handbook (2 docs)"))[0] == "llm_medium"     # after the escalation
    assert vm.answer_model(route(data, "greeting")) == ("llm_small", "gpt-oss-20b · low")   # P8: model + effort
    assert vm.answer_model(route(data, "image"))[0] == "vision"


# ================================================================ Step B: benchmark + traces

from tests.dashboard_fixtures import bench_row, bench_summary  # noqa: E402


def test_default_run_is_newest_real_never_mock():
    runs = [{"run_id": "a", "mock": False, "created": "2026-12-01"}, {"run_id": "b", "mock": False, "created": "2026-12-02"},
            {"run_id": "m", "mock": True, "created": "2026-12-09"}]
    assert vm.default_run(runs) == "b"
    assert vm.default_run([r for r in runs if r["mock"]]) is None
    assert vm.default_run([]) is None
    assert vm.run_label({"run_id": "m", "mock": True, "created": "2026-12-09T01:00", "total_cases": 5}).endswith("MOCK")


@pytest.mark.parametrize("acc_a,acc_f,cost_a,cost_f,emph,tail", [
    (0.9, 0.8, 0.0001, 0.0002, "cost 50% less than the fixed pipeline", "with 90% accuracy against its 80%."),
    (0.7, 0.8, 0.0003, 0.0002, "cost 50% more than the fixed pipeline", "but was less accurate: 70% against its 80%."),
    (0.8, 0.8, 0.0002, 0.0002, "cost the same as the fixed pipeline", "with the same accuracy (80%)."),
    (0.8, 0.8, 0.0001, 0.0, "cost more than the fixed pipeline", "with the same accuracy (80%)."),
])
def test_bench_lead_says_better_worse_and_tied_plainly(acc_a, acc_f, cost_a, cost_f, emph, tail):
    h = vm.bench_lead(bench_summary(acc_a=acc_a, acc_f=acc_f, cost_a=cost_a, cost_f=cost_f))
    assert h["lead"] == "Across 10 cases, NeuroRoute "
    assert h["emph"] == emph and h["tail"].endswith(tail)


def test_bench_metrics_carry_the_fixed_value_and_direction():
    cards = {c["label"]: c for c in vm.bench_metrics(bench_summary(p50_a=700.0, p50_f=600.0))}
    assert cards["ACCURACY"]["value"] == pytest.approx(90.0) and cards["ACCURACY"]["sub"] == "fixed 80.0%"
    assert cards["ACCURACY"]["better"] is True                 # higher accuracy is better
    assert cards["AVG EST. COST"]["better"] is True            # lower cost is better
    assert cards["P50 LATENCY"]["better"] is False and cards["P50 LATENCY"]["sub"] == "fixed 0.60 s"
    assert cards["ESCALATION RATE"]["value"] == pytest.approx(10.0) and cards["ESCALATION RATE"]["better"] is None


def test_pct_change_text_zero_negative_and_small():
    assert vm.pct_change_text(vm.delta(50, 100)) == "−50%"
    assert vm.pct_change_text(vm.delta(100.4, 100)) == "+0.4%"
    assert vm.pct_change_text(vm.delta(0, 0)) == "SAME"
    assert vm.pct_change_text(vm.delta(5, 0)) == "n/a"         # no percentage against a zero base
    assert vm.pct_change_text(vm.delta(None, 3)) == "n/a"
    assert vm.pct_change_text(vm.delta(-2, -4)) == "+50%"      # sign follows the difference, base taken absolute


def test_chart_data_and_headlines_come_from_the_summary():
    s = bench_summary()
    pts = {p["mode"]: p for p in vm.acc_cost_points(s)}
    assert set(pts) == {"adaptive", "baseline_strong", "baseline_small", "oracle"} and pts["oracle"]["hollow"]
    assert vm.acc_cost_headline(s) == {"lead": "NeuroRoute is ", "emph": "10.0 points more accurate",
                                       "tail": " than the fixed pipeline, at 50% lower cost"}
    assert vm.latency_headline(s)["emph"] == "100 ms faster"
    bars = vm.cost_by_category(s)
    assert {(b["category"], b["mode"]) for b in bars} >= {("simple", "adaptive"), ("math", "baseline_strong")}
    assert vm.cost_category_headline(s)["emph"] in ("simple", "math")
    worse = bench_summary(cost_a=0.0003, cost_f=0.0002)
    assert vm.cost_category_headline(worse)["emph"] == "No category"


def test_escalation_outcomes_and_resumed_rows():
    rows = [bench_row("A", "adaptive", escalated=True, pre=False, correct=True),
            bench_row("B", "adaptive", escalated=True, pre=True, correct=True),
            bench_row("C", "adaptive", escalated=True, pre=False, correct=False),
            bench_row("D", "adaptive", status="rate_limited", correct=None, refused=True),   # failed attempt ...
            bench_row("D", "adaptive", correct=True),                                       # ... and its ok retry
            bench_row("E", "adaptive", refused=True),
            bench_row("A", "baseline_strong", escalated=False)]
    eo = vm.escalation_outcomes(rows)
    counts = {b["outcome"]: b["count"] for b in eo["bars"]}
    assert eo["total"] == 5 and eo["escalated"] == 3
    assert counts == {"fixed a wrong answer": 1, "already right (unnecessary)": 1, "still wrong": 1,
                      "not graded before": 0, "wanted, not run": 1}
    assert vm.escalation_headline(eo) == {"lead": "3 of 5 cases escalated; ", "emph": "1 fixed a wrong answer",
                                          "tail": ", 1 was unnecessary"}
    cases = {c["case_id"]: c for c in vm.case_table(rows)}
    assert cases["D"]["modes"]["adaptive"]["status"] == "ok"   # the retry wins over the failed attempt
    assert len(vm.latest_rows(rows)) == 6


def test_case_filters_and_side_by_side():
    rows = [bench_row("S1", m, correct=(m != "baseline_small")) for m in vm.MODE_ORDER] + \
           [bench_row("M1", m, category="math", correct=(m == "adaptive"), escalated=(m == "adaptive"), pre=False)
            for m in vm.MODE_ORDER]
    cases = vm.case_table(rows)
    ids = lambda **kw: [c["case_id"] for c in vm.filter_cases(cases, **kw)]   # noqa: E731
    assert ids() == ["S1", "M1"]
    assert ids(category="math") == ["M1"]
    assert ids(mode="baseline_strong", outcome="incorrect") == ["M1"]
    assert ids(mode="baseline_small", outcome="correct") == []
    assert ids(escalated="yes") == ["M1"] and ids(escalated="no") == ["S1"]
    side = vm.case_side_by_side(cases[1])
    assert [s["mode"] for s in side] == list(vm.MODE_ORDER)
    assert side[0]["grade"] == "correct" and side[0]["outcome"] == "fixed a wrong answer"
    assert side[1]["grade"] == "incorrect" and side[1]["request_id"] == "bm_M1_baseline_strong"


def test_category_rows_and_footnotes():
    s = bench_summary()
    rows = {r["category"]: r for r in vm.category_rows(s)}
    assert rows["simple"]["cost_delta"] == "−50%" and rows["simple"]["better"] is True
    notes = vm.bench_footnotes(s, {"mock": False}, {"model_count": 5, "todo_verify": 5, "free_providers": ["groq"]},
                               {"agree": "10/10", "judge": "3/3"})
    text = " ".join(notes)
    # a run without a price snapshot (before P8) says its costs used the placeholder prices of that time
    assert "estimated cost at reference prices" in text and "predates the verified prices" in text
    assert "groq" in text and "billed for this run: $0.00" in text
    assert "3 rows were graded by an LLM judge (the VERIFIER_LLM role, judge/model)" in text
    assert "10/10" in text and "3/3" in text
    assert "No hand audit" in " ".join(vm.bench_footnotes(s, {"mock": False}, {}, None))
    assert "MOCK RUN" in " ".join(vm.bench_footnotes(s, {"mock": True}, {}, None))


def test_footnote_reads_the_prices_the_run_recorded():
    s = bench_summary()
    checked = {"openai/gpt-oss-20b": {"verified": True}, "openai/gpt-oss-120b": {"verified": True}}
    text = " ".join(vm.bench_footnotes(s, {"mock": False, "prices": checked}, {}, None))
    assert "all 2 model prices checked" in text and "placeholder" not in text
    mixed = {**checked, "gemini-3-flash-preview": {"verified": False}}
    text = " ".join(vm.bench_footnotes(s, {"mock": False, "prices": mixed}, {}, None))
    assert "1 of 3 model prices are unverified placeholders: gemini-3-flash-preview" in text


def test_run_modes_only_lists_modes_the_run_has():
    old = {"modes": ["adaptive", "baseline_strong", "baseline_small"]}
    assert vm.run_modes(old) == ["adaptive", "baseline_strong", "baseline_small"]
    new = {"modes": ["adaptive", "baseline_small", "baseline_medium", "baseline_strong"]}
    assert vm.run_modes(new) == ["adaptive", "baseline_strong", "baseline_medium", "baseline_small"]


def test_model_label_shows_effort_and_falls_back_for_old_traces():
    assert vm.model_label({"model": "openai/gpt-oss-120b", "model_label": "gpt-oss-120b · high"}) == "gpt-oss-120b · high"
    assert vm.model_label({"model": "mock:openai/gpt-oss-20b"}) == "gpt-oss-20b"
    assert vm.model_label(None) == ""
    health = {"roles": {"strong": {"model": "openai/gpt-oss-120b", "label": "gpt-oss-120b · high"},
                        "small": {"model": "openai/gpt-oss-20b"}}}
    rm = vm.role_models(health)
    assert rm["llm_strong"] == "gpt-oss-120b · high" and rm["llm_small"] == "gpt-oss-20b"


def test_audit_result_reads_only_a_filled_in_audit():
    assert vm.audit_result("## Result\n\n- Agree: 10 / 10\n- LLM-judge rows agree: 3 / 3\n") == {"agree": "10/10", "judge": "3/3"}
    assert vm.audit_result("## Result (fill in)\n\n- Agree:  /\n") is None
    assert vm.audit_result(None) is None


def test_trace_rows_search_and_fields(data):
    traces = data["traces"]
    rows = vm.trace_rows(traces)
    assert len(rows) == len(traces) and rows[0]["request_id"] == traces[0]["request_id"]   # order kept: newest first
    assert all(r["mock"] for r in rows)
    first = traces[0]
    assert rows[0]["latency_ms"] == first["total_latency_ms"] and rows[0]["cost"] == first["estimated_cost_usd"]
    word = (first["input_text"] or "x").split()[0].lower()
    assert all(word in (t["input_text"] or "").lower() or word in t["request_id"].lower()
               for t in traces if t["request_id"] in {r["request_id"] for r in vm.trace_rows(traces, word)})
    assert vm.trace_rows(traces, "no-such-text-anywhere") == []
