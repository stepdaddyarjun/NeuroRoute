"""P10 routing memory: store, similarity, policy, wiring. Mock mode, no network."""
import json

import pytest
from fastapi.testclient import TestClient

from neuroroute.adapters.mock import MockAdapter
from neuroroute.api.main import create_app
from neuroroute.benchmark.dataset import load_cases
from neuroroute.benchmark.runner import MEMORY_FILE, read_rows, run_benchmark
from neuroroute.core.config import load_settings
from neuroroute.core.schemas import (ComplexityCategory as Cat, MemoryNeighbour, Mode, ModelRole, NodeType as NT,
                                     RouteRequest, TaskType, TerminationReason as TR)
from neuroroute.execution.graph import NeuroRouter
from neuroroute.learning.memory import (MemoryRecord, RoutingMemory, decide, default_path, escalation_kind,
                                        normalise_query, similarity)
from neuroroute.planning.planner import dry_run
from tests.conftest import env
from tests.test_benchmark import CASES
from tests.test_executor import Recorder

PHOTO = "How does photosynthesis work in plants?"          # trivial, knowledge_intensive -> llm_small, no retrieval
PHOTO_TASK = TaskType.knowledge_intensive


def rec(i: int, query: str = PHOTO, *, task=PHOTO_TASK, first="llm_small", accepted=True, conf=0.95,
        escalated=False, kind=None, final=None, final_ok=True, has_image=False, mock=True, **kw) -> MemoryRecord:
    return MemoryRecord(memory_id=f"m{i}", created_at=f"2026-12-05T00:00:{i:02d}", mock=mock,
                        query=normalise_query(query), category=Cat.trivial, task_type=task, has_image=has_image,
                        first_tier=first, first_confidence=conf, first_accepted=accepted, escalated=escalated,
                        escalation_kind=kind, final_tier=final or first, final_accepted=final_ok,
                        termination_reason=TR.confidence_met if final_ok else TR.max_escalations_reached,
                        cost_usd=0.0001, latency_ms=100.0, **kw)


def failed_small(i: int, query: str = PHOTO, **kw) -> MemoryRecord:
    """Started at llm_small, not accepted, escalated by the tier bump ONLY, accepted at llm_medium."""
    return rec(i, query, accepted=False, conf=0.3, escalated=True, kind="tier_only", final="llm_medium", **kw)


def nb(i: int, *, first="llm_small", accepted=True, conf=0.95, escalated=False, kind=None, final=None,
       final_ok=True, sim=0.9) -> MemoryNeighbour:
    return MemoryNeighbour(memory_id=f"m{i}", similarity=sim, first_tier=first, first_accepted=accepted,
                           first_confidence=conf, escalated=escalated, escalation_kind=kind,
                           final_tier=final or first, final_accepted=final_ok)


def store(tmp_path, settings, records=(), name="mem.jsonl", mock=True) -> RoutingMemory:
    m = RoutingMemory(tmp_path / name, mock=mock, cfg=settings.app.memory, label="test")
    for r in records:
        m.append(r)
    return m


def run_decide(settings, rule, nbs, *, cat=Cat.simple, task=TaskType.factual_query, verifier=False, na=None):
    return decide(rule, nbs, {"records": len(nbs)}, store="test", cfg=settings.app.memory, not_applicable=na,
                  category=cat, task_type=task, has_verifier=verifier, code_min_tier=NT.llm_medium)


# ---------------------------------------------------------------- similarity and filtering

def test_similarity_identical_paraphrase_unrelated():
    assert similarity(PHOTO, PHOTO) == 1.0
    assert similarity(PHOTO, "how does PHOTOSYNTHESIS   work in plants") == 1.0      # normalised text
    assert 0.3 < similarity(PHOTO, "Explain how photosynthesis works in plants.") < 1.0
    assert similarity(PHOTO, "What is the capital of France?") == 0.0
    # a short record inside a long, different question is NOT similar (backward direction)
    assert similarity("How does photosynthesis work?",
                      "How does photosynthesis work in plants and algae under low light conditions?") < 0.55


def test_lookup_filters_task_type_image_threshold_and_top_k(tmp_path, settings):
    records = [rec(i) for i in range(1, 8)]                                   # 7 identical -> top_k 5
    records += [rec(20, task=TaskType.factual_query), rec(21, has_image=True), rec(22, "capital of France")]
    m = store(tmp_path, settings, records)
    nbs, facts = m.lookup(PHOTO, PHOTO_TASK, False)
    assert len(nbs) == settings.app.memory.top_k == 5
    assert {n.memory_id for n in nbs} <= {f"m{i}" for i in range(1, 8)}       # other task type / image excluded
    assert all(n.similarity >= settings.app.memory.min_similarity for n in nbs)
    assert facts["records"] == 10
    nbs, facts = m.lookup("capital of France", PHOTO_TASK, False)
    assert [n.memory_id for n in nbs] == ["m22"]
    nbs, facts = m.lookup("Tell me about volcanoes", PHOTO_TASK, False)
    assert nbs == [] and facts["best_similarity"] == 0.0


def test_index_rebuilds_lazily_when_the_file_grows(tmp_path, settings):
    m = store(tmp_path, settings, [rec(1)])
    assert len(m.lookup(PHOTO, PHOTO_TASK, False)[0]) == 1
    other = RoutingMemory(m.path, mock=True, cfg=settings.app.memory)       # another writer, same file
    other.append(rec(2))
    assert len(m.lookup(PHOTO, PHOTO_TASK, False)[0]) == 2


def test_max_records_drops_the_oldest(tmp_path, settings):
    cfg = settings.app.memory.model_copy(update={"max_records": 10})
    m = RoutingMemory(tmp_path / "m.jsonl", mock=True, cfg=cfg)
    for i in range(15):
        m.append(rec(i))
    ids = [r.memory_id for r in m.records()]
    assert ids == [f"m{i}" for i in range(5, 15)]
    assert len(m.path.read_text(encoding="utf-8").splitlines()) == 10


# ---------------------------------------------------------------- mock / real kept apart

def test_mock_and_real_files_are_kept_apart(tmp_path, settings):
    real = load_settings(env(NEUROROUTE_MOCK="false"))
    assert default_path(settings).name == "mock.jsonl" and default_path(real).name == "real.jsonl"
    assert default_path(settings).parent == default_path(real).parent
    m = store(tmp_path, settings, [rec(1)])
    with pytest.raises(ValueError, match="refusing to write a real record"):
        m.append(rec(2, mock=False))
    # a real line that somehow got into the mock file is never used
    with open(m.path, "a", encoding="utf-8") as fh:
        fh.write(rec(3, mock=False).model_dump_json() + "\n")
    assert [r.memory_id for r in m.records()] == ["m1"] and m.ignored["other_mode"] == 1
    assert RoutingMemory(m.path, mock=False, cfg=settings.app.memory).records()[0].memory_id == "m3"


# ---------------------------------------------------------------- policy

def test_skip_ahead_fires_with_support_2_not_1(settings):
    tier, inf = run_decide(settings, NT.llm_small, [nb(1, accepted=False, escalated=True, kind="tier_only",
                                                       final="llm_medium")])
    assert tier is None and inf.action == "none" and "not enough support" in inf.reason and "1 of 2" in inf.reason
    two = [nb(i, accepted=False, escalated=True, kind="tier_only", final="llm_medium") for i in (1, 2)]
    tier, inf = run_decide(settings, NT.llm_small, two)
    assert tier == NT.llm_medium and inf.action == "skip_ahead" and inf.support_ids == ["m1", "m2"]
    assert inf.reason.startswith("learned: 2 similar requests (m1, m2) failed at llm_small and passed at "
                                 "llm_medium; starting at llm_medium saves a call")


def test_skip_ahead_needs_the_tier_bump_to_be_the_only_fix(settings):
    mixed = [nb(i, accepted=False, escalated=True, kind="tier_plus_other", final="llm_medium") for i in (1, 2)]
    tier, inf = run_decide(settings, NT.llm_small, mixed)
    assert tier is None and "more than the tier bump" in inf.reason
    repair = [nb(i, accepted=False, escalated=True, kind="pathway_repair", final="llm_small") for i in (1, 2)]
    assert run_decide(settings, NT.llm_small, repair)[0] is None
    assert escalation_kind(["model llm_small -> llm_medium (one tier up)"]) == "tier_only"
    assert escalation_kind(["math: expression extraction llm_small -> llm_medium"]) == "tier_only"
    assert escalation_kind(["widen retrieval: top_k 3 -> 6", "model llm_small -> llm_medium"]) == "tier_plus_other"
    assert escalation_kind(["drop context: answer from general knowledge"]) == "pathway_repair"


def test_step_down_fires_and_is_blocked_for_high_risk_vision_and_verify(settings):
    good = [nb(i, first="llm_small", conf=0.9) for i in (1, 2)]
    tier, inf = run_decide(settings, NT.llm_medium, good)
    assert tier == NT.llm_small and inf.action == "step_down" and inf.reason.startswith("learned: 2 similar")
    # confidence below step_down_min_confidence does not count
    assert run_decide(settings, NT.llm_medium, [nb(i, conf=0.7) for i in (1, 2)])[0] is None
    # high_risk, a planned verifier, a code task below code_min_tier: never
    for kw in ({"cat": Cat.high_risk}, {"verifier": True}, {"task": TaskType.code_tool}):
        tier, inf = run_decide(settings, NT.llm_medium, good, **kw)
        assert tier is None and "step-down blocked" in inf.reason, kw
    # image plans: not applicable at all
    tier, inf = run_decide(settings, None, good, na="image plans have one vision model; memory never changes them")
    assert tier is None and "vision model" in inf.reason


def test_step_down_needs_no_failure_at_the_lower_tier(settings):
    nbs = [nb(1), nb(2), nb(3, accepted=False, escalated=True, kind="tier_only", final="llm_medium")]
    tier, inf = run_decide(settings, NT.llm_medium, nbs)
    assert tier is None and "conflicting evidence at llm_small" in inf.reason


def test_conflicting_evidence_means_no_change(settings):
    # 2 escalated small -> medium, but 1 similar request was accepted at small first time
    nbs = [nb(i, accepted=False, escalated=True, kind="tier_only", final="llm_medium") for i in (1, 2)] + [nb(3)]
    tier, inf = run_decide(settings, NT.llm_small, nbs)
    assert tier is None and "conflicting evidence" in inf.reason
    # skip-ahead AND step-down both supported -> no change
    both = [nb(i, first="llm_medium", accepted=False, escalated=True, kind="tier_only", final="llm_strong")
            for i in (1, 2)] + [nb(i, first="llm_small", conf=0.9) for i in (3, 4)]
    tier, inf = run_decide(settings, NT.llm_medium, both)
    assert tier is None and "conflicting evidence" in inf.reason


def test_at_most_one_tier(settings):
    # escalations that jumped small -> strong do not support a skip-ahead (and never a jump of 2)
    jump = [nb(i, accepted=False, escalated=True, kind="tier_only", final="llm_strong") for i in (1, 2)]
    assert run_decide(settings, NT.llm_small, jump)[0] is None
    # evidence at small does not step strong down to small (only to medium, and only with evidence AT medium)
    assert run_decide(settings, NT.llm_strong, [nb(i, first="llm_small") for i in (1, 2)])[0] is None
    # strong has no tier above it
    up = [nb(i, first="llm_strong", accepted=False, escalated=True, kind="tier_only", final="llm_strong")
          for i in (1, 2)]
    assert run_decide(settings, NT.llm_strong, up)[0] is None


# ---------------------------------------------------------------- planner

def test_planner_skip_ahead_and_records_the_decision(tmp_path, settings, prices):
    m = store(tmp_path, settings, [failed_small(1), failed_small(2)])
    r = dry_run(PHOTO, settings=settings, prices=prices, memory=m)
    plan = r.plan
    assert [n.type for n in plan.nodes] == [NT.llm_medium]
    d = next(d for d in plan.routing_decisions if d.decision == "memory")
    assert d.choice == "skip_ahead: llm_small -> llm_medium" and d.reason.startswith("learned: 2 similar")
    assert "m1 (sim 1.00)" in d.reason
    assert plan.memory.changed_plan and plan.memory.planned_tier == "llm_medium"
    assert [n.memory_id for n in plan.memory.neighbours] == ["m1", "m2"]
    # without memory: the rule tier
    assert [n.type for n in dry_run(PHOTO, settings=settings, prices=prices).plan.nodes] == [NT.llm_small]
    assert dry_run(PHOTO, settings=settings, prices=prices).plan.memory is None


def test_planner_records_every_lookup_even_without_support(tmp_path, settings, prices):
    plan = dry_run(PHOTO, settings=settings, prices=prices, memory=store(tmp_path, settings)).plan
    d = next(d for d in plan.routing_decisions if d.decision == "memory")
    assert d.choice == "no change" and "no similar past request" in d.reason
    m = store(tmp_path, settings, [failed_small(1)], name="one.jsonl")
    d = next(d for d in dry_run(PHOTO, settings=settings, prices=prices, memory=m).plan.routing_decisions
             if d.decision == "memory")
    assert d.choice == "no change" and "consulted" in d.reason and "not enough support" in d.reason


def test_budget_fit_wins_over_memory(tmp_path, settings, prices):
    m = store(tmp_path, settings, [failed_small(1), failed_small(2)])
    tiny = settings.app.budgets["normal"].model_copy(update={"max_cost_usd": 0.0002})
    s = settings.model_copy(update={"app": settings.app.model_copy(update={"budgets": {**settings.app.budgets,
                                                                                      "tiny": tiny}})})
    plan = dry_run(PHOTO, settings=s, prices=prices, memory=m, budget_preset="tiny").plan
    assert [n.type for n in plan.nodes] == [NT.llm_small]
    assert plan.memory.memory_tier == "llm_medium" and plan.memory.planned_tier == "llm_small"
    assert plan.memory.changed_plan is False
    d = next(d for d in plan.routing_decisions if d.decision == "memory")
    assert "undone by the budget fit" in d.choice


def test_memory_never_changes_vision_or_bare_arithmetic(tmp_path, settings, prices):
    import base64
    from neuroroute.benchmark.dataset import IMAGES_DIR
    img = base64.b64encode((IMAGES_DIR / "receipt.png").read_bytes()).decode()
    q = "What is the total amount on this receipt?"
    r0 = dry_run(q, img, settings=settings, prices=prices)
    m = store(tmp_path, settings, [rec(i, q, task=r0.estimate.task_type, has_image=True, first="vision",
                                       accepted=False, escalated=True, kind="tier_only", final="vision")
                                   for i in (1, 2)])
    plan = dry_run(q, img, settings=settings, prices=prices, memory=m).plan
    assert [n.type for n in plan.nodes] == [n.type for n in r0.plan.nodes] and plan.memory.action == "none"
    plan = dry_run("12 * 7", settings=settings, prices=prices, memory=m).plan
    assert plan.memory.action == "none" and plan.estimate.model_calls == 0


def test_memory_never_removes_retrieval_calculator_or_verifier(tmp_path, settings, prices):
    from tests.conftest import FakeProbe
    q = "Please calculate the cost of 3 laptops at 1200 each plus 8 percent tax"
    r0 = dry_run(q, settings=settings, prices=prices, probe=FakeProbe())
    assert any(n.type == NT.calculator for n in r0.plan.nodes)
    m = store(tmp_path, settings, [failed_small(i, q, task=r0.estimate.task_type) for i in (1, 2)])
    plan = dry_run(q, settings=settings, prices=prices, probe=FakeProbe(), memory=m).plan
    types = [n.type for n in plan.nodes]
    assert plan.memory.action == "skip_ahead" and NT.calculator in types
    extract = next(n for n in plan.nodes if n.params.get("task") == "extract_expression")
    assert extract.type == NT.llm_medium                    # math: the EXTRACTION tier moves
    assert {n.type for n in r0.plan.nodes} - {NT.llm_small} <= set(types)


# ---------------------------------------------------------------- router wiring

def hedging_small(role, settings):
    """Small says "I don't know" (hedging -> not accepted); every other role answers normally."""
    return MockAdapter(role, settings.model_for(role),
                       fixed_text="I don't know." if role == ModelRole.small else None)


def test_online_learning_end_to_end(tmp_path, settings, tracer):
    m = RoutingMemory(tmp_path / "m.jsonl", mock=True, cfg=settings.app.memory)
    router = NeuroRouter(settings, trace_logger=tracer, adapter_factory=hedging_small, memory=m)
    texts = [PHOTO, "How does photosynthesis work in plants?", "how does photosynthesis work in plants"]
    traces = [router.route(RouteRequest(text=t)) for t in texts]
    t1, t2, t3 = traces
    assert t1.escalation_count == 1 and t2.escalation_count == 1        # small hedged, medium accepted
    assert t1.budget.model_calls_used == 2 and t2.budget.model_calls_used == 2
    assert t3.initial_plan.memory.action == "skip_ahead" and t3.escalation_count == 0
    assert t3.budget.model_calls_used == 1 and t3.initial_plan.nodes[0].type == NT.llm_medium
    recs = m.records()
    assert [r.memory_id for r in recs] == [t.request_id for t in traces]
    assert recs[0].escalation_kind == "tier_only" and recs[0].final_tier == "llm_medium"
    assert recs[2].memory_influence["action"] == "skip_ahead" and recs[2].first_tier == "llm_medium"
    # what is stored: runtime signals only, no grade / expected answer
    assert not {"correct", "expected", "grade"} & set(json.loads(m.path.read_text(encoding="utf-8").splitlines()[0]))


def test_memory_off_neither_reads_nor_writes(tmp_path, settings, tracer):
    m = store(tmp_path, settings, [failed_small(1), failed_small(2)])
    calls = []
    original = m.lookup
    m.lookup = lambda *a, **k: calls.append(a) or original(*a, **k)
    router = NeuroRouter(settings, trace_logger=tracer, memory=m)
    before = m.path.read_text(encoding="utf-8")
    t = router.route(RouteRequest(text=PHOTO, use_memory=False))
    assert calls == [] and t.initial_plan.memory is None and t.initial_plan.nodes[0].type == NT.llm_small
    assert t.initial_plan.overrides["use_memory"] == "off"
    assert m.path.read_text(encoding="utf-8") == before
    # settings memory.enabled=false: same
    off = settings.model_copy(update={"app": settings.app.model_copy(
        update={"memory": settings.app.memory.model_copy(update={"enabled": False})})})
    NeuroRouter(off, trace_logger=tracer, memory=m).route(RouteRequest(text=PHOTO))
    assert calls == [] and m.path.read_text(encoding="utf-8") == before
    # on: reads and writes
    router.route(RouteRequest(text=PHOTO))
    assert len(calls) == 1 and len(m.records()) == 3


def test_baselines_never_write(tmp_path, settings, tracer):
    m = RoutingMemory(tmp_path / "m.jsonl", mock=True, cfg=settings.app.memory)
    router = NeuroRouter(settings, trace_logger=tracer, memory=m)
    for mode in (Mode.baseline_strong, Mode.baseline_medium, Mode.baseline_small):
        t = router.baseline(RouteRequest(text=PHOTO, use_memory=True), mode)
        assert t.initial_plan.memory is None
    assert not m.path.exists()
    with pytest.raises(ValueError):
        router.baseline(RouteRequest(text=PHOTO), Mode.adaptive_memory)


def test_failed_requests_never_write(tmp_path, settings, tracer):
    m = RoutingMemory(tmp_path / "m.jsonl", mock=True, cfg=settings.app.memory)
    rec_ = Recorder(fail={ModelRole.small, ModelRole.medium, ModelRole.strong})
    t = NeuroRouter(settings, trace_logger=tracer, adapter_factory=rec_, memory=m).route(RouteRequest(text=PHOTO))
    assert t.abstained and not m.path.exists()
    # a provider error on the first call that a stronger model then answered: still not a lesson about tiers
    rec_ = Recorder(fail={ModelRole.small})
    t = NeuroRouter(settings, trace_logger=tracer, adapter_factory=rec_, memory=m).route(RouteRequest(text=PHOTO))
    assert t.escalation_count == 1 and not t.abstained and not m.path.exists()


def test_default_store_is_the_mode_file(settings, tracer):
    router = NeuroRouter(settings, trace_logger=tracer)
    assert router.memory.path == default_path(settings) and router.memory.path.name == "mock.jsonl"
    router.route(RouteRequest(text=PHOTO))
    assert len(router.memory.records()) == 1 and router.memory.records()[0].mock is True


# ---------------------------------------------------------------- API

def test_memory_stats_and_reset(settings, tracer):
    client = TestClient(create_app(settings, trace_logger=tracer))
    assert client.get("/memory/stats").json()["records"] == 0
    for _ in range(2):      # no_cache: a cache hit runs no model, so it would teach memory nothing
        assert client.post("/route", json={"text": PHOTO, "no_cache": True}).status_code == 200
    client.post("/route", json={"text": PHOTO, "use_memory": False})
    st = client.get("/memory/stats").json()
    assert st["records"] == 2 and st["per_task_type"] == {PHOTO_TASK.value: 2} and st["mock"] is True
    assert st["store"] == "mock" and st["skip_aheads_applied"] == 0 and st["step_downs_applied"] == 0
    assert "never from benchmark labels" in st["note"]
    # /plan reads memory (never writes) and shows the decision
    body = client.post("/plan", json={"text": PHOTO}).json()
    assert any(d["decision"] == "memory" for d in body["plan"]["routing_decisions"])
    assert client.get("/memory/stats").json()["records"] == 2
    assert client.post("/memory/reset").status_code == 400
    assert client.post("/memory/reset?confirm=true").json()["deleted_records"] == 2
    assert client.get("/memory/stats").json()["records"] == 0


# ---------------------------------------------------------------- benchmark

def test_benchmark_adaptive_memory_is_online_per_run_and_starts_empty(tmp_path, settings, tracer):
    from neuroroute.benchmark.runner import benchmark_settings
    router = NeuroRouter(benchmark_settings(settings), trace_logger=tracer)
    cases = [c for c in load_cases(CASES) if c.id in {"S01", "S02", "F01"}]
    out = tmp_path / "run"
    (out).mkdir()
    (out / MEMORY_FILE).write_text(failed_small(9).model_dump_json() + "\n", encoding="utf-8")   # stale
    run_benchmark(router, cases, [Mode.adaptive, Mode.adaptive_memory], out, cases_path=CASES, log=lambda s: None)
    rows = read_rows(out)
    mem_rows = [r for r in rows if r["mode"] == "adaptive_memory"]
    plain = [r for r in rows if r["mode"] == "adaptive"]
    assert [r["case_id"] for r in mem_rows] == [c.id for c in cases]               # file order
    assert all(r["memory_influence"] is not None and r["memory_changed_plan"] is False for r in mem_rows)
    assert all(r["memory_influence"] is None and r["memory_changed_plan"] is None for r in plain)
    lines = (out / MEMORY_FILE).read_text(encoding="utf-8").splitlines()
    assert len(lines) == 3 and all("_adaptive_memory_" in json.loads(ln)["memory_id"] for ln in lines)
    assert "m9" not in (out / MEMORY_FILE).read_text(encoding="utf-8")            # started empty
    assert not router.memory.path.exists()           # the run never touched the default store
    from neuroroute.benchmark.metrics import summarize
    s = summarize(out)
    assert s["metrics"]["adaptive_memory"]["memory_changed_plans"] == 0


def test_similarity_does_not_drift_as_records_on_one_topic_accumulate(tmp_path, settings):
    # P10 real demo regression: with plain BM25 IDF these two fixed questions went 0.80 -> 0.63 -> 0.48 as more
    # TCP/UDP records were stored, so memory "forgot" a topic exactly when evidence for it grew.
    q = "What is the difference between TCP and UDP, and how do they compare?"
    texts = ["What is the difference between TCP and UDP?",
             "What is the difference between the TCP and UDP protocols?", q]
    m = RoutingMemory(tmp_path / "m.jsonl", mock=True, cfg=settings.app.memory)
    seen = []
    for i, t in enumerate(texts):
        m.append(rec(i, t, task=TaskType.complex_multi_step))
        sims = {n.memory_id: n.similarity for n in m.lookup(q, TaskType.complex_multi_step, False)[0]}
        seen.append(sims.get("m0", 0.0))
    assert min(seen) >= settings.app.memory.min_similarity
    assert max(seen) - min(seen) < 0.1, seen
