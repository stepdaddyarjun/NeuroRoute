import pytest

from neuroroute.analysis.analyzer import analyze
from neuroroute.analysis.estimator import estimate
from neuroroute.components.retrieval import Retriever, chunk_document, tokenize
from neuroroute.core.schemas import NodeStatus, NodeType, PlanNode


@pytest.fixture(scope="module")
def retriever():
    from neuroroute.core.config import load_app_settings
    return Retriever.from_dir(load_app_settings().retrieval)


def test_ingest_all_docs_but_readme(retriever):
    docs = {c.doc for c in retriever.chunks}
    assert len(docs) == 9 and not any("readme" in d.lower() for d in docs)
    assert all(c.chunk_id == f"{c.doc}:{c.chunk_id.split(':')[1]}" for c in retriever.chunks)


def test_chunks_are_bounded_and_overlap(retriever):
    # roughly chunk_max_words (a single long paragraph/table may exceed it) plus the title/section prefix
    assert max(len(c.text.split()) for c in retriever.chunks) < 260
    by_doc: dict[str, list] = {}
    for c in retriever.chunks:
        by_doc.setdefault(c.doc, []).append(c)
    overlaps = 0
    for chunks in by_doc.values():
        for a, b in zip(chunks, chunks[1:]):
            last_para = a.text.split("\n\n")[-1]
            overlaps += last_para in b.text
    assert overlaps >= 10          # the overlap paragraph appears at the start of the next chunk


def test_chunk_document_unit():
    text = "# Title\n\n## Sec A\n\none two three\n\nfour five six\n\n## Sec B\n\nseven eight nine"
    chunks = chunk_document("d", text, max_words=4, overlap=1)
    assert [c.chunk_id for c in chunks][:2] == ["d:0", "d:1"]
    assert chunks[0].title == "Title" and chunks[0].section == "Sec A"
    assert "four five six" in chunks[1].text            # paragraph 2 starts chunk 1


def test_tokenize_keeps_product_names_and_drops_stopwords():
    assert tokenize("What is the payload of the KR-7?") == ["payload", "kr-7"]


@pytest.mark.parametrize("query,doc", [
    ("How many paid vacation days do employees get?", "02_leave_and_travel_policy"),
    ("parental leave for primary caregivers", "02_leave_and_travel_policy"),
    ("What is the payload of the KR-7?", "03_product_kr7_arm"),
    ("Scout battery runtime per charge", "04_product_scout_amr"),
    ("restocking fee for returned products", "05_warranty_and_refunds"),
    ("minimum password length", "06_it_security_policy"),
    ("on-call stipend for the primary engineer", "07_oncall_runbook"),
    ("Fleet API partner tier requests per minute", "08_api_rate_limits"),
    ("Kestrel revenue in 2025", "09_annual_summary_2025"),
    ("probation period for new employees", "01_employee_handbook"),
])
def test_top_hit_is_the_right_document(retriever, query, doc):
    res = retriever.retrieve(query, 3)
    assert res.hits[0].chunk.doc == doc and res.relevant


@pytest.mark.parametrize("query", ["What is the capital of France?", "Hi there", "Write a poem about the ocean",
                                   "How do I bake sourdough bread?", "What is 17 * 23?"])
def test_off_topic_fails_the_gate(retriever, query):
    res = retriever.retrieve(query, 3)
    assert not res.relevant and res.relevance < retriever.settings.relevance_threshold


def test_numbers_alone_are_not_relevant(retriever):
    assert retriever.retrieve("17 23 2025", 3).relevance == 0.0


def test_context_has_citations_and_cap(retriever):
    res = retriever.retrieve("hotel cap in London", 3)
    ctx = retriever.build_context(res)
    assert ctx.startswith("[02_leave_and_travel_policy:") and "EUR 220" in ctx
    assert len(ctx) <= retriever.settings.max_context_chars + 50


def test_probe_is_callable_and_drives_estimator(retriever, settings):
    assert retriever("What is the KR-7 list price?") >= 0.35        # callable = probe
    a = analyze("What is the KR-7 list price?", settings=settings.app.analyzer)
    assert estimate(a, settings.app.estimator, retriever).needs_retrieval
    b = analyze("What is the capital of France?", settings=settings.app.analyzer)
    assert not estimate(b, settings.app.estimator, retriever).needs_retrieval


def test_document_wording_alone_no_longer_triggers_retrieval(retriever, settings):
    a = analyze("Please leave me alone, I need a break from expenses talk", settings=settings.app.analyzer)
    e = estimate(a, settings.app.estimator, retriever)
    assert not e.needs_retrieval and any("scored low" in f for f in e.uncertainty_flags)


def test_component_output(retriever, settings):
    node = PlanNode(id="n1", type=NodeType.retrieve, params={"top_k": 3})
    good = retriever.component(node, analyze("What is the on-call stipend?", settings=settings.app.analyzer), {})
    assert good.status == NodeStatus.executed and good.data["relevant"] is True
    assert good.data["context"].startswith("[07_oncall_runbook:") and len(good.data["chunks"]) == 3
    bad = retriever.component(node, analyze("Tell me a joke", settings=settings.app.analyzer), {})
    assert bad.data["relevant"] is False and bad.data["context"] == ""


def test_index_built_once_per_router(settings, tracer, monkeypatch):
    from neuroroute.core.schemas import RouteRequest
    from neuroroute.execution.graph import NeuroRouter
    calls = []
    original = Retriever.from_dir.__func__

    def counting(cls, *a, **k):
        calls.append(1)
        return original(cls, *a, **k)
    monkeypatch.setattr(Retriever, "from_dir", classmethod(counting))
    router = NeuroRouter(settings, trace_logger=tracer)
    for q in ["What is the KR-7 payload?", "Hi there", "What is the Scout runtime?"]:
        router.route(RouteRequest(text=q))
    assert len(calls) == 1


# ---------------------------------------------------------------- P4: sub-question coverage check

def test_split_sub_questions():
    from neuroroute.analysis.analyzer import split_sub_questions
    assert split_sub_questions("What is the Scout's payload capacity and how many requests per minute are allowed?") \
        == ["What is the Scout's payload capacity", "how many requests per minute are allowed"]
    assert split_sub_questions("Who is eligible? How long is it?") == ["Who is eligible", "How long is it"]
    assert split_sub_questions("Tea and biscuits for the team") == ["Tea and biscuits for the team"]


@pytest.mark.parametrize("query", [
    "How many paid vacation days do employees get per year?",
    "Explain who is eligible for Kestrel's parental leave and how long it lasts.",
    "How much is the on-call stipend for the primary engineer, and how long is the warranty on the Scout battery?",
    "How many vacation days do Kestrel employees get per year, and what is the minimum password length?",
])
def test_part_check_does_not_flag_covered_questions(retriever, query):
    result = retriever.retrieve(query, 3)
    assert not any(p["missed"] for p in retriever.part_check(query, result))


def test_part_check_flags_a_missed_half(retriever):
    q = "What is the Scout's payload capacity and how many requests per minute does the standard API tier allow?"
    rows = retriever.part_check(q, retriever.retrieve(q, 3))
    assert [r["missed"] for r in rows] == [True, False]
    assert rows[0]["coverage"] < 0.34 and rows[0]["coverage_wide"] >= 0.67 and rows[0]["wide_k"] == 6
    wide = retriever.retrieve(q, 6)
    assert not any(r["missed"] for r in retriever.part_check(q, wide))    # widening fixes it
