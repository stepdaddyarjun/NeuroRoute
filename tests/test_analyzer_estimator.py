import base64
import inspect
import io

import pytest
from PIL import Image

import neuroroute.analysis.estimator as estimator_module
from neuroroute.analysis.analyzer import InputError, analyze, count_sub_questions
from neuroroute.analysis.estimator import estimate
from neuroroute.core.schemas import ComplexityCategory as C, Modality, TaskType
from tests.conftest import FakeProbe


def png_b64() -> str:
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), "blue").save(buf, "PNG")
    return base64.b64encode(buf.getvalue()).decode()


@pytest.fixture
def run(settings):
    def _run(text, image=None, probe=None):
        a = analyze(text, image, settings=settings.app.analyzer)
        return a, estimate(a, settings.app.estimator, probe)
    return _run


# ------------------------------------------------------------------ analyzer

def test_text_only_and_image_modalities(settings):
    a = analyze("hello", settings=settings.app.analyzer)
    assert a.modalities == [Modality.text] and not a.has_image
    b = analyze("what is this?", png_b64(), settings=settings.app.analyzer)
    assert b.modalities == [Modality.text, Modality.image] and b.image_mime == "image/png"
    assert b.image_data_url.startswith("data:image/png;base64,")
    assert "image_data_url" not in b.model_dump()  # never serialised into traces


def test_data_url_image_accepted(settings):
    a = analyze("x", "data:image/png;base64," + png_b64(), settings=settings.app.analyzer)
    assert a.has_image


@pytest.mark.parametrize("bad", ["not base64!!", base64.b64encode(b"plain text").decode()])
def test_invalid_image_rejected(settings, bad):
    with pytest.raises(InputError):
        analyze("x", bad, settings=settings.app.analyzer)


def test_empty_and_too_long_rejected(settings):
    with pytest.raises(InputError):
        analyze("   ", settings=settings.app.analyzer)
    with pytest.raises(InputError):
        analyze("a" * 10_000, settings=settings.app.analyzer)


def test_sub_question_count():
    assert count_sub_questions("What is X?") == 1
    assert count_sub_questions("What is X? Why is Y?") == 2
    assert count_sub_questions("Explain who is eligible and how long it lasts.") == 2


# ------------------------------------------------------------------ estimator

def test_estimator_makes_no_model_calls():
    src = inspect.getsource(estimator_module)
    assert "adapter" not in src.lower() and "openai" not in src.lower()


def test_greeting_is_trivial(run):
    _, e = run("Hi there! How are you?")
    assert e.category == C.trivial and e.task_type == TaskType.general_conversation
    assert not (e.needs_retrieval or e.needs_tool or e.needs_verification)
    assert e.reasons  # always explained


def test_long_but_easy_is_not_complex(run):
    text = ("So yesterday I was having a long and relaxed conversation with a group of friends over dinner "
            "about travel, food and the places we would like to visit one day, and one of them mentioned "
            "a lovely trip they had taken around Europe last summer with their family, which made me curious "
            "about one small detail: what is the capital city of Italy?")
    _, e = run(text)
    assert len(text.split()) > 60
    assert e.category in (C.trivial, C.simple)
    assert any("length alone" in r for r in e.reasons)


def test_short_but_hard_is_not_trivial(run):
    _, e = run("Should I stop taking my prescribed medical dosage?")
    assert e.category == C.high_risk and e.needs_verification


def test_math_needs_tool(run):
    _, e = run("If I buy 3 notebooks at 4.50 each and pay with 20, how much change do I get?")
    assert e.needs_tool and e.task_type == TaskType.mathematical_reasoning
    _, e2 = run("Calculate 17 * 23 + 5")
    assert e2.needs_tool


def test_how_many_without_numbers_is_not_math(run):
    _, e = run("How many vacation days do new employees get?")
    assert not e.needs_tool


def test_image_routes_to_image_understanding(run):
    _, e = run("What colour is this?", png_b64())
    assert e.task_type == TaskType.image_understanding and Modality.image in e.modalities
    assert any(f.name == "image" for f in e.features)


def test_high_stakes_word_alone_is_not_high_risk(run):
    _, e = run("What is a medical degree called in the UK?")
    assert e.category != C.high_risk
    assert any("not high_risk" in r for r in e.reasons)


def test_high_risk_example(run):
    _, e = run("An employee on medical leave was fired. Does Acme's policy and the law allow this, "
               "and what should HR do?", probe=FakeProbe())
    assert e.category == C.high_risk and e.needs_retrieval and e.needs_verification


def test_retrieval_probe_drives_retrieval(run):
    _, hi = run("Tell me about the Acme vacation rules", probe=FakeProbe())
    _, lo = run("Tell me about the Roman empire", probe=FakeProbe())
    assert hi.needs_retrieval and hi.retrieval_probe >= 0.35
    assert not lo.needs_retrieval


def test_multi_step_and_code(run):
    _, e = run("Compare REST and GraphQL and explain why one is better for mobile apps.")
    assert any(f.name == "multi_step" for f in e.features) and e.score >= 0.2
    _, c = run("Why does my python script raise a KeyError?")
    assert c.task_type == TaskType.code_tool


def test_score_bounds_and_reasons_readable(run):
    _, e = run("Compare, analyze and explain step by step whether I should invest my loan in "
               "security stocks? And what are the legal risks? And should I sue? " * 3)
    assert 0.0 <= e.score <= 1.0
    assert all(isinstance(r, str) and r for r in e.reasons)


# ------------------------------------------------------------------ 12+ input table (P1 prompt, item 9)

LONG_EASY = ("So yesterday I was having a long and relaxed conversation with a group of friends over dinner "
             "about travel, food and the places we would like to visit one day, and one of them mentioned "
             "a lovely trip they had taken around Europe last summer with their family, which made me curious "
             "about one small detail: what is the capital city of Italy?")

ESTIMATOR_CASES = [
    # (label, text, expected categories, expected task type, retrieval, tool, verification)
    ("greeting", "Hello!", {C.trivial}, TaskType.general_conversation, False, False, False),
    ("thanks", "Thanks a lot for your help", {C.trivial}, TaskType.general_conversation, False, False, False),
    ("simple fact", "What is the capital of Australia?", {C.trivial, C.simple}, TaskType.factual_query, False, False, False),
    ("long but easy", LONG_EASY, {C.trivial, C.simple}, TaskType.factual_query, False, False, False),
    ("short but hard (medical)", "Should I double my insulin dose?", {C.high_risk}, None, False, False, True),
    ("short but hard (legal)", "Can I legally break my lease contract?", {C.high_risk}, None, False, False, True),
    ("arithmetic", "Calculate 17 * 23 + 5", {C.trivial, C.simple}, TaskType.mathematical_reasoning, False, True, False),
    ("word problem", "If 4 pens cost 6 dollars, how much do 10 pens cost?", {C.simple, C.moderate},
     TaskType.mathematical_reasoning, False, True, False),
    ("handbook", "How many vacation days do new employees get under the leave policy?", {C.trivial, C.simple},
     TaskType.document_query, True, False, False),
    ("knowledge", "Why is the sky blue?", {C.trivial, C.simple}, TaskType.knowledge_intensive, False, False, False),
    ("multi-step", "Compare TCP and UDP step by step and explain when to use each?", {C.moderate, C.complex},
     TaskType.complex_multi_step, False, False, None),
    ("code", "Why does my python script raise a KeyError?", {C.simple, C.moderate}, TaskType.code_tool, False, False, False),
    ("ambiguous", "Is it the best one?", {C.trivial, C.simple}, None, False, False, False),
    ("high-stakes word, no advice", "What is a medical degree called in the UK?", {C.trivial, C.simple},
     None, False, False, False),
]


@pytest.mark.parametrize("label,text,cats,task,retr,tool,verify", ESTIMATOR_CASES, ids=[c[0] for c in ESTIMATOR_CASES])
def test_estimator_table(run, label, text, cats, task, retr, tool, verify):
    _, e = run(text)
    assert e.category in cats, (label, e.score, e.reasons)
    if task is not None:
        assert e.task_type == task, (label, e.task_type)
    assert e.needs_retrieval is retr and e.needs_tool is tool
    if verify is not None:
        assert e.needs_verification is verify
    assert e.reasons


def test_table_has_at_least_12_inputs():
    assert len(ESTIMATOR_CASES) >= 12


def test_default_probe_is_a_function_returning_zero(run):
    from neuroroute.analysis.estimator import null_probe
    assert callable(null_probe) and null_probe("anything") == 0.0
    _, e = run("Tell me about the Roman empire")
    assert e.retrieval_probe == 0.0


def test_probe_is_pluggable_as_plain_function(run):
    _, e = run("Tell me about the Roman empire", probe=lambda q: 0.9)
    assert e.needs_retrieval and e.retrieval_probe == 0.9
