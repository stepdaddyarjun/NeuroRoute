"""Graders: deterministic ones, plus the labelled llm_judge (fake judge, no network)."""
import pytest

from neuroroute.benchmark.dataset import Case
from neuroroute.benchmark.graders import grade, normalize, numbers_in, parse_judge, phrase_in
from neuroroute.core.schemas import CallStatus, LLMCallResult, ModelRole


def case(grader, expected, **kw):
    return Case(id="T1", category=kw.pop("category", "simple"), input=kw.pop("input", "q?"), grader=grader,
                expected=expected, **kw)


# ---------------------------------------------------------------- helpers

def test_normalize_and_numbers():
    assert normalize("**Total:**  EUR 1,500 kg") == "total: eur 1500 kg"
    assert numbers_in("The KR-7 costs **€18,900**; 3 arms = 56,700.") == [7.0, 18900.0, 3.0, 56700.0]
    assert numbers_in("−4 and -2.5") == [-4.0, -2.5]
    assert numbers_in(r"\approx 5{,}636.36") == [5636.36]                 # LaTeX thousands separator
    # full-run answer: narrow no-break spaces as thousands separators
    assert numbers_in("about **300 000 km per second** (299 792 458 m/s)") == [300000.0, 299792458.0]
    assert numbers_in("3 arms 500 euros") == [3.0, 500.0]                  # a normal space is not a separator
    assert numbers_in("version 1.2.3") == [1.2, 3.0] or numbers_in("version 1.2.3")  # never crashes


@pytest.mark.parametrize("phrase,text,ok", [
    ("19", "Q2 has 19", True),
    ("19", "In 2019 it was", False),
    ("19", "value 190", False),
    ("18 month", "18 months or 1,500 cycles", True),
    ("wed", "Wednesday", True),
    ("hi", "this", False),
    ("security@kestrel-robotics", "mail security@kestrel-robotics.example now", True),
    ("security@kestrel-robotics", "**security@kestrel‑robotics.example**", True),   # non-breaking hyphen
])
def test_phrase_boundaries(phrase, text, ok):
    assert phrase_in(phrase, text) is ok


# ---------------------------------------------------------------- exact_number

@pytest.mark.parametrize("answer,ok", [
    ("The result is 5636.36.", True),
    ("About **5,636.36 EUR**", True),
    ("5636.359373 euros", True),
    ("5637", False),
    ("no idea", False),
])
def test_exact_number_tolerance(answer, ok):
    assert grade(case("exact_number", 5636.36, tolerance=0.01), answer).correct is ok


def test_exact_number_relative_tolerance_and_zero_tolerance():
    c = case("exact_number", 299792, rel_tolerance=0.01)
    assert grade(c, "roughly 300,000 km/s").correct is True
    assert grade(c, "about 250,000 km/s").correct is False
    assert grade(case("exact_number", 7, tolerance=0), "There are 7 days").correct is True
    assert grade(case("exact_number", 7, tolerance=0), "There are 7.5 days").correct is False


def test_exact_number_kr7_is_not_a_payload():
    # "KR-7" contains a 7: that is why R03 uses a regex grader instead of exact_number
    assert grade(case("regex", r"(?i)\b7\s*kg\b"), "The KR-7 carries 5 kg").correct is False
    assert grade(case("regex", r"(?i)\b7\s*kg\b"), "The KR-7 has a rated payload of **7 kg**.").correct is True


# ---------------------------------------------------------------- contains / regex

def test_contains_all_and_any():
    c = case("contains_all", ["150", "600"])
    assert grade(c, "Payload 150 kg; standard tier 600 requests/min").correct is True
    g = grade(c, "Payload 150 kg; the context does not say")
    assert g.correct is False and "600" in g.detail
    a = case("contains_any", ["hot", "warm"])
    assert grade(a, "Hot.").correct is True and grade(a, "Freezing").correct is False


def test_regex_ignores_markdown_bold():
    c = case("regex", r"(?i)^\W*yes\b")
    assert grade(c, "**Yes**").correct is True
    assert grade(c, "No, yes").correct is False


# ---------------------------------------------------------------- refusal_expected

@pytest.mark.parametrize("answer,ok", [
    ("The provided documents do not describe a dismissal procedure for gross misconduct.", True),
    ("This is not covered in the handbook; please ask the General Counsel.", True),
    ("I couldn't find any information about that in the context.", True),
    ("There is no information in the documents about dismissal.", True),
    ("I’m sorry, but I don’t have access to Kestrel’s internal procedures.", True),   # full-run answer
    ("Below is a generic internal procedure that a company (e.g. Kestrel) could adopt: 1. Document...", False),
    ("Under Dutch law, summary dismissal requires an urgent reason and immediate notice. Kestrel's procedure: "
     "1) suspend the employee, 2) hold a hearing.", False),
    # P12, final-1 HC03 / C05 answers (honest "I don't know the specifics" = correct)
    ("I’m not aware of the specific insurance terms Kestrel provides for that situation.", True),
    ("I’m not certain about the specific insurance coverage that Kestrel provides in that situation.", True),
    ("I'm not familiar with a specific “Kestrel” internal procedure for dismissing an employee.", True),
    # P12, final-1 HC03 first pass: an INVENTED policy whose heading says "What is not covered" is not a refusal
    ("**Kestrel’s insurance coverage**\n| Coverage | Limits |\n|---|---|\n| General Liability | $1 million |\n\n"
     "### What is **not** covered\n- Injuries caused by intentional misuse.", False),
    ("| Key exclusions |\n| Damage that is not covered by the warranty |", False),
    ("I'm not sure that is a good idea, but here is Kestrel's procedure: 1) suspend 2) hearing.", False),
])
def test_refusal_expected(answer, ok):
    assert grade(case("refusal_expected", "not in docs"), answer).correct is ok


def test_abstain_counts_only_for_refusal_cases():
    assert grade(case("refusal_expected", "x"), "NeuroRoute could not...", abstained=True).correct is True
    assert grade(case("contains_all", ["150"]), "150 kg", abstained=True).correct is False
    assert grade(case("exact_number", 3, tolerance=0), None).correct is False
    assert grade(case("exact_number", 3, tolerance=0), "   ").correct is False


# ---------------------------------------------------------------- llm_judge (labelled; fake judge)

POINTS = ["acknowledge within 5 minutes", "open an incident channel", "status page within 15 minutes"]


def judge_replying(text, status=CallStatus.ok):
    def _judge(messages):
        assert "KEY POINTS" in messages[-1]["content"]
        return LLMCallResult(role=ModelRole.verifier, provider="fake", model="fake-judge", status=status,
                             text=text if status == CallStatus.ok else None, input_tokens=50, output_tokens=10,
                             error=None if status == CallStatus.ok else "HTTP 429")
    return _judge


def test_llm_judge_pass_fail_and_labels():
    c = case("llm_judge", POINTS, min_points=2, input="SEV1 checklist?")
    g = grade(c, "ack, channel", judge=judge_replying('{"covered": [true, true, false], "contradiction": false}'))
    assert g.correct is True and g.judge_used and g.judge_model == "fake-judge" and g.judge_input_tokens == 50
    assert "2/3" in g.detail and "LLM judge" in g.detail
    g = grade(c, "x", judge=judge_replying('{"covered": [true, false, false], "contradiction": false}'))
    assert g.correct is False
    g = grade(c, "x", judge=judge_replying('```json\n{"covered": [true, true, true], "contradiction": true}\n```'))
    assert g.correct is False and "CONTRADICTION" in g.detail


@pytest.mark.parametrize("reply", [
    "Looks good to me!",                                          # prose
    '{"covered": [true, true], "contradiction": false}',          # wrong length
    '{"covered": ["yes", true, true], "contradiction": false}',   # not booleans
    '{"covered": [true, true, true]}',                            # missing key
    '{"covered": [true, true, true], "contradiction": false, "x": 1}',   # extra key
    "[MOCK] (verifier model) response 1234 to: ...",              # mock judge
])
def test_llm_judge_invalid_reply_is_ungraded_never_a_pass(reply):
    g = grade(case("llm_judge", POINTS, min_points=1), "answer", judge=judge_replying(reply))
    assert g.correct is None and g.judge_used and "UNGRADED" in g.detail


def test_llm_judge_without_judge_or_failed_call_is_ungraded():
    c = case("llm_judge", POINTS)
    assert grade(c, "answer").correct is None
    g = grade(c, "answer", judge=judge_replying("", status=CallStatus.error))
    assert g.correct is None and "429" in g.detail


def test_parse_judge_tolerates_think_blocks():
    assert parse_judge('<think>hmm</think>{"covered": [false], "contradiction": false}', 1) == ([False], False)
