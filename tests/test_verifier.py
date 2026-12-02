"""Verifier: strict JSON {"verdict", "issues"}; anything else = signal MISSING (never a pass)."""
import pytest

from neuroroute.core.schemas import VerifierVerdict as V
from neuroroute.evaluation.verifier import NO_EVIDENCE, parse_verdict, verifier_messages


@pytest.mark.parametrize("text,verdict,issues", [
    ('{"verdict": "supported", "issues": []}', V.supported, []),
    ('{"verdict": "unsupported", "issues": ["claims 30 days, docs say 25"]}', V.unsupported,
     ["claims 30 days, docs say 25"]),
    ('{"verdict": "UNSURE", "issues": ["legal part not covered"]}', V.unsure, ["legal part not covered"]),
    ('```json\n{"verdict": "supported", "issues": []}\n```', V.supported, []),                 # code fence
    ('<think>let me check</think>{"verdict": "supported", "issues": []}', V.supported, []),   # reasoning block
    ('[MOCK] {"verdict": "unsure", "issues": ["mock"]}', V.unsure, ["mock"]),                 # mock prefix
    ('Here you go: {"verdict": "unsupported", "issues": ["x"]} hope it helps', V.unsupported, ["x"]),
    ('{"verdict": "supported", "issues": [], "reason": "extra keys are ignored"}', V.supported, []),
])
def test_valid_verdicts(text, verdict, issues):
    r = parse_verdict(text)
    assert r.verdict == verdict and r.issues == issues and r.parse_error is None


@pytest.mark.parametrize("text", [
    None, "", "   ",
    "The answer looks correct to me.",                              # prose, no JSON
    '{"verdict": "supported"',                                      # broken JSON
    '{"verdict": "pass", "issues": []}',                            # unknown verdict word
    '{"verdict": "supported"}',                                     # issues missing
    '{"issues": []}',                                               # verdict missing
    '{"verdict": "supported", "issues": "none"}',                   # issues not a list
    '{"verdict": "supported", "issues": [1, 2]}',                   # issues not strings
    '{"verdict": true, "issues": []}',                              # verdict not a string
    '["supported"]',                                                # not an object
])
def test_invalid_replies_mean_signal_missing(text):
    r = parse_verdict(text)
    assert r.verdict is None and r.parse_error            # missing, never "supported"


def test_verifier_messages_contain_question_answer_evidence():
    msgs = verifier_messages("How many days?", "25 days.", "[02_leave:0] 25 paid vacation days")
    assert msgs[0]["role"] == "system" and '"verdict"' in msgs[0]["content"]
    user = msgs[1]["content"]
    assert "QUESTION:\nHow many days?" in user and "ANSWER:\n25 days." in user and "25 paid vacation" in user
    assert NO_EVIDENCE in verifier_messages("q", "a", None)[1]["content"]
    assert len(verifier_messages("q", "a", "x" * 10000)[1]["content"]) < 4200   # evidence is capped
