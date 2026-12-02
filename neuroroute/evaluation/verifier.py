"""Verifier (decision 10/11 input): VERIFIER_LLM checks an answer against the evidence.

The verifier gets the question, the answer and the evidence (retrieved context or the calculator result)
and must reply with strict JSON:  {"verdict": "supported|unsupported|unsure", "issues": ["..."]}

Parsing is DEFENSIVE: anything that is not exactly that shape (no JSON, wrong verdict word, issues not a
list of strings) means the verifier signal is MISSING. A missing verdict is never treated as a pass.
"""
from __future__ import annotations

import json
import re

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.adapters.base import Message, build_messages, clean_output
from neuroroute.core.schemas import VerifierVerdict

VERIFY_SYSTEM = (
    "You are a strict, independent fact-checker. Check whether the ANSWER to the QUESTION is supported by the "
    "EVIDENCE. If there is no evidence, check it against well-established general knowledge. "
    'Reply with JSON only, exactly in this shape: {"verdict": "supported", "issues": []}. '
    'verdict is one of: "supported" (every important claim is backed), "unsupported" (an important claim '
    'contradicts the evidence or is invented), "unsure" (the evidence does not cover the important claims). '
    "issues is a list of short strings, one per problem (empty when supported)."
)

NO_EVIDENCE = "(no documents or tool result: judge against well-established general knowledge)"
MAX_EVIDENCE_CHARS = 4000

_JSON_OBJ = re.compile(r"\{.*?\}", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


class VerifierResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    verdict: VerifierVerdict | None = None          # None = signal missing
    issues: list[str] = Field(default_factory=list)
    parse_error: str | None = None


def verifier_messages(question: str, answer: str, evidence: str | None) -> list[Message]:
    ev = (evidence or "").strip() or NO_EVIDENCE
    if len(ev) > MAX_EVIDENCE_CHARS:
        ev = ev[:MAX_EVIDENCE_CHARS] + " …"
    user = f"QUESTION:\n{question.strip() or '(no text)'}\n\nANSWER:\n{answer.strip()}\n\nEVIDENCE:\n{ev}"
    return build_messages(user, system=VERIFY_SYSTEM)


def _validate(data: object) -> VerifierResult | None:
    if not isinstance(data, dict) or "verdict" not in data or "issues" not in data:
        return None
    verdict = data["verdict"]
    issues = data["issues"]
    if not isinstance(verdict, str) or verdict.strip().lower() not in VerifierVerdict.__members__:
        return None
    if not isinstance(issues, list) or not all(isinstance(i, str) for i in issues):
        return None
    return VerifierResult(verdict=VerifierVerdict(verdict.strip().lower()),
                          issues=[i.strip()[:300] for i in issues if i.strip()][:10])


def parse_verdict(text: str | None) -> VerifierResult:
    """Strict JSON {"verdict", "issues"}; tolerates <think> blocks, code fences and a "[MOCK]" prefix around it.
    Anything else -> VerifierResult(verdict=None, parse_error=...)."""
    raw = clean_output(text)
    if not raw:
        return VerifierResult(parse_error="verifier returned no text")
    candidates = [_FENCE.sub("", raw).strip(), *_JSON_OBJ.findall(raw)]
    saw_json = False
    for candidate in candidates:
        try:
            data = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        saw_json = True
        result = _validate(data)
        if result is not None:
            return result
    if saw_json:
        return VerifierResult(parse_error='JSON did not match {"verdict": supported|unsupported|unsure, '
                                          '"issues": [strings]}')
    return VerifierResult(parse_error="verifier reply was not valid JSON")
