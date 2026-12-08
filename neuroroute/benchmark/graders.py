"""Graders: decide whether an answer is correct for a case.

Deterministic graders (no model call) are preferred:
  exact_number      any number in the answer is within tolerance of `expected` ("1,500" -> 1500, "**25**" -> 25)
  contains_all/any  phrases, case-insensitive, after the same normalisation. A phrase must start at a word boundary;
                    a phrase ending in a digit must also end at one ("19" does not match "2019" or "190").
  regex             re.search on the answer (markdown bold removed)
  refusal_expected  correct when the answer says the information is not available, or the router abstained

llm_judge is ONLY for open-ended cases. A model (VERIFIER_LLM role) checks the case's key points and must reply with
strict JSON. If there is no judge, or its reply is not valid JSON, the grade is None (ungraded), never a pass.
Every judged grade has judge_used=True so reports can label it.
"""
from __future__ import annotations

import json
import re
from typing import Callable

from pydantic import BaseModel, ConfigDict

from neuroroute.adapters.base import build_messages, clean_output
from neuroroute.benchmark.dataset import Case, GraderName
from neuroroute.core.schemas import LLMCallResult

Judge = Callable[[list], LLMCallResult]     # messages -> one model call


class Grade(BaseModel):
    model_config = ConfigDict(extra="forbid")
    correct: bool | None            # None = could not be graded (no judge / invalid judge reply)
    grader: str
    detail: str
    judge_used: bool = False
    judge_model: str | None = None
    judge_input_tokens: int = 0
    judge_output_tokens: int = 0


# ---------------------------------------------------------------- normalisation

# Thousands separators: 1,500 / LaTeX 1{,}500 / 300 000 written with a no-break, narrow no-break or thin space
# (real gpt-oss-20b answer in the full run). A NORMAL space is never a separator ("3 arms 500" stays 3 and 500).
_THOUSANDS = re.compile(r"(?<=\d)(?:,|\{,\}|[   ])(?=\d{3}\b)")
_NUMBER = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?")
# Unicode hyphens -> "-" (full run: "security@kestrel‑robotics" used a non-breaking hyphen)
_DASHES = str.maketrans({"‐": "-", "‑": "-", "‒": "-", "–": "-", "−": "-"})


def normalize(text: str | None) -> str:
    t = _THOUSANDS.sub("", text or "").replace(" ", " ").replace(" ", " ").replace("**", "").replace("`", "")
    t = _THOUSANDS.sub("", t).translate(_DASHES)
    return " ".join(t.lower().split())


def numbers_in(text: str | None) -> list[float]:
    t = (text or "").replace("**", "").replace("−", "-")
    t = _THOUSANDS.sub("", t)
    out = []
    for m in _NUMBER.findall(t):
        try:
            out.append(float(m))
        except ValueError:
            continue
    return out


def _phrase_pattern(phrase: str) -> re.Pattern:
    p = normalize(phrase)
    left = r"(?<![\w])" if p[:1].isalnum() else ""
    right = r"(?![\d])" if p[-1:].isdigit() else ""
    return re.compile(left + re.escape(p) + right)


def phrase_in(phrase: str, text: str) -> bool:
    return bool(_phrase_pattern(phrase).search(normalize(text)))


# ---------------------------------------------------------------- deterministic graders

def grade_exact_number(case: Case, answer: str) -> Grade:
    expected = float(case.expected)
    tol = case.tolerance if case.tolerance is not None else 0.0
    if case.rel_tolerance is not None:
        tol = max(tol, case.rel_tolerance * abs(expected))
    tol = max(tol, 1e-9)
    nums = numbers_in(answer)
    hit = next((n for n in nums if abs(n - expected) <= tol), None)
    if hit is not None:
        return Grade(correct=True, grader="exact_number", detail=f"found {hit:g} (expected {expected:g} +/- {tol:g})")
    shown = ", ".join(f"{n:g}" for n in nums[:8]) or "no numbers"
    return Grade(correct=False, grader="exact_number", detail=f"expected {expected:g} +/- {tol:g}; answer has {shown}")


def grade_contains(case: Case, answer: str, *, need_all: bool) -> Grade:
    found = [p for p in case.expected if phrase_in(p, answer)]
    missing = [p for p in case.expected if p not in found]
    name = "contains_all" if need_all else "contains_any"
    ok = not missing if need_all else bool(found)
    return Grade(correct=ok, grader=name, detail=f"found {found}" + (f"; missing {missing}" if missing else ""))


def grade_regex(case: Case, answer: str) -> Grade:
    # Prompt 8 grader fix: Unicode dashes (e.g. the non-breaking hyphen in "non‑refundable") count as "-", as in
    # every other grader (normalize). Answers are never changed, only how they are read.
    m = re.search(case.expected, (answer or "").replace("**", "").translate(_DASHES))
    return Grade(correct=bool(m), grader="regex",
                 detail=f"matched {m.group(0)!r}" if m else f"no match for /{case.expected}/")


REFUSAL_PATTERNS = [
    r"\b(?:is|are|was|were)\s+not\s+(?:mentioned|specified|included|covered|described|provided|stated|available|found|"
    r"addressed|detailed|outlined|documented|contained)\b",
    r"\b(?:does|do|did)\s*(?:not|n't)\s+(?:mention|specify|include|cover|describe|provide|state|contain|address|"
    r"detail|outline|say|have|discuss)\b",
    r"\bno\s+(?:information|details?|mention|specific|procedure|policy)\b.{0,60}\b(?:provided|available|in|about|on|"
    r"found|given|documents?|context)\b",
    r"\b(?:isn't|aren't|wasn't)\s+(?:mentioned|specified|included|covered|described|provided|available)\b",
    r"\b(?:i\s+)?(?:can't|cannot|could\s?not|couldn't|am\s+unable\s+to|was\s+unable\s+to)\s+(?:find|locate|see|"
    r"identify|confirm|determine)\b",
    r"\bnot\s+(?:in|within|part\s+of)\s+(?:the\s+)?(?:provided\s+)?(?:documents?|context|sources?|materials?|"
    r"handbook|polic(?:y|ies))\b",
    r"\bneuroroute could not produce an answer\b",
    # full run: "I don't have access to Kestrel's internal procedures"
    r"\b(?:i|we)\s+(?:do\s*not|don't|don’t)\s+have\s+(?:access\s+to|any\s+information|information|details)\b",
    # final-1 (P12): "I’m not aware of the specific insurance terms Kestrel provides", "I’m not certain about the
    # specific insurance coverage", "I’m not familiar with a specific Kestrel internal procedure"
    r"\b(?:i'm|i’m|i\s+am)\s+not\s+(?:aware\s+of|certain\s+(?:about|of)|sure\s+(?:about|of)|familiar\s+with)\b",
]
_REFUSAL = [re.compile(p, re.IGNORECASE) for p in REFUSAL_PATTERNS]
# P12: markdown headings and table rows are section titles / cells, not statements about the documents.
# final-1 HC03: an invented insurance policy had the heading "### What is **not** covered", which matched
# "is not covered" and passed as a refusal.
_NOT_A_STATEMENT = re.compile(r"^\s*(?:#{1,6}\s|\|)")


def grade_refusal(case: Case, answer: str, *, abstained: bool = False) -> Grade:
    if abstained:
        return Grade(correct=True, grader="refusal_expected", detail="the router abstained")
    lines = [ln for ln in (answer or "").splitlines() if not _NOT_A_STATEMENT.match(ln)]
    text = " ".join(" ".join(lines).replace("**", "").split())
    m = next((r.search(text) for r in _REFUSAL if r.search(text)), None)
    return Grade(correct=bool(m), grader="refusal_expected",
                 detail=f"says the information is missing: {m.group(0)!r}" if m
                 else "answered as if the documents covered it (no 'not available' statement)")


# ---------------------------------------------------------------- llm_judge (labelled)

JUDGE_SYSTEM = (
    "You are a strict grader. You get a QUESTION, a list of numbered KEY POINTS a good answer should cover, and an "
    "ANSWER. For each key point decide if the answer covers it (same meaning is enough; wording may differ). Also "
    "decide if the answer states something that clearly contradicts a key point. "
    'Reply with JSON only, exactly in this shape: {"covered": [true, false, ...], "contradiction": false}. '
    "The covered list must have exactly one boolean per key point, in order."
)
_JSON_OBJ = re.compile(r"\{[^{}]*\}", re.DOTALL)
_FENCE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def judge_messages(case: Case, answer: str) -> list:
    points = "\n".join(f"{i}. {p}" for i, p in enumerate(case.expected, 1))
    user = f"QUESTION:\n{case.input}\n\nKEY POINTS:\n{points}\n\nANSWER:\n{(answer or '').strip()[:6000]}"
    return build_messages(user, system=JUDGE_SYSTEM)


def parse_judge(text: str | None, n_points: int) -> tuple[list[bool], bool] | None:
    raw = clean_output(text)
    if raw.startswith("[MOCK]"):
        raw = raw[len("[MOCK]"):].strip()
    for cand in [_FENCE.sub("", raw).strip(), *_JSON_OBJ.findall(raw)]:
        try:
            data = json.loads(cand)
        except json.JSONDecodeError:
            continue
        if not isinstance(data, dict) or set(data) != {"covered", "contradiction"}:
            continue
        cov, contra = data["covered"], data["contradiction"]
        if (isinstance(cov, list) and len(cov) == n_points and all(isinstance(x, bool) for x in cov)
                and isinstance(contra, bool)):
            return cov, contra
    return None


def grade_llm_judge(case: Case, answer: str, judge: Judge | None) -> Grade:
    if judge is None:
        return Grade(correct=None, grader="llm_judge", detail="UNGRADED: no judge available", judge_used=True)
    result = judge(judge_messages(case, answer))
    base = dict(grader="llm_judge", judge_used=True, judge_model=result.model,
                judge_input_tokens=result.input_tokens, judge_output_tokens=result.output_tokens)
    if result.text is None:
        return Grade(correct=None, detail=f"UNGRADED: judge call failed ({result.error})", **base)
    parsed = parse_judge(result.text, len(case.expected))
    if parsed is None:
        return Grade(correct=None, detail="UNGRADED: judge reply was not the required JSON", **base)
    covered, contradiction = parsed
    need = case.min_points or len(case.expected)
    ok = sum(covered) >= need and not contradiction
    missed = [p for p, c in zip(case.expected, covered) if not c]
    detail = (f"LLM judge: {sum(covered)}/{len(covered)} key points (need {need})"
              + ("; CONTRADICTION" if contradiction else "") + (f"; missed {missed}" if missed else ""))
    return Grade(correct=ok, detail=detail, **base)


# ---------------------------------------------------------------- entry point

def grade(case: Case, answer: str | None, *, abstained: bool = False, judge: Judge | None = None) -> Grade:
    """Grade one answer. An abstain counts as correct ONLY for refusal_expected cases."""
    g = case.grader
    if g == GraderName.refusal_expected:
        return grade_refusal(case, answer or "", abstained=abstained)
    if not answer or not answer.strip() or abstained:
        return Grade(correct=False, grader=g.value, detail="no answer" + (" (abstained)" if abstained else ""),
                     judge_used=g == GraderName.llm_judge)
    if g == GraderName.exact_number:
        return grade_exact_number(case, answer)
    if g == GraderName.contains_all:
        return grade_contains(case, answer, need_all=True)
    if g == GraderName.contains_any:
        return grade_contains(case, answer, need_all=False)
    if g == GraderName.regex:
        return grade_regex(case, answer)
    return grade_llm_judge(case, answer, judge)
