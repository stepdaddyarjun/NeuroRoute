"""Evidence about ONE answer (Final Prompt 6): the inputs of the learned confidence.

The same functions run offline (on the stored answers of results/matrix-*) and live (on a fresh answer), so the
model never sees one kind of feature in training and another in use. Nothing here calls a model.

Evidence, in plain words:
- truncated        the answer was cut off by the output-token limit (finish_reason "length")
- effort_retry     the adapter had to ask again at a lower reasoning effort (empty answer after reasoning)
- refusal          "I can't help with that" or a hedge such as "I don't know" / "the context does not contain"
- empty_or_short   no answer, or fewer than 4 words when the question did not ask for a fixed answer line
- format_ok        the question asked for "Answer: X" / "Answer: <number>" and the answer has a valid one
- overlap          share of the question's key words found in the answer (as in the v1 heuristic)
- retr_support     share of the answer's key words found in the retrieved passages (only when retrieval was used)
- calc_agree       the answer's own arithmetic ("12 x 3 = 36") re-checked with the safe calculator
- verifier         the verifier's verdict on this answer (supported / unsure / unsupported / missing)
- consistent       a second small answer (temperature 0.7) agrees with this one (only in the evaluation)
- logit_p          the learned router's pre-answer estimate p_t for this tier (as a logit)

A missing piece of evidence is never guessed: its value is 0 and a "<name>_missing" indicator is 1.
"""
from __future__ import annotations

import math
import re

from neuroroute.benchmark.graders import numbers_in
from neuroroute.components.calculator import CalculatorError, safe_eval
from neuroroute.components.retrieval import _NUMBER, tokenize
from neuroroute.matrix.graders import extract_letter, extract_number, is_refusal

MOCK_PREFIX = "[MOCK]"
TIERS = ("small", "medium", "strong")

# The fixed column list (written down before training; changing it needs a retrain).
FEATURES: tuple[str, ...] = (
    "bias", "tier_medium", "tier_strong", "logit_p",
    "truncated", "effort_retry", "effort_retry_missing", "refusal", "empty_or_short",
    "format_ok", "format_missing", "overlap", "overlap_missing", "retr_support", "retr_missing",
    "calc_agree", "calc_missing",
    "verifier_supported", "verifier_unsupported", "verifier_missing",
    "consistent", "consistency_missing")
VERIFIER_COLUMNS = ("verifier_supported", "verifier_unsupported", "verifier_missing")
CONSISTENCY_COLUMNS = ("consistent", "consistency_missing")
PRIOR_COLUMNS = ("logit_p",)
# Variants = which columns a model may use. "live" = what the running system has (no verifier outside high_risk,
# never a second sample); it is the one the policy uses. The others are the evaluation's ablations.
VARIANT_DROP: dict[str, tuple[str, ...]] = {
    "full": (),
    "no_verifier": VERIFIER_COLUMNS,
    "no_consistency": CONSISTENCY_COLUMNS,
    "no_prior": PRIOR_COLUMNS,
    "live": VERIFIER_COLUMNS + CONSISTENCY_COLUMNS,
}
# Feature groups for the plain-words explanation (a group is switched to its training mean as a whole).
GROUPS: dict[str, tuple[str, ...]] = {
    "tier": ("tier_medium", "tier_strong"), "prior": ("logit_p",), "truncated": ("truncated",),
    "effort_retry": ("effort_retry", "effort_retry_missing"), "refusal": ("refusal",),
    "empty_or_short": ("empty_or_short",), "format": ("format_ok", "format_missing"),
    "overlap": ("overlap", "overlap_missing"), "retrieval": ("retr_support", "retr_missing"),
    "calculator": ("calc_agree", "calc_missing"), "verifier": VERIFIER_COLUMNS, "consistency": CONSISTENCY_COLUMNS}

P_CLIP = (0.02, 0.98)
SHORT_WORDS = 4
JACCARD_AGREE = 0.4
OVERLAP_MIN_TERMS = 3
OVERLAP_FULL = 0.5

_ASK_LETTER = re.compile(r"answer:\s*x\b", re.IGNORECASE)
_ASK_NUMBER = re.compile(r"answer:\s*<number>", re.IGNORECASE)
_OPTION_LINE = re.compile(r"^\s*([A-J])\.\s+\S", re.MULTILINE)


# ---------------------------------------------------------------- what the question asks for

def answer_kind(question: str) -> str:
    """letter | number | free, read from the question's own instruction (no answer key is used)."""
    if _ASK_LETTER.search(question or "") and option_count(question) >= 2:
        return "letter"
    if _ASK_NUMBER.search(question or ""):
        return "number"
    return "free"


def option_count(question: str) -> int:
    return len(set(_OPTION_LINE.findall(question or "")))


def strip_mock(answer: str | None) -> str:
    a = (answer or "").strip()
    return a.removeprefix(MOCK_PREFIX).strip() if a.startswith(MOCK_PREFIX) else a


def format_ok(question: str, answer: str | None) -> float | None:
    """1/0 when the question asks for an 'Answer:' line; None (does not apply) otherwise."""
    kind = answer_kind(question)
    a = strip_mock(answer)
    if kind == "letter":
        return 1.0 if extract_letter(a, option_count(question)) is not None else 0.0
    if kind == "number":
        return 1.0 if re.search(r"answer", a, re.IGNORECASE) and extract_number(a) is not None else 0.0
    return None


# ---------------------------------------------------------------- answer checks

def refusal(answer: str | None, hedge_phrases: list[str]) -> bool:
    a = strip_mock(answer)
    low = a.lower()
    return is_refusal(a) or any(p in low for p in hedge_phrases)


def empty_or_short(question: str, answer: str | None) -> bool:
    a = strip_mock(answer)
    if not a:
        return True
    return answer_kind(question) == "free" and len(a.split()) < SHORT_WORDS


def overlap(question: str, answer: str | None) -> float | None:
    """Share of the question's key words (numbers left out) in the answer, scaled like the v1 heuristic."""
    terms = [t for t in dict.fromkeys(tokenize(question or "")) if not _NUMBER.fullmatch(t)]
    if len(terms) < OVERLAP_MIN_TERMS:
        return None
    have = set(tokenize(strip_mock(answer)))
    return min(1.0, (sum(1 for t in terms if t in have) / len(terms)) / OVERLAP_FULL)


def retrieval_support(answer: str | None, context: str | None) -> float | None:
    """Share of the answer's key words found in the retrieved passages. None = no (relevant) context."""
    if not context:
        return None
    words = set(tokenize(strip_mock(answer)))
    if not words:
        return 0.0
    ctx = set(tokenize(context))
    return sum(1 for w in words if w in ctx) / len(words)


_EQUATION = re.compile(r"((?:[\d.,]+|[()])(?:\s*(?:[-+*/×÷x^]|\\times|\\div)?\s*(?:[\d.,]+|[()]))*)\s*=\s*\$?\s*(-?[\d,]*\.?\d+)")


def _clean_expr(expr: str) -> str:
    e = expr.replace("\\times", "*").replace("\\div", "/").replace("×", "*").replace("÷", "/")
    e = re.sub(r"(?<=\d)\s*x\s*(?=\d)", "*", e)
    return re.sub(r"(?<=\d),(?=\d{3}\b)", "", e)


def calc_agreement(answer: str | None) -> float | None:
    """The answer's own arithmetic, re-checked: share of 'a op b = c' statements that the safe calculator confirms
    (1% or 0.01 tolerance, so normal rounding passes). None = the answer shows no arithmetic to check."""
    text = strip_mock(answer).replace("**", "").replace("$", "")
    checked = ok = 0
    for m in _EQUATION.finditer(text):
        lhs = _clean_expr(m.group(1)).strip()
        if not re.search(r"\d\s*[-+*/^]\s*[\d(]|\)\s*[-+*/^]", lhs):
            continue                      # "x = 5" or a lone number: nothing to compute
        try:
            value = float(safe_eval(lhs))
            rhs = float(m.group(2).replace(",", ""))
        except (CalculatorError, ValueError, ZeroDivisionError, OverflowError, TypeError):
            continue
        checked += 1
        if abs(value - rhs) <= max(0.01, 0.01 * abs(rhs)):
            ok += 1
    return None if checked == 0 else ok / checked


def answers_agree(question: str, a: str | None, b: str | None) -> bool:
    """Do two answers to the same question say the same thing? letter: same option; number: same final number;
    free text: word-set Jaccard >= 0.4 and the same numbers (if any)."""
    a, b = strip_mock(a), strip_mock(b)
    if not a or not b:
        return False
    kind = answer_kind(question)
    if kind == "letter":
        n = option_count(question)
        la, lb = extract_letter(a, n), extract_letter(b, n)
        return la is not None and la == lb
    if kind == "number":
        na, nb = extract_number(a), extract_number(b)
        return na is not None and nb is not None and abs(na - nb) <= 1e-6 * max(1.0, abs(na))
    ta, tb = set(tokenize(a)), set(tokenize(b))
    jac = len(ta & tb) / len(ta | tb) if ta | tb else 0.0
    nums_a, nums_b = set(numbers_in(a)), set(numbers_in(b))
    same_numbers = not (nums_a or nums_b) or bool(nums_a & nums_b)
    return jac >= JACCARD_AGREE and same_numbers


# ---------------------------------------------------------------- the feature dict

def logit(p: float) -> float:
    p = min(P_CLIP[1], max(P_CLIP[0], float(p)))
    return math.log(p / (1 - p))


def features(*, question: str, answer: str | None, tier: str, p_t: float, truncated: bool,
             effort_retry: bool | None, context: str | None, verifier: str | None, consistent: bool | None,
             hedge_phrases: list[str]) -> dict[str, float]:
    """All columns of FEATURES. verifier: supported | unsure | unsupported | None (missing).
    effort_retry / consistent: None = unknown (missing indicator)."""
    if tier not in TIERS:
        raise ValueError(f"unknown tier {tier!r}")
    fmt = format_ok(question, answer)
    ov = overlap(question, answer)
    rs = retrieval_support(answer, context)
    ca = calc_agreement(answer)
    f = {
        "bias": 1.0, "tier_medium": float(tier == "medium"), "tier_strong": float(tier == "strong"),
        "logit_p": logit(p_t),
        "truncated": float(bool(truncated)),
        "effort_retry": float(bool(effort_retry)), "effort_retry_missing": float(effort_retry is None),
        "refusal": float(refusal(answer, hedge_phrases)),
        "empty_or_short": float(empty_or_short(question, answer)),
        "format_ok": fmt or 0.0, "format_missing": float(fmt is None),
        "overlap": ov or 0.0, "overlap_missing": float(ov is None),
        "retr_support": rs or 0.0, "retr_missing": float(rs is None),
        "calc_agree": ca or 0.0, "calc_missing": float(ca is None),
        "verifier_supported": float(verifier == "supported"),
        "verifier_unsupported": float(verifier == "unsupported"),
        "verifier_missing": float(verifier is None),
        "consistent": float(bool(consistent)), "consistency_missing": float(consistent is None),
    }
    assert tuple(f) == FEATURES
    return f


def columns(variant: str) -> tuple[str, ...]:
    if variant not in VARIANT_DROP:
        raise ValueError(f"unknown variant {variant!r}; choose one of {tuple(VARIANT_DROP)}")
    drop = set(VARIANT_DROP[variant])
    return tuple(c for c in FEATURES if c not in drop)


def describe(group: str, f: dict[str, float]) -> str:
    """The plain-words name of a feature group's value, for the explanation ("verifier agreed")."""
    if group == "tier":
        return "answered by the " + ("strong" if f["tier_strong"] else "medium" if f["tier_medium"] else "small") \
            + " model"
    if group == "prior":
        p = 1 / (1 + math.exp(-f["logit_p"]))
        return f"router expected this tier to be right ({p:.2f})"
    if group == "truncated":
        return "answer was cut off" if f["truncated"] else "answer complete (not cut off)"
    if group == "effort_retry":
        return ("effort retry unknown" if f["effort_retry_missing"] else
                "model had to retry at lower effort" if f["effort_retry"] else "no effort retry")
    if group == "refusal":
        return "answer refuses or hedges" if f["refusal"] else "no refusal or hedging"
    if group == "empty_or_short":
        return "answer empty or very short" if f["empty_or_short"] else "answer has substance"
    if group == "format":
        return ("no fixed answer format asked" if f["format_missing"] else
                "requested 'Answer:' line present" if f["format_ok"] else "requested 'Answer:' line missing")
    if group == "overlap":
        return "question too short to compare" if f["overlap_missing"] else \
            f"answer covers {f['overlap']:.0%} of the question's key words"
    if group == "retrieval":
        return "no documents used" if f["retr_missing"] else \
            f"{f['retr_support']:.0%} of the answer's words are in the documents"
    if group == "calculator":
        return "no arithmetic to check" if f["calc_missing"] else \
            ("calculator confirms the answer's arithmetic" if f["calc_agree"] >= 1 else
             "calculator disagrees with some of the answer's arithmetic")
    if group == "verifier":
        return ("no verifier verdict" if f["verifier_missing"] else "verifier agreed" if f["verifier_supported"]
                else "verifier disagreed" if f["verifier_unsupported"] else "verifier unsure")
    if group == "consistency":
        return ("no second sample" if f["consistency_missing"] else
                "a second answer agreed" if f["consistent"] else "a second answer disagreed")
    raise ValueError(group)
