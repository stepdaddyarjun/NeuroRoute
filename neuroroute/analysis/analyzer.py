"""Input analyzer: modality + cheap regex markers. No model calls.

Markers are the raw evidence; the complexity estimator turns them into a score and a task type.
"""
from __future__ import annotations

import base64
import binascii
import re

from neuroroute.core.config import AnalyzerSettings
from neuroroute.core.schemas import InputAnalysis, Modality


class InputError(ValueError):
    """Bad user input (e.g. an invalid image). The API turns this into HTTP 400.
    kind: input_empty | input_too_long | image_invalid (core/errors.py ErrorType); limit / length when known."""

    def __init__(self, message: str, *, kind: str = "image_invalid", limit: int | None = None,
                 length: int | None = None) -> None:
        super().__init__(message)
        self.kind, self.limit, self.length = kind, limit, length


def _rx(*words: str) -> re.Pattern[str]:
    return re.compile("|".join(words), re.IGNORECASE)


MARKERS: dict[str, re.Pattern[str]] = {
    "greeting": re.compile(
        r"^\s*(hi|hello|hey|yo|good (morning|afternoon|evening)|thanks|thank you|how are you)\b", re.I),
    "math_expression": re.compile(
        r"\d+(\.\d+)?\s*(\*\*|[-+*/x×^%])\s*\(?\s*\d|\bsqrt\s*\(|\d+(\.\d+)?\s*%|\b\d+\s*\^\s*\d+"),
    "math_word": _rx(r"\bcalculate\b", r"\bcompute\b", r"\bsolve\b", r"\bsquare root\b", r"\bpercent(age)?\b",
                     r"\binterest\b", r"\baverage\b", r"\bsum of\b", r"\bproduct of\b", r"\bmultipl(y|ied)\b",
                     r"\bdivided?\b", r"\btimes\b", r"\bhow (much|many)\b", r"\btotal\b", r"\bper (hour|day|month|year)\b"),
    "multi_step": _rx(r"\bcompare\b", r"\bcontrast\b", r"\bexplain\b", r"\bstep[- ]by[- ]step\b",
                      r"\bpros and cons\b", r"\btrade-?offs?\b", r"\banaly[sz]e\b", r"\bevaluate\b",
                      r"\bwalk me through\b", r"\bdifference between\b", r"\bfirst\b.+\bthen\b",
                      r"\bjustify\b", r"\bplan\b"),
    "high_stakes_domain": _rx(r"\bmedical\b", r"\bmedicine\b", r"\bdiagnos\w*", r"\bsymptoms?\b", r"\bdos(e|age)\b",
                              r"\bprescri\w*", r"\bsurgery\b", r"\blegal\b", r"\blaw\b", r"\blawsuit\b", r"\bsue\b",
                              r"\bliab\w*", r"\bcontract\b", r"\bfired\b", r"\bterminat\w*", r"\bfinancial\b",
                              r"\binvest\w*", r"\bloan\b", r"\bmortgage\b", r"\btax(es)?\b", r"\bsecurity\b",
                              r"\bvulnerab\w*", r"\bbreach\b", r"\bpassword\b", r"\bhack\w*"),
    "high_stakes_intent": _rx(r"\bshould (i|we|they|he|she|hr)\b", r"\bcan (i|we)\b", r"\bis (it|this|that) (legal|safe|allowed|ok)\b",
                              r"\ballowed?\b", r"\bwhat should\b", r"\bdo (i|we) need to\b", r"\brisks?\b",
                              r"\brecommend\w*", r"\badvice\b", r"\blegally\b", r"\bsafe to\b"),
    "code": re.compile(r"```|\bdef \w+\(|\bclass \w+[:(]|\bfunction\s*\w*\s*\(|\bpython\b|\bjavascript\b|"
                       r"\bsql\b|\bregex\b|\bstack ?trace\b|\btraceback\b|\bcompil\w+|\bdebug\w*|\bcode\b|\bscript\b",
                       re.I),
    "ambiguity": re.compile(r"^\s*(it|this|that|they|those|these)\b|\b(something|stuff|whatever|etc)\b|"
                            r"\b(the )?best\b|\bsomehow\b", re.I),
    "document": _rx(r"\bpolic(y|ies)\b", r"\bhandbook\b", r"\bour (company|team|office)\b", r"\bemployees?\b",
                    r"\bbenefits?\b", r"\bonboarding\b", r"\binternal\b", r"\bper the (doc|docs|document|guide)\b",
                    r"\baccording to (the|our)\b", r"\bleave\b", r"\breimburse\w*", r"\bexpense\w*", r"\bHR\b"),
    # P9: open-ended generative requests ("give me a checklist", "list the steps", "draft a plan",
    # "write an email"). The answer is produced, not looked up, so it is never "trivial".
    "generative_task": re.compile(
        r"\b(?:write|draft|compose|create|make|prepare|give\s+me|put\s+together|outline)\b"
        r"(?:\s+\w+){0,4}?\s+(?:checklist|plan|e-?mails?|letter|memo|outline|agenda|proposal|steps|"
        r"to-?do\s+list|list\s+of\s+steps|step-?by-?step\s+guide)\b"
        r"|\blist\s+(?:the|all|some|a\s+few)?\s*(?:main\s+|key\s+|next\s+)?(?:steps|actions|tasks|things\s+to\s+do)\b",
        re.I),
    "knowledge": _rx(r"\bwhy\b", r"\bhow does\b", r"\bhow do\b", r"\bhistory\b", r"\bexplain\b", r"\bdescribe\b",
                     r"\bwhat causes\b", r"\bdefine\b", r"\bmeaning of\b"),
}

_NUMBER = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")
_SUBQ_JOINER = re.compile(r"\b(and|also|plus)\s+(what|why|how|who|when|where|which|should|does|is|can|"
                          r"explain|describe|compare|list|show)\b", re.I)

_MAGIC = {
    b"\x89PNG\r\n\x1a\n": "image/png",
    b"\xff\xd8\xff": "image/jpeg",
    b"GIF87a": "image/gif",
    b"GIF89a": "image/gif",
}


def decode_image(image_b64: str, max_bytes: int) -> tuple[bytes, str]:
    """Accept plain base64 or a data URL. Returns (bytes, mime). Raises InputError if invalid."""
    payload = image_b64.strip()
    if payload.startswith("data:"):
        _, _, payload = payload.partition(",")
    try:
        raw = base64.b64decode(payload, validate=True)
    except (binascii.Error, ValueError):
        raise InputError("image is not valid base64") from None
    if not raw:
        raise InputError("image is empty")
    if len(raw) > max_bytes:
        raise InputError(f"image is {len(raw)} bytes; the limit is {max_bytes}", limit=max_bytes, length=len(raw))
    for magic, mime in _MAGIC.items():
        if raw.startswith(magic):
            return raw, mime
    if raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return raw, "image/webp"
    raise InputError("unsupported image format (use PNG, JPEG, GIF or WEBP)")


def count_sub_questions(text: str) -> int:
    """'?' marks (at least 1 for any request) + extra questions joined by 'and what/how/why...'."""
    if not text.strip():
        return 0
    return max(1, text.count("?")) + len(_SUBQ_JOINER.findall(text))


_SPLIT_JOINER = re.compile(r"(?:,\s*)?\b(?:and|also|plus)\s+(?=(?:what|why|how|who|when|where|which|should|does|"
                           r"is|can|explain|describe|compare|list|show)\b)", re.I)


def split_sub_questions(text: str) -> list[str]:
    """Split a request into its parts: at '?' / ';' and at 'and what/how/...' joiners.
    "What is X and how many Y?" -> ["What is X", "how many Y"]."""
    parts: list[str] = []
    for segment in re.split(r"[?;]", text):
        parts += [p.strip(" ,.") for p in _SPLIT_JOINER.split(segment) if p.strip(" ,.")]
    return parts


def analyze(text: str, image_b64: str | None = None, *, settings: AnalyzerSettings,
            has_audio: bool = False, typed_text: str | None = None, transcript: str | None = None) -> InputAnalysis:
    """Session 2: for an audio request, `text` is already typed text + transcript (it may be empty when nothing was
    heard; the router then stops before planning any model call)."""
    text = (text or "").strip()
    if not text and not image_b64 and not has_audio:
        raise InputError("request has no text and no image", kind="input_empty")
    typed = (typed_text or "").strip() if has_audio else text    # the limit is on what the user TYPED
    if len(typed) > settings.max_text_chars:
        raise InputError(f"text is {len(typed)} characters; the limit is {settings.max_text_chars}",
                         kind="input_too_long", limit=settings.max_text_chars, length=len(typed))

    modalities = [Modality.text] if text else []
    if has_audio:
        modalities.append(Modality.audio)
    image_mime, image_bytes, data_url = None, 0, None
    if image_b64:
        raw, image_mime = decode_image(image_b64, settings.max_image_bytes)
        image_bytes = len(raw)
        data_url = f"data:{image_mime};base64,{base64.b64encode(raw).decode()}"
        modalities.append(Modality.image)

    markers: dict[str, list[str]] = {}
    for name, pattern in MARKERS.items():
        hits = sorted({m.group(0).strip().lower() for m in pattern.finditer(text)})
        if hits:
            markers[name] = hits
    numbers = _NUMBER.findall(text)
    if numbers:
        markers["numbers"] = numbers

    return InputAnalysis(
        text=text, modalities=modalities, has_image=image_b64 is not None, image_mime=image_mime,
        has_audio=has_audio, typed_text=typed_text if has_audio else None, transcript=transcript,
        image_bytes=image_bytes, image_data_url=data_url, word_count=len(text.split()),
        sub_question_count=count_sub_questions(text), markers=markers,
    )
