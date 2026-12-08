"""Every way a request can go wrong, explained for people who are not engineers (reliability session).

Two lists:
- ErrorType: the request (or a node) FAILED. Each type has a plain title, one sentence of explanation and what to
  try. The raw technical detail travels with it (redacted), for the "Technical details" box.
- NoteType: the request WORKED, but something is worth knowing (retried, backup model, cached, not verified, ...).

The dashboard has its own copy of the wording (it never imports the engine); the API sends these fields too, so a
client that only reads the JSON still gets plain words.
"""
from __future__ import annotations

from enum import StrEnum

from neuroroute.core.redact import redact
from neuroroute.core.schemas import ErrorInfo, Note


class ErrorType(StrEnum):
    empty_after_reasoning = "empty_after_reasoning"
    rate_limited = "rate_limited"
    quota_exhausted = "quota_exhausted"
    timeout = "timeout"
    provider_down = "provider_down"
    missing_key = "missing_key"
    invalid_key = "invalid_key"
    config_error = "config_error"          # a model / provider / effort setting is wrong (not the key)
    model_not_found = "model_not_found"
    content_blocked = "content_blocked"
    bad_request = "bad_request"            # the provider rejected the request (HTTP 400): switching won't help
    bad_response = "bad_response"          # malformed / unparseable / empty reply
    budget_exhausted = "budget_exhausted"
    deadline_exceeded = "deadline_exceeded"
    input_empty = "input_empty"
    input_too_long = "input_too_long"
    image_invalid = "image_invalid"
    invalid_request = "invalid_request"    # OUR API rejected the request (bad JSON / field / mode / preset)
    not_found = "not_found"                # e.g. no trace with this request_id
    # Session 2: voice input
    audio_invalid = "audio_invalid"        # unknown format / not decodable
    audio_too_long = "audio_too_long"      # longer than audio.max_seconds
    audio_too_large = "audio_too_large"    # bigger than audio.max_mb
    empty_transcript = "empty_transcript"  # the recording had no speech we could hear
    transcription_failed = "transcription_failed"   # the speech service did not answer
    audio_not_configured = "audio_not_configured"   # AUDIO_PROVIDER / AUDIO_MODEL missing
    plan_needs_text = "plan_needs_text"    # /plan (dry run) got audio: it cannot transcribe
    # Session 3: public demo protection (only when NEUROROUTE_PUBLIC_DEMO=true)
    demo_busy = "demo_busy"                # the demo's per-minute limit (all visitors together)
    demo_daily_limit = "demo_daily_limit"  # the demo's per-day limit (all visitors together)
    demo_admin_off = "demo_admin_off"      # an admin endpoint (e.g. /memory/reset) in the public demo
    client_busy = "client_busy"            # Final Prompt 3: this visitor's per-minute limit (public API)
    client_daily_limit = "client_daily_limit"  # Final Prompt 3: this visitor's per-day limit (public API)
    too_fast = "too_fast"                  # Final Prompt 3: /plan/live called more than 15 times a second
    access_code_required = "access_code_required"  # Final Prompt 4: DEMO_REQUIRE_ACCESS and no / a wrong X-Demo-Code
    unknown = "unknown"


# Errors where the SAME request may work on another provider: the role's backup is tried (if configured).
# Never on a bad key (401/403) or a bad request (400): switching provider would not fix those.
FALLBACK_ERRORS = {ErrorType.rate_limited, ErrorType.quota_exhausted, ErrorType.provider_down, ErrorType.timeout}

# {title, explanation, what_to_try}. "{n}" = seconds to wait, "{limit}" = a size limit.
CATALOGUE: dict[ErrorType, tuple[str, str, str]] = {
    ErrorType.empty_after_reasoning: (
        "The AI model ran out of space while thinking.",
        "It used its whole word limit planning the answer and didn't get to write it. We retried with less "
        "thinking, and that didn't work either.",
        "Ask a more specific question, or click Try again."),
    ErrorType.rate_limited: (
        "The free AI service is busy.",
        "Too many questions in a short time.",
        "Try again in {n} s."),
    ErrorType.quota_exhausted: (
        "Today's free usage limit has been reached.",
        "The free AI plan allows a set number of questions per day.",
        "The Benchmark and Traces pages still work, and the demo video shows everything. Try again later."),
    ErrorType.timeout: (
        "The AI took too long to answer.",
        "It didn't reply within 30 seconds.",
        "Try again, or try a shorter question."),
    ErrorType.provider_down: (
        "The AI service isn't responding.",
        "This is a problem on the provider's side, not in NeuroRoute.",
        "Try again in a minute."),
    ErrorType.missing_key: (
        "This model isn't set up correctly.",
        "Its access key is missing or was rejected.",
        "This is a setup issue for the project owner."),
    ErrorType.invalid_key: (
        "This model isn't set up correctly.",
        "Its access key is missing or was rejected.",
        "This is a setup issue for the project owner."),
    ErrorType.config_error: (
        "This model isn't set up correctly.",
        "One of its settings is missing or not accepted.",
        "This is a setup issue for the project owner."),
    ErrorType.model_not_found: (
        "This AI model is no longer available.",
        "The provider may have retired it.",
        "This is a setup issue for the project owner."),
    ErrorType.content_blocked: (
        "The AI provider declined to answer this.",
        "Its safety filter blocked the request.",
        "Try rephrasing the question."),
    ErrorType.bad_request: (
        "The AI service rejected this request.",
        "It said the request was not valid, so trying another provider would not help.",
        "Try a shorter or simpler question. If it keeps happening, it is a setup issue for the project owner."),
    ErrorType.bad_response: (
        "The AI sent back a reply we couldn't use.",
        "The reply was empty or not in the expected format.",
        "Click Try again."),
    ErrorType.budget_exhausted: (
        "Stopped to stay within the cost limit.",
        "Answering this fully would cost more than the selected budget allows.",
        "Pick a larger budget, or ask a simpler question."),
    ErrorType.deadline_exceeded: (
        "Stopped to stay within the time limit.",
        "Answering this fully would take longer than the selected budget allows.",
        "Pick a larger budget, or ask a simpler question."),
    ErrorType.input_empty: (
        "There is nothing to answer.",
        "The question is empty and no image or audio was attached.",
        "Type a question, attach an image or record a question."),
    ErrorType.input_too_long: (
        "The question is too long.",
        "It is {length} characters; the limit is {limit}.",
        "Shorten it to {limit} characters or fewer."),
    ErrorType.image_invalid: (
        "This image can't be used.",
        "{reason}",
        "Use a PNG, JPEG, GIF or WEBP image under {limit_mb} MB."),
    ErrorType.invalid_request: (
        "This request isn't valid.",
        "NeuroRoute's API could not use it, so no AI model was called.",
        "Check the field named in the details and send it again."),
    ErrorType.not_found: (
        "That wasn't found.",
        "There is no saved request with this id.",
        "Check the id, or pick one from the Traces list."),
    ErrorType.audio_invalid: (
        "This audio format isn't supported.",
        "We accept mp3, wav, m4a, ogg, webm, flac and mp4.",
        "Record again, or upload one of those formats."),
    ErrorType.audio_too_long: (
        "This recording is too long.",
        "The demo accepts up to 60 seconds (5 MB).",
        "Ask a shorter question."),
    ErrorType.audio_too_large: (
        "This recording is too long.",
        "The demo accepts up to 60 seconds (5 MB).",
        "Ask a shorter question."),
    ErrorType.empty_transcript: (
        "We couldn't hear any speech.",
        "The recording seems silent or too quiet.",
        "Try again closer to the microphone."),
    ErrorType.transcription_failed: (
        "We couldn't turn the audio into text.",
        "The speech service didn't answer.",
        "Try again, or type your question."),
    ErrorType.audio_not_configured: (
        "Voice input isn't set up on this server.",
        "The speech model isn't configured.",
        "Type your question instead."),
    ErrorType.plan_needs_text: (
        "The planning preview needs text.",
        "Audio is transcribed when you Route.",
        "Click Route, or type the question to preview its plan."),
    ErrorType.demo_busy: (
        "A few people are using the demo right now.",
        "To stay inside the free AI limits, the demo answers a few questions per minute.",
        "Try again in {n} s."),
    ErrorType.demo_daily_limit: (
        "Today's demo limit has been reached.",
        "This free demo answers up to {limit} questions a day to stay free.",
        "The Benchmark and Traces pages still work, and the demo video shows the full flow."),
    ErrorType.demo_admin_off: (
        "This action is turned off in the public demo.",
        "It would change the demo for every visitor.",
        "Run NeuroRoute on your own computer to use it."),
    ErrorType.client_busy: (
        "You're asking questions quickly.",
        "To keep the free demo fair, each visitor can ask only a few questions per minute.",
        "Try again in {n} s."),
    ErrorType.client_daily_limit: (
        "You've reached today's limit for this demo.",
        "To keep the free demo fair, each visitor has a daily question limit.",
        "Come back tomorrow, or run NeuroRoute on your own computer."),
    ErrorType.too_fast: (
        "The live preview is being asked too often.",
        "The preview allows a limited number of updates per second per visitor.",
        "Slow down a little; the preview catches up on the next keystroke."),
    ErrorType.access_code_required: (
        "This demo needs an access code to run questions.",
        "Running a question calls real AI models, so the public link asks for the code the team shared.",
        "Type the access code in the box above the question. The live preview, Benchmark, Traces and Ops pages work without it."),
    ErrorType.unknown: (
        "Something unexpected went wrong.",
        "The details are below.",
        "Try again. If it keeps happening, watch the demo video."),
}

DEFAULT_WAIT_S = 30


def error_info(kind: ErrorType | str, detail: str = "", *, retry_after_s: float | None = None,
               **fmt: object) -> ErrorInfo:
    """The plain-English card for an error type. Unknown types get the 'unknown' wording (never a blank)."""
    try:
        etype = ErrorType(kind)
    except ValueError:
        etype = ErrorType.unknown
    title, explanation, what = CATALOGUE[etype]
    values: dict[str, object] = {"n": round(retry_after_s) if retry_after_s else DEFAULT_WAIT_S,
                                 "limit": "the limit", "length": "too many", "reason": "It could not be read.",
                                 "limit_mb": 3}
    values.update({k: v for k, v in fmt.items() if v is not None})
    return ErrorInfo(type=etype.value, title=title.format(**values), explanation=explanation.format(**values),
                     what_to_try=what.format(**values), retry_after_s=retry_after_s,
                     detail=redact(detail or "")[:800])


# ---------------------------------------------------------------- notes (the answer still worked)

class NoteType(StrEnum):
    retried_lower_effort = "retried_lower_effort"
    fallback_used = "fallback_used"
    cached = "cached"
    truncated = "truncated"
    not_verified = "not_verified"
    retrieval_empty = "retrieval_empty"
    calculator_failed = "calculator_failed"
    escalation_failed = "escalation_failed"
    budget_exhausted = "budget_exhausted"
    trace_write_failed = "trace_write_failed"
    memory_unavailable = "memory_unavailable"


NOTE_TEXT: dict[NoteType, str] = {
    NoteType.retried_lower_effort: "Retried with less thinking",
    NoteType.fallback_used: "Answered by backup model ({to}) because {frm} was {why}",
    NoteType.cached: "Instant: same question answered {age} ago",
    NoteType.truncated: "This answer was cut off because it hit the length limit.",
    NoteType.not_verified: "Not verified: the fact-check could not run",
    NoteType.retrieval_empty: "No matching company documents found, answered from general knowledge.",
    NoteType.calculator_failed: "The calculator couldn't compute this, so the AI answered directly.",
    NoteType.escalation_failed: "Tried a stronger model but it failed: {reason}",
    NoteType.budget_exhausted: "Not double-checked by a stronger model: {reason}",
    NoteType.trace_write_failed: "This request could not be saved to the trace log.",
    NoteType.memory_unavailable: "Routing memory was unavailable, so it was not used for this request.",
}

# fallback_reason -> the plain words in "because Groq was busy"
FALLBACK_WHY = {ErrorType.rate_limited.value: "busy", ErrorType.quota_exhausted.value: "out of free quota",
                ErrorType.provider_down.value: "not responding", ErrorType.timeout.value: "too slow"}
PROVIDER_NAMES = {"groq": "Groq", "gemini": "Gemini", "openai_compatible": "the custom provider", "mock": "mock"}


def provider_name(provider_model: str | None) -> str:
    """'groq:openai/gpt-oss-120b' -> 'Groq'."""
    provider = (provider_model or "").split(":", 1)[0]
    return PROVIDER_NAMES.get(provider, provider or "the provider")


def note(kind: NoteType, detail: str = "", **fmt: object) -> Note:
    defaults = {"to": "backup", "frm": "the main provider", "why": "busy", "age": "a moment",
                "reason": "see the technical details"}
    defaults.update({k: v for k, v in fmt.items() if v is not None})
    return Note(type=kind.value, text=NOTE_TEXT[kind].format(**defaults), detail=redact(detail or "")[:500])


def age_text(seconds: float) -> str:
    """12 -> 'a few seconds', 150 -> '2 minutes'."""
    if seconds < 60:
        return "a few seconds"
    minutes = int(seconds // 60)
    return "1 minute" if minutes == 1 else f"{minutes} minutes"
