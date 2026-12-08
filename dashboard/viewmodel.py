"""Pure functions: API / trace JSON -> view data. No Streamlit, no HTTP, no randomness.

Every number produced here is read from the API response or trace that is passed in. Nothing is invented:
when a value is missing, the view gets None and shows a dash.
"""
from __future__ import annotations

import math
import re
from typing import Any

# ---------------------------------------------------------------- normalising

TERMINATION_TEXT = {
    "confidence_met": "confidence met",
    "max_escalations_reached": "max escalations reached",
    "budget_exhausted": "budget exhausted",
    "deadline_exceeded": "deadline exceeded",
    "unrecoverable_error": "unrecoverable error",
    "baseline_complete": "fixed pipeline complete",
    "no_fix_available": "no fix available",
    "not_worth_escalating": "not worth escalating",
    "empty_transcript": "no speech heard",
    "audio_too_long": "recording too long",
}

NODE_ROLE = {"llm_small": "small", "llm_medium": "medium", "llm_strong": "strong", "vision": "vision",
             "verify": "verifier", "transcribe": "audio"}
MODEL_NODES = set(NODE_ROLE)
TIER_WORD = {"llm_small": "the small model", "llm_medium": "the medium model", "llm_strong": "the strong model",
             "vision": "the vision model"}


def normalize(data: dict[str, Any]) -> dict[str, Any]:
    """Accept a /route or /baseline response OR a raw trace line; return the /route response shape
    (+ input_text, timestamp, has_image when known)."""
    if "initial_plan" in data:          # a trace line (route responses call it "plan")
        cs = data.get("confidence_signals") or {}
        budget = data.get("budget") or {}
        return {
            "request_id": data.get("request_id"), "trace_id": data.get("request_id"),
            "mode": data.get("mode"), "mock": bool(data.get("mock")),
            "final_answer": data.get("final_answer"), "termination_reason": data.get("termination_reason"),
            "low_confidence": bool(data.get("low_confidence")), "abstained": bool(data.get("abstained")),
            "confidence": data.get("confidence"), "final_answer_plan_id": data.get("final_answer_plan_id"),
            "error": data.get("error"), "complexity": data.get("complexity"),
            "plan": data.get("initial_plan"), "amended_plan": data.get("amended_plan"),
            "node_results": data.get("node_results") or [],
            "metrics": {
                "total_latency_ms": data.get("total_latency_ms", 0.0),
                "input_tokens": data.get("input_tokens", 0), "output_tokens": data.get("output_tokens", 0),
                "model_calls": budget.get("model_calls_used", 0),
                "models_invoked": data.get("models_invoked") or [],
                "roles_invoked": data.get("roles_invoked") or [],
                "reasoning_tokens": data.get("reasoning_tokens"),
                "estimated_cost_usd": data.get("estimated_cost_usd", 0.0),
                "billed_cost_usd": data.get("billed_cost_usd", 0.0),
            },
            "evaluation": cs.get("evaluation"), "evaluations": cs.get("evaluations") or [],
            "escalation_count": data.get("escalation_count", 0), "escalations": data.get("escalations") or [],
            "budget": budget, "input_text": data.get("input_text", ""), "timestamp": data.get("timestamp"),
            "has_image": bool(data.get("has_image")), "has_audio": bool(data.get("has_audio")),
            # reliability session (older traces: absent -> no card, no notes, not cached)
            "error_info": data.get("error_info"), "notes": data.get("notes") or [],
            "cached": bool(data.get("cached")), "cached_age_s": data.get("cached_age_s"),
            "cache": ({"original_request_id": data.get("cached_from_request_id"), "age_s": data.get("cached_age_s")}
                      if data.get("cached") else None),
        }
    out = dict(data)
    out.setdefault("input_text", "")
    out.setdefault("node_results", [])
    out.setdefault("evaluations", [])
    out.setdefault("escalations", [])
    out.setdefault("metrics", {})
    out.setdefault("notes", [])
    return out


def short_model(model: str | None) -> str:
    """'mock:openai/gpt-oss-20b' -> 'gpt-oss-20b'."""
    if not model:
        return ""
    m = model.split(":", 1)[1] if model.startswith("mock:") else model
    return m.rsplit("/", 1)[-1]


def model_label(res: dict[str, Any] | None) -> str:
    """A node result's model as shown in the UI: model + reasoning effort, e.g. 'gpt-oss-120b · high' (P8).
    Older traces have no model_label: the short model name."""
    if not res:
        return ""
    return res.get("model_label") or short_model(res.get("model"))


def role_models(health: dict[str, Any] | None) -> dict[str, str]:
    """node type -> model + effort label, from /health (used only for nodes that never ran)."""
    roles = (health or {}).get("roles") or {}
    return {t: (roles[r].get("label") or short_model(roles[r].get("model"))) for t, r in NODE_ROLE.items()
            if roles.get(r)}


# ---------------------------------------------------------------- formatting

MINUS = "−"


NOT_RECORDED = "not recorded"     # shown instead of a bare dash when a value is missing


def fmt_ms(ms: float | None) -> str:
    if ms is None:
        return NOT_RECORDED
    if ms < 1:
        return "<1 ms"
    if ms < 1000:
        return f"{ms:.0f} ms"
    return f"{ms / 1000:.2f} s"


def fmt_usd(x: float | None) -> str:
    if x is None:
        return NOT_RECORDED
    if x == 0:
        return "$0"
    return f"${x:.6f}"


def fmt_int(n: int | float | None) -> str:
    return NOT_RECORDED if n is None else f"{int(n):,}"


# ---------------------------------------------------------------- plain-English failures (reliability session)
# ONE catalogue from each kind of failure to words a non-technical judge understands. It mirrors
# neuroroute/core/errors.py (the dashboard never imports the engine); the API also sends the words with each error.
# Every place that can show a failure (Answer, both sides of Compare, the flow-diagram node, the terminal, Traces,
# Benchmark) goes through failure_view / node_failure / error_view, and keeps the raw technical detail (redacted by the
# API) in a collapsed "Technical details" box. Never a blank, a dash, "None", "nan" or a bare "No answer".

_SETUP = "This is a setup issue for the project owner."
ERROR_TEXT: dict[str, dict[str, str]] = {
    "empty_after_reasoning": {
        "title": "The AI model ran out of space while thinking.",
        "explain": "It used its whole word limit planning the answer and didn't get to write it. We retried with less "
                   "thinking, and that didn't work either.",
        "try": "Ask a more specific question, or click Try again.",
        "short": "ran out of space while thinking"},
    "rate_limited": {
        "title": "The free AI service is busy.",
        "explain": "Too many questions in a short time.",
        "try": "Try again in {n} s.",
        "short": "service busy"},
    "quota_exhausted": {
        "title": "Today's free usage limit has been reached.",
        "explain": "The free AI plan allows a set number of questions per day.",
        "try": "The Benchmark and Traces pages still work, and the demo video shows everything. Try again later.",
        "short": "daily limit reached"},
    "timeout": {
        "title": "The AI took too long to answer.",
        "explain": "It didn't reply within 30 seconds.",
        "try": "Try again, or try a shorter question.",
        "short": "took too long"},
    "provider_down": {
        "title": "The AI service isn't responding.",
        "explain": "This is a problem on the provider's side, not in NeuroRoute.",
        "try": "Try again in a minute.",
        "short": "service not responding"},
    "missing_key": {
        "title": "This model isn't set up correctly.",
        "explain": "Its access key is missing or was rejected.",
        "try": _SETUP, "short": "not set up"},
    "invalid_key": {
        "title": "This model isn't set up correctly.",
        "explain": "Its access key is missing or was rejected.",
        "try": _SETUP, "short": "not set up"},
    "config_error": {
        "title": "This model isn't set up correctly.",
        "explain": "One of its settings is missing or not accepted.",
        "try": _SETUP, "short": "not set up"},
    "model_not_found": {
        "title": "This AI model is no longer available.",
        "explain": "The provider may have retired it.",
        "try": _SETUP, "short": "model retired"},
    "content_blocked": {
        "title": "The AI provider declined to answer this.",
        "explain": "Its safety filter blocked the request.",
        "try": "Try rephrasing the question.",
        "short": "blocked by safety filter"},
    "bad_request": {
        "title": "The AI service rejected this request.",
        "explain": "It said the request was not valid, so trying another provider would not help.",
        "try": "Try a shorter or simpler question. If it keeps happening, it is a setup issue for the project owner.",
        "short": "request rejected"},
    "bad_response": {
        "title": "The AI sent back a reply we couldn't use.",
        "explain": "The reply was empty or not in the expected format.",
        "try": "Click Try again.",
        "short": "unusable reply"},
    "budget_exhausted": {
        "title": "Stopped to stay within the cost limit.",
        "explain": "Answering this fully would cost more than the selected budget allows.",
        "try": "Pick a larger budget, or ask a simpler question.",
        "short": "cost limit reached"},
    "deadline_exceeded": {
        "title": "Stopped to stay within the time limit.",
        "explain": "Answering this fully would take longer than the selected budget allows.",
        "try": "Pick a larger budget, or ask a simpler question.",
        "short": "time limit reached"},
    "input_empty": {
        "title": "There is nothing to answer.",
        "explain": "The question is empty and no image or audio was attached.",
        "try": "Type a question, attach an image or record a question.",
        "short": "empty question"},
    "input_too_long": {
        "title": "The question is too long.",
        "explain": "It is longer than the limit of 8,000 characters.",
        "try": "Shorten it to 8,000 characters or fewer.",
        "short": "question too long"},
    "image_invalid": {
        "title": "This image can't be used.",
        "explain": "It is not a supported image, it is too large, or no vision model is set up.",
        "try": "Use a PNG, JPEG, GIF or WEBP image under 3 MB.",
        "short": "image unusable"},
    "api_unreachable": {
        "title": "NeuroRoute's server isn't running or can't be reached.",
        "explain": "The dashboard is up but the engine behind it isn't.",
        "try": "If you're running locally, start the API. If this is the hosted demo, wait a minute: it may be "
               "waking up.",
        "short": "server unreachable"},
    "invalid_request": {
        "title": "This request isn't valid.",
        "explain": "NeuroRoute's API could not use it, so no AI model was called.",
        "try": "Check the field named in the details and send it again.",
        "short": "invalid request"},
    "not_found": {
        "title": "That wasn't found.",
        "explain": "There is no saved request with this id.",
        "try": "Check the id, or pick one from the Traces list.",
        "short": "not found"},
    # Session 2: voice input
    "audio_invalid": {
        "title": "This audio format isn't supported.",
        "explain": "We accept mp3, wav, m4a, ogg, webm, flac and mp4.",
        "try": "Record again, or upload one of those formats.",
        "short": "audio format"},
    "audio_too_long": {
        "title": "This recording is too long.",
        "explain": "The demo accepts up to 60 seconds (5 MB).",
        "try": "Ask a shorter question.",
        "short": "recording too long"},
    "audio_too_large": {
        "title": "This recording is too long.",
        "explain": "The demo accepts up to 60 seconds (5 MB).",
        "try": "Ask a shorter question.",
        "short": "recording too large"},
    "empty_transcript": {
        "title": "We couldn't hear any speech.",
        "explain": "The recording seems silent or too quiet.",
        "try": "Try again closer to the microphone.",
        "short": "no speech heard"},
    "transcription_failed": {
        "title": "We couldn't turn the audio into text.",
        "explain": "The speech service didn't answer.",
        "try": "Try again, or type your question.",
        "short": "transcription failed"},
    "audio_not_configured": {
        "title": "Voice input isn't set up on this server.",
        "explain": "The speech model isn't configured.",
        "try": "Type your question instead.",
        "short": "voice input off"},
    "plan_needs_text": {
        "title": "The planning preview needs text.",
        "explain": "Audio is transcribed when you Route.",
        "try": "Click Route, or type the question to preview its plan.",
        "short": "needs text"},
    # Session 3: public demo protection
    "demo_busy": {
        "title": "A few people are using the demo right now.",
        "explain": "To stay inside the free AI limits, the demo answers a few questions per minute.",
        "try": "Try again in {n} s.",
        "short": "demo busy"},
    "demo_daily_limit": {
        "title": "Today's demo limit has been reached.",
        "explain": "This free demo answers up to 300 questions a day to stay free.",
        "try": "The Benchmark and Traces pages still work, and the demo video shows the full flow.",
        "short": "demo daily limit"},
    "demo_admin_off": {
        "title": "This action is turned off in the public demo.",
        "explain": "It would change the demo for every visitor.",
        "try": "Run NeuroRoute on your own computer to use it.",
        "short": "turned off in the demo"},
    "client_busy": {            # Final Prompt 3: per-visitor limit of the public API
        "title": "You're asking questions quickly.",
        "explain": "To keep the free demo fair, each visitor can ask only a few questions per minute.",
        "try": "Try again in {n} s.",
        "short": "per-visitor limit"},
    "client_daily_limit": {
        "title": "You've reached today's limit for this demo.",
        "explain": "To keep the free demo fair, each visitor has a daily question limit.",
        "try": "Come back tomorrow, or run NeuroRoute on your own computer.",
        "short": "per-visitor daily limit"},
    "too_fast": {
        "title": "The live preview is being asked too often.",
        "explain": "The preview allows a limited number of updates per second per visitor.",
        "try": "Slow down a little; the preview catches up on the next keystroke.",
        "short": "preview too fast"},
    "access_code_required": {   # Final Prompt 4: DEMO_REQUIRE_ACCESS on the public API (the web console asks for it)
        "title": "This demo needs an access code to run questions.",
        "explain": "Running a question calls real AI models, so the public link asks for the code the team shared.",
        "try": "Type the access code in the box above the question. The live preview, Benchmark, Traces and Ops pages work without it.",
        "short": "access code needed"},
    "session_limit": {          # dashboard only: the per-visitor soft cap (DEMO_SESSION_LIMIT)
        "title": "You've reached this visitor's question limit for now.",
        "explain": "To keep this free demo fair for everyone, each visitor gets {limit} questions per 10 minutes.",
        "try": "Try again in {m} min.",
        "short": "visitor limit"},
    "unknown": {
        "title": "Something unexpected went wrong.",
        "explain": "The details are below.",
        "try": "Try again. If it keeps happening, watch the demo video.",
        "short": "failed"},
}
KIND_ALIASES = {"unreachable": "api_unreachable", "configuration": "config_error"}
DEFAULT_WAIT_S = 30
EMPTY_AFTER_REASONING = "empty_after_reasoning"     # NodeResult.retried_reason (neuroroute/core/schemas.py)

# Older traces (before error types were recorded): classify the raw error text. First match wins.
_ERROR_RULES: list[tuple[str, tuple[str, ...]]] = [
    ("empty_after_reasoning", ("empty answer",)),
    ("quota_exhausted", ("per day", "(tpd)", "(rpd)", "quota", "daily limit")),
    ("rate_limited", ("http 429", "rate limit", "ratelimit", "rate_limited", "too many requests")),
    ("invalid_key", ("http 401", "http 403", "invalid api key", "authentication")),
    ("missing_key", ("_api_key", "api key")),
    ("model_not_found", ("http 404", "decommissioned", "does not exist", "model_not_found")),
    ("content_blocked", ("content_filter", "safety")),
    ("timeout", ("timeout", "timed out", "did not answer within")),
    ("budget_exhausted", ("budget",)),
    ("api_unreachable", ("no api is answering", "could not reach the api")),
    ("provider_down", ("http 500", "http 502", "http 503", "http 504", "connection", "unavailable")),
]


def classify_error(raw: str | None) -> str:
    """Raw technical error text -> one ERROR_TEXT key ("unknown" when nothing matches)."""
    low = (raw or "").lower()
    for kind, words in _ERROR_RULES:
        if any(w in low for w in words):
            return kind
    return "unknown"


def _kind(kind: str | None) -> str:
    k = KIND_ALIASES.get(kind or "", kind or "unknown")
    return k if k in ERROR_TEXT else "unknown"


def error_view(kind: str | None, raw: str | None = None, *, retried: bool = False,
               retry_after: float | None = None, **fmt: Any) -> dict[str, Any]:
    """{kind, title, explain, try, short, raw, retry_after}: what the UI shows for one failure.
    retried=False: an empty answer that was NOT retried (the effort was already the lowest), so the text does not
    claim a retry. retry_after: seconds the provider asked us to wait (the Try again button counts down).
    fmt: values for other placeholders (session_limit: limit, m)."""
    k = _kind(kind)
    t = dict(ERROR_TEXT[k])
    if k == "empty_after_reasoning" and not retried:
        t["explain"] = "It used its whole word limit planning the answer and didn't get to write it."
    values = {"n": round(retry_after) if retry_after else DEFAULT_WAIT_S, "limit": 15, "m": 10, **fmt}
    t["explain"] = t["explain"].format(**values)
    t["try"] = t["try"].format(**values)
    return {"kind": k, **t, "raw": (raw or "").strip(), "retry_after": retry_after}


def info_view(info: dict[str, Any] | None, raw: str | None = None) -> dict[str, Any] | None:
    """An error card the API sent ({type, title, explanation, what_to_try, retry_after_s, detail}). The API's own
    words are used (they carry specifics such as the exact length limit); a missing field falls back to ours."""
    if not info:
        return None
    base = error_view(info.get("type"), raw or info.get("detail"), retry_after=info.get("retry_after_s"))
    return {**base, "title": info.get("title") or base["title"], "explain": info.get("explanation") or base["explain"],
            "try": info.get("what_to_try") or base["try"]}


def api_error_view(err: dict[str, Any] | None) -> dict[str, Any] | None:
    """A dashboard -> API failure ({"kind": offline|timeout|http, "message", "info"?}) in plain words."""
    if not err:
        return None
    if err.get("view"):          # already in plain words (e.g. the per-visitor cap, built in the dashboard)
        return err["view"]
    msg = err.get("message") or ""
    if err.get("kind") == "offline":
        return error_view("api_unreachable", msg)
    if err.get("info") and err["info"].get("type"):
        return info_view(err["info"], msg)
    if err.get("kind") == "timeout":
        return error_view("timeout", msg)
    return error_view(classify_error(msg), msg)


def is_failed(result: dict[str, Any] | None) -> bool:
    """True when the request produced no answer (adaptive abstained, or a fixed pipeline with no answer text)."""
    if not result:
        return False
    return bool(result.get("abstained")) or not (result.get("final_answer") or "").strip()


def failure_view(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """Why this request has no answer, in plain words (None when it has one). The API's error card comes first;
    older results: the failing model call's error type, then its raw text, then the termination reason."""
    if not is_failed(result):
        return None
    assert result is not None
    raw = str(result.get("error") or "")
    if result.get("error_info"):
        return info_view(result["error_info"], raw or None)
    failed = [r for r in result.get("node_results") or [] if r.get("status") in ("failed", "not_implemented")
              and (r.get("error") or r.get("reason") or r.get("error_type"))]
    for r in reversed(failed):
        kind = r.get("error_type") or classify_error(r.get("error") or r.get("reason"))
        if kind != "unknown":
            return error_view(kind, raw or f"{r['node_id']} {r['type']}: {r.get('error') or r.get('reason')}",
                              retried=bool(r.get("retried_reason")), retry_after=r.get("retry_after_s"))
    term = result.get("termination_reason") or ""
    if term in ("budget_exhausted", "deadline_exceeded"):
        return error_view(term, raw or term)
    return error_view(classify_error(raw), raw or (f"termination: {term}" if term else "no answer text returned"))


def node_failure(res: dict[str, Any] | None) -> dict[str, Any] | None:
    """A failed node's failure in plain words (None when it did not fail)."""
    if not res or res.get("status") not in ("failed", "not_implemented"):
        return None
    raw = res.get("error") or res.get("reason") or ""
    return error_view(res.get("error_type") or classify_error(raw), raw, retried=bool(res.get("retried_reason")),
                      retry_after=res.get("retry_after_s"))


def retried_lower(result: dict[str, Any] | None, plan_id: str | None = None) -> bool:
    """True when a model call that ANSWERED needed the lower-thinking-level retry."""
    rows = (result or {}).get("node_results") or []
    if plan_id:
        rows = next((a["results"] for a in attempts(result or {}) if a["plan"]["plan_id"] == plan_id), rows)
    return any(r.get("status") == "executed" and r.get("retried_reason") == EMPTY_AFTER_REASONING for r in rows)


def row_failure(row: dict[str, Any] | None) -> dict[str, Any] | None:
    """A benchmark row that has no usable answer, in plain words (None when it answered)."""
    if not row:
        return None
    status, detail = row.get("status") or "ok", row.get("status_detail") or ""
    if status == "rate_limited":
        kind = classify_error(detail)
        return error_view(kind if kind == "quota_exhausted" else "rate_limited", detail)
    if status != "ok":
        return error_view(classify_error(detail), detail or status)
    if not row.get("abstained") and (row.get("answer") or "").strip():
        return None
    term = row.get("termination") or ""
    kind = term if term in ("budget_exhausted", "deadline_exceeded") else "unknown"
    return error_view(kind, f"termination: {term}" if term else "no answer text returned")


# ---------------------------------------------------------------- success tags (small, neutral, never alarming)

RETRIED_TAG = "Retried with less thinking"
TRUNCATED_TEXT = "This answer was cut off because it hit the length limit."
NOTE_TAG = {
    "retried_lower_effort": RETRIED_TAG,
    "truncated": "Answer was cut off",
    "not_verified": "Not verified",
    "retrieval_empty": "No matching documents, answered from general knowledge",
    "calculator_failed": "Calculator failed, answered by the AI directly",
    "trace_write_failed": "Not saved to the trace log",
    "memory_unavailable": "Routing memory unavailable",
}
PROVIDER_LABEL = {"groq": "Groq", "gemini": "Gemini", "openai_compatible": "custom provider"}
FALLBACK_WHY = {"rate_limited": "busy", "quota_exhausted": "out of free quota", "provider_down": "not responding",
                "timeout": "too slow"}


def _provider(provider_model: str | None) -> str:
    p = (provider_model or "").split(":", 1)[0]
    return PROVIDER_LABEL.get(p, p or "the main provider")


def fallback_tag(res: dict[str, Any]) -> str:
    """'Answered by backup model (Gemini) because Groq was busy'."""
    return (f"Answered by backup model ({_provider(res.get('fallback_to'))}) because "
            f"{_provider(res.get('fallback_from'))} was {FALLBACK_WHY.get(res.get('fallback_reason') or '', 'unavailable')}")


def backup_notice(result: dict[str, Any]) -> str | None:
    """One clear sentence whenever a backup provider (e.g. Gemini) did some of the work, saying why.
    'Groq was busy, so the backup AI service Gemini (gemini-3-flash-preview) was used instead.'"""
    nodes = [r for r in result.get("node_results") or [] if r.get("fallback_to") and r.get("status") == "executed"]
    if not nodes:
        return None
    first = nodes[0]
    frm, to = _provider(first.get("fallback_from")), _provider(first.get("fallback_to"))
    model = (first.get("fallback_to") or "").split(":", 1)[-1]
    why = FALLBACK_WHY.get(first.get("fallback_reason") or "", "unavailable")
    calls = [r for r in result.get("node_results") or [] if r.get("status") == "executed" and r.get("model")]
    part = "" if len(nodes) >= len(calls) else f" for {len(nodes)} of {len(calls)} steps"
    return f"Backup used: {frm} was {why}, so {to} ({model}) answered{part} instead."


def cache_age(result: dict[str, Any]) -> str:
    c = result.get("cache") or {}
    if c.get("age_text"):
        return c["age_text"]
    age = c.get("age_s", result.get("cached_age_s"))
    if age is None:
        return "earlier"
    return "a few seconds" if age < 60 else ("1 minute" if age < 120 else f"{int(age // 60)} minutes")


def answer_tags(result: dict[str, Any]) -> list[dict[str, str]]:
    """Small neutral tags for an answer that worked: cached, retried, backup model, cut off, not verified, ...
    From the API's notes; older results (no notes) still get the retried / cut-off tags from their nodes."""
    tags: list[dict[str, str]] = []
    if result.get("cached"):
        tags.append({"type": "cached", "text": f"Instant: cached from {cache_age(result)} ago",
                     "detail": "same question answered earlier; this request made 0 model calls and cost $0"})
    notes = [n for n in result.get("notes") or [] if n.get("type") != "cached"]
    for n in notes:
        text = NOTE_TAG.get(n.get("type") or "") or n.get("text") or ""
        if text:
            tags.append({"type": n.get("type") or "note", "text": text, "detail": n.get("detail") or ""})
    if not notes:
        if retried_lower(result, result.get("final_answer_plan_id")):
            tags.append({"type": "retried_lower_effort", "text": RETRIED_TAG, "detail": ""})
        if any(r.get("truncated") and r.get("status") == "executed" for r in result.get("node_results") or []):
            tags.append({"type": "truncated", "text": NOTE_TAG["truncated"], "detail": ""})
    seen, out = set(), []
    for t in tags:
        if t["text"] not in seen:
            seen.add(t["text"])
            out.append(t)
    return out


def run_metrics(result: dict[str, Any]) -> dict[str, Any]:
    """The numbers that describe how this answer was PRODUCED: for a cached answer, the original run's
    (this request itself made 0 calls and cost $0). Used for metric cards and Compare, so a cached side never looks
    faster or cheaper than a fresh run."""
    if result.get("cached") and result.get("original_metrics"):
        return result["original_metrics"]
    return result.get("metrics") or {}


# ---------------------------------------------------------------- attempts (original plan, amended plan)

def attempts(result: dict[str, Any]) -> list[dict[str, Any]]:
    """Split node_results by plan. The executor records every node of the original plan first (skipped ones
    too), then every node of the amended plan."""
    plans = [p for p in (result.get("plan"), result.get("amended_plan")) if p]
    results = list(result.get("node_results") or [])
    evals = {e.get("plan_id"): e for e in (result.get("evaluations") or []) if e}
    out, i = [], 0
    for k, plan in enumerate(plans):
        ids = {n["id"] for n in plan["nodes"]}
        chunk: list[dict] = []
        seen: set[str] = set()
        while i < len(results) and results[i]["node_id"] in ids and results[i]["node_id"] not in seen:
            seen.add(results[i]["node_id"])
            chunk.append(results[i])
            i += 1
        out.append({"index": k, "plan": plan, "results": chunk, "evaluation": evals.get(plan["plan_id"])})
    return out


def final_evaluation(result: dict[str, Any]) -> dict[str, Any] | None:
    evals = [e for e in (result.get("evaluations") or []) if e]
    pid = result.get("final_answer_plan_id")
    for e in evals:
        if e.get("plan_id") == pid and e.get("signals"):
            return e
    if evals:
        return evals[-1]
    ev = result.get("evaluation")
    return ev if ev and ev.get("signals") else None


# ---------------------------------------------------------------- routing memory (P10 data, shown since P12)

MEMORY_ACTION = {"skip_ahead": "skip-ahead", "step_down": "step-down"}


def memory_view(result: dict[str, Any]) -> dict[str, Any] | None:
    """What routing memory did for this request's FIRST plan, read from plan.memory. None = memory was not
    consulted (memory off, a baseline, or a trace older than P10)."""
    mem = (result.get("plan") or {}).get("memory")
    if not mem:
        return None
    neighbours = mem.get("neighbours") or []
    support = mem.get("support_ids") or []
    changed = bool(mem.get("changed_plan"))
    action = mem.get("action") or "none"
    rule, wanted, planned = mem.get("rule_tier"), mem.get("memory_tier"), mem.get("planned_tier")
    n_sim = len(neighbours)
    similar = f"{n_sim} similar request{'' if n_sim == 1 else 's'}"
    if changed:
        n = len(support)
        line = f"{n} similar request{'' if n == 1 else 's'} -> start at {planned}"
        short = f"{MEMORY_ACTION.get(action, action)} → {planned}"
    elif wanted:
        line = f"{similar} -> {wanted}, undone by the budget fit"
        short = "undone by budget"
    elif rule is None and n_sim:
        line = f"{similar} · this plan type is never changed"
        short = "consulted · n/a"
    elif n_sim:
        line = f"{similar} · not enough evidence · no change"
        short = f"{n_sim} similar · no change"
    else:
        line = "no similar past request · no change"
        short = "no similar"
    return {"changed": changed, "action": action, "rule_tier": rule, "memory_tier": wanted, "planned_tier": planned,
            "support_ids": support, "n_similar": n_sim, "line": line, "short": short,
            "reason": mem.get("reason") or "", "store": mem.get("store") or ""}


def learned_node_ids(plan: dict[str, Any] | None) -> set[str]:
    """The node(s) whose tier routing memory changed: the answer model of a text / RAG plan, or the expression
    extraction model of a math word problem. Empty when memory did not change the plan."""
    mem = (plan or {}).get("memory") or {}
    if not mem.get("changed_plan") or not mem.get("planned_tier"):
        return set()
    tier = mem["planned_tier"]
    return {n["id"] for n in plan.get("nodes") or [] if n["type"] == tier
            and (n["id"] == plan.get("answer_node") or (n.get("params") or {}).get("task") == "extract_expression")}


# ---------------------------------------------------------------- DAG layout (vertical: information flows down)

# The pathway reads top to bottom: REQUEST -> ESTIMATE -> PLAN -> [the plan's nodes] -> CHECK
#   -> (ESCALATION lane -> CHECK) -> ANSWER. Plan nodes in the same layer sit side by side.
GRAPH_W = 600
NODE_W, NODE_H = 172, 58
STAGE_W, STAGE_H = 248, 40
GAP_X, GAP_Y = 22, 40
LANE_PAD, LANE_LABEL_H, LANE_INSET = 14, 22, 8
PAD_TOP, PAD_BOTTOM = 4, 8

# colour family of each node type (the three logo clusters are the three model tiers)
TIER = {"llm_small": "small", "llm_medium": "medium", "llm_strong": "strong", "vision": "vision",
        "verify": "verify", "retrieve": "tool", "calculator": "tool", "transcribe": "audio"}
TIER_LABEL = {"llm_small": "Small model", "llm_medium": "Medium model", "llm_strong": "Strong model",
              "vision": "Vision model", "verify": "Verifier", "retrieve": "Retrieval", "calculator": "Calculator",
              "transcribe": "Speech-to-text"}


def node_layers(nodes: list[dict]) -> dict[str, int]:
    """layer = longest path from a source (a node with no dependencies)."""
    by_id = {n["id"]: n for n in nodes}
    memo: dict[str, int] = {}

    def layer(nid: str, stack: frozenset = frozenset()) -> int:
        if nid in memo:
            return memo[nid]
        if nid in stack:          # plans are validated acyclic by the API; guard anyway
            raise ValueError(f"cycle at {nid}")
        deps = [d for d in by_id[nid].get("depends_on", []) if d in by_id]
        memo[nid] = 0 if not deps else 1 + max(layer(d, stack | {nid}) for d in deps)
        return memo[nid]

    for n in nodes:
        layer(n["id"])
    return memo


SHORT_CONDITION = {"if_retrieval_relevant": "if relevant", "if_retrieval_not_relevant": "if not relevant",
                   "if_tool_succeeded": "if tool ok", "if_tool_failed": "if tool failed"}


def _short_condition(cond: str | None) -> str:
    if not cond or cond == "always":
        return ""
    return SHORT_CONDITION.get(cond, cond.replace("if_", "if ").replace("_", " "))


# ---------------------------------------------------------------- audio (Session 2)

def audio_view(result: dict[str, Any] | None) -> dict[str, Any] | None:
    """The transcribe node of the FIRST attempt (an escalation never re-transcribes): what was heard, how long, what
    it cost. None when the request had no audio."""
    for r in (result or {}).get("node_results") or []:
        if r.get("type") == "transcribe":
            a = r.get("audio") or {}
            return {"status": r.get("status"), "model": model_label(r) or "speech model",
                    "transcript": (a.get("transcript") or "").strip(), "duration_s": a.get("duration_s"),
                    "billed_s": a.get("billed_s"), "words": a.get("word_count", 0), "no_speech": a.get("no_speech"),
                    "format": a.get("audio_format"), "latency_ms": r.get("latency_ms"), "cost_usd": r.get("cost_usd")}
    return None


def fmt_seconds(s: float | None) -> str:
    return NOT_RECORDED if s is None else f"{s:.1f} s"


def heard_line(result: dict[str, Any] | None) -> str | None:
    """'Heard: “what is …” · 4.0 s audio' - exactly what the router received from the recording."""
    av = audio_view(result)
    if av is None:
        return None
    if av["status"] != "executed" or not av["transcript"]:
        why = (node_failure(next(r for r in result["node_results"] if r.get("type") == "transcribe")) or {})
        return f"Heard: nothing usable · {why.get('title', 'no transcript')}"
    return f"Heard: “{av['transcript']}” · {fmt_seconds(av['duration_s'])} audio"


def _node_sub(node: dict, res: dict | None, models: dict[str, str]) -> str:
    t = node["type"]
    if t == "transcribe" and res and res.get("status") == "executed":
        a = res.get("audio") or {}
        return f"whisper · {fmt_seconds(a.get('duration_s'))}" if "whisper" in model_label(res)             else model_label(res)          # short: a long model name + length overflowed the box
    if t == "retrieve":
        return f"bm25 k={node.get('params', {}).get('top_k', '?')}"
    if t == "calculator":
        return "ast whitelist"
    nf = node_failure(res)
    if nf:
        return f"✗ {nf['short']}"
    if res and res.get("model"):
        tags = ""
        if res.get("status") == "executed":
            if res.get("retried_reason") == EMPTY_AFTER_REASONING:
                tags += " · retried"
            if res.get("fallback_from"):
                tags += " · backup"
        return model_label(res) + tags
    return models.get(t, "")


def _vpath(x1: float, y1: float, x2: float, y2: float) -> str:
    """Smooth top-to-bottom connector from (x1, y1) down to (x2, y2)."""
    dy = max(14.0, (y2 - y1) * 0.5)
    return f"M{x1:.1f},{y1:.1f} C{x1:.1f},{y1 + dy:.1f} {x2:.1f},{y2 - dy:.1f} {x2:.1f},{y2:.1f}"


def _check_sub(ev: dict | None, mode: str | None) -> tuple[str, str]:
    """(text, status) for a CHECK pill."""
    if not ev:
        return ("fixed pipeline · no check", "executed") if mode != "adaptive" else ("no score recorded", "warn")
    if ev.get("score") is None:
        return (ev.get("reason") or "no answer to score")[:34], "warn"
    s, t = ev["score"], ev["threshold"]
    if ev.get("accepted"):
        return f"{s:.2f} ≥ {t:.2f} · accepted", "executed"
    return f"{s:.2f} {'<' if s < t else '≥'} {t:.2f} · not accepted", "warn"


def layout_graph(result: dict[str, Any], models: dict[str, str] | None = None) -> dict[str, Any]:
    """Vertical layout: stage pills and the plan's DAG (original plan, then the ESCALATION lane), top to bottom.
    Every node carries `kind` ('stage' or 'node'); plan nodes keep the key a{attempt}:{node_id}."""
    models = models or {}
    atts = attempts(result)
    cx = result.get("complexity")
    mode = result.get("mode")
    escalations = result.get("escalations") or []
    esc = escalations[0] if escalations else None

    layer_maps = [node_layers(a["plan"]["nodes"]) for a in atts]
    widest = 1
    for lm in layer_maps:
        counts: dict[int, int] = {}
        for v in lm.values():
            counts[v] = counts.get(v, 0) + 1
        widest = max([widest, *counts.values()])
    width = max(GRAPH_W, widest * NODE_W + (widest - 1) * GAP_X + 2 * (LANE_INSET + LANE_PAD))
    mid = width / 2

    nodes_out: list[dict] = []
    edges_out: list[dict] = []
    lanes: list[dict] = []
    y = float(PAD_TOP)

    def stage(key: str, label: str, sub: str, status: str = "executed", lane: int | None = None) -> dict:
        nonlocal y
        nd = {"key": key, "kind": "stage", "node_id": None, "type": "stage", "tier": "stage", "label": label,
              "sub": sub, "x": mid - STAGE_W / 2, "y": y, "w": STAGE_W, "h": STAGE_H, "lane": lane,
              "shape": "pill", "status": status, "latency_ms": None, "condition": "", "reason": "",
              "answer": False, "trigger": False}
        nodes_out.append(nd)
        y += STAGE_H + GAP_Y
        return nd

    def edge(src: dict, dst: dict, kind: str, status: str) -> None:
        x1, y1 = src["x"] + src["w"] / 2, src["y"] + src["h"]
        x2, y2 = dst["x"] + dst["w"] / 2, dst["y"]
        edges_out.append({"key": f"{src['key']}>{dst['key']}", "src": src["key"], "dst": dst["key"],
                          "kind": kind, "path": _vpath(x1, y1, x2, y2), "status": status,
                          "lane": dst.get("lane") if dst.get("lane") is not None else src.get("lane")})

    words = len((result.get("input_text") or "").split())
    has_image = result.get("has_image") or any(n["type"] == "vision" for a in atts for n in a["plan"]["nodes"])
    has_audio = result.get("has_audio") or any(n["type"] == "transcribe" for a in atts for n in a["plan"]["nodes"])
    req_sub = ((f"{words} words" if words else "no text") + (" + image" if has_image else "")
               + (" + audio" if has_audio else ""))
    prev = stage("s:input", "REQUEST", req_sub)
    est = stage("s:analyze", "ESTIMATE",
                f"complexity {cx['score']:.2f} · {cx['category'].replace('_', ' ')}" if cx else f"fixed · {mode}")
    edge(prev, est, "flow", "executed")
    prev = est
    if atts:
        p = atts[0]["plan"]
        plan = stage("s:plan", "PLAN", f"{len(p['nodes'])} nodes · budget {(p.get('budget') or {}).get('preset', '?')}")
        edge(prev, plan, "flow", "executed")
        prev = plan

    trigger = escalation_trigger(result, atts[0]) if len(atts) > 1 and atts else None
    for att, lm in zip(atts, layer_maps):
        k = att["index"]
        plan = att["plan"]
        res_by_id = {r["node_id"]: r for r in att["results"]}
        n_layers = max(lm.values()) + 1
        lane_top = y - (GAP_Y / 2 if k else 0)
        rows_top = lane_top + LANE_LABEL_H + LANE_PAD
        lane_h = LANE_LABEL_H + 2 * LANE_PAD + n_layers * NODE_H + (n_layers - 1) * GAP_Y
        lanes.append({"index": k, "x": LANE_INSET, "y": lane_top, "w": width - 2 * LANE_INSET, "height": lane_h,
                      "label": "PLAN" if k == 0 else "ESCALATION", "plan_id": plan["plan_id"]})
        learned = learned_node_ids(plan) if k == 0 else set()      # P12: "LEARNED" tag (routing memory)
        per_layer: dict[int, list[dict]] = {}
        for n in plan["nodes"]:
            per_layer.setdefault(lm[n["id"]], []).append(n)
        lane_nodes: dict[str, dict] = {}
        for layer_i in sorted(per_layer):
            members = per_layer[layer_i]
            row_w = len(members) * NODE_W + (len(members) - 1) * GAP_X
            for col, n in enumerate(members):
                res = res_by_id.get(n["id"])
                status = (res or {}).get("status", "pending")
                if status == "not_implemented":
                    status = "failed"
                nd = {"key": f"a{k}:{n['id']}", "kind": "node", "node_id": n["id"], "type": n["type"],
                      "tier": TIER.get(n["type"], "tool"), "label": n["type"].upper(),
                      "sub": _node_sub(n, res, models) + (" · cached" if result.get("cached") and res
                                                          and res.get("status") == "executed" and res.get("model")
                                                          else ""),
                      "x": mid - row_w / 2 + col * (NODE_W + GAP_X), "y": rows_top + layer_i * (NODE_H + GAP_Y),
                      "w": NODE_W, "h": NODE_H, "layer": layer_i, "lane": k,
                      "shape": "diamond" if n["type"] == "verify" else "rect",
                      "status": status, "latency_ms": (res or {}).get("latency_ms"),
                      "condition": _short_condition(n.get("condition")), "reason": (res or {}).get("reason", ""),
                      "answer": n["id"] == plan.get("answer_node"), "trigger": k == 0 and n["id"] == trigger,
                      "learned": n["id"] in learned}
                nodes_out.append(nd)
                lane_nodes[n["id"]] = nd
        # into the lane: PLAN pill (original) or the failed CHECK (escalation) feeds every source node
        for n in plan["nodes"]:
            deps = [d for d in n.get("depends_on", []) if d in lane_nodes]
            dst = lane_nodes[n["id"]]
            if not deps:
                edge(prev, dst, "escalation" if k else "flow", dst["status"])
            for d in deps:
                edge(lane_nodes[d], dst, "data", dst["status"])
        y = lane_top + lane_h + GAP_Y
        sub, st = _check_sub(att["evaluation"], mode)
        if k == 0 and esc and not esc.get("affordable", True):
            sub, st = f"{sub.split(' · ')[0]} · budget stop", "warn"
        chk = stage(f"s:check{k}", "CHECK", sub, st, lane=k if k else None)
        dependents = {d for n in plan["nodes"] for d in n.get("depends_on", [])}
        for n in plan["nodes"]:
            if n["id"] not in dependents:
                src = lane_nodes[n["id"]]
                edge(src, chk, "flow", src["status"] if src["status"] in ("skipped", "failed") else "executed")
        prev = chk

    term = result.get("termination_reason") or ""
    bad = result.get("low_confidence") or result.get("abstained") or term not in ("confidence_met",
                                                                                  "baseline_complete")
    fv = failure_view(result)
    out_sub = f"not answered · {fv['short']}" if fv else TERMINATION_TEXT.get(term, term or "finished")
    out = stage("s:output", "ANSWER", out_sub, "warn" if bad else "executed")
    edge(prev, out, "flow", "executed")
    return {"width": width, "height": y - GAP_Y + PAD_BOTTOM, "nodes": nodes_out, "edges": edges_out,
            "lanes": lanes}


def escalation_trigger(result: dict[str, Any], first: dict[str, Any]) -> str | None:
    """The node of the original plan that 'caused' the escalation: the verifier when its verdict failed,
    otherwise the answer node (or the last node that ran). It gets an amber ring in the pathway."""
    failed: set[str] = set()
    for e in result.get("escalations") or []:
        failed.update(e.get("failed_signals") or [])
    executed = [r for r in first["results"] if r["status"] == "executed"]
    if "verifier" in failed:
        for r in executed:
            if r["type"] == "verify":
                return r["node_id"]
    answer = first["plan"].get("answer_node")
    if any(r["node_id"] == answer for r in executed):
        return answer
    return executed[-1]["node_id"] if executed else None


def rects_overlap(a: dict, b: dict, margin: float = 0.0) -> bool:
    return not (a["x"] + a["w"] + margin <= b["x"] or b["x"] + b["w"] + margin <= a["x"]
                or a["y"] + a["h"] + margin <= b["y"] or b["y"] + b["h"] + margin <= a["y"])

# ---------------------------------------------------------------- replay timeline

REPLAY_MIN_MS, REPLAY_MAX_MS, REPLAY_TARGET_MS = 2500, 4000, 3200
STEP_FIXED_MS = 320          # analyze, plan, check, escalate, done
STEP_SKIPPED_MS = 180
STEP_NODE_MIN_MS = 220


_RELEVANCE = re.compile(r"relevance ([0-9.]+).*?-> (relevant|not relevant)")
_CHUNKS = re.compile(r"^(\d+) chunks")


def _node_line(node: dict, res: dict, plan_node: dict, escalation: bool) -> dict[str, str]:
    t = res["type"]
    tag = "↳ " if escalation else ""     # escalation steps are marked in the message column
    status = res["status"]
    if status == "skipped":
        cond = _short_condition(plan_node.get("condition")) or "not needed"
        return {"g": "○", "cls": "dim", "name": t, "text": f"{tag}skipped · {cond} is false", "right": ""}
    if status in ("failed", "not_implemented"):
        nf = node_failure(res) or error_view("unknown")
        text = f"{tag}failed · {nf['title']}"
        if res.get("fallback_from"):
            text += f" (backup {_provider(res.get('fallback_to'))} failed too)"
        elif res.get("retried_reason") == EMPTY_AFTER_REASONING:
            efforts = [a.get("reasoning_effort") or "default" for a in res.get("effort_attempts") or []]
            if len(efforts) == 2:
                text += f" → retried at {efforts[1]} → empty again"
        return {"g": "✗", "cls": "red", "name": t, "text": text,
                "right": fmt_ms(res.get("latency_ms")) if res.get("latency_ms") else ""}
    reason = res.get("reason") or ""
    if t == "retrieve":
        k = plan_node.get("params", {}).get("top_k", "?")
        m, c = _RELEVANCE.search(reason), _CHUNKS.search(reason)
        bits = [f"bm25 k={k}"]
        if c:
            bits.append(f"{c.group(1)} chunks")
        if m:
            bits.append(f"relevance {float(m.group(1)):.2f} · {m.group(2)}")
        if "MISSED" in reason:
            bits.append("missed a sub-question")
        text = " · ".join(bits)
    elif t == "calculator":
        text = reason[:90]
    elif t == "verify":
        m = re.search(r": (supported|unsupported|unsure)", reason)
        text = f"{model_label(res)} · verdict {m.group(1) if m else 'missing'}"
    elif t == "transcribe":
        a = res.get("audio") or {}
        text = f"{model_label(res)} · {fmt_seconds(a.get('duration_s'))} audio → {a.get('word_count', 0)} words"
    else:
        text = f"{model_label(res)} · {res.get('input_tokens', 0)}→{res.get('output_tokens', 0)} tok"
        if res.get("reasoning_tokens") is not None:
            text += f" ({res['reasoning_tokens']} reasoning)"
        if res.get("truncated"):
            text += " · TRUNCATED"
    if res.get("retried_reason") == EMPTY_AFTER_REASONING:
        efforts = [a.get("reasoning_effort") or "default" for a in res.get("effort_attempts") or []]
        text += (f" · ✗ ran out of space while thinking → retried at {efforts[1]} → answered" if len(efforts) == 2
                 else f" · {RETRIED_TAG.lower()}")
    if res.get("fallback_from"):
        text += (f" · {_provider(res.get('fallback_from'))} was "
                 f"{FALLBACK_WHY.get(res.get('fallback_reason') or '', 'unavailable')} → answered by backup "
                 f"({_provider(res.get('fallback_to'))})")
    right = fmt_ms(res.get("latency_ms")) if (res.get("latency_ms") or 0) > 0 else ""
    return {"g": "●", "cls": "green" if not escalation else "amber", "name": t, "text": tag + text, "right": right}


def _check_line(ev: dict | None, will_escalate: bool) -> dict[str, str]:
    if not ev or ev.get("score") is None:
        if ev:
            return {"g": "!", "cls": "amber", "name": "check", "text": ev.get("reason", "no answer to score"),
                    "right": ""}
        return {"g": "✓", "cls": "green", "name": "check", "text": "fixed pipeline · no confidence check",
                "right": ""}
    score, thr = ev["score"], ev["threshold"]
    if ev.get("accepted"):
        return {"g": "✓", "cls": "green", "name": "check",
                "text": f"confidence {score:.2f} ≥ {thr:.2f} · accepted", "right": ""}
    cmp = "<" if score < thr else "≥"
    blocked = ev.get("blocking_failures") or []
    tail = f" · blocked by {', '.join(blocked)}" if blocked else ""
    return {"g": "!", "cls": "amber", "name": "check",
            "text": f"confidence {score:.2f} {cmp} {thr:.2f}{tail}" + (" → escalate" if will_escalate else ""),
            "right": ""}


def build_replay(result: dict[str, Any], layout: dict[str, Any]) -> dict[str, Any]:
    """Ordered replay steps. Durations are proportional to the REAL node latencies, compressed so the whole replay
    lasts REPLAY_MIN_MS..REPLAY_MAX_MS. Displayed values (`right`, node badges) are always the real ones."""
    atts = attempts(result)
    cx = result.get("complexity")
    escalated = bool(result.get("escalation_count"))
    esc = (result.get("escalations") or [None])[0]
    edges_into: dict[str, list[str]] = {}
    for e in layout["edges"]:
        edges_into.setdefault(e["dst"], []).append(e["key"])

    raw: list[dict] = []      # each: kind, weight (ms) and payload
    if cx:
        bits = [f"complexity {cx['score']:.2f}", cx["category"]]
        if cx.get("needs_retrieval"):
            bits.append("needs retrieval")
        if cx.get("needs_tool"):
            bits.append("needs a tool")
        if cx.get("needs_verification"):
            bits.append("verify")
        analyze = {"g": ">", "cls": "", "name": "analyze", "text": " · ".join(bits), "right": ""}
    else:
        analyze = {"g": ">", "cls": "", "name": "analyze", "text": f"fixed pipeline ({result.get('mode')})",
                   "right": ""}
    raw.append({"stage": "analyze", "fixed": True, "node": "s:analyze", "line": analyze})
    if atts:
        p = atts[0]["plan"]
        budget = (p.get("budget") or {}).get("preset", "?")
        verify = "verify required" if p.get("verification_required") else "no verifier"
        raw.append({"stage": "plan", "fixed": True, "node": "s:plan",
                    "line": {"g": ">", "cls": "", "name": "plan",
                             "text": f"{len(p['nodes'])} nodes · budget {budget} · {verify}", "right": ""}})
        mv = memory_view(result)
        if mv:                 # P12: what routing memory did (only when it was consulted)
            raw.append({"stage": "plan", "fixed": True,
                        "line": {"g": "★" if mv["changed"] else ">", "cls": "amber" if mv["changed"] else "",
                                 "name": "memory", "text": mv["line"] + (" · LEARNED" if mv["changed"] else ""),
                                 "right": ""}})

    for att in atts:
        is_esc = att["index"] > 0
        plan_nodes = {n["id"]: n for n in att["plan"]["nodes"]}
        if is_esc:
            raw.append({"stage": "escalate", "fixed": True,
                        "line": {"g": "!", "cls": "amber", "name": "escalate",
                                 "text": (esc or {}).get("action") or "amended plan", "right": ""}})
        for res in att["results"]:
            key = f"a{att['index']}:{res['node_id']}"
            step = {"stage": "escalate" if is_esc else "execute", "node": key, "kind": "node",
                    "state": res["status"], "edges": edges_into.get(key, []),
                    "line": _node_line({}, res, plan_nodes.get(res["node_id"], {}), is_esc)}
            if res["status"] == "executed" and (res.get("latency_ms") or 0) > 0:
                step["latency"] = float(res["latency_ms"])
            else:
                step["fixed_ms"] = STEP_SKIPPED_MS if res["status"] == "skipped" else STEP_NODE_MIN_MS
            raw.append(step)
        will_escalate = att["index"] == 0 and escalated
        ev = att["evaluation"]
        if ev is not None or result.get("mode") != "adaptive":
            check = _check_line(ev, will_escalate)
        else:
            check = {"g": "!", "cls": "amber", "name": "check", "text": "no confidence score recorded", "right": ""}
        raw.append({"stage": "check", "fixed": True, "node": f"s:check{att['index']}", "line": check})
        if att["index"] == 0 and esc and not esc.get("affordable", True):
            raw.append({"stage": "check", "fixed": True,
                        "line": {"g": "!", "cls": "amber", "name": "budget",
                                 "text": f"escalation refused · {esc.get('reason', '')}", "right": ""}})

    m = run_metrics(result)
    conf = result.get("confidence")
    done_bits = [f"confidence {conf:.2f}" if conf is not None else "no confidence score",
                 f"total {fmt_ms(m.get('total_latency_ms'))}", fmt_usd(m.get("estimated_cost_usd"))]
    term = result.get("termination_reason") or ""
    bad = result.get("low_confidence") or result.get("abstained") or term not in ("confidence_met",
                                                                                  "baseline_complete")
    fv = failure_view(result)
    if fv:      # plain words first: what went wrong, then the numbers
        done_bits = [f"not answered · {fv['title']}", *done_bits[1:]]
    if result.get("cached"):   # the steps above are the ORIGINAL run; this request was answered from the cache
        done_bits.append(f"original run · this time answered instantly from the cache ({cache_age(result)} old): "
                         "0 calls, $0")
    raw.append({"stage": "done", "fixed": True, "node": "s:output",
                "line": {"g": "✗" if fv else "!" if bad else "✓", "cls": "red" if fv else "amber" if bad else "green",
                         "name": "done",
                         "text": " · ".join(done_bits) + ("" if fv else f" · {TERMINATION_TEXT.get(term, term)}"),
                         "right": ""}})

    # ---- timing: fixed steps + latency-proportional model steps, then scale into [MIN, MAX]
    fixed_total = sum(STEP_FIXED_MS if s.get("fixed") else s.get("fixed_ms", 0) for s in raw if "latency" not in s)
    lat_total = sum(s["latency"] for s in raw if "latency" in s)
    n_lat = sum(1 for s in raw if "latency" in s)
    room = max(REPLAY_TARGET_MS - fixed_total, n_lat * STEP_NODE_MIN_MS)
    durs = []
    for s in raw:
        if "latency" in s:
            durs.append(max(STEP_NODE_MIN_MS, room * s["latency"] / lat_total) if lat_total else STEP_NODE_MIN_MS)
        elif s.get("fixed"):
            durs.append(STEP_FIXED_MS)
        else:
            durs.append(s["fixed_ms"])
    total = sum(durs)
    scale = 1.0
    if total > REPLAY_MAX_MS:
        scale = REPLAY_MAX_MS / total
    elif total < REPLAY_MIN_MS:
        scale = REPLAY_MIN_MS / total
    t = 0.0
    steps = []
    for s, d in zip(raw, durs):
        d = d * scale
        node = s.get("node")
        edges = s["edges"] if "edges" in s else edges_into.get(node, []) if node else []
        steps.append({"t": round(t), "dur": round(d), "stage": s["stage"], "node": node,
                      "kind": s.get("kind", "stage" if node else None),
                      "state": s.get("state"), "edges": edges, "line": s["line"],
                      "real_ms": s.get("latency")})
        t += d
    stages = ["analyze", "plan", "execute", "check"] + (["escalate"] if escalated else []) + ["done"]
    return {"steps": steps, "total_ms": round(t), "stages": stages,
            "termination": TERMINATION_TEXT.get(term, term)}


# ---------------------------------------------------------------- request / metrics / answer

def title_view(text: str, limit: int = 160) -> dict[str, Any]:
    t = " ".join((text or "").split())
    truncated = len(t) > limit
    if truncated:
        cut = t[:limit].rsplit(" ", 1)[0]
        t = cut.rstrip(",;:.") + "…"
    return {"text": t, "question": (text or "").strip().endswith("?"), "truncated": truncated}


def metric_strip(result: dict[str, Any]) -> list[dict[str, Any]]:
    cx = result.get("complexity") or {}
    m = run_metrics(result)          # a cached answer shows the ORIGINAL run's numbers, labelled as such
    cached = bool(result.get("cached"))
    term = result.get("termination_reason") or ""
    stopped_early = term not in ("confidence_met", "baseline_complete", "")
    lat = m.get("total_latency_ms")
    failed = is_failed(result)
    if result.get("confidence") is not None:
        conf_text, conf_sub = None, "heuristic" + (" · low" if result.get("low_confidence") else "")
    elif failed:
        conf_text, conf_sub = "none", "no answer to score"
    else:
        conf_text, conf_sub = "none", "fixed pipeline: not scored" if not cx else "not scored"
    return [
        {"label": "COMPLEXITY", "value": cx.get("score"), "decimals": 2, "prefix": "", "suffix": "",
         "text": "n/a", "sub": cx.get("category", "fixed pipeline").replace("_", " ") if cx
         else "fixed pipeline: not estimated"},
        {"label": "LATENCY", "value": None if lat is None else lat / 1000, "decimals": 2, "prefix": "",
         "suffix": " s", "sub": ("original run · now instant" if cached else
                                 f"{m.get('model_calls', 0)} model call{'' if m.get('model_calls', 0) == 1 else 's'}")},
        {"label": "EST. COST", "value": m.get("estimated_cost_usd"), "decimals": 6, "prefix": "$", "suffix": "",
         "sub": "original run · now $0, 0 calls" if cached else "at reference prices"},
        {"label": "CONFIDENCE", "value": result.get("confidence"), "decimals": 2, "prefix": "", "suffix": "",
         "text": conf_text, "sub": conf_sub},
        {"label": "ESCALATIONS", "value": result.get("escalation_count", 0), "decimals": 0, "prefix": "",
         "suffix": "", "sub": TERMINATION_TEXT.get(term, term) if stopped_early else ""},
    ]


CITATION = re.compile(r"\[(\d{2}_[a-z0-9_]+:\d+)\]")


def answer_view(result: dict[str, Any]) -> dict[str, Any]:
    """Final answer + inline tool results + the low-confidence label (never hidden)."""
    text = result.get("final_answer") or ""
    text = CITATION.sub(lambda mt: f"`[{mt.group(1)}]`", text)       # citations render in mono
    tools = []
    final_pid = result.get("final_answer_plan_id")
    for att in attempts(result):
        if final_pid and att["plan"]["plan_id"] != final_pid:
            continue
        for r in att["results"]:
            if r["type"] == "calculator" and r["status"] == "executed":
                tools.append(f"CALCULATOR · {r.get('reason', '')}")
            if r["type"] == "retrieve" and r["status"] == "executed":
                chunks = re.search(r"\(([^)]*)\)", r.get("reason", ""))
                if chunks:
                    tools.append(f"SOURCES · {chunks.group(1)}")
    warn = None
    fv = failure_view(result)
    if fv:      # no answer: the failure card says why (plain words + the raw error), so no warning line
        return {"text": "", "tools": tools, "warning": None, "mock": bool(result.get("mock")), "failure": fv,
                "retried": False, "tags": [], "cached": bool(result.get("cached"))}
    if result.get("low_confidence"):
        ev = final_evaluation(result)
        reason = TERMINATION_TEXT.get(result.get("termination_reason", ""), "")
        if ev and ev.get("reason"):
            reason += " · " + ev["reason"]
        warn = "LOW CONFIDENCE · " + reason
    if result.get("error"):
        warn = (warn + " · " if warn else "") + "ERROR · " + str(result["error"])[:200]
    tags = answer_tags(result)
    notes = [t for t in tags if t["type"] in ("truncated", "escalation_failed", "budget_exhausted")]
    lines = [TRUNCATED_TEXT if t["type"] == "truncated" else t["text"] for t in notes]
    backup = backup_notice(result)
    if backup:      # a full sentence instead of a small tag: the judge should notice another AI answered
        lines.insert(0, backup)
        notes += [t for t in tags if t["type"] == "fallback_used"]
    return {"text": text, "tools": tools, "warning": warn, "mock": bool(result.get("mock")), "failure": None,
            "retried": retried_lower(result, final_pid), "tags": [t for t in tags if t not in notes],
            "notes": lines, "cached": bool(result.get("cached"))}


def confidence_view(result: dict[str, Any]) -> dict[str, Any] | None:
    ev = final_evaluation(result)
    if not ev:
        return None
    signals = [{"name": s["name"], "value": s["value"], "weight": s["weight"], "passed": s.get("passed"),
                "blocking": s.get("blocking", False), "detail": s.get("detail", "")}
               for s in ev["signals"] if s.get("applies")]
    earlier = []
    for e in result.get("evaluations") or []:
        if e is not ev and e.get("plan_id") != ev.get("plan_id") and e.get("score") is not None:
            earlier.append({"score": e["score"], "accepted": e.get("accepted"), "reason": e.get("reason", "")})
    first = next((e for e in result.get("evaluations") or [] if e), None)
    return {"score": ev.get("score"), "threshold": ev.get("threshold"), "accepted": ev.get("accepted"),
            "reason": ev.get("reason", ""), "signals": signals,
            "not_applicable": [s["name"] for s in ev["signals"] if not s.get("applies")], "earlier": earlier,
            # Final Prompt 6: learned confidence of the final answer, VoC arithmetic after the FIRST answer
            "learned": learned_view(ev.get("learned")), "voc": voc_view((first or {}).get("voc"))}


def learned_view(lc: dict[str, Any] | None) -> dict[str, Any] | None:
    """Final Prompt 6: the learned confidence (a probability calibrated on dev) and its top reasons."""
    if not lc:
        return None
    return {"p": lc.get("probability"), "tier": lc.get("tier"), "prior": lc.get("prior_p"),
            "decides": bool(lc.get("decides")), "model_id": lc.get("model_id"), "label": lc.get("label"),
            "reasons": [{"label": r.get("label", ""), "delta": r.get("delta", 0.0),
                         "text": f"{r.get('label', '')} {r.get('delta', 0.0):+.2f}"} for r in lc.get("reasons") or []]}


def voc_view(v: dict[str, Any] | None) -> dict[str, Any] | None:
    """Final Prompt 6: the expected-gain arithmetic, one row per higher tier, in plain numbers."""
    if not v:
        return None
    q, lam = v.get("q", 0.0), v.get("cost_penalty", 0.0)
    rows = []
    for c in v.get("candidates") or []:
        rows.append({"tier": c["tier"], "chosen": c["tier"] == v.get("choice"),
                     "p_u": f"{q:.2f} × {c['p_right_if_right']:.2f} + {1 - q:.2f} × {c['p_right_if_wrong']:.2f} = "
                            f"{c['p_u']:.2f}",
                     "gain": f"{c['gain']:+.2f}", "cost": f"${c['cost']:.6f} × {lam:g} = {c['penalty']:.2f}",
                     "net": f"{c['net']:+.2f}", "positive": c["net"] > 0})
    return {"from": v.get("from_tier"), "q": q, "lambda": lam, "lambda_source": v.get("lambda_source", ""),
            "choice": v.get("choice"), "sentence": v.get("sentence", ""), "rows": rows,
            "decides": bool(v.get("decides"))}


def node_rows(result: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for att in attempts(result):
        for r in att["results"]:
            rows.append({"plan": "escalation" if att["index"] else "original", "node": r["node_id"],
                         "type": r["type"], "model": model_label(r) or ("no model (tool)" if r["type"] in
                                                                         ("retrieve", "calculator") else "not run"),
                         "tokens in": r.get("input_tokens", 0), "tokens out": r.get("output_tokens", 0),
                         "latency ms": round(r.get("latency_ms") or 0.0, 1),
                         "est. cost $": r.get("cost_usd", 0.0), "status": r["status"],
                         "note": _row_note(r)})
    return rows


def _row_note(r: dict[str, Any]) -> str:
    nf = node_failure(r)
    if nf:
        return nf["title"]
    if r.get("type") == "transcribe" and r.get("audio"):
        a = r["audio"]
        return (f"{fmt_seconds(a.get('duration_s'))} audio, billed {fmt_seconds(a.get('billed_s'))}, "
                f"{a.get('word_count', 0)} words")
    if r.get("fallback_from"):
        parts = [f"{_provider(a.get('provider'))}: {a.get('output_tokens', 0)} tok, {fmt_usd(a.get('cost_usd'))}"
                 for a in r.get("fallback_attempts") or []]
        return fallback_tag(r) + (" · " + " → ".join(parts) if parts else "")
    if r.get("retried_reason") == EMPTY_AFTER_REASONING:
        parts = [f"{a.get('reasoning_effort') or 'default'}: {a.get('output_tokens', 0)} tok, "
                 f"{fmt_usd(a.get('cost_usd'))}{' (empty)' if a.get('empty') else ''}"
                 for a in r.get("effort_attempts") or []]
        return RETRIED_TAG + (" · " + " → ".join(parts) if parts else "")
    return ""


# ---------------------------------------------------------------- deltas / compare

def delta(new: float | None, base: float | None) -> dict[str, Any]:
    """Change from `base` (fixed pipeline) to `new` (NeuroRoute). Lower is better for every compared metric.
    better: True / False / None (tie or unknown). pct is None when base is 0 and new is not."""
    if new is None or base is None:
        return {"diff": None, "pct": None, "better": None}
    diff = new - base
    if base == 0:
        pct = 0.0 if new == 0 else None
    else:
        pct = diff / abs(base) * 100.0
    better = None if math.isclose(new, base, rel_tol=1e-9, abs_tol=1e-12) else (new < base)
    return {"diff": diff, "pct": pct, "better": better}


def _signed(x: float, unit: str, decimals: int = 0) -> str:
    sign = MINUS if x < 0 else "+"
    return f"{sign}{abs(x):,.{decimals}f}{unit}"


def delta_text(d: dict[str, Any], kind: str) -> str:
    """'−62% COST', '−0.8 s', '+1 CALL', 'SAME'."""
    if d["diff"] is None:
        return NOT_RECORDED.upper()
    if d["better"] is None:
        return "SAME"
    if kind == "latency":
        return _signed(d["diff"] / 1000, " s", 2)
    if kind in ("cost", "tokens"):
        if d["pct"] is None:
            return _signed(d["diff"], "", 6 if kind == "cost" else 0) + (" COST" if kind == "cost" else " TOK")
        return _signed(d["pct"], "%", 0) + (" COST" if kind == "cost" else " TOKENS")
    unit = {"calls": " CALL", "nodes": " NODE"}.get(kind, "")
    n = abs(d["diff"])
    return _signed(d["diff"], unit + ("S" if n != 1 and unit else ""), 0)


def nodes_run(result: dict[str, Any]) -> int:
    return sum(1 for r in result.get("node_results") or [] if r["status"] == "executed")


def compare_rows(adaptive: dict[str, Any], baseline: dict[str, Any]) -> list[dict[str, Any]]:
    """Each side's numbers (a CACHED side shows its original run's numbers, so it never looks faster or cheaper
    than a fresh run). If a side failed, the deltas say "not comparable" instead of a number."""
    a, b = run_metrics(adaptive), run_metrics(baseline)
    failed = [name for name, r in (("NeuroRoute", adaptive), ("fixed pipeline", baseline)) if is_failed(r)]
    not_comparable = ("NOT COMPARABLE: " + " AND ".join(failed).upper() + " FAILED") if failed else None
    spec = [
        ("LATENCY", "latency", a.get("total_latency_ms"), b.get("total_latency_ms"), fmt_ms),
        ("EST. COST", "cost", a.get("estimated_cost_usd"), b.get("estimated_cost_usd"), fmt_usd),
        ("TOKENS IN", "tokens", a.get("input_tokens"), b.get("input_tokens"), fmt_int),
        ("TOKENS OUT", "tokens", a.get("output_tokens"), b.get("output_tokens"), fmt_int),
        ("MODEL CALLS", "calls", a.get("model_calls"), b.get("model_calls"), fmt_int),
        ("NODES RUN", "nodes", nodes_run(adaptive), nodes_run(baseline), fmt_int),
    ]
    rows = []
    for label, kind, av, bv, fmt in spec:
        d = delta(av, bv)
        top = max(av or 0, bv or 0)
        rows.append({"label": label, "kind": kind, "a": av, "b": bv, "a_text": fmt(av), "b_text": fmt(bv),
                     "a_frac": (av or 0) / top if top else 0.0, "b_frac": (bv or 0) / top if top else 0.0,
                     "delta": not_comparable or delta_text(d, kind), "better": None if not_comparable else d["better"]})
    return rows


# ---------------------------------------------------------------- why this path

def _decisions(plan: dict | None) -> dict[str, dict]:
    return {d["decision"]: d for d in (plan or {}).get("routing_decisions") or []}


def _start_answer(result: dict[str, Any]) -> dict[str, str] | None:
    """P12 'Why did it start here?': the starting tier and what routing memory had to do with it.
    Adaptive requests only (a fixed pipeline has no starting choice)."""
    if result.get("mode") not in (None, "adaptive") or not result.get("plan"):
        return None
    mv = memory_view(result)
    if mv is None:
        return {"q": "Why did it start here?", "rule": "",
                "a": "Routing memory was not used for this request (switched off), so the starting tier comes from "
                     "the rules alone."}
    rule = mv["rule_tier"]
    if mv["changed"]:
        verb = "needed one tier more" if mv["action"] == "skip_ahead" else "were accepted first time one tier lower"
        a = (f"LEARNED. The rules chose {rule}. {len(mv['support_ids'])} similar past requests "
             f"({', '.join(mv['support_ids'])}) {verb}, so routing memory started this one at {mv['planned_tier']}"
             f" ({MEMORY_ACTION.get(mv['action'], mv['action'])}). Memory moves at most one tier and only uses "
             f"the router's own outcomes, never benchmark grades.")
    elif mv["memory_tier"]:
        a = (f"Routing memory asked for {mv['memory_tier']}, but the budget did not allow it, so the plan starts at "
             f"{mv['planned_tier'] or rule}.")
    elif rule is None:
        a = ("Routing memory was consulted, but it never changes image plans (one vision model) or bare arithmetic "
             "(no model call).")
    elif mv["n_similar"]:
        a = (f"Routing memory found {mv['n_similar']} similar past request{'' if mv['n_similar'] == 1 else 's'}, "
             f"but not enough agreeing evidence to move the tier, so the rules' choice ({rule}) stands.")
    else:
        a = f"Routing memory found no similar past request, so the rules' choice ({rule}) stands."
    return {"q": "Why did it start here?", "a": a, "rule": mv["reason"]}


def why_questions(result: dict[str, Any], models: dict[str, str] | None = None) -> list[dict[str, str]]:
    """Plain questions answered only from the plan's real routing reasons and the confidence checks.
    A question that does not apply to this request is left out."""
    models = models or {}
    plan = result.get("plan")
    if not plan:
        return []
    dec = _decisions(plan)
    cx = result.get("complexity") or {}
    atts = attempts(result)
    first_results = {r["node_id"]: r for r in atts[0]["results"]} if atts else {}
    out: list[dict[str, str]] = []

    md = dec.get("model")
    if md:
        choice = md["choice"]
        model_name = ""
        ans_node = next((n for n in plan["nodes"] if n["id"] == plan.get("answer_node")), None)
        if ans_node:
            r = first_results.get(ans_node["id"])
            model_name = model_label(r) or models.get(ans_node["type"], "")
        who = TIER_WORD.get(choice, choice.replace("_", " "))
        a = (f"The estimator scored this request {cx['score']:.2f} ({cx['category'].replace('_', ' ')}), "
             if cx else "")
        a += f"so the planner sent it to {who}" + (f" ({model_name})" if model_name else "") + "."
        feats = [r for r in cx.get("reasons", []) if "->" not in r][:3]
        if feats:
            a += " Signals: " + "; ".join(feats) + "."
        out.append({"q": "Why this model?", "a": a, "rule": md["reason"]})

    start = _start_answer(result)
    if start:
        out.append(start)

    rd = dec.get("retrieval")
    if rd:
        if rd["choice"] == "skip":
            out.append({"q": "Why no retrieval?",
                        "a": "The question does not look like it needs the company documents, so no search ran "
                             "and no document text was added to the prompt.", "rule": rd["reason"]})
        else:
            k = next((n.get("params", {}).get("top_k") for n in plan["nodes"] if n["type"] == "retrieve"), None)
            a = f"A quick keyword (BM25) search of the documents matched well enough, so the plan reads the top {k} " \
                f"chunks before answering."
            r = next((r for r in atts[0]["results"] if r["type"] == "retrieve"), None) if atts else None
            if r and r["status"] == "executed":
                m = _RELEVANCE.search(r.get("reason", ""))
                if m:
                    a += f" The search came back {m.group(2)} (relevance {float(m.group(1)):.2f})."
            out.append({"q": "Why retrieval?", "a": a, "rule": rd["reason"]})

    td = dec.get("tool")
    if td and td["choice"] != "skip":
        a = ("The question contains a calculation. A model only extracts the expression; a safe calculator "
             "computes it, so no model does the arithmetic.")
        r = next((r for r in atts[-1]["results"] if r["type"] == "calculator"), None) if atts else None
        if r and r["status"] == "executed":
            a += f" Result: {r.get('reason', '')}."
        elif r and r["status"] == "failed":
            a += " The calculator failed here, so the fallback branch answered instead."
        out.append({"q": "Why the calculator?", "a": a, "rule": td["reason"]})

    vd = dec.get("verification")
    if vd and vd["choice"] != "skip":
        a = "An independent model" + (f" ({models['verify']})" if models.get("verify") else "") + \
            " checks the answer against the evidence before it is accepted."
        r = next((r for r in reversed(result.get("node_results") or []) if r["type"] == "verify"
                  and r["status"] == "executed"), None)
        if r:
            m = re.search(r": (supported|unsupported|unsure)", r.get("reason", ""))
            a += f" Its verdict: {m.group(1) if m else 'missing'}."
        out.append({"q": "Why verify?", "a": a, "rule": vd["reason"]})

    esc = (result.get("escalations") or [None])[0]
    first_ev = atts[0]["evaluation"] if atts else None
    term = result.get("termination_reason") or ""
    if result.get("escalation_count") and esc:
        a = ""
        if first_ev and first_ev.get("score") is not None:
            a = f"The first answer scored {first_ev['score']:.2f} but was not accepted. "
        a += f"Failed check: {', '.join(esc.get('failed_signals') or [])}. "
        a += f"The router made one fix: {'; '.join(esc.get('fixes') or [esc.get('action', '')])}."
        out.append({"q": "Why escalate?", "a": a, "rule": esc.get("reason", "")})
    else:
        ev = final_evaluation(result)
        if esc and not esc.get("affordable", True):
            a = (f"The check failed ({', '.join(esc.get('failed_signals') or [])}) and the fix did not fit the "
                 f"budget, so NeuroRoute kept the best answer and marked it low confidence instead of overspending.")
            out.append({"q": "Why stop here?", "a": a, "rule": esc.get("reason", "")})
        elif ev and ev.get("score") is not None:
            if ev.get("accepted"):
                a = (f"The answer scored {ev['score']:.2f} against a threshold of {ev['threshold']:.2f} and no "
                     f"blocking check failed, so it was accepted without escalating.")
            else:
                a = (f"The answer was not accepted ({ev.get('reason', '')}), and the router stopped: "
                     f"{TERMINATION_TEXT.get(term, term)}.")
            out.append({"q": "Why stop here?", "a": a, "rule": ev.get("reason", "")})
    return out


def why_cards(result: dict[str, Any], models: dict[str, str] | None = None) -> list[dict[str, Any]]:
    """The same real reasons as why_questions, told as three statement cards: MODEL, CONTEXT & TOOLS, OUTCOME."""
    qs = {q["q"]: q for q in why_questions(result, models)}
    if not result.get("plan"):
        return []
    atts = attempts(result)
    plan = result["plan"]
    ans = next((n for n in plan["nodes"] if n["id"] == plan.get("answer_node")), None)
    ans_type = (ans or {}).get("type", "")
    cards: list[dict[str, Any]] = []

    m = qs.get("Why this model?")
    _, model_name = answer_model({**result, "final_answer_plan_id": plan.get("plan_id")})
    start = qs.get("Why did it start here?")
    mv = memory_view(result)
    cards.append({"kicker": ("MODEL · FIRST CHOICE" if result.get("escalation_count") else "MODEL")
                  + (" · LEARNED" if mv and mv["changed"] else ""),
                  "tone": TIER.get(ans_type, "tool"),
                  "headline": TIER_LABEL.get(ans_type, ans_type.replace("_", " ") or "No model answered"), "sub": model_name,
                  "text": (m or {}).get("a") or "The fixed pipeline always uses the strong model.",
                  "items": [{"title": start["q"], "text": start["a"], "rule": start["rule"]}] if start else [],
                  "rule": (m or {}).get("rule", "")})

    items = []
    for q, title in (("Why retrieval?", "Retrieval"), ("Why no retrieval?", "No retrieval"),
                     ("Why the calculator?", "Calculator"), ("Why verify?", "Verifier")):
        if q in qs:
            items.append({"title": title, "text": qs[q]["a"], "rule": qs[q]["rule"]})
    if any(n["type"] == "vision" for n in plan["nodes"]):
        items.append({"title": "Vision", "text": "The request carries an image, so it goes only to the vision "
                                                 "model.", "rule": ""})
    has_audio = any(n["type"] == "transcribe" for n in plan["nodes"])
    if has_audio:
        audio_rule = _decisions(plan).get("audio", {}).get("reason", "")
        items.insert(0, {"title": "Audio", "text": "Audio detected → transcribed first, then routed as text.",
                         "rule": audio_rule})
    used = [t for t, on in (("audio", has_audio), ("Documents", "Why retrieval?" in qs),
                            ("calculator", "Why the calculator?" in qs), ("verifier", "Why verify?" in qs),
                            ("image", any(i["title"] == "Vision" for i in items)))
            if on]
    headline = " + ".join(used) if used else "Model only"
    cards.append({"kicker": "CONTEXT & TOOLS", "tone": "tool", "headline": headline[:1].upper() + headline[1:],
                  "sub": "", "text": "" if items else "No documents, tools or checks were needed.",
                  "items": items, "rule": ""})

    esc = (result.get("escalations") or [None])[0]
    if "Why escalate?" in qs:
        amended = atts[1]["plan"] if len(atts) > 1 else {}
        a_node = next((n for n in amended.get("nodes", []) if n["id"] == amended.get("answer_node")), None)
        sub = f"to the {TIER_LABEL.get(a_node['type'], '').lower()}" if a_node else ""
        q, headline, tone = qs["Why escalate?"], "Escalated once", "esc"
    elif "Why stop here?" in qs:
        q = qs["Why stop here?"]
        ev = final_evaluation(result)
        if esc and not esc.get("affordable", True):
            headline, tone, sub = "Stopped by the budget", "warn", "kept the best answer"
        elif ev and ev.get("accepted"):
            headline, tone, sub = "Accepted first time", "ok", f"{ev['score']:.2f} ≥ {ev['threshold']:.2f}"
        else:
            headline, tone, sub = "Not accepted", "warn", TERMINATION_TEXT.get(result.get("termination_reason", ""), "")
    else:
        q, headline, tone, sub = {"a": "", "rule": ""}, "Finished", "ok", ""
    cards.append({"kicker": "OUTCOME", "tone": tone, "headline": headline, "sub": sub, "text": q["a"], "items": [],
                  "rule": q.get("rule", "")})
    return cards


# ---------------------------------------------------------------- headlines (every one built from real values)

def answer_model(result: dict[str, Any]) -> tuple[str, str]:
    """(node type, short model name) of the node that produced the final answer."""
    atts = attempts(result)
    pid = result.get("final_answer_plan_id")
    chosen = next((a for a in atts if a["plan"]["plan_id"] == pid), atts[-1] if atts else None)
    if not chosen:
        return "", ""
    by_id = {r["node_id"]: r for r in chosen["results"]}
    r = by_id.get(chosen["plan"].get("answer_node"))
    if not r or r["status"] != "executed":
        r = next((x for x in reversed(chosen["results"]) if x["status"] == "executed" and x.get("model")
                  and x["type"] != "verify"), None)
    return ((r or {}).get("type", ""), model_label(r))


def answer_headline(result: dict[str, Any]) -> dict[str, str]:
    """'Answered by gpt-oss-120b · high' or 'Not answered: The free AI service is busy' (never a bare dash)."""
    fv = failure_view(result)
    if fv:
        return {"lead": "Not answered: ", "emph": fv["title"], "tail": ""}
    a_type, a_model = answer_model(result)
    who = a_model or TIER_WORD.get(a_type) or ("the calculator" if a_type == "calculator" else "a model whose name "
                                                                                                 "was not recorded")
    return {"lead": "Answered by ", "emph": who, "tail": ""}


def pathway_headline(result: dict[str, Any]) -> dict[str, str]:
    res = result.get("node_results") or []
    ran = sum(1 for r in res if r["status"] == "executed")
    skipped = sum(1 for r in res if r["status"] == "skipped")
    failed = sum(1 for r in res if r["status"] in ("failed", "not_implemented"))
    lead = f"{ran} {'node' if ran == 1 else 'nodes'} ran"
    lead += f", {skipped} skipped" if skipped else ""
    lead += f", {failed} failed" if failed else ""
    term = result.get("termination_reason") or ""
    if result.get("escalation_count"):
        emph = "escalated once"
    elif term == "budget_exhausted":
        emph = "stopped by the budget"
    elif term == "baseline_complete":
        emph = "fixed pipeline"
    elif term == "confidence_met":
        emph = "accepted first time"
    else:
        emph = TERMINATION_TEXT.get(term, term or "finished")
    return {"lead": lead + " · ", "emph": emph, "tail": ""}


def confidence_headline(cv: dict[str, Any] | None) -> dict[str, str]:
    if not cv or cv.get("score") is None:
        return {"lead": "", "emph": "No confidence score", "tail": ""}
    return {"lead": "Scored ", "emph": f"{cv['score']:.2f}", "tail": f" against a {cv['threshold']:.2f} bar"}


def compare_headline(adaptive: dict[str, Any], baseline: dict[str, Any]) -> dict[str, str]:
    fa, fb = failure_view(adaptive), failure_view(baseline)
    if fa and fb:
        return {"lead": "", "emph": "Neither side answered", "tail": " · the numbers below are what each one used"}
    if fb:
        return {"lead": "Only NeuroRoute answered · ", "emph": "the fixed pipeline did not", "tail": f": {fb['title']}"}
    if fa:
        return {"lead": "Only the fixed pipeline answered · ", "emph": "NeuroRoute did not", "tail": f": {fa['title']}"}
    a, b = run_metrics(adaptive), run_metrics(baseline)
    c = delta(a.get("estimated_cost_usd"), b.get("estimated_cost_usd"))
    lat = delta(a.get("total_latency_ms"), b.get("total_latency_ms"))
    if c["diff"] is None or c["better"] is None:
        cost = "the same cost"
    elif c["pct"] is None:
        cost = "cheaper" if c["better"] else "dearer"
    else:
        cost = f"{abs(c['pct']):.0f}% {'cheaper' if c['better'] else 'dearer'}"
    if lat["diff"] is None or lat["better"] is None:
        speed = "the same speed"
    else:
        speed = f"{fmt_ms(abs(lat['diff']))} {'faster' if lat['better'] else 'slower'}"
    return {"lead": "", "emph": cost, "tail": f", {speed} than the fixed pipeline"}


# ================================================================ BENCHMARK (results/<run>/ files)
# Inputs are the run's own files, already parsed: run.json, summary.json, raw/results.jsonl rows.
# "The fixed pipeline" always means baseline_strong (one call to the strong model, no routing).

FIXED = "baseline_strong"
MODE_ORDER = ("adaptive", "baseline_strong", "baseline_medium", "baseline_small")
MODE_LABEL = {"adaptive": "NeuroRoute", "baseline_strong": "Fixed · strong", "baseline_medium": "Fixed · medium",
              "baseline_small": "Fixed · small", "oracle": "Oracle"}
CATEGORY_ORDER = ("simple", "factual", "retrieval", "math", "vision", "complex")


def run_modes(summary: dict[str, Any]) -> list[str]:
    """The modes this run has, in display order (runs before P8 have no baseline_medium)."""
    have = set(summary.get("modes") or []) | set(summary.get("metrics") or {})
    return [m for m in MODE_ORDER if m in have] or list(MODE_ORDER)


def default_run(runs: list[dict[str, Any]]) -> str | None:
    """Newest REAL run (by its created time). A mock run is never the default; None if there is no real run."""
    real = [r for r in runs if not r.get("mock")]
    if not real:
        return None
    return max(real, key=lambda r: (r.get("created") or "", r.get("run_id") or ""))["run_id"]


def run_label(run: dict[str, Any]) -> str:
    n = run.get("total_cases")
    tag = "MOCK" if run.get("mock") else "REAL"
    day = (run.get("created") or "")[:10]
    return " · ".join(x for x in (run.get("run_id", "?"), f"{n} cases" if n is not None else "", day, tag) if x)


def _m(summary: dict[str, Any], mode: str) -> dict[str, Any]:
    return (summary.get("metrics") or {}).get(mode) or {}


def _correct_count(m: dict[str, Any]) -> int | None:
    if m.get("accuracy") is None or not m.get("graded"):
        return None
    return round(m["accuracy"] * m["graded"])


def pct(x: float | None, decimals: int = 0) -> str:
    return NOT_RECORDED if x is None else f"{x * 100:.{decimals}f}%"


def bench_lead(summary: dict[str, Any]) -> dict[str, str]:
    """The lead sentence, written only from the summary numbers. Worse results are said plainly."""
    a, f = _m(summary, "adaptive"), _m(summary, FIXED)
    n = summary.get("paired_cases") or a.get("n") or 0
    c = delta(a.get("avg_estimated_cost_usd"), f.get("avg_estimated_cost_usd"))
    if c["diff"] is None:
        cost = "had no cost figure to compare"
    elif c["better"] is None:
        cost = "cost the same as the fixed pipeline"
    elif c["pct"] is None:      # the fixed pipeline cost $0
        cost = "cost more than the fixed pipeline"
    else:
        cost = f"cost {abs(c['pct']):.0f}% {'less' if c['better'] else 'more'} than the fixed pipeline"
    ka, kf = _correct_count(a), _correct_count(f)
    if ka is None or kf is None:
        acc = ", but accuracy could not be compared"
    elif ka > kf:
        acc = f", with {pct(a['accuracy'])} accuracy against its {pct(f['accuracy'])}."
    elif ka < kf:
        acc = f", but was less accurate: {pct(a['accuracy'])} against its {pct(f['accuracy'])}."
    else:
        acc = f", with the same accuracy ({pct(a['accuracy'])})."
    return {"lead": f"Across {n} cases, NeuroRoute ", "emph": cost, "tail": acc}


def bench_metrics(summary: dict[str, Any]) -> list[dict[str, Any]]:
    """Metric cards for NeuroRoute, with the fixed-pipeline value under each."""
    a, f = _m(summary, "adaptive"), _m(summary, FIXED)

    def card(label, key, scale, decimals, prefix, suffix, fixed_fmt, lower_better=True):
        av, fv = a.get(key), f.get(key)
        d = delta(av, fv)
        better = d["better"] if lower_better or d["better"] is None else (not d["better"])
        return {"label": label, "value": None if av is None else av * scale, "decimals": decimals, "prefix": prefix,
                "suffix": suffix, "sub": f"fixed {fixed_fmt(fv)}" if fv is not None else f"fixed {NOT_RECORDED}",
                "better": better}

    ms = lambda v: NOT_RECORDED if v is None else f"{v / 1000:.2f} s"   # noqa: E731
    cards = [
        card("ACCURACY", "accuracy", 100, 1, "", "%", lambda v: pct(v, 1), lower_better=False),
        card("AVG EST. COST", "avg_estimated_cost_usd", 1, 6, "$", "", fmt_usd),
        card("P50 LATENCY", "p50_latency_ms", 1 / 1000, 2, "", " s", ms),
        card("P95 LATENCY", "p95_latency_ms", 1 / 1000, 2, "", " s", ms),
    ]
    for label, key in (("ESCALATION RATE", "escalation_rate"), ("UNNECESSARY ESC.", "unnecessary_escalation_rate")):
        v = a.get(key)
        cards.append({"label": label, "value": None if v is None else v * 100, "decimals": 1, "prefix": "",
                      "suffix": "%", "sub": "fixed never escalates", "better": None})
    return cards


# ---------------------------------------------------------------- chart data + takeaway headlines

def acc_cost_points(summary: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for mode in (*MODE_ORDER, "oracle"):
        m = _m(summary, mode)
        if not m or m.get("accuracy") is None or m.get("avg_estimated_cost_usd") is None:
            continue
        out.append({"mode": mode, "label": MODE_LABEL[mode], "accuracy": m["accuracy"],
                    "avg_cost": m["avg_estimated_cost_usd"], "hollow": mode == "oracle"})
    return out


def acc_cost_headline(summary: dict[str, Any]) -> dict[str, str]:
    a, f = _m(summary, "adaptive"), _m(summary, FIXED)
    if a.get("accuracy") is None or f.get("accuracy") is None:
        return {"lead": "Accuracy against ", "emph": "average cost", "tail": ""}
    pts = (a["accuracy"] - f["accuracy"]) * 100
    acc = ("the same accuracy" if abs(pts) < 0.05 else
           f"{abs(pts):.1f} points {'more' if pts > 0 else 'less'} accurate")
    c = delta(a.get("avg_estimated_cost_usd"), f.get("avg_estimated_cost_usd"))
    if c["better"] is None or c["pct"] is None:
        cost = "at the same cost" if c["better"] is None else "at a higher cost"
    else:
        cost = f"at {abs(c['pct']):.0f}% {'lower' if c['better'] else 'higher'} cost"
    return {"lead": "NeuroRoute is ", "emph": acc, "tail": f" than the fixed pipeline, {cost}"}


def latency_points(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{"mode": r["mode"], "label": MODE_LABEL.get(r["mode"], r["mode"]), "case_id": r["case_id"],
             "latency_s": r["latency_ms"] / 1000}
            for r in latest_rows(rows) if r.get("status") == "ok" and r.get("latency_ms") is not None and r["mode"] in MODE_ORDER]


def latency_headline(summary: dict[str, Any]) -> dict[str, str]:
    a, f = _m(summary, "adaptive"), _m(summary, FIXED)
    d = delta(a.get("p50_latency_ms"), f.get("p50_latency_ms"))
    if d["diff"] is None:
        return {"lead": "Latency ", "emph": "by mode", "tail": ""}
    if d["better"] is None:
        return {"lead": "", "emph": "The same median latency", "tail": " as the fixed pipeline"}
    return {"lead": "Median request ", "emph": f"{fmt_ms(abs(d['diff']))} {'faster' if d['better'] else 'slower'}",
            "tail": f" than the fixed pipeline ({fmt_ms(a['p50_latency_ms'])} vs {fmt_ms(f['p50_latency_ms'])})"}


def cost_by_category(summary: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for cat in _categories(summary):
        for mode in MODE_ORDER:
            pc = (_m(summary, mode).get("per_category") or {}).get(cat) or {}
            if pc.get("avg_estimated_cost_usd") is not None:
                out.append({"category": cat, "mode": mode, "label": MODE_LABEL[mode],
                            "avg_cost": pc["avg_estimated_cost_usd"], "n": pc.get("n")})
    return out


def _categories(summary: dict[str, Any]) -> list[str]:
    seen = set()
    for mode in MODE_ORDER:
        seen |= set((_m(summary, mode).get("per_category") or {}))
    return [c for c in CATEGORY_ORDER if c in seen] + sorted(seen - set(CATEGORY_ORDER))


def cost_category_headline(summary: dict[str, Any]) -> dict[str, str]:
    best = None
    for cat in _categories(summary):
        a = ((_m(summary, "adaptive").get("per_category") or {}).get(cat) or {}).get("avg_estimated_cost_usd")
        f = ((_m(summary, FIXED).get("per_category") or {}).get(cat) or {}).get("avg_estimated_cost_usd")
        d = delta(a, f)
        if d["better"] and d["pct"] is not None and (best is None or d["pct"] < best[1]):
            best = (cat, d["pct"])
    if best is None:
        return {"lead": "", "emph": "No category", "tail": " is cheaper than the fixed pipeline"}
    return {"lead": "Biggest saving on ", "emph": best[0], "tail": f" questions: {abs(best[1]):.0f}% less than the fixed pipeline"}


ESC_OUTCOMES = ("fixed a wrong answer", "already right (unnecessary)", "still wrong", "not graded before",
                "wanted, not run")


def escalation_outcome(row: dict[str, Any]) -> str | None:
    """One adaptive row -> its escalation outcome, or None if it did not try to escalate."""
    if row.get("escalation_refused"):          # the check asked for it; budget or "no fix available" stopped it
        return "wanted, not run"
    if not row.get("escalated"):
        return None
    pre = row.get("pre_escalation_correct")
    if pre is None:
        return "not graded before"
    if pre:
        return "already right (unnecessary)"
    return "fixed a wrong answer" if row.get("correct") else "still wrong"


def escalation_outcomes(rows: list[dict[str, Any]]) -> dict[str, Any]:
    ad = [r for r in latest_rows(rows) if r.get("mode") == "adaptive" and r.get("status") == "ok"]
    counts = {k: 0 for k in ESC_OUTCOMES}
    for r in ad:
        o = escalation_outcome(r)
        if o:
            counts[o] += 1
    return {"total": len(ad), "escalated": sum(1 for r in ad if r.get("escalated")),
            "bars": [{"outcome": k, "count": v} for k, v in counts.items()]}


def escalation_headline(eo: dict[str, Any]) -> dict[str, str]:
    c = {b["outcome"]: b["count"] for b in eo["bars"]}
    if not eo["escalated"] and not c.get("wanted, not run"):
        return {"lead": "", "emph": "No escalations", "tail": f" in {eo['total']} cases"}
    fixed, unn = c.get("fixed a wrong answer", 0), c.get("already right (unnecessary)", 0)
    return {"lead": f"{eo['escalated']} of {eo['total']} cases escalated; ",
            "emph": f"{fixed} fixed a wrong answer", "tail": f", {unn} {'was' if unn == 1 else 'were'} unnecessary"}


# ---------------------------------------------------------------- tables

def category_rows(summary: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for cat in _categories(summary):
        pcs = {m: ((_m(summary, m).get("per_category") or {}).get(cat) or {}) for m in MODE_ORDER}
        d = delta(pcs["adaptive"].get("avg_estimated_cost_usd"), pcs[FIXED].get("avg_estimated_cost_usd"))
        out.append({"category": cat, "n": pcs["adaptive"].get("n") or pcs[FIXED].get("n"),
                    "acc": {m: pcs[m].get("accuracy") for m in MODE_ORDER},
                    "cost": {m: pcs[m].get("avg_estimated_cost_usd") for m in MODE_ORDER},
                    "latency": {m: pcs[m].get("avg_latency_ms") for m in MODE_ORDER},
                    "cost_delta": pct_change_text(d), "better": d["better"]})
    return out


def pct_change_text(d: dict[str, Any]) -> str:
    """'−47%', '+0.5%' (one decimal under 1%), 'SAME', 'n/a' (no value, or no percentage against a zero base)."""
    if d["diff"] is None or d["pct"] is None:
        return "n/a" if d["diff"] is None or d["better"] is not None else "SAME"
    if d["better"] is None:
        return "SAME"
    p = d["pct"]
    return _signed(p, "%", 1 if abs(p) < 1 else 0)


ESC_SHORT = {"fixed a wrong answer": "FIXED", "already right (unnecessary)": "UNNEEDED", "still wrong": "STILL WRONG",
             "not graded before": "ESCALATED", "wanted, not run": "NOT RUN"}


def case_table(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per case, each mode's row under it; in the order the cases appear in the file."""
    cases: dict[str, dict[str, Any]] = {}
    for r in rows:
        c = cases.setdefault(r["case_id"], {"case_id": r["case_id"], "category": r.get("category"),
                                            "input": r.get("input") or "", "image": r.get("image"),
                                            "expected": r.get("expected"), "grader": r.get("grader"), "modes": {}})
        old = c["modes"].get(r["mode"])
        # a resumed run can hold a failed attempt (e.g. rate_limited) and its later retry: the ok row wins
        if old is None or r.get("status") == "ok" or old.get("status") != "ok":
            c["modes"][r["mode"]] = r
    return list(cases.values())


def latest_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The rows the summary counts: one per (case, mode), the ok attempt preferred."""
    return [r for c in case_table(rows) for r in c["modes"].values()]


def filter_cases(cases: list[dict[str, Any]], *, mode: str = "adaptive", category: str | None = None,
                 outcome: str | None = None, escalated: str | None = None) -> list[dict[str, Any]]:
    """outcome: None / 'correct' / 'incorrect' (of `mode`); escalated: None / 'yes' / 'no' (NeuroRoute only)."""
    out = []
    for c in cases:
        r = c["modes"].get(mode)
        if r is None or (category and c["category"] != category):
            continue
        if outcome == "correct" and r.get("correct") is not True:
            continue
        if outcome == "incorrect" and r.get("correct") is not False:
            continue
        ad = c["modes"].get("adaptive") or {}
        if escalated == "yes" and not ad.get("escalated"):
            continue
        if escalated == "no" and ad.get("escalated"):
            continue
        out.append(c)
    return out


def case_side_by_side(case: dict[str, Any]) -> list[dict[str, Any]]:
    out = []
    for mode in MODE_ORDER:
        r = case["modes"].get(mode)
        if not r:
            continue
        grade = ("correct" if r.get("correct") else "incorrect") if r.get("correct") is not None else "not graded"
        out.append({"mode": mode, "label": MODE_LABEL[mode], "answer": r.get("answer") or "", "grade": grade,
                    "detail": r.get("grade_detail") or "", "judge": bool(r.get("judge_used")),
                    "cost": r.get("estimated_cost_usd"), "latency_ms": r.get("latency_ms"),
                    "request_id": r.get("request_id"), "status": r.get("status"),
                    "escalated": bool(r.get("escalated")), "models": [short_model(x) for x in (r.get("models") or [])] if not r.get("roles") else r["roles"],
                    "outcome": escalation_outcome(r) if mode == "adaptive" else None,
                    "failure": row_failure(r)})
    return out


def audit_result(audit_md: str | None) -> dict[str, str] | None:
    """The filled-in result lines of results/<run>/AUDIT.md (the hand audit), or None if it is not filled in."""
    if not audit_md:
        return None
    agree = re.search(r"^- Agree:\s*(\d+\s*/\s*\d+)", audit_md, re.M)
    judge = re.search(r"^- LLM-judge rows agree:\s*(\d+\s*/\s*\d+)", audit_md, re.M)
    if not agree:
        return None
    return {"agree": agree.group(1).replace(" ", ""), "judge": judge.group(1).replace(" ", "") if judge else None}


def bench_footnotes(summary: dict[str, Any], run: dict[str, Any], pricing: dict[str, Any] | None,
                    audit: dict[str, str] | None) -> list[str]:
    notes = []
    labels = summary.get("labels") or {}
    pricing = pricing or {}
    cost = f"Cost = {labels.get('cost', 'estimated cost at reference prices')}"
    prices = run.get("prices")
    if prices:      # P8+: the run recorded the prices it used
        todo = sorted(m for m, p in prices.items() if not p.get("verified"))
        src = run.get("prices_source") or "config/pricing.yaml at run time"
        notes.append(f"{cost} ({src}); "
                     + (f"{len(todo)} of {len(prices)} model prices are unverified placeholders: {', '.join(todo)}."
                        if todo else f"all {len(prices)} model prices checked on the provider's pricing page."))
    else:           # older runs: costs were computed with the placeholder prices of that time
        notes.append(f"{cost}. This run predates the verified prices (P8): its costs use the placeholder prices "
                     "of that time (TODO-VERIFY). See the repriced copy, if there is one.")
    billed = sum((_m(summary, m).get("total_billed_usd") or 0) for m in MODE_ORDER)
    free = pricing.get("free_providers") or []
    notes.append(f"Free tier: {', '.join(free) if free else 'no provider'} marked free_tier; "
                 f"actually billed for this run: ${billed:.2f}.")
    judged = sum((_m(summary, m).get("llm_judge_rows") or 0) for m in MODE_ORDER)
    judge_model = (summary.get("models") or run.get("models") or {}).get("verifier")
    judge_line = (f"{judged} rows were graded by an LLM judge (the VERIFIER_LLM role"
                  + (f", {judge_model})." if judge_model else ")."))
    if audit:
        judge_line += (f" Hand audit (AUDIT.md): {audit['agree']} sampled grades agree"
                       + (f", LLM-judge rows {audit['judge']}." if audit.get("judge") else "."))
    else:
        judge_line += " No hand audit recorded for this run."
    notes.append(judge_line)
    if labels.get("oracle"):
        notes.append(f"Oracle = {labels['oracle']}.")
    excluded = summary.get("excluded_cases") or {}
    if excluded:
        notes.append(f"Excluded from paired metrics: {len(excluded)} case(s) ({', '.join(sorted(excluded))}).")
    if run.get("mock"):
        notes.append("MOCK RUN: simulated outputs. These numbers are not benchmark results.")
    return notes


# ================================================================ TRACES

def trace_rows(traces: list[dict[str, Any]], query: str = "") -> list[dict[str, Any]]:
    """Quiet list rows, newest first as given. query filters on request text, id, mode and model names."""
    q = (query or "").strip().lower()
    out = []
    for t in traces:
        text = t.get("input_text") or ""
        models = [*(t.get("models_invoked") or []), *(t.get("roles_invoked") or [])]
        hay = " ".join([text, t.get("request_id") or "", t.get("mode") or "", *models]).lower()
        if q and q not in hay:
            continue
        cx = t.get("complexity") or {}
        mv = memory_view({"plan": t.get("initial_plan")})      # P12: memory decision of the first plan
        out.append({"request_id": t.get("request_id"), "time": (t.get("timestamp") or "")[:19].replace("T", " "),
                    "memory": mv["short"] if mv else ("off" if t.get("mode") == "adaptive" else "not used (fixed)"),
                    "failure": (failure_view(normalize(t)) or {}).get("title"),
                    "cached": bool(t.get("cached")),
                    "learned": bool(mv and mv["changed"]),
                    "text": text if len(text) <= 70 else text[:69].rstrip() + "…", "has_image": bool(t.get("has_image")),
                    "has_audio": bool(t.get("has_audio")),
                    "complexity": cx.get("score"), "category": cx.get("category"),
                    "nodes": len(t.get("nodes_executed") or []), "latency_ms": t.get("total_latency_ms"),
                    "cost": t.get("estimated_cost_usd"), "confidence": t.get("confidence"),
                    "mode": t.get("mode"), "mock": bool(t.get("mock")),
                    "escalated": bool(t.get("escalation_count"))})
    return out


# ================================================================ P11: splits, learning curve, confidence quality

SPLIT_LABEL = {"combined": "Dev + held-out", "dev": "Dev", "heldout": "Held-out"}
CURVE_SERIES = {"adaptive": "Memory off", "adaptive_memory": "Memory on"}


def split_options(summary: dict[str, Any]) -> list[str]:
    """['combined', 'dev', 'heldout'] when the run has more than one source; [] otherwise (no selector)."""
    splits = summary.get("splits") or {}
    srcs = [s for s in splits if s != "combined"]
    return ["combined", *srcs] if len(srcs) > 1 else []


def split_summary(summary: dict[str, Any], split: str | None) -> dict[str, Any]:
    """The summary seen through one split: same shape as the run summary (metrics, paired_cases, ...)."""
    sp = (summary.get("splits") or {}).get(split or "combined")
    return {**summary, **sp} if sp else summary


def split_rows(rows: list[dict[str, Any]], split: str | None, run: dict[str, Any]) -> list[dict[str, Any]]:
    """Rows of one source. Rows written before P11 have no source: they belong to the run's cases file."""
    if not split or split == "combined":
        return rows
    name = str(run.get("cases_file") or "cases.jsonl").replace("\\", "/").rsplit("/", 1)[-1]
    default = {"cases.jsonl": "dev", "heldout.jsonl": "heldout"}.get(name, name.rsplit(".", 1)[0])
    return [r for r in rows if (r.get("source") or default) == split]


def learning_points(lc: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Long format for the chart: one entry per request index and series."""
    if not lc:
        return []
    worse = {w["i"]: "; ".join(w["problems"]) for w in lc.get("worse_when_changed") or []}
    out = []
    for p in lc["points"]:
        for mode, suffix in (("adaptive", "adaptive"), ("adaptive_memory", "memory")):
            out.append({"i": p["i"], "series": CURVE_SERIES[mode], "case_id": p["case_id"],
                        "cum_avg_cost": p[f"cum_avg_cost_{suffix}"],
                        "calls": p[f"cum_calls_per_request_{suffix}"],
                        "share_changed": p["cum_share_changed"],
                        "changed": bool(p["changed"]) and mode == "adaptive_memory",
                        "action": p.get("action") or "",
                        "worse": worse.get(p["i"], "") if mode == "adaptive_memory" else ""})
    return out


def learning_headline(lc: dict[str, Any] | None) -> dict[str, str]:
    """Written from the curve's numbers; a change that made things worse is always named."""
    if not lc:
        return {"lead": "Learning curve: ", "emph": "needs adaptive and adaptive_memory", "tail": " in the same run"}
    f = lc["final"]
    nw = len(lc.get("worse_when_changed") or [])
    d = delta(f["avg_cost_memory"], f["avg_cost_adaptive"])
    cost = ("the same average cost" if d["better"] is None else
            f"{abs(d['pct']):.1f}% {'lower' if d['better'] else 'higher'} average cost" if d["pct"] is not None else
            "a different average cost")
    worse = f"; {nw} change{'s' if nw != 1 else ''} made a case worse" if nw else "; no change made a case worse"
    return {"lead": f"Memory changed {f['plans_changed']} of {lc['n']} plans: ", "emph": cost,
            "tail": f", {f['calls_per_request_memory']:.2f} vs {f['calls_per_request_adaptive']:.2f} calls per "
                    f"request{worse}"}


def confidence_rows(cq: dict[str, Any] | None) -> list[dict[str, Any]]:
    """The 5-bin table plus the accepted / escalated lines, as display rows."""
    if not cq:
        return []
    rows = [{"label": b["range"], "n": b["n"], "accuracy": b["accuracy"], "kind": "bin"} for b in cq["bins"]]
    rows.append({"label": "accepted first time", "n": cq["accepted"]["n"], "accuracy": cq["accepted"]["accuracy"],
                 "kind": "group"})
    rows.append({"label": "escalated (first answer)", "n": cq["escalated"]["n"],
                 "accuracy": cq["escalated"]["accuracy"], "kind": "group"})
    rows.append({"label": "escalated (after escalation)", "n": cq["escalated"]["n"],
                 "accuracy": cq["escalated"].get("accuracy_after_escalation"), "kind": "group"})
    return rows


def confidence_quality_headline(cq: dict[str, Any] | None) -> dict[str, str]:
    if not cq or not cq.get("n"):
        return {"lead": "Confidence quality: ", "emph": "no graded first-pass answers", "tail": ""}
    auc = cq.get("auroc")
    if auc is None:
        return {"lead": f"{cq['n']} first answers, ", "emph": "AUROC undefined", "tail": " (all right or all wrong)"}
    word = "better than chance" if auc > 0.5 else ("no better than chance" if auc == 0.5 else "worse than chance")
    return {"lead": "Confidence ranks right above wrong answers ", "emph": f"AUROC {auc:.2f}",
            "tail": f", {word} (n = {cq['n']}; small n, not a calibration)"}


# ================================================================ status strip (Route page, from /health)

def status_strip(health: dict[str, Any] | None, recent_error: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """[{label, value, tone}]: API reachable, REAL or MOCK, and per provider OK / busy / not configured.
    Built only from /health and the dashboard's own last error; never shows any key."""
    if health is None:
        return [{"label": "API", "value": "not reachable", "tone": "bad"}]
    mock = bool(health.get("mock"))
    items = [{"label": "API", "value": "reachable", "tone": "ok"},
             {"label": "MODE", "value": "MOCK (simulated, no real calls)" if mock else "REAL", "tone":
              "warn" if mock else "ok"}]
    roles = health.get("roles") or {}
    used = {r.get("provider") for r in roles.values() if r.get("provider")}
    used |= {f.get("provider") for f in (health.get("fallbacks") or {}).values() if f.get("provider")}
    providers = health.get("providers") or {}
    busy_kind = (recent_error or {}).get("kind")
    for name in sorted(p for p in used if p):
        p = providers.get(name) or {}
        label = PROVIDER_LABEL.get(name, name).upper()
        ago = p.get("rate_limited_s_ago")
        if mock:
            value, tone = "not needed in mock mode", "warn"
        elif not p.get("key_set"):
            value, tone = "not configured", "bad"
        elif (p.get("blocked_for_s") or 0) > 0 or (ago is not None and ago < 300):
            value = f"busy {ago:.0f} s ago" if ago is not None else "busy"
            tone = "warn"
        else:
            value, tone = "OK", "ok"
        items.append({"label": label, "value": value, "tone": tone})
    if busy_kind in ("rate_limited", "quota_exhausted") and not mock:
        items.append({"label": "LAST ERROR", "value": ERROR_TEXT[busy_kind]["short"], "tone": "warn"})
    # Session 3: the public demo's shared daily count, and Groq's own count when it sent one (never a key)
    demo = demo_view(health)
    if demo["public"] and demo["per_day"]:
        used = demo["used_today"] or 0
        items.append({"label": "DEMO QUESTIONS TODAY", "value": f"{used} / {demo['per_day']}",
                      "tone": "warn" if used >= demo["per_day"] else "ok"})
    # Groq counts each model's daily requests separately: one count per model ("gpt-oss-20b 998 · gpt-oss-120b 995")
    left = (providers.get("groq") or {}).get("requests_left")
    counts = {m: n for m, n in left.items() if isinstance(n, int)} if isinstance(left, dict) else {}
    if not mock and counts:
        value = " · ".join(f"{short_model(m)} {n:,}" for m, n in sorted(counts.items()))
        items.append({"label": "GROQ REQUESTS LEFT TODAY", "value": value,
                      "tone": "warn" if min(counts.values()) < 50 else "ok"})
    return items


# ================================================================ Session 3: free-tier limits + public demo

ROUTE_TIMEOUT_MIN_S = 150.0
TIMEOUT_MARGIN_S = 30.0


def route_timeout(health: dict[str, Any] | None) -> float:
    """The dashboard's HTTP timeout for /route and /baseline: longer than the API's worst case (retries + empty-answer
    retry + backup model + escalation, computed by the API from its config), so a slow request that still works is
    never shown as a failure."""
    worst = (health or {}).get("worst_case_request_s")
    if not isinstance(worst, (int, float)) or worst <= 0:
        return ROUTE_TIMEOUT_MIN_S
    return max(ROUTE_TIMEOUT_MIN_S, float(worst) + TIMEOUT_MARGIN_S)


STAGE_MODEL = {"llm_small": "calling the small model", "llm_medium": "calling the medium model",
               "llm_strong": "calling the strong model", "vision": "looking at the image with the vision model"}


def stage_text(plan: dict[str, Any] | None, has_audio: bool = False) -> str:
    """What the router is about to do, for the line shown while waiting: 'Routing… calling the strong model'.
    From the /plan dry run (no model call). Unknown -> plain 'Routing'."""
    if has_audio:
        return "Routing… transcribing your recording first"
    nodes = ((plan or {}).get("plan") or {}).get("nodes") or []
    types = [n.get("type") for n in nodes]
    parts = []
    if "retrieve" in types:
        parts.append("searching the documents")
    if "calculator" in types:
        parts.append("using the calculator")
    model = next((STAGE_MODEL[t] for t in types if t in STAGE_MODEL), None)
    if model:
        parts.append(model)
    if "verify" in types:
        parts.append("double-checking the answer")
    return "Routing… " + ", then ".join(parts) if parts else "Routing"


SESSION_WINDOW_S = 600.0       # the per-visitor soft cap counts the last 10 minutes
DEFAULT_SESSION_LIMIT = 15


def session_limit_view(times: list[float], *, now: float, limit: int, need: int = 1,
                       window_s: float = SESSION_WINDOW_S) -> dict[str, Any] | None:
    """The per-visitor soft cap (public demo): `times` = when this browser session sent its routed requests.
    None = these `need` requests may go (Compare = 2). Otherwise the session_limit card, with minutes to wait."""
    recent = sorted(t for t in times if now - t < window_s)
    over = len(recent) + need - limit
    if over <= 0:
        return None
    oldest = recent[min(over, len(recent)) - 1] if recent else now
    minutes = max(1, math.ceil((window_s - (now - oldest)) / 60))
    return error_view("session_limit", f"{len(recent)} questions in the last 10 minutes; the limit is {limit}",
                      limit=limit, m=minutes)


def backup_used(result: dict[str, Any] | None) -> bool:
    """A backup provider answered at least one step of this result."""
    return any(r.get("fallback_to") and r.get("status") == "executed" for r in (result or {}).get("node_results") or [])


def like_for_like_note(adaptive: dict[str, Any], baseline: dict[str, Any]) -> str | None:
    """Compare: when a backup model answered a side, the two sides did not run on the configured models."""
    sides = [name for name, r in (("NeuroRoute", adaptive), ("the fixed pipeline", baseline)) if backup_used(r)]
    if not sides:
        return None
    if len(sides) == 2:
        return "Not like-for-like this time: NeuroRoute and the fixed pipeline were answered by the backup model."
    return f"Not like-for-like this time: {sides[0]} was answered by the backup model."


# Session 4, cold start on the free host: the dashboard can be up before the API answers. On the public link the
# page then says the server is waking up and checks /health again every WAKE_RETRY_S, for up to WAKE_MAX_S.
WAKE_RETRY_S = 3
WAKE_MAX_S = 120
WAKING_TITLE = "Waking up the demo server (free hosting sleeps when idle), about a minute…"
WAKING_EXPLAIN = "This page checks again every 3 seconds and opens by itself when the server is ready."
ASLEEP_TITLE = "The demo server didn't wake up this time."
ASLEEP_EXPLAIN = ("It has been more than 2 minutes. The free host may still be restarting. Try again in a minute, "
                  "or open the Benchmark page, which works without the server.")


def offline_screen(public: bool, waited_s: float) -> str:
    """Which screen to show while /health fails. "local" = the API-offline screen with the command to start it (only
    on your own computer); on the public link: "waking" for the first WAKE_MAX_S seconds, then "asleep" (never a
    command: a visitor can't run one)."""
    if not public:
        return "local"
    return "waking" if waited_s < WAKE_MAX_S else "asleep"


def shows_wake_screen(offline: str | None, page: str) -> bool:
    """The waking / asleep screen replaces Route and Traces. Benchmark reads only files, so it stays open."""
    return offline in ("waking", "asleep") and page != "benchmark"


def wake_progress(waited_s: float) -> str:
    """'WAITED 12 S OF UP TO 120 S'."""
    return f"WAITED {int(max(0.0, waited_s))} S OF UP TO {WAKE_MAX_S} S"


def demo_view(health: dict[str, Any] | None) -> dict[str, Any]:
    """{public, used_today, per_day, max_text_chars} from /health (public demo protection)."""
    pd = (health or {}).get("public_demo") or {}
    return {"public": bool(pd.get("enabled")), "used_today": pd.get("used_today"), "per_day": pd.get("per_day"),
            "max_text_chars": pd.get("max_text_chars")}
