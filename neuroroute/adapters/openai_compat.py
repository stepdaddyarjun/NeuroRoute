"""One adapter for every OpenAI-compatible endpoint (Groq, Gemini, custom), on the official SDK.

- 30 s timeout per call
- at most 2 retries, ONLY on 429 / 5xx, exponential backoff that honours Retry-After
- a Retry-After longer than backoff_max_s (e.g. a free-tier daily limit) is reported, not waited for
- tokens come from the API's `usage` field (reasoning tokens from usage.completion_tokens_details when reported);
  latency is measured here
- reasoning_effort is sent only when the role sets *_REASONING_EFFORT. gpt-oss models also get
  include_reasoning=false, so reasoning text never enters the answer (Qwen's <think> blocks are stripped)
- errors are returned as status="error" with text=None (never an invented answer), redacted
- empty answer after reasoning (text empty, finish_reason "length"): ONE retry at the next lower reasoning effort
  (high -> medium -> low; Qwen also low -> none); both requests are recorded (effort_attempts,
  retried_reason="empty_after_reasoning")
- reliability session: every failure gets an error_type (core/errors.py): rate_limited, quota_exhausted, timeout,
  provider_down, invalid_key, model_not_found, content_blocked, bad_request, bad_response. A 429 with Retry-After
  blocks the shared provider throttle for that long, so other requests wait (or fail fast) instead of each
  hitting the same 429. A queue wait over max_queue_wait_s fails fast as rate_limited.
- Session 2: transcribe() sends a recording to the OpenAI-compatible /audio/transcriptions endpoint (Groq Whisper),
  with the SAME timeout, 429/5xx retries + Retry-After, shared per-provider throttle (so it queues with Groq chat
  calls) and redaction. The audio bytes are sent and then forgotten: never logged, never returned.
- Session 3: when the provider sends x-ratelimit-remaining-requests (Groq: requests left today), it is recorded on
  the provider's throttle for the dashboard's status strip, per model (Groq counts each model separately). Only that
  number is kept; no other header.
"""
from __future__ import annotations

import email.utils
import logging
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import openai

from neuroroute.adapters.base import Message, RetryGuard, clean_output, guard_audio, guard_image
from neuroroute.adapters.throttle import Throttle, ThrottleWaitTooLong
from neuroroute.core.config import AdapterSettings, is_gpt_oss
from neuroroute.core.errors import ErrorType
from neuroroute.core.redact import redact
from neuroroute.core.schemas import (EMPTY_ANSWER_ERROR, RETRIED_EMPTY_AFTER_REASONING, CallStatus, EffortAttempt,
                                     LLMCallResult, ModelRole, TranscriptionResult)

log = logging.getLogger(__name__)


def _status_code(exc: Exception) -> int | None:
    code = getattr(exc, "status_code", None)
    return code if isinstance(code, int) else None


def _retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if not headers:
        return None
    raw = headers.get("retry-after") or headers.get("Retry-After")
    if raw is None:
        return None
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = email.utils.parsedate_to_datetime(raw)
        return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())
    except (TypeError, ValueError):
        return None


REMAINING_REQUESTS_HEADER = "x-ratelimit-remaining-requests"


def remaining_requests(headers: Any) -> int | None:
    """Groq's x-ratelimit-remaining-requests (requests left in the current day), or None."""
    if not headers:
        return None
    try:
        raw = headers.get(REMAINING_REQUESTS_HEADER)
    except AttributeError:
        return None
    try:
        return max(0, int(float(raw))) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _reasoning_tokens(usage: Any) -> int | None:
    details = getattr(usage, "completion_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
    value = details.get("reasoning_tokens") if isinstance(details, dict) else getattr(details, "reasoning_tokens", None)
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _is_retryable(exc: Exception) -> bool:
    code = _status_code(exc)
    return code is not None and (code == 429 or 500 <= code < 600)


# The one step down used when a reasoning model returns an empty answer. gpt-oss: "low" has nothing lower (no
# retry). Qwen 3 also accepts "none" (no hidden reasoning at all), so low -> none there.
LOWER_EFFORT = {"high": "medium", "medium": "low"}
LOWER_EFFORT_QWEN = {**LOWER_EFFORT, "low": "none"}


def lower_effort(model: str, effort: str | None) -> str | None:
    table = LOWER_EFFORT_QWEN if "qwen" in model.lower() else LOWER_EFFORT
    return table.get(effort or "")


# Provider finish reasons that mean "refused for safety" (OpenAI: content_filter; Gemini: SAFETY / blocked ...).
BLOCKED_FINISH = {"content_filter", "safety", "blocked", "prohibited_content", "spii", "blocklist"}
_BLOCKED_WORDS = ("safety", "blocked", "content_filter", "content filter", "prohibited")
_PER_MINUTE_WORDS = ("per minute", "(rpm)", "(tpm)", "requests per min", "tokens per min")
_QUOTA_WORDS = ("per day", "daily", "(rpd)", "(tpd)", "quota")
_GONE_WORDS = ("decommissioned", "model_not_found", "does not exist", "no longer supported", "deprecated")


def classify_exception(exc: Exception, retry_after: float | None, quota_after_s: float = 300) -> ErrorType:
    """Which ErrorType a failed request is (see core/errors.py for what each means to a person)."""
    if isinstance(exc, ThrottleWaitTooLong):    # our own queue: a very long wait means the provider's quota is out
        return ErrorType.quota_exhausted if exc.wait_s > quota_after_s else ErrorType.rate_limited
    if isinstance(exc, openai.APITimeoutError) or "timeout" in type(exc).__name__.lower():
        return ErrorType.timeout
    if isinstance(exc, openai.APIConnectionError):
        return ErrorType.provider_down
    code = _status_code(exc)
    msg = str(exc).lower()
    if code == 429:
        if any(w in msg for w in _PER_MINUTE_WORDS):
            return ErrorType.rate_limited
        if any(w in msg for w in _QUOTA_WORDS) or (retry_after is not None and retry_after > quota_after_s):
            return ErrorType.quota_exhausted
        return ErrorType.rate_limited
    if code in (401, 403):
        return ErrorType.invalid_key
    if code == 404 or (code is not None and 400 <= code < 500 and any(w in msg for w in _GONE_WORDS)):
        return ErrorType.model_not_found
    if code is not None and 400 <= code < 500 and any(w in msg for w in _BLOCKED_WORDS):
        return ErrorType.content_blocked
    if code is not None and 500 <= code < 600:
        return ErrorType.provider_down
    if code is not None and 400 <= code < 500:
        return ErrorType.bad_request
    if isinstance(exc, (openai.APIResponseValidationError, ValueError, TypeError, AttributeError, IndexError,
                        KeyError)):
        return ErrorType.bad_response
    if "connect" in type(exc).__name__.lower():
        return ErrorType.provider_down
    return ErrorType.unknown


def _empty_after_reasoning(r: LLMCallResult) -> bool:
    """The call worked, but every output token went to hidden reasoning: no answer text, stopped by max_tokens."""
    return r.status == CallStatus.ok and not r.text and r.finish_reason == "length"


def _attempt(r: LLMCallResult) -> EffortAttempt:
    return EffortAttempt(reasoning_effort=r.reasoning_effort, status=r.status,
                         empty=r.status == CallStatus.ok and not r.text, finish_reason=r.finish_reason,
                         input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                         reasoning_tokens=r.reasoning_tokens, latency_ms=r.latency_ms, error=r.error)


def _combine(first: LLMCallResult, second: LLMCallResult) -> LLMCallResult:
    """The retry's outcome, with the TOTAL tokens/latency of both requests (both were used and both cost money)."""
    reasoning = [x.reasoning_tokens for x in (first, second) if x.reasoning_tokens is not None]
    return second.model_copy(update={
        "input_tokens": first.input_tokens + second.input_tokens,
        "output_tokens": first.output_tokens + second.output_tokens,
        "reasoning_tokens": sum(reasoning) if reasoning else None,
        "latency_ms": round(first.latency_ms + second.latency_ms, 1),
        "attempts": first.attempts + second.attempts,
        "usage_reported": first.usage_reported or second.usage_reported,
        "retried_reason": RETRIED_EMPTY_AFTER_REASONING,
        "effort_attempts": [_attempt(first), _attempt(second)],
    })


class OpenAICompatAdapter:
    mock = False

    def __init__(self, *, role: ModelRole, provider: str, model: str, base_url: str, api_key: str,
                 settings: AdapterSettings, throttle: Throttle, client: Any | None = None,
                 reasoning_effort: str | None = None,
                 sleep: Callable[[float], None] = time.sleep,
                 clock: Callable[[], float] = time.perf_counter) -> None:
        self.role = role
        self.provider = provider
        self.model = model
        self.reasoning_effort = reasoning_effort or None
        self.settings = settings
        self.throttle = throttle
        self._sleep = sleep
        self._clock = clock
        # SDK retries are disabled: we do our own, so attempts are counted and Retry-After is honoured.
        self.client = client or openai.OpenAI(base_url=base_url, api_key=api_key,
                                              timeout=settings.timeout_s, max_retries=0)

    def _result(self, status: CallStatus, start: float, attempts: int, effort: str | None,
                **kw: Any) -> LLMCallResult:
        return LLMCallResult(role=self.role, provider=self.provider, model=self.model, status=status,
                             reasoning_effort=effort, latency_ms=round((self._clock() - start) * 1000, 1),
                             attempts=attempts, **kw)

    def complete(self, messages: list[Message], *, max_tokens: int | None = None,
                 temperature: float | None = None, json_mode: bool = False,
                 retry_guard: RetryGuard | None = None) -> LLMCallResult:
        """One model call. If a reasoning model spends ALL its output tokens on hidden reasoning (empty answer,
        finish_reason "length"), ask ONCE more at the next lower reasoning effort (high -> medium -> low).
        Both requests are recorded. If the retry is empty too, the empty result is returned: never an invented
        answer. retry_guard (the request budget) is asked first: if it says no, the retry is NOT sent and the call
        fails as budget_exhausted."""
        guard_image(self.role, messages)
        kwargs = self._kwargs(messages, max_tokens, temperature, json_mode)
        first = self._request(kwargs, self.reasoning_effort)
        lower = lower_effort(self.model, self.reasoning_effort)
        if not (_empty_after_reasoning(first) and lower):
            return first
        refused = retry_guard(first, kwargs["max_tokens"]) if retry_guard is not None else None
        if refused:
            return first.model_copy(update={
                "status": CallStatus.error, "error_type": ErrorType.budget_exhausted.value,
                "error": f"{EMPTY_ANSWER_ERROR}; retry at {lower} not sent: it would go over the budget ({refused})"})
        second = self._request({**kwargs, "reasoning_effort": lower}, lower)
        return _combine(first, second)

    def _kwargs(self, messages: list[Message], max_tokens: int | None, temperature: float | None,
                json_mode: bool) -> dict[str, Any]:
        kwargs: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens or self.settings.max_tokens_for(self.role.value),
            "temperature": self.settings.temperature if temperature is None else temperature,
        }
        if json_mode:
            kwargs["response_format"] = {"type": "json_object"}
        if self.reasoning_effort:
            kwargs["reasoning_effort"] = self.reasoning_effort
        if is_gpt_oss(self.model):
            kwargs["extra_body"] = {"include_reasoning": False}
        return kwargs

    def _send(self, call: Callable[[], Any]) -> tuple[Any, int, dict[str, Any] | None]:
        """Send one request with the throttle and the 429/5xx retries. Returns (response, attempts, None) or
        (None, attempts, error fields). Shared by chat calls and transcriptions."""
        attempts = 0
        while True:
            attempts += 1
            try:
                self.throttle.wait(self.settings.max_queue_wait_s)
                return call(), attempts, None
            except Exception as exc:  # noqa: BLE001 - every failure becomes a recorded error result
                self._note_headers(getattr(getattr(exc, "response", None), "headers", None))
                retry_after = exc.wait_s if isinstance(exc, ThrottleWaitTooLong) else _retry_after_seconds(exc)
                code = _status_code(exc)
                label = f"HTTP {code}" if code else type(exc).__name__
                message = redact(f"{label}: {exc}")[:500]
                kind = classify_exception(exc, retry_after, self.settings.quota_after_s)
                if code == 429:      # tell every other request on this provider to hold back too
                    if retry_after is not None:
                        self.throttle.block_for(retry_after)
                    else:
                        self.throttle.mark_rate_limited()
                if _is_retryable(exc) and attempts <= self.settings.max_retries:
                    delay = retry_after if retry_after is not None \
                        else self.settings.backoff_base_s * (2 ** (attempts - 1))
                    if delay <= self.settings.backoff_max_s and kind != ErrorType.quota_exhausted:
                        self._sleep(delay)
                        continue
                    message += f" (server asked to wait {delay:.0f}s - likely a free-tier limit; not waiting)"
                return None, attempts, {"error": message, "error_type": kind.value,
                                        "retry_after_s": round(retry_after, 1) if retry_after is not None else None}

    # Final sessions (outcome matrix): an optional listener for the provider's rate-limit headers (the collector's
    # quota guard records x-ratelimit-reset-requests etc.). None = nothing extra happens (normal routing).
    header_hook: Callable[[str, Any], None] | None = None

    def _note_headers(self, headers: Any) -> None:
        left = remaining_requests(headers)
        if left is not None:
            self.throttle.note_requests_left(self.model, left)
        if self.header_hook is not None and headers:
            try:
                self.header_hook(self.model, headers)
            except Exception as exc:  # noqa: BLE001 - a listener must never break a model call
                log.warning("header hook failed: %s", exc)

    def _chat_call(self, kwargs: dict[str, Any]) -> Callable[[], Any]:
        """The SDK call. With the real SDK the raw response is read so the rate-limit header can be recorded;
        test clients without with_raw_response get the plain call."""
        completions = self.client.chat.completions
        raw_api = getattr(completions, "with_raw_response", None)
        if raw_api is None or not hasattr(raw_api, "create"):
            return lambda: completions.create(**kwargs)

        def call() -> Any:
            raw = raw_api.create(**kwargs)
            self._note_headers(getattr(raw, "headers", None))
            return raw.parse()
        return call

    def _request(self, kwargs: dict[str, Any], effort: str | None) -> LLMCallResult:
        """One request, with the 429/5xx retries."""
        start = self._clock()
        resp, attempts, err = self._send(self._chat_call(kwargs))
        if err is not None:
            return self._result(CallStatus.error, start, attempts, effort, **err)
        try:
            usage = getattr(resp, "usage", None)
            choice = resp.choices[0] if getattr(resp, "choices", None) else None
            if choice is None:
                raise ValueError("the reply had no choices")
            raw_text = choice.message.content if choice.message else None
            if raw_text is not None and not isinstance(raw_text, str):
                raise ValueError(f"the reply's content is a {type(raw_text).__name__}, not text")
            text = clean_output(raw_text)
            finish = getattr(choice, "finish_reason", None)
            input_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
            output_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        except (AttributeError, IndexError, KeyError, TypeError, ValueError) as exc:
            return self._result(CallStatus.error, start, attempts, effort, error_type=ErrorType.bad_response.value,
                                error=redact(f"malformed reply: {type(exc).__name__}: {exc}")[:500])
        if isinstance(finish, str) and finish.lower() in BLOCKED_FINISH and not text:
            return self._result(CallStatus.error, start, attempts, effort, finish_reason=finish,
                                error_type=ErrorType.content_blocked.value,
                                input_tokens=input_tokens, output_tokens=output_tokens,
                                usage_reported=usage is not None,
                                error=f"the provider blocked the reply (finish_reason={finish!r})")
        return self._result(
            CallStatus.ok, start, attempts, effort, text=text,
            finish_reason=finish, truncated=finish == "length",
            input_tokens=input_tokens, output_tokens=output_tokens,
            reasoning_tokens=_reasoning_tokens(usage) if usage is not None else None,
            usage_reported=usage is not None,
        )

    # ------------------------------------------------------------ speech-to-text (Session 2)
    def transcribe(self, audio_bytes: bytes, filename: str, fmt: str, *,
                   no_speech_prob: float = 0.6, min_billed_s: float = 10.0,
                   language: str | None = None) -> TranscriptionResult:
        """One transcription (Groq Whisper via the OpenAI SDK). Never raises; never invents a transcript.
        duration_s = end of the last segment (0 if none); billed_s = max(duration_s, min_billed_s);
        no_speech = the text has no letters/digits (Whisper returns "." for silence) or every segment's
        no_speech_prob is above the threshold."""
        guard_audio(self.role)
        start = self._clock()
        resp, attempts, err = self._send(lambda: self.client.audio.transcriptions.create(
            file=(filename, audio_bytes), model=self.model, response_format="verbose_json", temperature=0,
            **({"language": language} if language else {})))

        def result(status: CallStatus, **kw: Any) -> TranscriptionResult:
            return TranscriptionResult(provider=self.provider, model=self.model, status=status, attempts=attempts,
                                       latency_ms=round((self._clock() - start) * 1000, 1), **kw)
        if err is not None:
            return result(CallStatus.error, **err)
        try:
            text, segments = transcript_fields(resp)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:
            return result(CallStatus.error, error_type=ErrorType.bad_response.value,
                          error=redact(f"malformed transcription: {type(exc).__name__}: {exc}")[:500])
        duration = max((s["end"] for s in segments), default=0.0)
        silent = not any(ch.isalnum() for ch in text) or (bool(segments) and all(s["no_speech_prob"] > no_speech_prob for s in segments))
        return result(CallStatus.ok, text=text, duration_s=round(duration, 2), segments=len(segments),
                      billed_s=round(max(duration, min_billed_s), 2), no_speech=silent)


def _field(obj: Any, name: str) -> Any:
    return obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)


def transcript_fields(resp: Any) -> tuple[str, list[dict[str, float]]]:
    """(text, segments with end / no_speech_prob) from a verbose_json reply (an SDK object, a dict or a string)."""
    if isinstance(resp, str):
        return resp.strip(), []
    text = _field(resp, "text")
    if text is not None and not isinstance(text, str):
        raise ValueError(f"the transcript is a {type(text).__name__}, not text")
    segments = []
    for seg in _field(resp, "segments") or []:
        end = _field(seg, "end")
        prob = _field(seg, "no_speech_prob")
        segments.append({"end": float(end) if end is not None else 0.0,
                         "no_speech_prob": float(prob) if prob is not None else 0.0})
    return (text or "").strip(), segments
