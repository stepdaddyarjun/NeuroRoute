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
  (high -> medium -> low); both requests are recorded (effort_attempts, retried_reason="empty_after_reasoning")
"""
from __future__ import annotations

import email.utils
import time
from collections.abc import Callable
from datetime import datetime, timezone
from typing import Any

import openai

from neuroroute.adapters.base import Message, clean_output, guard_image
from neuroroute.adapters.throttle import Throttle
from neuroroute.core.config import AdapterSettings, is_gpt_oss
from neuroroute.core.redact import redact
from neuroroute.core.schemas import (RETRIED_EMPTY_AFTER_REASONING, CallStatus, EffortAttempt, LLMCallResult,
                                     ModelRole)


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


def _reasoning_tokens(usage: Any) -> int | None:
    details = getattr(usage, "completion_tokens_details", None)
    if details is None and isinstance(usage, dict):
        details = usage.get("completion_tokens_details")
    value = details.get("reasoning_tokens") if isinstance(details, dict) else getattr(details, "reasoning_tokens", None)
    return int(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def _is_retryable(exc: Exception) -> bool:
    code = _status_code(exc)
    return code is not None and (code == 429 or 500 <= code < 600)


# The one step down used when a reasoning model returns an empty answer. "low" has nothing lower: no retry.
LOWER_EFFORT = {"high": "medium", "medium": "low"}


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
                 temperature: float | None = None, json_mode: bool = False) -> LLMCallResult:
        """One model call. If a reasoning model spends ALL its output tokens on hidden reasoning (empty answer,
        finish_reason "length"), ask ONCE more at the next lower reasoning effort (high -> medium -> low).
        Both requests are recorded. If the retry is empty too, the empty result is returned: never an invented
        answer."""
        guard_image(self.role, messages)
        kwargs = self._kwargs(messages, max_tokens, temperature, json_mode)
        first = self._request(kwargs, self.reasoning_effort)
        lower = LOWER_EFFORT.get(self.reasoning_effort or "")
        if not (_empty_after_reasoning(first) and lower):
            return first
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

    def _request(self, kwargs: dict[str, Any], effort: str | None) -> LLMCallResult:
        """One request, with the 429/5xx retries."""
        start = self._clock()
        attempts = 0
        while True:
            attempts += 1
            self.throttle.wait()
            try:
                resp = self.client.chat.completions.create(**kwargs)
            except Exception as exc:  # noqa: BLE001 - every failure becomes a recorded error result
                retry_after = _retry_after_seconds(exc)
                code = _status_code(exc)
                label = f"HTTP {code}" if code else type(exc).__name__
                message = redact(f"{label}: {exc}")[:500]
                if _is_retryable(exc) and attempts <= self.settings.max_retries:
                    delay = retry_after if retry_after is not None \
                        else self.settings.backoff_base_s * (2 ** (attempts - 1))
                    if delay <= self.settings.backoff_max_s:
                        self._sleep(delay)
                        continue
                    message += f" (server asked to wait {delay:.0f}s - likely a free-tier limit; not waiting)"
                return self._result(CallStatus.error, start, attempts, effort, error=message)

            usage = getattr(resp, "usage", None)
            choice = resp.choices[0] if getattr(resp, "choices", None) else None
            text = clean_output(choice.message.content if choice and choice.message else None)
            finish = getattr(choice, "finish_reason", None) if choice else None
            return self._result(
                CallStatus.ok, start, attempts, effort, text=text,
                finish_reason=finish, truncated=finish == "length",
                input_tokens=int(getattr(usage, "prompt_tokens", 0) or 0),
                output_tokens=int(getattr(usage, "completion_tokens", 0) or 0),
                reasoning_tokens=_reasoning_tokens(usage) if usage is not None else None,
                usage_reported=usage is not None,
            )
