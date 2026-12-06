"""Create the adapter for a role: MockAdapter in mock mode, otherwise the real one.

There is NO silent fallback to mock: with mock off, a missing key/model raises ConfigError.

Reliability session - provider fallback (real mode only, never mock):
if a role has *_FALLBACK_PROVIDER / *_FALLBACK_MODEL and settings.fallback_enabled, its adapter is wrapped in a
FallbackAdapter. When the main call still fails after its own retries with rate_limited / quota_exhausted /
provider_down / timeout, the SAME messages are sent ONCE to the backup. A bad key (401/403), a bad request (400),
a safety block or an empty answer are NOT sent to the backup: switching provider would not fix them.
Both sides are recorded (fallback_from / fallback_to / fallback_reason / fallback_attempts) and both are charged.
Session 3: the backup is budget-checked BEFORE it is sent (retry_guard.fallback, priced at the backup's model). If
the budget cannot pay for it, it is not sent and the main provider's error (e.g. "busy, try again in N s") stays.
"""
from __future__ import annotations

import threading
from collections.abc import Callable

from neuroroute.adapters.base import Message, ModelAdapter, RetryGuard, message_text
from neuroroute.adapters.mock import MockAdapter
from neuroroute.adapters.openai_compat import OpenAICompatAdapter
from neuroroute.adapters.throttle import Throttle
from neuroroute.core.config import ConfigError, Settings
from neuroroute.core.errors import FALLBACK_ERRORS
from neuroroute.core.schemas import CallStatus, EffortAttempt, LLMCallResult, ModelRole

_throttles: dict[str, Throttle] = {}
_lock = threading.Lock()


def provider_throttle(provider: str, rpm: int) -> Throttle:
    """One shared throttle per provider (all roles on Groq share Groq's RPM, across concurrent requests)."""
    with _lock:
        if provider not in _throttles:
            _throttles[provider] = Throttle(rpm)
        return _throttles[provider]


def reset_throttles() -> None:
    with _lock:
        _throttles.clear()


def provider_status() -> dict[str, dict]:
    """For /health: per provider used so far in this process, how busy it is (never any key)."""
    with _lock:
        items = list(_throttles.items())
    return {name: t.status() for name, t in items}


def _side(r: LLMCallResult) -> EffortAttempt:
    return EffortAttempt(provider=r.provider, model=r.model, reasoning_effort=r.reasoning_effort, status=r.status,
                         empty=r.status == CallStatus.ok and not r.text, finish_reason=r.finish_reason,
                         input_tokens=r.input_tokens, output_tokens=r.output_tokens,
                         reasoning_tokens=r.reasoning_tokens, latency_ms=r.latency_ms, error=r.error,
                         error_type=r.error_type, requests=r.requests)


def combine_fallback(first: LLMCallResult, second: LLMCallResult) -> LLMCallResult:
    """The backup's outcome, with the TOTAL tokens / latency of both sides (both were sent; nothing hidden)."""
    reasoning = [x.reasoning_tokens for x in (first, second) if x.reasoning_tokens is not None]
    update: dict = {
        "input_tokens": first.input_tokens + second.input_tokens,
        "output_tokens": first.output_tokens + second.output_tokens,
        "reasoning_tokens": sum(reasoning) if reasoning else None,
        "latency_ms": round(first.latency_ms + second.latency_ms, 1),
        "attempts": first.attempts + second.attempts,
        "usage_reported": first.usage_reported or second.usage_reported,
        "fallback_from": f"{first.provider}:{first.model}",
        "fallback_to": f"{second.provider}:{second.model}",
        "fallback_reason": first.error_type,
        "fallback_attempts": [_side(first), _side(second)],
    }
    if second.status == CallStatus.error:
        update["error"] = f"{first.error}; backup {second.provider}:{second.model} also failed: {second.error}"
    return second.model_copy(update=update)


def estimate_tokens(messages: list[Message]) -> int:
    """A rough input-token count (~4 characters per token, plus a little per message) for pricing a backup request
    when the failed main request reported no usage. Images are not counted (their cost is provider-specific)."""
    return len(message_text(messages)) // 4 + 8 * len(messages)


def backup_max_tokens(adapter: ModelAdapter) -> int:
    settings = getattr(adapter, "settings", None)
    return settings.max_tokens_for(adapter.role.value) if settings is not None else 512


class FallbackAdapter:
    """The role's main adapter, plus ONE try on its backup when the main provider is busy or down."""
    mock = False

    def __init__(self, primary: ModelAdapter, make_backup: Callable[[], ModelAdapter],
                 backup_problems: list[str] | None = None) -> None:
        self.primary = primary
        self._make_backup = make_backup
        self.backup_problems = list(backup_problems or [])
        self.role = primary.role
        self.provider = primary.provider
        self.model = primary.model
        self.reasoning_effort = getattr(primary, "reasoning_effort", None)

    def complete(self, messages: list[Message], *, max_tokens: int | None = None,
                 temperature: float | None = None, json_mode: bool = False,
                 retry_guard: RetryGuard | None = None) -> LLMCallResult:
        first = self.primary.complete(messages, max_tokens=max_tokens, temperature=temperature, json_mode=json_mode,
                                      retry_guard=retry_guard)
        if first.status == CallStatus.ok or first.error_type not in FALLBACK_ERRORS:
            return first
        if self.backup_problems:      # a backup is named but cannot be used: say why, keep the main error
            return first.model_copy(update={
                "error": f"{first.error} (backup not used: {'; '.join(self.backup_problems)})"})
        backup = self._make_backup()
        check = getattr(retry_guard, "fallback", None)
        if check is not None:            # Session 3: can the budget pay for the backup request? Ask BEFORE sending.
            out = max_tokens or backup_max_tokens(backup)
            tin = first.input_tokens or estimate_tokens(messages)
            refused = check(first, backup.model, tin, out)
            if refused:
                return first.model_copy(update={
                    "error": f"{first.error} (backup {backup.provider}:{backup.model} not sent: it would go over the "
                             f"budget ({refused}))"})
        second = backup.complete(messages, max_tokens=max_tokens, temperature=temperature,
                                 json_mode=json_mode, retry_guard=retry_guard)
        if second.mock:               # never: a fallback is a real provider (defence in depth)
            raise RuntimeError("a provider fallback must never be a mock")
        return combine_fallback(first, second)


def _real_adapter(role: ModelRole, settings: Settings, provider: str, model: str,
                  effort: str | None) -> OpenAICompatAdapter:
    pc = settings.providers[provider]
    assert pc.api_key is not None and pc.base_url is not None
    return OpenAICompatAdapter(
        role=role, provider=pc.name, model=model, base_url=pc.base_url,
        api_key=pc.api_key.get_secret_value(), settings=settings.app.adapter,
        throttle=provider_throttle(pc.name, pc.rpm), reasoning_effort=effort,
    )


def create_adapter(role: ModelRole, settings: Settings) -> ModelAdapter:
    if settings.mock:
        return MockAdapter(role, settings.model_for(role), reasoning_effort=settings.roles[role].reasoning_effort)
    rc, pc = settings.require_role(role)  # raises ConfigError naming the env var
    primary = _real_adapter(role, settings, pc.name, rc.model, rc.reasoning_effort)
    if not (settings.fallback_enabled and rc.has_fallback):
        return primary
    problems = settings.fallback_problems(role)
    assert rc.fallback_provider is not None and rc.fallback_model is not None
    backup_provider, backup_model = rc.fallback_provider, rc.fallback_model
    return FallbackAdapter(primary, lambda: _real_adapter(role, settings, backup_provider, backup_model, None),
                           problems)


def create_audio_adapter(settings: Settings) -> MockAdapter | OpenAICompatAdapter:
    """Session 2: the AUDIO role (speech-to-text). Mock in mock mode; otherwise the real adapter on the SAME shared
    provider throttle as the chat roles (a Groq transcription queues with Groq chat calls). No backup model.
    Raises ConfigError naming AUDIO_PROVIDER / AUDIO_MODEL (or the key) when voice input is not set up."""
    problems = settings.audio_problems()
    if problems:
        raise ConfigError("; ".join(problems))
    rc = settings.roles[ModelRole.audio]
    if settings.mock:
        return MockAdapter(ModelRole.audio, rc.model)
    return _real_adapter(ModelRole.audio, settings, rc.provider, rc.model, None)
