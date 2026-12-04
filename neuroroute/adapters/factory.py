"""Create the adapter for a role: MockAdapter in mock mode, otherwise the real one.

There is NO silent fallback: with mock off, a missing key/model raises ConfigError.
"""
from __future__ import annotations

import threading

from neuroroute.adapters.base import ModelAdapter
from neuroroute.adapters.mock import MockAdapter
from neuroroute.adapters.openai_compat import OpenAICompatAdapter
from neuroroute.adapters.throttle import Throttle
from neuroroute.core.config import Settings
from neuroroute.core.schemas import ModelRole

_throttles: dict[str, Throttle] = {}
_lock = threading.Lock()


def provider_throttle(provider: str, rpm: int) -> Throttle:
    """One shared throttle per provider (all roles on Groq share Groq's RPM)."""
    with _lock:
        if provider not in _throttles:
            _throttles[provider] = Throttle(rpm)
        return _throttles[provider]


def reset_throttles() -> None:
    with _lock:
        _throttles.clear()


def create_adapter(role: ModelRole, settings: Settings) -> ModelAdapter:
    if settings.mock:
        return MockAdapter(role, settings.model_for(role), reasoning_effort=settings.roles[role].reasoning_effort)
    rc, pc = settings.require_role(role)  # raises ConfigError naming the env var
    assert pc.api_key is not None and pc.base_url is not None
    return OpenAICompatAdapter(
        role=role, provider=pc.name, model=rc.model, base_url=pc.base_url,
        api_key=pc.api_key.get_secret_value(), settings=settings.app.adapter,
        throttle=provider_throttle(pc.name, pc.rpm), reasoning_effort=rc.reasoning_effort,
    )
