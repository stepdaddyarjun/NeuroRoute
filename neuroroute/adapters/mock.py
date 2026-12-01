"""Deterministic MockAdapter: no network, same input -> same output, always marked "[MOCK]"."""
from __future__ import annotations

import hashlib
import time

from neuroroute.adapters.base import Message, guard_image, message_text
from neuroroute.core.schemas import CallStatus, LLMCallResult, ModelRole

MOCK_PREFIX = "[MOCK]"


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockAdapter:
    mock = True
    provider = "mock"

    def __init__(self, role: ModelRole, configured_model: str, *,
                 fixed_text: str | None = None, fail_with: str | None = None) -> None:
        self.role = role
        self.model = f"mock:{configured_model}"
        self._fixed_text = fixed_text   # for tests that need a specific answer
        self._fail_with = fail_with     # for tests that need a failed call

    def complete(self, messages: list[Message], *, max_tokens: int | None = None,
                 temperature: float | None = None, json_mode: bool = False) -> LLMCallResult:
        guard_image(self.role, messages)
        start = time.perf_counter()
        prompt = message_text(messages)
        common = dict(role=self.role, provider=self.provider, model=self.model, mock=True,
                      input_tokens=_approx_tokens(prompt), usage_reported=False)
        if self._fail_with:
            return LLMCallResult(status=CallStatus.error, error=f"{MOCK_PREFIX} {self._fail_with}",
                                 latency_ms=round((time.perf_counter() - start) * 1000, 3), **common)
        if self._fixed_text is not None:
            body = self._fixed_text
        else:
            last_user = next((m for m in reversed(messages) if m.get("role") == "user"), {})
            question = message_text([last_user]).strip().replace("\n", " ")
            digest = hashlib.sha256(f"{self.role}|{prompt}".encode()).hexdigest()[:8]
            body = f"({self.role.value} model) response {digest} to: {question[:80]}"
        text = f"{MOCK_PREFIX} {body}"
        return LLMCallResult(status=CallStatus.ok, text=text, output_tokens=_approx_tokens(text), finish_reason="stop",
                             latency_ms=round((time.perf_counter() - start) * 1000, 3), **common)
