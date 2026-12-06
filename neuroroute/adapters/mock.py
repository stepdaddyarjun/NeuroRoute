"""Deterministic MockAdapter: no network, same input -> same output, always marked "[MOCK]"."""
from __future__ import annotations

import hashlib
import json
import re
import time

from neuroroute.adapters.base import Message, RetryGuard, guard_image, message_text
from neuroroute.core.schemas import CallStatus, LLMCallResult, ModelRole

MOCK_PREFIX = "[MOCK]"
_TOOL_RESULT = re.compile(r"using exactly this result: (\S+)")
_EXPR = re.compile(r"\(?\s*\d+(?:\.\d+)?(?:\s*(?:\*\*|[-+*/%])\s*\(?\s*\d+(?:\.\d+)?\s*\)?)+")


def _approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class MockAdapter:
    mock = True
    provider = "mock"

    def __init__(self, role: ModelRole, configured_model: str, *,
                 fixed_text: str | None = None, fail_with: str | None = None,
                 reasoning_effort: str | None = None) -> None:
        self.role = role
        self.model = f"mock:{configured_model}"
        self.reasoning_effort = reasoning_effort or None   # recorded only; a mock has no reasoning tokens
        self._fixed_text = fixed_text   # for tests that need a specific answer
        self._fail_with = fail_with     # for tests that need a failed call

    @staticmethod
    def _extracts(messages: list[Message]) -> str | None:
        """Longest arithmetic-looking substring of the user's text, e.g. "17 * 23 + 5" (None if absent)."""
        last_user = next((m for m in reversed(messages) if m.get("role") == "user"), {})
        found = _EXPR.findall(message_text([last_user]))
        return max(found, key=len).strip() if found else None

    def complete(self, messages: list[Message], *, max_tokens: int | None = None,
                 temperature: float | None = None, json_mode: bool = False,
                 retry_guard: RetryGuard | None = None) -> LLMCallResult:   # a mock never retries
        guard_image(self.role, messages)
        start = time.perf_counter()
        prompt = message_text(messages)
        common = dict(role=self.role, provider=self.provider, model=self.model, mock=True,
                      reasoning_effort=self.reasoning_effort,
                      input_tokens=_approx_tokens(prompt), usage_reported=False)
        if self._fail_with:
            return LLMCallResult(status=CallStatus.error, error=f"{MOCK_PREFIX} {self._fail_with}",
                                 latency_ms=round((time.perf_counter() - start) * 1000, 3), **common)
        if self._fixed_text is not None:
            body = self._fixed_text
        elif self.role == ModelRole.verifier and '"verdict"' in prompt:
            # A mock cannot check facts, so it honestly says "unsure" (never a fake "supported").
            body = json.dumps({"verdict": "unsure", "issues": ["mock verifier: no real fact check was made"]})
        elif (m := _TOOL_RESULT.search(prompt)) is not None:
            # "Phrase the tool result" step: repeat the calculator's number (it came from the real calculator).
            body = f"The calculator result is {m.group(1)}."
        elif '"expression"' in prompt and json_mode is False and self._extracts(messages):
            # Calculator flow: "[MOCK] {"expression": ...}" - still marked; the calculator finds the JSON inside.
            expr = self._extracts(messages)
            return LLMCallResult(status=CallStatus.ok, text=f"{MOCK_PREFIX} " + json.dumps({"expression": expr}),
                                 output_tokens=_approx_tokens(expr), finish_reason="stop",
                                 latency_ms=round((time.perf_counter() - start) * 1000, 3), **common)
        else:
            last_user = next((m for m in reversed(messages) if m.get("role") == "user"), {})
            question = message_text([last_user]).strip().replace("\n", " ")
            digest = hashlib.sha256(f"{self.role}|{prompt}".encode()).hexdigest()[:8]
            body = f"({self.role.value} model) response {digest} to: {question[:80]}"
        text = f"{MOCK_PREFIX} {body}"
        return LLMCallResult(status=CallStatus.ok, text=text, output_tokens=_approx_tokens(text), finish_reason="stop",
                             latency_ms=round((time.perf_counter() - start) * 1000, 3), **common)
