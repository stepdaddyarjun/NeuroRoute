"""Deterministic MockAdapter: no network, same input -> same output, always marked "[MOCK]".

Session 2: transcribe() always "hears" MOCK_TRANSCRIPT (4.0 s), except for a SILENT WAV (every sample below 2% of
full scale), which gives an empty transcript - so tests (and a mock demo) can show the "no speech" stop.

Final Prompt 7 (load test): NEUROROUTE_MOCK_LATENCY_MS="300,100" makes every mock complete() sleep a uniform
300 +/- 100 ms, like a real provider. Unset (the default) = no sleep, so nothing else changes."""
from __future__ import annotations

import array
import hashlib
import io
import json
import os
import random
import re
import sys
import time
import wave

from neuroroute.adapters.base import Message, RetryGuard, guard_audio, guard_image, message_text
from neuroroute.core.schemas import CallStatus, LLMCallResult, ModelRole, TranscriptionResult

MOCK_PREFIX = "[MOCK]"
MOCK_TRANSCRIPT = f"{MOCK_PREFIX} transcript: what is the payload limit of the K2 robot arm?"
MOCK_AUDIO_SECONDS = 4.0
SILENCE_PEAK = 0.02     # a WAV whose loudest sample is below 2% of full scale counts as silence
_TOOL_RESULT = re.compile(r"using exactly this result: (\S+)")
_EXPR = re.compile(r"\(?\s*\d+(?:\.\d+)?(?:\s*(?:\*\*|[-+*/%])\s*\(?\s*\d+(?:\.\d+)?\s*\)?)+")


MOCK_LATENCY_ENV = "NEUROROUTE_MOCK_LATENCY_MS"


def mock_latency_s() -> float:
    """Seconds to sleep for one mock call, from NEUROROUTE_MOCK_LATENCY_MS="mean[,jitter]" (0 when unset)."""
    raw = os.environ.get(MOCK_LATENCY_ENV, "").strip()
    if not raw:
        return 0.0
    try:
        parts = [float(x) for x in raw.split(",")]
    except ValueError:
        raise ValueError(f"{MOCK_LATENCY_ENV} must look like 300 or 300,100 (milliseconds)") from None
    mean, jitter = parts[0], (parts[1] if len(parts) > 1 else 0.0)
    if len(parts) > 2 or mean < 0 or jitter < 0 or jitter > mean or mean > 60000:
        raise ValueError(f"{MOCK_LATENCY_ENV} must look like 300 or 300,100 (milliseconds, 0 <= jitter <= mean)")
    return random.uniform(mean - jitter, mean + jitter) / 1000.0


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
        if (delay := mock_latency_s()) > 0:     # load test only: pretend to be a provider
            time.sleep(delay)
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

    def transcribe(self, audio_bytes: bytes, filename: str, fmt: str, *,
                   no_speech_prob: float = 0.6, min_billed_s: float = 10.0,
                   language: str | None = None) -> TranscriptionResult:
        guard_audio(self.role)
        start = time.perf_counter()
        common = dict(provider=self.provider, model=self.model, mock=True)
        if self._fail_with:
            return TranscriptionResult(status=CallStatus.error, error=f"{MOCK_PREFIX} {self._fail_with}",
                                       error_type="provider_down",
                                       latency_ms=round((time.perf_counter() - start) * 1000, 3), **common)
        silent = fmt == "wav" and is_silent_wav(audio_bytes)
        text = "" if silent else (self._fixed_text if self._fixed_text is not None else MOCK_TRANSCRIPT)
        duration = 0.0 if silent else MOCK_AUDIO_SECONDS
        return TranscriptionResult(status=CallStatus.ok, text=text, duration_s=duration,
                                   billed_s=max(duration, min_billed_s), no_speech=not text,
                                   segments=0 if silent else 1,
                                   latency_ms=round((time.perf_counter() - start) * 1000, 3), **common)


def is_silent_wav(data: bytes) -> bool:
    """True for a 16-bit PCM WAV whose loudest sample is below SILENCE_PEAK of full scale."""
    try:
        with wave.open(io.BytesIO(data), "rb") as w:
            if w.getsampwidth() != 2:
                return False
            frames = w.readframes(w.getnframes())
    except (wave.Error, EOFError):
        return False
    samples = array.array("h", frames)
    if sys.byteorder == "big":
        samples.byteswap()
    return not samples or max(abs(x) for x in samples) < SILENCE_PEAK * 32768
