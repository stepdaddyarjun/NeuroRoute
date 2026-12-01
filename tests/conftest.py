"""Shared test setup: mock mode, no .env, and NO network (any socket connect fails the test)."""
from __future__ import annotations

import socket

import pytest

from neuroroute.adapters.factory import reset_throttles
from neuroroute.core.config import Settings, load_settings
from neuroroute.core.pricing import PriceTable

KEY_VARS = ["GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL"]


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROROUTE_SKIP_DOTENV", "1")
    monkeypatch.setenv("NEUROROUTE_MOCK", "true")
    for var in KEY_VARS:
        monkeypatch.delenv(var, raising=False)

    def _no_network(*args, **kwargs):
        raise RuntimeError("network access is not allowed in tests")

    monkeypatch.setattr(socket.socket, "connect", _no_network)
    monkeypatch.setattr(socket.socket, "connect_ex", _no_network)
    monkeypatch.setattr(socket, "create_connection", _no_network)
    reset_throttles()


def env(**overrides: str) -> dict[str, str]:
    base = {
        "NEUROROUTE_MOCK": "true",
        "SMALL_LLM_PROVIDER": "groq", "SMALL_LLM_MODEL": "llama-3.1-8b-instant",
        "MEDIUM_LLM_PROVIDER": "groq", "MEDIUM_LLM_MODEL": "qwen/qwen3-32b",
        "STRONG_LLM_PROVIDER": "groq", "STRONG_LLM_MODEL": "llama-3.3-70b-versatile",
        "VISION_LLM_PROVIDER": "groq", "VISION_LLM_MODEL": "meta-llama/llama-4-scout-17b-16e-instruct",
        "VERIFIER_LLM_PROVIDER": "groq", "VERIFIER_LLM_MODEL": "openai/gpt-oss-120b",
    }
    base.update(overrides)
    return base


@pytest.fixture
def settings() -> Settings:
    return load_settings(env())


@pytest.fixture
def prices(settings: Settings) -> PriceTable:
    return PriceTable.load(settings.pricing_path)


class FakeProbe:
    """Stand-in for the P3 BM25 probe: high score for company-handbook-ish queries."""
    available = True

    def __init__(self, score: float = 0.8, words: tuple[str, ...] = ("leave", "policy", "vacation", "acme")):
        self.score, self.words = score, words

    def probe(self, query: str) -> float:
        return self.score if any(w in query.lower() for w in self.words) else 0.05
