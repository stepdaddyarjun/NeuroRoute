"""Shared test setup: mock mode, no .env, and NO network (only loopback sockets are allowed;
Windows' asyncio needs a local socketpair for the FastAPI TestClient)."""
from __future__ import annotations

import os
import socket

# Set before ANY test module imports neuroroute (e.g. neuroroute.api.main builds its app at import time),
# so the real .env is never loaded during tests.
os.environ["NEUROROUTE_SKIP_DOTENV"] = "1"
os.environ["NEUROROUTE_MOCK"] = "true"
# P10: routing memory never touches data/memory/ during tests (each test also gets its own folder below).
import tempfile  # noqa: E402
os.environ["NEUROROUTE_MEMORY_DIR"] = tempfile.mkdtemp(prefix="nr-memory-")

import pytest  # noqa: E402

from neuroroute.adapters.factory import reset_throttles
from neuroroute.core.config import Settings, load_settings
from neuroroute.core.pricing import PriceTable

KEY_VARS = ["GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL"]


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    monkeypatch.setenv("NEUROROUTE_SKIP_DOTENV", "1")
    monkeypatch.setenv("NEUROROUTE_MEMORY_DIR", str(tmp_path / "memory"))
    monkeypatch.setenv("NEUROROUTE_MOCK", "true")
    for var in KEY_VARS:
        monkeypatch.delenv(var, raising=False)

    real_connect, real_connect_ex = socket.socket.connect, socket.socket.connect_ex
    loopback = {"127.0.0.1", "::1", "localhost"}

    def _host(address) -> str:
        return address[0] if isinstance(address, tuple) else str(address)

    def _connect(self, address):
        if _host(address) in loopback:
            return real_connect(self, address)
        raise RuntimeError(f"network access is not allowed in tests (tried {address!r})")

    def _connect_ex(self, address):
        if _host(address) in loopback:
            return real_connect_ex(self, address)
        raise RuntimeError(f"network access is not allowed in tests (tried {address!r})")

    def _no_create_connection(*args, **kwargs):
        raise RuntimeError("network access is not allowed in tests")

    monkeypatch.setattr(socket.socket, "connect", _connect)
    monkeypatch.setattr(socket.socket, "connect_ex", _connect_ex)
    monkeypatch.setattr(socket, "create_connection", _no_create_connection)
    reset_throttles()


def env(**overrides: str) -> dict[str, str]:
    base = {
        "NEUROROUTE_MOCK": "true",
        # the P8 default ladder (.env.example)
        "SMALL_LLM_PROVIDER": "groq", "SMALL_LLM_MODEL": "openai/gpt-oss-20b", "SMALL_LLM_REASONING_EFFORT": "low",
        "MEDIUM_LLM_PROVIDER": "groq", "MEDIUM_LLM_MODEL": "openai/gpt-oss-120b", "MEDIUM_LLM_REASONING_EFFORT": "low",
        "STRONG_LLM_PROVIDER": "groq", "STRONG_LLM_MODEL": "openai/gpt-oss-120b", "STRONG_LLM_REASONING_EFFORT": "high",
        "VISION_LLM_PROVIDER": "groq", "VISION_LLM_MODEL": "qwen/qwen3.8-27b", "VISION_LLM_REASONING_EFFORT": "none",
        "VERIFIER_LLM_PROVIDER": "groq", "VERIFIER_LLM_MODEL": "qwen/qwen3.8-27b",
        "VERIFIER_LLM_REASONING_EFFORT": "none",
    }
    base.update(overrides)
    return base


@pytest.fixture
def settings() -> Settings:
    return load_settings(env())


@pytest.fixture
def prices(settings: Settings) -> PriceTable:
    return PriceTable.load(settings.pricing_path)


@pytest.fixture
def tracer(tmp_path):
    from neuroroute.observability.tracing import TraceLogger
    return TraceLogger(tmp_path / "traces")


class FakeProbe:
    """Stand-in for the P3 BM25 probe: high score for company-handbook-ish queries."""
    available = True

    def __init__(self, score: float = 0.8, words: tuple[str, ...] = ("leave", "policy", "vacation", "acme")):
        self.score, self.words = score, words

    def __call__(self, query: str) -> float:
        return self.score if any(w in query.lower() for w in self.words) else 0.05
