"""In-memory answer cache for the API process (reliability session).

Why: on free tiers, the same demo question asked twice should not spend a second rate-limited call.

Rules (simple words):
- The key is: normalised question text + image fingerprint + audio fingerprint and format + mode + budget preset +
  confidence threshold +
  use_memory + every role's provider / model / reasoning effort (and its backup). Change any of those and it is a
  different question.
- Only SUCCESSFUL answers are stored: an answer exists, nothing failed to answer, not abstained, not low confidence,
  and the trace's mock flag matches the server's mode (a mock result is never served in real mode).
- Entries live 1 hour; at most 200 are kept (the least recently USED is dropped first: a hit counts as a use).
- A hit is free: 0 model calls, $0. The ORIGINAL run's metrics travel with it, clearly labelled as the original's.
- The benchmark never uses this cache (it calls the router directly, and asserts the cache is off).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass

from neuroroute.core.config import Settings
from neuroroute.core.schemas import ModelRole, RouteRequest, Trace

DEFAULT_TTL_S = 3600.0
DEFAULT_MAX_ENTRIES = 200


def normalise_text(text: str) -> str:
    return " ".join((text or "").split()).lower()


def _fingerprint(b64: str | None) -> str | None:
    payload = (b64 or "").strip()
    if payload.startswith("data:"):
        payload = payload.partition(",")[2]
    return hashlib.sha256(payload.encode()).hexdigest() if payload else None


def cache_key(req: RouteRequest, mode: str, settings: Settings, *, use_memory: bool) -> str:
    roles = {}
    for role in ModelRole:
        rc = settings.roles[role]
        roles[role.value] = [rc.provider, rc.model, rc.reasoning_effort,
                             rc.fallback_provider if settings.fallback_enabled else None,
                             rc.fallback_model if settings.fallback_enabled else None]
    material = {
        "text": normalise_text(req.text),
        "image": _fingerprint(req.image_b64),
        "audio": _fingerprint(req.audio_b64),           # Session 2: a different recording = a different question
        "audio_format": (req.audio_format or "").lower() or None,
        "mode": mode,
        "budget": req.budget_preset or settings.default_budget_preset,
        "threshold": req.confidence_threshold,
        "use_memory": use_memory,
        "policy": settings.policy,                 # Final Prompt 2: a different router = a different answer
        "cost_penalty": req.cost_penalty,
        "max_cost_usd": req.max_cost_usd,          # Final Prompt 3 knobs: a tighter budget may give another answer
        "deadline_ms": req.deadline_ms,
        "mock": settings.mock,
        "roles": roles,
    }
    return hashlib.sha256(json.dumps(material, sort_keys=True).encode()).hexdigest()


def cacheable(trace: Trace, settings: Settings) -> bool:
    """Only a clean, successful answer from the server's own mode is worth serving again."""
    return (trace.mock == settings.mock and bool(trace.final_answer and trace.final_answer.strip())
            and not trace.abstained and trace.error is None and trace.error_info is None
            and not trace.low_confidence and not trace.cached)


@dataclass
class CacheEntry:
    trace: Trace
    stored_at: float


class AnswerCache:
    def __init__(self, *, ttl_s: float = DEFAULT_TTL_S, max_entries: int = DEFAULT_MAX_ENTRIES,
                 clock: Callable[[], float] = time.monotonic) -> None:
        self.ttl_s, self.max_entries, self._clock = ttl_s, max_entries, clock
        self._items: OrderedDict[str, CacheEntry] = OrderedDict()
        self._lock = threading.Lock()
        self.hits = self.misses = 0

    def get(self, key: str) -> tuple[Trace, float] | None:
        """(the original trace, its age in seconds), or None."""
        with self._lock:
            entry = self._items.get(key)
            now = self._clock()
            if entry is None or now - entry.stored_at > self.ttl_s:
                if entry is not None:
                    del self._items[key]
                self.misses += 1
                return None
            self.hits += 1
            self._items.move_to_end(key)       # LRU: a question asked again stays in the cache longest
            return entry.trace, now - entry.stored_at

    def put(self, key: str, trace: Trace) -> None:
        with self._lock:
            self._items[key] = CacheEntry(trace=trace, stored_at=self._clock())
            self._items.move_to_end(key)
            while len(self._items) > self.max_entries:
                self._items.popitem(last=False)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    def clear(self) -> None:
        with self._lock:
            self._items.clear()


def cached_trace(original: Trace, age_s: float, request_id: str, timestamp: str, latency_ms: float) -> Trace:
    """What THIS request cost: nothing. No model ran, so no nodes, tokens or cost; the answer is the original's,
    and cached_from_request_id points at the run that produced it."""
    return original.model_copy(update={
        "request_id": request_id, "timestamp": timestamp, "cached": True,
        "cached_from_request_id": original.request_id, "cached_age_s": round(age_s, 1),
        "nodes_executed": [], "node_results": [], "models_invoked": [], "roles_invoked": [],
        "input_tokens": 0, "output_tokens": 0, "reasoning_tokens": None, "total_latency_ms": round(latency_ms, 1),
        "estimated_cost_usd": 0.0, "billed_cost_usd": 0.0, "budget": None,
    }, deep=True)
