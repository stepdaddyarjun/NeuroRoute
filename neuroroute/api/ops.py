"""GET /ops/live (Final Prompt 3): what this API process did since it started, as totals only.

It NEVER keeps prompt text, images, audio or answers: only category, answering tier, node types, latency, estimated
cost, the stop rule and the mock flag of each request. Everything is in memory and forgotten on restart.

Costs are "estimated cost at reference prices" (free-tier calls are billed $0). The always-strong figure is the
PRE-RUN estimate of the fixed strong pipeline (retrieve -> strong model, or vision for an image) for the same
requests, from the planner's token estimates; it was not measured. Cache hits are counted separately and left out
of both cost sums (a cache would help a fixed pipeline just as much).
"""
from __future__ import annotations

import threading
import time
from collections import Counter, deque
from datetime import datetime, timezone

from neuroroute.core.schemas import NodeStatus, NodeType, Trace

ANSWER_TYPES = (NodeType.llm_small, NodeType.llm_medium, NodeType.llm_strong, NodeType.vision)
LAST_N = 20
LATENCY_WINDOW = 2000


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return round(v[lo] + (v[hi] - v[lo]) * (pos - lo), 1)


def answering_tier(trace: Trace) -> str:
    """The node type of the last executed model node that answered (calculator for a 0-call fast path)."""
    executed = [r for r in trace.node_results if r.status == NodeStatus.executed]
    for r in reversed(executed):
        if r.type in ANSWER_TYPES:
            return r.type.value
    if any(r.type == NodeType.calculator for r in executed):
        return "calculator"
    return "none"


class OpsStats:
    def __init__(self) -> None:
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self._t0 = time.monotonic()
        self._lock = threading.Lock()
        self.requests = 0
        self.cache_hits = 0
        self.by_category: Counter[str] = Counter()
        self.by_tier: Counter[str] = Counter()
        self.by_mode: Counter[str] = Counter()
        self.latencies: deque[float] = deque(maxlen=LATENCY_WINDOW)
        self.spent_usd = 0.0
        self.always_strong_usd = 0.0
        self.priced_requests = 0
        self.last: deque[dict] = deque(maxlen=LAST_N)

    def record(self, trace: Trace, *, always_strong_usd: float | None) -> None:
        category = trace.complexity.category.value if trace.complexity else "fixed_pipeline"
        tier = answering_tier(trace) if not trace.cached else "cache"
        nodes: list[str] = []
        for r in trace.node_results:
            if r.status == NodeStatus.executed and r.type.value not in nodes:
                nodes.append(r.type.value)
        with self._lock:
            self.requests += 1
            self.by_mode[trace.mode.value] += 1
            self.by_category[category] += 1
            self.by_tier[tier] += 1
            self.latencies.append(float(trace.total_latency_ms))
            if trace.cached:
                self.cache_hits += 1
            elif always_strong_usd is not None:
                self.spent_usd += trace.estimated_cost_usd
                self.always_strong_usd += always_strong_usd
                self.priced_requests += 1
            self.last.appendleft({
                "time": trace.timestamp, "mode": trace.mode.value, "category": category, "tier": tier,
                "node_types": nodes, "ms": round(trace.total_latency_ms, 1),
                "estimated_cost_usd": round(trace.estimated_cost_usd, 8), "mock": trace.mock,
                "cached": trace.cached,
                "stop_rule": trace.stop_decision.rule.value if trace.stop_decision else None,
            })

    def snapshot(self, provider_status: dict) -> dict:
        with self._lock:
            lat = list(self.latencies)
            saved = self.always_strong_usd - self.spent_usd
            return {
                "since": self.started_at, "uptime_s": round(time.monotonic() - self._t0, 1),
                "requests": self.requests, "cache_hits": self.cache_hits,
                "by_mode": dict(self.by_mode), "by_category": dict(self.by_category), "by_tier": dict(self.by_tier),
                "latency_ms": {"p50": _pct(lat, 0.5), "p95": _pct(lat, 0.95), "n": len(lat)},
                "cost": {
                    "requests_priced": self.priced_requests,
                    "estimated_spent_usd": round(self.spent_usd, 8),
                    "estimated_always_strong_usd": round(self.always_strong_usd, 8),
                    "estimated_difference_usd": round(saved, 8),
                    "note": ("estimated cost at reference prices (free-tier calls are billed $0); always-strong = "
                             "the planner's PRE-RUN estimate of retrieve -> strong (vision for images) for the same "
                             "non-cached requests, not measured"),
                },
                "providers": provider_status,
                "last_decisions": list(self.last),
                "privacy": "totals only: no prompt text, images, audio or answers are kept",
            }
