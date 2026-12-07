"""Run events (Final Prompt 3): a live stream of what the router is doing while a request runs.

Simple words: the router, the LangGraph loop and the DAG executor accept an OPTIONAL `on_event` callback. Each step
calls it with a small RunEvent {seq, t_ms, type, data}. With on_event=None nothing is sent and nothing changes.

Rules:
- seq counts 0, 1, 2, ... per run; t_ms is milliseconds since the run started.
- data is key-redacted. It NEVER contains keys, the user's prompt text or the prompts sent to a model; model output
  only as the existing redacted 200-character summary.
- A callback that raises is logged and ignored: watching a run can never break it.
"""
from __future__ import annotations

import logging
import threading
import time
from collections.abc import Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.redact import redact, redact_obj

log = logging.getLogger(__name__)


class EventType(StrEnum):
    run_started = "run_started"
    analysis = "analysis"
    estimate = "estimate"
    plan = "plan"
    node_started = "node_started"
    node_finished = "node_finished"
    node_skipped = "node_skipped"
    confidence = "confidence"
    escalation_decision = "escalation_decision"
    stop = "stop"
    final = "final"
    error = "error"


class RunEvent(BaseModel):
    model_config = ConfigDict(extra="forbid")
    seq: int = Field(ge=0)
    t_ms: float = Field(ge=0)
    type: EventType
    data: dict[str, Any] = Field(default_factory=dict)


OnEvent = Callable[[RunEvent], None]


class EventEmitter:
    """Numbers and times the events of ONE run and hands them to on_event."""

    def __init__(self, on_event: OnEvent | None = None, *, started: float | None = None) -> None:
        self.on_event = on_event
        self.started = started if started is not None else time.perf_counter()
        self._seq = 0
        self._lock = threading.Lock()

    @property
    def active(self) -> bool:
        return self.on_event is not None

    def __call__(self, kind: EventType | str, data: dict[str, Any] | None = None) -> None:
        if self.on_event is None:
            return
        with self._lock:
            event = RunEvent(seq=self._seq, t_ms=round((time.perf_counter() - self.started) * 1000, 1),
                             type=EventType(kind), data=redact_obj(data or {}))
            self._seq += 1
        try:
            self.on_event(event)
        except Exception as exc:  # noqa: BLE001 - a watcher must never break the run
            log.warning("run event callback failed: %s", redact(f"{type(exc).__name__}: {exc}"))


NULL_EMITTER = EventEmitter(None)


def node_payload(result: Any) -> dict[str, Any]:
    """A NodeResult for an event: what ran, how long, what it cost, and a redacted <= 200-character summary."""
    return {
        "node_id": result.node_id, "type": result.type.value, "status": result.status.value,
        "model": result.model, "model_label": result.model_label,
        "latency_ms": result.latency_ms, "input_tokens": result.input_tokens,
        "output_tokens": result.output_tokens, "reasoning_tokens": result.reasoning_tokens,
        "estimated_cost_usd": result.cost_usd, "reason": redact(result.reason or "")[:300],
        "error_type": result.error_type,
        "output_summary": redact(" ".join((result.output_summary or "").split()))[:200],
    }
