"""Quota guard for the outcome-matrix collector.

Groq's x-ratelimit-remaining-tokens header counts tokens per MINUTE, not per day. So we keep our OWN daily token
counter per model, from each call's `usage` (input + output tokens), in data/matrix/usage-<UTC date>.json.

- daily stop: the collector stops cleanly before the next call once any model has used >= stop_fraction (60%) of
  its daily token limit.
- per-minute window: before a call, wait (never fail) until the last 60 s of tokens for that model plus the next
  call's estimate fit under the tokens-per-minute limit.
- error streak: stop after N (5) failed tier runs in a row.
- headers: x-ratelimit-reset-requests (time until the requests-per-DAY window is full again), the limits and the
  remaining requests are recorded so we learn when the daily window resets.

Daily limits: Groq rate-limits page (https://console.groq.com/docs/rate-limits), read 2026-12-07: openai/gpt-oss-20b,
openai/gpt-oss-120b and qwen/qwen3.8-27b each 200K tokens/day, 8K tokens/min, 1K requests/day, 30 requests/min.
The page did not make clear whether that table is the Free or the Developer plan, so the collector ALSO stops on a
real "tokens per day" 429 (quota_exhausted), and records the limit headers Groq actually sends.
"""
from __future__ import annotations

import json
import re
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

GROQ_LIMITS_SOURCE = "https://console.groq.com/docs/rate-limits (read 2026-12-07)"
DAILY_TOKEN_LIMITS = {"openai/gpt-oss-20b": 200_000, "openai/gpt-oss-120b": 200_000, "qwen/qwen3.8-27b": 200_000}
TOKENS_PER_MINUTE = 8_000
STOP_FRACTION = 0.6
MAX_ERRORS_IN_A_ROW = 5

HEADERS_KEPT = ("x-ratelimit-reset-requests", "x-ratelimit-remaining-requests", "x-ratelimit-limit-requests",
                "x-ratelimit-limit-tokens", "x-ratelimit-remaining-tokens", "x-ratelimit-reset-tokens")


def utc_today() -> str:
    return datetime.now(timezone.utc).date().isoformat()


def parse_duration_s(text: str | None) -> float | None:
    """Groq durations like '2m59.56s', '7.66s', '1h2m3s', '120ms' -> seconds."""
    if not text:
        return None
    total, found = 0.0, False
    for value, unit in re.findall(r"(\d+(?:\.\d+)?)(ms|h|m|s)", text.strip()):
        found = True
        total += float(value) * {"h": 3600, "m": 60, "s": 1, "ms": 0.001}[unit]
    return round(total, 3) if found else None


class QuotaStop(Exception):
    """Raised (and caught by the collector) to stop cleanly."""


class QuotaGuard:
    def __init__(self, usage_dir: Path, *, daily_limits: dict[str, int] | None = None,
                 stop_fraction: float = STOP_FRACTION, tokens_per_minute: int = TOKENS_PER_MINUTE,
                 max_errors_in_a_row: int = MAX_ERRORS_IN_A_ROW, today: str | None = None,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 log: Callable[[str], None] = print) -> None:
        self.daily_limits = dict(DAILY_TOKEN_LIMITS if daily_limits is None else daily_limits)
        self.stop_fraction = stop_fraction
        self.tokens_per_minute = tokens_per_minute
        self.max_errors_in_a_row = max_errors_in_a_row
        self.today = today or utc_today()
        self.path = Path(usage_dir) / f"usage-{self.today}.json"
        self._clock, self._sleep, self._log = clock, sleep, log
        self._window: dict[str, deque[tuple[float, int]]] = {}
        self.errors_in_a_row = 0
        self.waited_s = 0.0
        self.state: dict[str, Any] = {"date": self.today, "counter": "our own, from usage (input + output tokens)",
                                      "tokens": {}, "calls": {}, "headers": {}, "limits": self.daily_limits,
                                      "stop_fraction": stop_fraction}
        if self.path.is_file():
            saved = json.loads(self.path.read_text(encoding="utf-8"))
            for k in ("tokens", "calls", "headers"):
                self.state[k] = saved.get(k, {})

    # ------------------------------------------------------------ daily counter
    def used(self, model: str) -> int:
        return int(self.state["tokens"].get(model, 0))

    def threshold(self, model: str) -> int | None:
        limit = self.daily_limits.get(model)
        return None if limit is None else int(limit * self.stop_fraction)

    def record(self, model: str, tokens: int) -> None:
        tokens = max(0, int(tokens))
        self.state["tokens"][model] = self.used(model) + tokens
        self.state["calls"][model] = int(self.state["calls"].get(model, 0)) + 1
        self._window.setdefault(model, deque()).append((self._clock(), tokens))
        self.save()

    def stop_reason(self, models: list[str] | None = None) -> str | None:
        """Why the collector must stop now, or None. Checked before every call."""
        for model in (models or list(self.daily_limits)):
            t = self.threshold(model)
            if t is not None and self.used(model) >= t:
                return (f"{model} used {self.used(model):,} tokens today (our counter), which reaches "
                        f"{self.stop_fraction:.0%} of its {self.daily_limits[model]:,}/day limit ({t:,})")
        if self.errors_in_a_row >= self.max_errors_in_a_row:
            return f"{self.errors_in_a_row} errors in a row"
        return None

    def check(self, models: list[str] | None = None) -> None:
        reason = self.stop_reason(models)
        if reason:
            raise QuotaStop(reason)

    def error(self) -> None:
        self.errors_in_a_row += 1

    def success(self) -> None:
        self.errors_in_a_row = 0

    # ------------------------------------------------------------ per-minute window (wait, don't fail)
    def minute_tokens(self, model: str) -> int:
        now = self._clock()
        win = self._window.setdefault(model, deque())
        while win and now - win[0][0] >= 60.0:
            win.popleft()
        return sum(t for _, t in win)

    def wait_for_minute(self, model: str, estimate: int) -> float:
        """Sleep until `estimate` more tokens fit in this model's last 60 s. Returns seconds waited."""
        waited = 0.0
        while True:
            used = self.minute_tokens(model)
            win = self._window.get(model)
            if not win or used + estimate <= self.tokens_per_minute:
                break
            delay = max(0.5, 60.0 - (self._clock() - win[0][0]) + 0.5)
            self._log(f"  waiting {delay:.0f}s: {model} used {used:,} tokens in the last minute "
                      f"(limit {self.tokens_per_minute:,}/min, next call ~{estimate:,})")
            self._sleep(delay)
            waited += delay
        self.waited_s += waited
        return waited

    def sleep(self, seconds: float) -> None:
        self._sleep(seconds)
        self.waited_s += seconds

    # ------------------------------------------------------------ headers
    def note_headers(self, model: str, headers: Any) -> None:
        kept = {}
        for name in HEADERS_KEPT:
            try:
                value = headers.get(name)
            except AttributeError:
                return
            if value is not None:
                kept[name] = str(value)
        if not kept:
            return
        kept["seen_at_utc"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        reset = parse_duration_s(kept.get("x-ratelimit-reset-requests"))
        if reset is not None:
            kept["requests_window_full_again_utc"] = datetime.fromtimestamp(
                datetime.now(timezone.utc).timestamp() + reset, timezone.utc).isoformat(timespec="seconds")
        self.state["headers"][model] = kept
        self.save()

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(self.state, indent=2, sort_keys=True), encoding="utf-8", newline="\n")

    def summary(self) -> dict[str, Any]:
        return {m: {"tokens_today": self.used(m), "stop_at": self.threshold(m), "limit": self.daily_limits.get(m),
                    "calls_today": self.state["calls"].get(m, 0), "headers": self.state["headers"].get(m)}
                for m in sorted(set(self.daily_limits) | set(self.state["tokens"]))}
