"""Client-side throttle: space calls to one provider so we stay under its requests-per-minute.

Free tiers have low RPM limits; waiting a little on our side is cheaper than getting 429 errors.

Reliability session (several judges at once):
- One throttle per provider is shared by every request in the API process (adapters/factory.py), so two
  overlapping requests queue: the second WAITS for its slot instead of both getting HTTP 429.
- A slot is reserved under the lock and the waiting happens outside it, so queued requests keep their order.
- If the wait for a slot would be longer than `max_wait_s` (default 20 s), we do not leave the page spinning:
  ThrottleWaitTooLong is raised (the adapter turns it into error type "rate_limited" with the wait in seconds).
- When the provider answers 429 with Retry-After, `block_for()` makes every request on that provider wait (or
  fail fast) until then, instead of each one hitting the same 429.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable


class ThrottleWaitTooLong(RuntimeError):
    def __init__(self, wait_s: float):
        super().__init__(f"the provider's request queue is {wait_s:.0f}s long (client-side rate limit); not waiting")
        self.wait_s = wait_s


class Throttle:
    def __init__(self, rpm: int, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep, max_wait_s: float | None = None) -> None:
        if rpm <= 0:
            raise ValueError("rpm must be > 0")
        self.interval = 60.0 / rpm
        self.max_wait_s = max_wait_s
        self._clock = clock
        self._sleep = sleep
        self._next_allowed = 0.0
        self._blocked_until = 0.0
        self.last_rate_limited: float | None = None    # clock() of the last 429 seen on this provider
        self.requests_left: int | None = None          # Session 3: x-ratelimit-remaining-requests, if sent
        self.requests_left_at: float | None = None
        self._lock = threading.Lock()

    def wait(self, max_wait_s: float | None = None) -> float:
        """Block until a call is allowed. Returns how many seconds we waited.
        Raises ThrottleWaitTooLong (without taking a slot) when the wait would exceed max_wait_s."""
        limit = self.max_wait_s if max_wait_s is None else max_wait_s
        with self._lock:
            now = self._clock()
            start = max(now, self._next_allowed, self._blocked_until)
            waited = start - now
            if limit is not None and waited > limit:
                raise ThrottleWaitTooLong(waited)
            self._next_allowed = start + self.interval
        if waited > 0:
            self._sleep(waited)
        return waited

    def block_for(self, seconds: float) -> None:
        """The provider said 'wait N seconds' (429 + Retry-After): every caller on this provider waits too."""
        with self._lock:
            now = self._clock()
            self.last_rate_limited = now
            self._blocked_until = max(self._blocked_until, now + max(0.0, seconds))

    def note_requests_left(self, left: int) -> None:
        """Session 3: the provider's own count of requests left (Groq: per day), from its response headers."""
        with self._lock:
            self.requests_left = left
            self.requests_left_at = self._clock()

    def mark_rate_limited(self) -> None:
        with self._lock:
            self.last_rate_limited = self._clock()

    def status(self) -> dict:
        """For /health: is this provider busy right now, and when was it last rate limited (seconds ago)?"""
        with self._lock:
            now = self._clock()
            ago = None if self.last_rate_limited is None else round(now - self.last_rate_limited, 1)
            blocked = max(0.0, self._blocked_until - now)
            queue = max(0.0, self._next_allowed - now)
            left = self.requests_left
        return {"rate_limited_s_ago": ago, "blocked_for_s": round(blocked, 1), "queue_s": round(queue, 1),
                "requests_left": left}
