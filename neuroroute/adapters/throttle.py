"""Client-side throttle: space calls to one provider so we stay under its requests-per-minute.

Free tiers have low RPM limits; waiting a little on our side is cheaper than getting 429 errors.
"""
from __future__ import annotations

import threading
import time
from collections.abc import Callable


class Throttle:
    def __init__(self, rpm: int, *, clock: Callable[[], float] = time.monotonic,
                 sleep: Callable[[float], None] = time.sleep) -> None:
        if rpm <= 0:
            raise ValueError("rpm must be > 0")
        self.interval = 60.0 / rpm
        self._clock = clock
        self._sleep = sleep
        self._next_allowed = 0.0
        self._lock = threading.Lock()

    def wait(self) -> float:
        """Block until a call is allowed. Returns how many seconds we waited."""
        with self._lock:
            now = self._clock()
            waited = 0.0
            if self._next_allowed > now:
                waited = self._next_allowed - now
                self._sleep(waited)
                now = self._next_allowed
            self._next_allowed = now + self.interval
            return waited
