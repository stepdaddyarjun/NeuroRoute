"""Session 3: protection for the PUBLIC demo link (only when NEUROROUTE_PUBLIC_DEMO=true).

Why in the API (server side): Streamlit's per-session state resets when a visitor refreshes the page, and on the
host every visitor reaches the API through localhost, so per-visitor or per-IP limits in the API would not work.
So the API keeps ONE count for everybody together, in memory:

- at most DEMO_MAX_REQUESTS_PER_MINUTE (default 6) model-calling requests (/route, /baseline) in any 60 seconds
  -> 429 demo_busy with retry_after_s (when the oldest of those requests leaves the 60-second window);
- at most DEMO_MAX_REQUESTS_PER_DAY (default 300) per UTC day -> 429 demo_daily_limit.

A cache hit calls no model, so it is free (not counted). A request refused before any model call (bad input,
setup problem) is given back (refund). Everything is forgotten when the server restarts.

apply_public_caps: smaller input limits for the public demo (text 2000 characters, image 3 MB, audio 60 s / 5 MB).
"""
from __future__ import annotations

import math
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone

from neuroroute.core.config import Settings
from neuroroute.core.errors import ErrorType

WINDOW_S = 60.0


class DemoLimiter:
    def __init__(self, per_minute: int, per_day: int, *, clock: Callable[[], float] = time.time) -> None:
        self.per_minute, self.per_day, self._clock = per_minute, per_day, clock
        self._window: deque[float] = deque()
        self._day: str | None = None
        self._today = 0
        self._lock = threading.Lock()

    def _roll(self, now: float) -> None:
        day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
        if day != self._day:
            self._day, self._today = day, 0
        while self._window and now - self._window[0] >= WINDOW_S:
            self._window.popleft()

    def try_acquire(self) -> tuple[ErrorType, float | None] | None:
        """None = go ahead (the request is counted). Otherwise (demo_busy, seconds to wait) or
        (demo_daily_limit, None)."""
        with self._lock:
            now = self._clock()
            self._roll(now)
            if self._today >= self.per_day:
                return ErrorType.demo_daily_limit, None
            if len(self._window) >= self.per_minute:
                wait = WINDOW_S - (now - self._window[0])
                return ErrorType.demo_busy, float(max(1, math.ceil(wait)))
            self._window.append(now)
            self._today += 1
            return None

    def refund(self) -> None:
        """The last counted request never called a model (it was refused before): give it back."""
        with self._lock:
            if self._window:
                self._window.pop()
            self._today = max(0, self._today - 1)

    def stats(self) -> dict[str, int]:
        with self._lock:
            self._roll(self._clock())
            return {"used_today": self._today, "per_day": self.per_day,
                    "used_last_minute": len(self._window), "per_minute": self.per_minute}


def apply_public_caps(settings: Settings) -> Settings:
    """The settings with the public demo's (smaller) input limits. Never raises a limit above the normal one."""
    pd = settings.public_demo
    app = settings.app
    analyzer = app.analyzer.model_copy(update={
        "max_text_chars": min(app.analyzer.max_text_chars, pd.max_text_chars),
        "max_image_bytes": min(app.analyzer.max_image_bytes, int(pd.max_image_mb * 1_000_000))})
    audio = app.audio.model_copy(update={"max_mb": min(app.audio.max_mb, pd.max_audio_mb),
                                         "max_seconds": min(app.audio.max_seconds, pd.max_audio_seconds)})
    return settings.model_copy(update={"app": app.model_copy(update={"analyzer": analyzer, "audio": audio})})
