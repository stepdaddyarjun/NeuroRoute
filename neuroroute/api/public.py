"""Final Prompt 3: what makes the API safe to put on the internet (NEUROROUTE_PUBLIC_API=true).

Simple words:
- WHO is asking (client_id): the socket address. Behind a proxy we control (NEUROROUTE_TRUST_PROXY=true) the FIRST
  X-Forwarded-For value instead; without that setting the header is ignored, because anyone can fake it.
- Per-client limits (ClientLimiter), ON TOP of the global demo limits: DEMO_CLIENT_PER_MINUTE (4) and
  DEMO_CLIENT_PER_DAY (40) model-calling requests. A cache hit is free; a request refused before any model call is
  given back. The right DEMO_ACCESS_CODE in the X-Demo-Code header lifts ONLY these per-client limits.
- /plan/live has its own small limit (RateWindow): 15 previews per second per client (it never calls a model).
- StreamGate: at most DEMO_MAX_STREAMS (4) /route/stream connections open at once.
- SECURITY_HEADERS go on every response: a strict Content-Security-Policy (own origin only; data: and blob: for
  images and audio), nosniff, no referrer. There is no CORS middleware, so browsers on other sites can't read us.
Everything is in memory and forgotten on restart.
"""
from __future__ import annotations

import hashlib
import hmac
import math
import secrets
import threading
import time
from collections import deque
from collections.abc import Callable
from datetime import datetime, timezone

from starlette.requests import Request

from neuroroute.core.config import Settings
from neuroroute.core.errors import ErrorType

CSP = ("default-src 'self'; img-src 'self' data: blob:; media-src 'self' data: blob:; "
       "script-src 'self'; style-src 'self'; connect-src 'self'; font-src 'self'; object-src 'none'; "
       "base-uri 'self'; form-action 'self'; frame-ancestors 'none'")
SECURITY_HEADERS = {
    "Content-Security-Policy": CSP,
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
}


def client_id(request: Request, trust_proxy: bool) -> str:
    """The first X-Forwarded-For value only when we trust the proxy; otherwise the socket address."""
    if trust_proxy:
        fwd = request.headers.get("x-forwarded-for", "")
        first = fwd.split(",")[0].strip()
        if first:
            return first[:64]
    return (request.client.host if request.client else "unknown")[:64]


def code_ok(request: Request, settings: Settings) -> bool:
    """A correct X-Demo-Code header (constant-time compare). No code configured = never ok."""
    code = settings.public_demo.access_code
    given = request.headers.get("x-demo-code")
    if code is None or not given:
        return False
    return hmac.compare_digest(given.encode("utf-8"), code.get_secret_value().encode("utf-8"))


def new_view_token() -> str:
    return secrets.token_urlsafe(16)


def token_hash(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def token_ok(token: str | None, stored_hash: str | None) -> bool:
    if not token or not stored_hash:
        return False
    return hmac.compare_digest(token_hash(token), stored_hash)


class ClientLimiter:
    """Per-client sliding minute + UTC-day counters (model-calling requests)."""

    WINDOW_S = 60.0

    def __init__(self, per_minute: int, per_day: int, *, clock: Callable[[], float] = time.time,
                 max_clients: int = 10000) -> None:
        self.per_minute, self.per_day, self._clock, self.max_clients = per_minute, per_day, clock, max_clients
        self._minute: dict[str, deque[float]] = {}
        self._days: dict[str, tuple[str, int]] = {}
        self._lock = threading.Lock()

    def _prune(self, now: float) -> None:
        if len(self._minute) <= self.max_clients:
            return
        for cid in [c for c, w in self._minute.items() if not w or now - w[-1] >= self.WINDOW_S]:
            del self._minute[cid]
        today = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
        for cid in [c for c, (d, _) in self._days.items() if d != today]:
            del self._days[cid]

    def try_acquire(self, client: str) -> tuple[ErrorType, float | None, int] | None:
        """None = go ahead (counted). Otherwise (error type, seconds to wait or None, the limit)."""
        with self._lock:
            now = self._clock()
            self._prune(now)
            today = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
            day, used = self._days.get(client, (today, 0))
            if day != today:
                used = 0
            if used >= self.per_day:
                return ErrorType.client_daily_limit, None, self.per_day
            window = self._minute.setdefault(client, deque())
            while window and now - window[0] >= self.WINDOW_S:
                window.popleft()
            if len(window) >= self.per_minute:
                return ErrorType.client_busy, float(max(1, math.ceil(self.WINDOW_S - (now - window[0])))), \
                    self.per_minute
            window.append(now)
            self._days[client] = (today, used + 1)
            return None

    def refund(self, client: str) -> None:
        with self._lock:
            window = self._minute.get(client)
            if window:
                window.pop()
            if client in self._days:
                day, used = self._days[client]
                self._days[client] = (day, max(0, used - 1))


class RateWindow:
    """At most `limit` calls per `window_s` seconds per client (the /plan/live limit)."""

    def __init__(self, limit: int, window_s: float = 1.0, *, clock: Callable[[], float] = time.monotonic,
                 max_clients: int = 10000) -> None:
        self.limit, self.window_s, self._clock, self.max_clients = limit, window_s, clock, max_clients
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def allow(self, client: str) -> bool:
        with self._lock:
            now = self._clock()
            if len(self._calls) > self.max_clients:
                self._calls = {c: w for c, w in self._calls.items() if w and now - w[-1] < self.window_s}
            w = self._calls.setdefault(client, deque())
            while w and now - w[0] >= self.window_s:
                w.popleft()
            if len(w) >= self.limit:
                return False
            w.append(now)
            return True


class StreamGate:
    """At most `limit` streams open at once (None = no limit: local use)."""

    def __init__(self, limit: int | None) -> None:
        self.limit = limit
        self.open = 0
        self._lock = threading.Lock()

    def try_open(self) -> bool:
        with self._lock:
            if self.limit is not None and self.open >= self.limit:
                return False
            self.open += 1
            return True

    def close(self) -> None:
        with self._lock:
            self.open = max(0, self.open - 1)
