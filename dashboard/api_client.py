"""All HTTP calls from the dashboard to the NeuroRoute API (httpx). The dashboard never imports the engine.

Errors become ApiError with a kind the UI can design for:
  offline  - nothing listening at the API URL
  timeout  - the API did not answer in time
  http     - the API answered with an error status (its JSON detail is kept, and its plain-English card
             {type, title, explanation, what_to_try, retry_after_s} when it sent one)
"""
from __future__ import annotations

import os
import sys
from typing import Any

import httpx

DEFAULT_URL = "http://127.0.0.1:8000"


def venv_python(platform: str = sys.platform) -> str:
    """The venv's python for the commands we show: Windows keeps it in .venv\\Scripts, Linux / macOS in .venv/bin
    (the demo is deployed on Linux)."""
    return r".\.venv\Scripts\python.exe" if platform == "win32" else ".venv/bin/python"


PYTHON = venv_python()
START_COMMAND = f"{PYTHON} -m uvicorn neuroroute.api.main:app --port 8000"


CARD_KEYS = ("type", "title", "explanation", "what_to_try", "retry_after_s")


class ApiError(Exception):
    def __init__(self, kind: str, message: str, status: int | None = None, info: dict[str, Any] | None = None):
        super().__init__(message)
        self.kind, self.message, self.status, self.info = kind, message, status, info

    def as_dict(self) -> dict[str, Any]:
        return {"kind": self.kind, "message": self.message, "status": self.status, "info": self.info}


class ApiClient:
    # route_timeout: the app sets it from /health (viewmodel.route_timeout: the API's worst case + a margin)
    def __init__(self, base_url: str | None = None, *, health_timeout: float = 2.0, route_timeout: float = 150.0):
        self.base_url = (base_url or os.environ.get("NEUROROUTE_API_URL") or DEFAULT_URL).rstrip("/")
        self.health_timeout, self.route_timeout = health_timeout, route_timeout

    def _request(self, method: str, path: str, timeout: float, **kw: Any) -> dict[str, Any]:
        url = self.base_url + path
        try:
            r = httpx.request(method, url, timeout=timeout, **kw)
        except httpx.ConnectError:
            raise ApiError("offline", f"No API is answering at {self.base_url}.") from None
        except httpx.TimeoutException:
            raise ApiError("timeout", f"The API did not answer within {timeout:.0f} s ({path}).") from None
        except httpx.HTTPError as exc:
            raise ApiError("offline", f"Could not reach the API at {self.base_url}: {type(exc).__name__}.") from None
        try:
            body = r.json()
        except ValueError:
            body = {"detail": r.text[:500]}
        if r.status_code >= 400:
            detail = body.get("detail") if isinstance(body, dict) else body
            if isinstance(detail, list):    # FastAPI validation errors
                detail = "; ".join(str(d.get("msg", d)) for d in detail)
            info = {k: body.get(k) for k in CARD_KEYS} if isinstance(body, dict) and body.get("type") else None
            raise ApiError("http", f"HTTP {r.status_code}: {detail}", status=r.status_code, info=info)
        return body

    def health(self) -> dict[str, Any]:
        return self._request("GET", "/health", self.health_timeout)

    def route(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self._request("POST", "/route", self.route_timeout, json=payload)

    def baseline(self, payload: dict[str, Any], mode: str = "baseline_strong") -> dict[str, Any]:
        return self._request("POST", "/baseline", self.route_timeout, params={"mode": mode}, json=payload)

    def plan(self, payload: dict[str, Any]) -> dict[str, Any]:
        """The dry run (no model call): used for the "Routing… calling the strong model" line while waiting."""
        return self._request("POST", "/plan", 10.0, json=payload)

    def traces(self, limit: int = 50, ids: list[str] | None = None) -> list[dict[str, Any]]:
        """ids (public demo): only these requests (a visitor sees only their own)."""
        params: dict[str, Any] = {"limit": limit}
        if ids is not None:
            params["ids"] = ",".join(ids[-200:])
        return self._request("GET", "/traces", 10.0, params=params).get("traces", [])

    def trace(self, request_id: str) -> dict[str, Any]:
        """One recorded trace (raises ApiError kind=http, status 404, if there is none)."""
        return self._request("GET", f"/traces/{request_id}", 10.0)["trace"]


def get_client() -> ApiClient:
    """Factory (tests replace it with a fake client)."""
    return ApiClient()
