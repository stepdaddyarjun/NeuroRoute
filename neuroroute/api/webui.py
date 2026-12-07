"""/ui/* (Final Prompt 4 redesign): the web console's pages, drawn in the dashboard's own design.

Simple words: the browser sends what it already has (a finished run, the events of a run in progress, its own
traces) or asks for a saved benchmark, and gets back the dashboard's HTML for it (dashboard/web_render.py). These
endpoints only FORMAT: they never call a model, never write a file and never read the trace log, so a visitor can
only see data they sent or the read-only results/ files. Limits: 20 per second per visitor and 2 MB per body.
"""
from __future__ import annotations

import logging
from collections.abc import Callable
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from neuroroute.api.public import RateWindow, client_id
from neuroroute.core.errors import ErrorType
from neuroroute.core.redact import redact

log = logging.getLogger(__name__)

UI_PER_SECOND = 20
MAX_BODY_BYTES = 2_000_000
MAX_TRACES = 60


class ResultView(BaseModel):
    model_config = ConfigDict(extra="forbid")
    result: dict[str, Any]
    baseline: dict[str, Any] | None = None
    baseline_error: dict[str, Any] | None = None
    can_retry: bool = True


class PartialView(BaseModel):
    model_config = ConfigDict(extra="forbid")
    partial: dict[str, Any]


class TracesView(BaseModel):
    model_config = ConfigDict(extra="forbid")
    traces: list[dict[str, Any]] = Field(default_factory=list, max_length=MAX_TRACES)
    query: str = Field(default="", max_length=200)
    selected: str | None = Field(default=None, max_length=64)


def register_ui(app: FastAPI, *, models: Callable[[], dict[str, str]], json_response: Callable[..., JSONResponse],
                error_payload: Callable[..., dict], trust_proxy: bool) -> None:
    """Adds the /ui/* routes. `models` gives node type -> model label (from /health)."""
    from dashboard import web_render as wr      # the dashboard's HTML (no Streamlit import)

    rate = RateWindow(UI_PER_SECOND, 1.0)

    def refused(request: Request) -> JSONResponse | None:
        if not rate.allow(client_id(request, trust_proxy)):
            return json_response(error_payload("rate_limit", ErrorType.too_fast,
                                               f"/ui: at most {UI_PER_SECOND} requests per second",
                                               retry_after_s=1.0, limit=UI_PER_SECOND), 429)
        size = request.headers.get("content-length")
        if size is not None and size.isdigit() and int(size) > MAX_BODY_BYTES:
            return json_response(error_payload("bad_request", ErrorType.invalid_request,
                                               f"/ui: the body is larger than {MAX_BODY_BYTES:,} bytes"), 413)
        return None

    def formatted(build: Callable[[], dict]) -> JSONResponse:
        try:
            return json_response(build())
        except Exception as exc:  # noqa: BLE001 - malformed input: one plain 400, never a stack trace
            log.info("ui view failed: %s", redact(f"{type(exc).__name__}: {exc}")[:300])
            return json_response(error_payload("bad_request", ErrorType.invalid_request,
                                               "this run could not be drawn (its data is incomplete)"), 400)

    @app.post("/ui/result")
    def ui_result(request: Request, body: ResultView) -> JSONResponse:
        if (bad := refused(request)) is not None:
            return bad
        return formatted(lambda: wr.result_view(body.result, models(), baseline=body.baseline,
                                                baseline_error=body.baseline_error, can_retry=body.can_retry))

    @app.post("/ui/pathway")
    def ui_pathway(request: Request, body: PartialView) -> JSONResponse:
        if (bad := refused(request)) is not None:
            return bad
        return formatted(lambda: wr.live_pathway(body.partial, models(), "l"))

    @app.post("/ui/traces")
    def ui_traces(request: Request, body: TracesView) -> JSONResponse:
        if (bad := refused(request)) is not None:
            return bad
        return formatted(lambda: wr.traces_table(body.traces, body.query, body.selected))

    @app.get("/ui/scenarios")
    def ui_scenarios() -> JSONResponse:
        return json_response({"scenarios": wr.scenarios()})

    def text_q(default: str = "all") -> Any:
        return Query(default, max_length=64)

    @app.get("/ui/benchmark")
    def ui_benchmark(request: Request, run: str | None = Query(None, max_length=64),
                     split: str | None = Query(None, max_length=16), mode: str = text_q("adaptive"),
                     category: str = text_q(), outcome: str = text_q(), escalated: str = text_q(),
                     case: str | None = Query(None, max_length=64)) -> JSONResponse:
        if (bad := refused(request)) is not None:
            return bad
        return formatted(lambda: wr.benchmark_view(run, split, mode=mode, category=category, outcome=outcome,
                                                   escalated=escalated, case_id=case))

    @app.get("/ui/benchmark/cases")
    def ui_cases(request: Request, run: str = Query(..., max_length=64),
                 split: str | None = Query(None, max_length=16), mode: str = text_q("adaptive"),
                 category: str = text_q(), outcome: str = text_q(), escalated: str = text_q(),
                 case: str | None = Query(None, max_length=64)) -> JSONResponse:
        if (bad := refused(request)) is not None:
            return bad
        return formatted(lambda: wr.cases_view(run, split, mode=mode, category=category, outcome=outcome,
                                               escalated=escalated, case_id=case))
