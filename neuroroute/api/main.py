"""NeuroRoute HTTP API (FastAPI).

  GET  /health                  roles, providers (key set yes/no - never the key), mode
  POST /plan                    dry run: analysis + complexity + plan, no model call
  POST /route                   adaptive routing: answer + plan + node results + metrics + trace id
  POST /baseline?mode=...       fixed pipeline (baseline_strong | baseline_medium | baseline_small)
  GET  /traces?limit=20         newest traces first
  GET  /traces/{request_id}     one recorded trace (dashboard: benchmark case -> its pathway)
  GET  /memory/stats            routing memory (P10): records, per task type, skip-aheads / step-downs applied
  POST /memory/reset?confirm=true   delete every routing-memory record of this mode (mock or real)

Reliability session:
- Every error response carries the old "error" + "detail" AND a plain card: type, title, explanation,
  what_to_try, retry_after_s (core/errors.py). Never a raw stack trace; everything is key-redacted.
- Empty input -> 400 input_empty; text over the limit -> 400 input_too_long (with the limit); a bad image or an
  image without a vision model -> 400 image_invalid. No model is called for any of these.
- /route and /baseline use an in-memory answer cache (api/cache.py): a repeated question is answered instantly
  (cached=true, 0 calls, $0) with the ORIGINAL run's metrics under original_metrics. "no_cache": true skips it.

Session 2, audio: "audio_b64" (+ "audio_format") on /route and /baseline. A bad / too large / too long (WAV)
recording -> 400 audio_invalid / audio_too_large / audio_too_long, before any call. Voice input not configured ->
503 audio_not_configured. /plan with audio -> 400 plan_needs_text (a dry run makes no call, so it cannot transcribe).

Session 3, public demo (only when NEUROROUTE_PUBLIC_DEMO=true; locally nothing changes):
- one global count for all visitors: DEMO_MAX_REQUESTS_PER_MINUTE (6) / DEMO_MAX_REQUESTS_PER_DAY (300) model-calling
  requests (/route, /baseline; a cache hit is free) -> 429 demo_busy (with retry_after_s) / demo_daily_limit;
- smaller input caps (text 2000 characters, image 3 MB, audio 60 s / 5 MB);
- /memory/reset -> 403 demo_admin_off; /traces lists only the request ids the dashboard asks for (?ids=a,b).
/health also reports worst_case_request_s (the dashboard's HTTP timeout is set above it).

Final Prompt 3, live engine + public-safe API:
  POST /route/stream?mode=adaptive|baseline_strong   Server-Sent Events while the request runs (run_started,
      analysis, estimate, plan, node_started/finished/skipped, confidence, escalation_decision, stop) and then
      ONE `final` event whose data is exactly the /route JSON (or one `error` event). Same body, validation, demo
      limits, cache and refunds as /route (shared code). Heartbeat every 10 s, timeout 120 s; if the browser leaves,
      sending stops but the run finishes and its trace is written. A race page opens 2 streams (counts 2).
  POST /plan/live    $0 preview (api/live_plan.py): no model call ever; 15 per second per client.
  GET  /ops/live     since-restart totals (api/ops.py): never prompt text, images, audio or answers.
  Knobs on every request: max_cost_usd, deadline_ms (they can only tighten the preset), lambda (= cost_penalty).
  Every /route-style response carries a random view_token (only its SHA-256 is stored in the trace).
  NEUROROUTE_PUBLIC_API=true (api/public.py): everything NEUROROUTE_PUBLIC_DEMO does + per-client limits,
  /traces list -> 404, /traces/{id} needs ?token=, /memory/reset -> 404, /memory/stats counts only, no /docs or
  /openapi.json. Security headers on every response (always); no CORS.

Final Prompt 4, the web console:
  GET  /             the single-page web console (neuroroute/web: plain HTML + CSS + ES modules, no build step),
                     mounted LAST so no file can shadow an API route; /fonts = dashboard/assets/fonts.
  GET  /proof        read-only data for the PROOF page (api/proof.py: results/final-1 + results/router-2, ?router=router-1).
  DEMO_REQUIRE_ACCESS=true (public API only): /route, /baseline and /route/stream need the right X-Demo-Code
  (403 access_code_required; a wrong code uses one per-visitor slot). /plan/live, /proof and /ops/live stay open.

Final Prompt 7, impact pack (no routing change):
  POST /replay/estimate         body = CSV (column "prompt") or JSONL, max 1 MB / 2,000 prompts (api/replay.py): plans
                                every prompt ($0, no model call), projects the bill; in memory only. Public: 3/hour/client.
  POST /v1/chat/completions     OpenAI-compatible (api/openai_api.py), model "neuroroute-auto", text only, no stream;
  GET  /v1/models               same code path as /route; public API mode needs the access code as the Bearer token.

Start (PowerShell, repo root):
  .\\.venv\\Scripts\\python.exe -m uvicorn neuroroute.api.main:app --port 8000
"""
from __future__ import annotations

import asyncio
import json
import logging
import mimetypes
import queue
import threading
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import ValidationError
from starlette.concurrency import run_in_threadpool

from neuroroute.adapters.factory import provider_status
from neuroroute.analysis.analyzer import InputError
from neuroroute.api.cache import AnswerCache, cache_key, cacheable, cached_trace
from neuroroute.api.demo_limits import DemoLimiter, apply_public_caps
from neuroroute.api.live_plan import PlanLiveRequest, live_plan, load_latency_priors, try_router_model,     always_strong_nodes
from neuroroute.api import openai_api as oa
from neuroroute.api.ops import OpsStats
from neuroroute.api.replay import (DEFAULT_MONTHLY_VOLUME, EXAMPLE_LABEL, EXAMPLE_NOTE, EXAMPLE_PROMPTS,
                                   MAX_REPLAY_BYTES,
                                   REPLAY_PER_HOUR, ReplayError,
                                   ReplayLimiter, parse_traffic, replay)
from neuroroute.api.proof import ROUTER_RUNS, ProofCache
from neuroroute.api.webui import register_ui
from neuroroute.api.public import (SECURITY_HEADERS, ClientLimiter, RateWindow, StreamGate, client_id, code_ok,
                                   new_view_token, token_hash, token_ok)
from neuroroute.core.events import EventType, RunEvent
from neuroroute.core.config import ConfigError, Settings, load_settings, worst_case_request_s
from neuroroute.core.errors import ErrorType, NoteType, age_text, error_info, note
from neuroroute.core.redact import install_log_redaction, redact, redact_obj
from neuroroute.core.config import OPTIONAL_ROLES
from neuroroute.core.schemas import CONFIDENCE_LABEL, EMPTY_REQUEST_MESSAGE, Mode, ModelRole, RouteRequest, Trace
from neuroroute.execution.graph import NeuroRouter
from neuroroute.observability.tracing import TraceLogger
from neuroroute.planning.planner import dry_run

# Final Prompt 4: the web console (plain HTML/CSS/JS, no build step) and the dashboard's font files.
WEB_DIR = Path(__file__).resolve().parents[1] / "web"
FONTS_DIR = Path(__file__).resolve().parents[2] / "dashboard" / "assets" / "fonts"
# Windows can map .js to text/plain in its registry; browsers refuse ES modules served like that.
for _ext, _type in ((".js", "text/javascript"), (".mjs", "text/javascript"), (".css", "text/css"),
                    (".woff2", "font/woff2"), (".svg", "image/svg+xml"), (".png", "image/png"),
                    (".html", "text/html")):
    mimetypes.add_type(_type, _ext)

class RevalidatedStaticFiles(StaticFiles):
    """StaticFiles + Cache-Control: no-cache. The browser keeps its copy but asks every time whether it changed
    (a cheap 304 when not), so after a redeploy it never mixes old and new ES modules."""

    async def get_response(self, path: str, scope) -> Response:
        response = await super().get_response(path, scope)
        response.headers["Cache-Control"] = "no-cache"
        return response


COST_NOTE = "estimated cost at reference prices (config/pricing.yaml); free-tier calls are billed $0"
log = logging.getLogger(__name__)


def error_payload(legacy: str, kind: ErrorType | str, detail: str, **kw: Any) -> dict[str, Any]:
    """The old {"error", "detail"} keys (kept for existing clients) + the plain-English card."""
    info = error_info(kind, detail, **kw)
    return {"error": legacy, "detail": redact(detail), **info.model_dump(exclude={"detail"})}


def config_error_type(message: str) -> ErrorType:
    return ErrorType.missing_key if "Missing " in message and "_API_KEY" in message else ErrorType.config_error


def _json(payload: Any, status_code: int = 200) -> JSONResponse:
    """Every response goes through key redaction."""
    data = json.loads(payload.model_dump_json()) if hasattr(payload, "model_dump_json") else payload
    # Explicit charset: Windows PowerShell 5.1 otherwise decodes JSON as Latin-1 and garbles non-ASCII text.
    return JSONResponse(redact_obj(data), status_code=status_code, media_type="application/json; charset=utf-8")


def route_response(trace: Trace) -> dict[str, Any]:
    t = json.loads(trace.model_dump_json())
    budget = t.get("budget") or {}
    return {
        "request_id": t["request_id"],
        "trace_id": t["request_id"],
        "mode": t["mode"],
        "mock": t["mock"],
        "final_answer": t["final_answer"],
        "termination_reason": t["termination_reason"],
        "low_confidence": t["low_confidence"],
        "abstained": t["abstained"],
        "confidence": t["confidence"],
        "confidence_label": CONFIDENCE_LABEL,
        "final_answer_plan_id": t["final_answer_plan_id"],
        "error": t["error"],
        "complexity": t["complexity"],
        "plan": t["initial_plan"],
        "amended_plan": t["amended_plan"],
        "node_results": t["node_results"],
        "metrics": {
            "total_latency_ms": t["total_latency_ms"],
            "input_tokens": t["input_tokens"],
            "output_tokens": t["output_tokens"],
            "model_calls": budget.get("model_calls_used", 0),
            "models_invoked": t["models_invoked"],
            "roles_invoked": t.get("roles_invoked", []),
            "reasoning_tokens": t.get("reasoning_tokens"),
            "estimated_cost_usd": t["estimated_cost_usd"],
            "billed_cost_usd": t["billed_cost_usd"],
            "cost_note": COST_NOTE,
        },
        "evaluation": t["confidence_signals"].get("evaluation"),
        "evaluations": t["confidence_signals"].get("evaluations", []),
        "escalation_count": t["escalation_count"],
        "escalations": t["escalations"],
        "budget": budget,
        # reliability session
        "error_info": t.get("error_info"),
        "notes": t.get("notes", []),
        "cached": t.get("cached", False),
        "cache": None,
        "original_metrics": None,
        "stop_decision": t.get("stop_decision"),         # Final Prompt 3: why it stopped, in one sentence
    }


def zero_metrics(latency_ms: float) -> dict[str, Any]:
    """What a cache hit cost: no model ran."""
    return {"total_latency_ms": round(latency_ms, 1), "input_tokens": 0, "output_tokens": 0, "model_calls": 0,
            "models_invoked": [], "roles_invoked": [], "reasoning_tokens": None, "estimated_cost_usd": 0.0,
            "billed_cost_usd": 0.0, "cost_note": COST_NOTE + "; answered from the cache: no model call"}


STREAM_HEARTBEAT_S = 10.0
STREAM_TIMEOUT_S = 120.0
LIVE_PLAN_PER_SECOND = 15
STREAM_MODES = (Mode.adaptive, Mode.baseline_strong)


class SecurityHeaders:
    """Pure ASGI middleware (safe with streaming): adds SECURITY_HEADERS to every HTTP response."""

    def __init__(self, app) -> None:
        self.app = app
        self.headers = [(k.lower().encode("latin-1"), v.encode("latin-1")) for k, v in SECURITY_HEADERS.items()]

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)

        async def send_with_headers(message):
            if message["type"] == "http.response.start":
                names = {k for k, _ in self.headers}
                message["headers"] = [h for h in message.get("headers", []) if h[0].lower() not in names] \
                    + self.headers
            await send(message)
        return await self.app(scope, receive, send_with_headers)


def sse(seq: int, kind: str, data: Any) -> str:
    """One Server-Sent Event. The data is key-redacted JSON on one line."""
    body = json.dumps(redact_obj(data), ensure_ascii=False, separators=(",", ":"))
    return f"id: {seq}\nevent: {kind}\ndata: {body}\n\n"


def create_app(settings: Settings | None = None, *, router: NeuroRouter | None = None,
               trace_logger: TraceLogger | None = None, cache: AnswerCache | None = None,
               use_cache: bool = True, limiter: DemoLimiter | None = None,
               client_limiter: ClientLimiter | None = None) -> FastAPI:
    install_log_redaction()
    settings = settings or load_settings()
    pd = settings.public_demo
    public = pd.enabled                # PUBLIC_DEMO or PUBLIC_API
    public_api = pd.public_api         # Final Prompt 3: the API itself faces the internet
    if public:                   # Session 3: smaller input caps on the public link (before the router is built)
        settings = apply_public_caps(settings)
    tracer = trace_logger or TraceLogger()
    router = router or NeuroRouter(settings, trace_logger=tracer)
    answer_cache = (cache or AnswerCache()) if use_cache else None
    demo = (limiter or DemoLimiter(pd.max_requests_per_minute, pd.max_requests_per_day)) if public else None
    clients = (client_limiter or ClientLimiter(pd.client_per_minute, pd.client_per_day)) if public_api else None
    live_rate = RateWindow(LIVE_PLAN_PER_SECOND, 1.0)
    streams = StreamGate(pd.max_streams if public else None)
    ops = OpsStats()
    priors = load_latency_priors()
    docs = {} if not public_api else {"docs_url": None, "redoc_url": None, "openapi_url": None}
    app = FastAPI(title="NeuroRoute", version="0.5.0",
                  description="Adaptive inference router: per-request model/tool graphs with budgets and traces.",
                  **docs)
    app.add_middleware(SecurityHeaders)
    app.state.cache = answer_cache
    app.state.demo_limiter = demo
    app.state.client_limiter = clients
    app.state.streams = streams
    app.state.ops = ops
    app.state.stream_heartbeat_s = STREAM_HEARTBEAT_S
    app.state.stream_timeout_s = STREAM_TIMEOUT_S
    max_chars = settings.app.analyzer.max_text_chars

    # Pre-run estimates of the fixed strong pipeline, for /ops/live's comparison (text and image shapes).
    from neuroroute.core.schemas import InputAnalysis, Modality
    _text = InputAnalysis(text="x", modalities=[Modality.text], word_count=1, sub_question_count=1)
    always_strong_usd = {
        False: router.planner.estimate_nodes(always_strong_nodes(_text, settings)).cost_usd,
        True: router.planner.estimate_nodes(always_strong_nodes(_text.model_copy(update={"has_image": True}),
                                                                 settings)).cost_usd,
    }

    def record_ops(trace: Trace) -> None:
        try:
            ops.record(trace, always_strong_usd=always_strong_usd[bool(trace.has_image)])
        except Exception:  # noqa: BLE001 - statistics must never break an answer
            log.exception("ops stats: could not record %s", trace.request_id)

    # ------------------------------------------------------------ errors (shared by handlers and the stream)
    def error_body(exc: Exception) -> tuple[dict[str, Any], int]:
        if isinstance(exc, InputError):
            reason = str(exc)
            # audio_not_configured is a server setup problem (like a missing key), not the caller's mistake
            status = 503 if exc.kind == ErrorType.audio_not_configured.value else 400
            return error_payload("bad_input", exc.kind, reason, limit=exc.limit or max_chars, length=exc.length,
                                 reason=(reason[:1].upper() + reason[1:]).rstrip(".") + ".",
                                 limit_mb=round(settings.app.analyzer.max_image_bytes / 1_000_000, 1)), status
        if isinstance(exc, ConfigError):
            return error_payload("configuration", config_error_type(str(exc)), str(exc)), 503
        if isinstance(exc, ValueError):
            return error_payload("bad_request", ErrorType.invalid_request, str(exc)), 400
        log.error("unexpected error: %s", redact(f"{type(exc).__name__}: {exc}"))
        return error_payload("internal", ErrorType.unknown, f"{type(exc).__name__}: {exc}"[:500]), 500

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default 422 echoes the request body back unredacted (P7 bug). Return the field + message only.
        raw = exc.errors()
        errors = [{"loc": [str(x) for x in e.get("loc", ())], "msg": str(e.get("msg", ""))} for e in raw]
        detail = "; ".join(f"{'.'.join(e['loc'])}: {e['msg']}" for e in errors)
        # Empty input / too long: a clear 400 with the limit (no model is called).
        if raw and all(e.get("type") == "string_too_long" and tuple(e.get("loc", ()))[-1:] == ("text",) for e in raw):
            length = len(raw[0].get("input") or "") or None
            limit = (raw[0].get("ctx") or {}).get("max_length") or max_chars
            return _json({**error_payload("bad_input", ErrorType.input_too_long, detail, limit=limit,
                                          length=length), "errors": errors}, 400)
        if raw and all(EMPTY_REQUEST_MESSAGE in str(e.get("msg", "")) for e in raw):
            return _json({**error_payload("bad_input", ErrorType.input_empty, detail), "errors": errors}, 400)
        if any(e.get("type") == "json_invalid" for e in raw):
            detail = "the request body is not valid JSON"
        return _json({**error_payload("bad_request", ErrorType.invalid_request, detail), "errors": errors}, 422)

    @app.exception_handler(InputError)
    async def _bad_input(_: Request, exc: InputError) -> JSONResponse:
        body, status = error_body(exc)
        return _json(body, status)

    @app.exception_handler(ConfigError)
    async def _config(_: Request, exc: ConfigError) -> JSONResponse:
        body, status = error_body(exc)
        return _json(body, status)

    @app.exception_handler(ValueError)
    async def _value(_: Request, exc: ValueError) -> JSONResponse:
        body, status = error_body(exc)
        return _json(body, status)

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        # Never a raw stack trace to the client: a plain card + the redacted one-line error.
        log.exception("unexpected error")
        return _json(error_payload("internal", ErrorType.unknown, f"{type(exc).__name__}: {exc}"[:500]), 500)

    def lambda_refused(preset: str | None, lam: float | None) -> str | None:
        """Final Prompt 2/3: the public link may only ask for CHEAPER routing (lambda at or above the preset's)."""
        if lam is None or not (public and settings.policy in ("learned", "learned+voc")):
            return None
        floor = router.planner.cost_penalty(preset or settings.default_budget_preset, None)[0]
        if lam < floor:
            return (f"on the public demo cost_penalty (lambda) may not be below the preset's {floor:g} "
                    "(it can only make routing cheaper)")
        return None

    def rejected(req: RouteRequest) -> JSONResponse | None:
        """A request the API can refuse before any work: an unknown budget preset is the caller's mistake (400),
        not a server setup problem (it used to come back as 503 "This model isn't set up correctly")."""
        if req.budget_preset is not None and req.budget_preset not in settings.app.budgets:
            detail = f"unknown budget_preset {req.budget_preset!r}; use one of {sorted(settings.app.budgets)}"
            return _json(error_payload("bad_request", ErrorType.invalid_request, detail), 400)
        if req.cost_penalty is not None:              # Final Prompt 2: lambda for policy "learned"
            rc = settings.app.router
            if not rc.cost_penalty_min <= req.cost_penalty <= rc.cost_penalty_max:
                detail = (f"cost_penalty must be between {rc.cost_penalty_min:g} and {rc.cost_penalty_max:g} "
                          "(per US dollar)")
                return _json(error_payload("bad_request", ErrorType.invalid_request, detail), 400)
            if (why := lambda_refused(req.budget_preset, req.cost_penalty)) is not None:
                return _json(error_payload("bad_request", ErrorType.invalid_request, why), 400)
        if public and len(req.text) > max_chars:      # public cap (2000): refused before any work or count
            return _json(error_payload("bad_input", ErrorType.input_too_long,
                                       f"text is {len(req.text)} characters; the public demo limit is {max_chars}",
                                       limit=max_chars, length=len(req.text)), 400)
        return None

    # ------------------------------------------------------------ shared by /route, /baseline, /route/stream
    def from_cache(req: RouteRequest, mode: Mode, token: str, started: float) -> tuple[str | None, dict | None]:
        """(cache key, the cache-hit response body or None). A hit is free: no limit is counted."""
        if answer_cache is None:
            return None, None
        use_memory = mode == Mode.adaptive and router.memory_for(req) is not None
        key = cache_key(req, mode.value, settings, use_memory=use_memory)
        hit = None if req.no_cache else answer_cache.get(key)
        if hit is None:
            return key, None
        original, age = hit
        trace = cached_trace(original, age, req.request_id or f"req_{uuid.uuid4().hex[:10]}",
                             datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                             (time.perf_counter() - started) * 1000)
        trace.view_token_sha256 = token_hash(token)
        trace.notes = [note(NoteType.cached, f"from {original.request_id}", age=age_text(age)),
                       *[n for n in original.notes if n.type != NoteType.cached.value]]
        try:
            tracer.write(trace)
        except OSError as exc:
            log.warning("trace log: could not write cached trace %s: %s", trace.request_id, exc)
            trace.notes.append(note(NoteType.trace_write_failed, f"{type(exc).__name__}: {exc}"))
        record_ops(trace)
        body = route_response(original)   # the original plan / nodes, for display (labelled as original)
        body.update({
            "request_id": trace.request_id, "trace_id": trace.request_id, "cached": True,
            "cache": {"original_request_id": original.request_id, "original_timestamp": original.timestamp,
                      "age_s": round(age, 1), "age_text": age_text(age)},
            "original_metrics": body["metrics"],
            "metrics": zero_metrics((time.perf_counter() - started) * 1000),
            "notes": [n.model_dump() for n in trace.notes],
            "view_token": token,
        })
        return key, body

    def refusal(kind: ErrorType, detail: str, wait: float | None, limit: int) -> JSONResponse:
        return _json(error_payload("demo_limit", kind, detail, retry_after_s=wait, limit=limit), 429)

    def code_gate(request: Request) -> JSONResponse | None:
        """Final Prompt 4 (DEMO_REQUIRE_ACCESS, public API only): no model-calling request (not even a cache hit)
        without the right X-Demo-Code. A WRONG code uses up one of the visitor's per-minute slots, so the code
        can't be guessed quickly. No code configured = every model-calling request is refused (fails closed)."""
        if not pd.require_code or code_ok(request, settings):
            return None
        if request.headers.get("x-demo-code") and clients is not None:
            r = clients.try_acquire(client_id(request, pd.trust_proxy))
            if r is not None:
                kind, wait, limit = r
                return refusal(kind, "per-visitor limit (wrong access codes count too)", wait, limit)
        return _json(error_payload("forbidden", ErrorType.access_code_required,
                                   "a correct X-Demo-Code header is required to run questions on this demo"), 403)

    def admit(request: Request) -> tuple[JSONResponse | None, Any]:
        """Count one model-calling request against the per-client limits (public API, unless X-Demo-Code is right)
        and the global demo limits. Returns (refusal or None, a refund function)."""
        client = client_id(request, pd.trust_proxy)
        counted_client = False
        if clients is not None and not code_ok(request, settings):
            r = clients.try_acquire(client)
            if r is not None:
                kind, wait, limit = r
                detail = (f"per-visitor limit: {limit} model-calling requests per minute" if wait is not None
                          else f"per-visitor limit: {limit} requests per day")
                return refusal(kind, detail, wait, limit), lambda: None
            counted_client = True
        if demo is not None:      # public demo: one global count; a cache hit never gets here
            r = demo.try_acquire()
            if r is not None:
                if counted_client:
                    clients.refund(client)
                kind, wait = r
                detail = (f"demo limit: {pd.max_requests_per_minute} model-calling requests per minute"
                          if kind == ErrorType.demo_busy else f"demo limit: {pd.max_requests_per_day} requests per day")
                return refusal(kind, detail, wait, pd.max_requests_per_day), lambda: None

        def refund() -> None:     # refused before any model call: it does not count
            if demo is not None:
                demo.refund()
            if counted_client:
                clients.refund(client)
        return None, refund

    def finish(trace: Trace, key: str | None, token: str) -> dict[str, Any]:
        if key is not None and answer_cache is not None and cacheable(trace, settings):
            answer_cache.put(key, trace)
        record_ops(trace)
        body = route_response(trace)
        body["view_token"] = token
        return body

    def answer(request: Request, req: RouteRequest, mode: Mode, run) -> JSONResponse:
        """Run (or serve from the cache) one /route or /baseline request. run(view_token_sha256) -> Trace."""
        started = time.perf_counter()
        token = new_view_token()
        key, hit = from_cache(req, mode, token, started)
        if hit is not None:
            return _json(hit)
        refused, refund = admit(request)
        if refused is not None:
            return refused
        try:
            trace = run(token_hash(token))
        except (InputError, ConfigError, ValueError):
            refund()
            raise
        return _json(finish(trace, key, token))

    # ------------------------------------------------------------ endpoints
    @app.get("/health")
    def health() -> JSONResponse:
        return _json(health_payload())

    def health_payload() -> dict[str, Any]:
        busy = provider_status()      # per provider: last 429 (seconds ago), blocked for, queue - never a key
        roles = {}
        for role in ModelRole:
            rc = settings.roles[role]
            if role == ModelRole.audio:
                problems = settings.audio_problems()
            else:
                problems = [] if settings.mock else settings.role_problems(role)
            roles[role.value] = {"provider": rc.provider, "model": rc.model,
                                 "reasoning_effort": rc.reasoning_effort, "label": rc.label,
                                 "ready": not problems, "problems": problems, "optional": role in OPTIONAL_ROLES}
        return {
            # AUDIO is optional: voice input off does not make the server "degraded"
            "status": "ok" if all(r["ready"] for r in roles.values() if not r["optional"]) else "degraded",
            "audio": {"enabled": roles[ModelRole.audio.value]["ready"], "max_mb": settings.app.audio.max_mb,
                      "max_seconds": settings.app.audio.max_seconds, "formats": settings.app.audio.formats},
            "mode": "mock" if settings.mock else "real",
            "mock": settings.mock,
            "roles": roles,
            "providers": {name: {"key_set": pc.api_key is not None, **busy.get(name, {})}
                          for name, pc in settings.providers.items()},
            "fallback_enabled": settings.fallback_enabled,
            "fallbacks": {r.value: {"provider": settings.roles[r].fallback_provider,
                                    "model": settings.roles[r].fallback_model,
                                    "problems": settings.fallback_problems(r)}
                          for r in ModelRole if settings.roles[r].fallback_provider or settings.roles[r].fallback_model},
            "cache": {"enabled": answer_cache is not None, "entries": len(answer_cache) if answer_cache else 0,
                      "ttl_s": answer_cache.ttl_s if answer_cache else None},
            # Session 3: the longest one request can take (the dashboard's HTTP timeout is set above it)
            "worst_case_request_s": worst_case_request_s(settings),
            "public_demo": {"enabled": public, "max_text_chars": max_chars,
                            **({"public_api": public_api, "max_streams": streams.limit,
                                # Final Prompt 4: for the web console (public only; locally the block is unchanged)
                                "max_image_mb": round(settings.app.analyzer.max_image_bytes / 1_000_000, 1),
                                "access_code_required": pd.require_code,
                                "open_streams": streams.open} if public else {}),
                            **({"client_per_minute": pd.client_per_minute, "client_per_day": pd.client_per_day}
                               if public_api else {}),
                            **(demo.stats() if demo is not None else {})},
            "escalation_enabled": settings.app.escalation.enabled,
            "memory_enabled": settings.app.memory.enabled,
            "policy": settings.policy,
            "retrieval": {"documents": router.retriever.doc_count, "chunks": len(router.retriever.chunks),
                          "relevance_threshold": settings.app.retrieval.relevance_threshold},
            "budget_presets": sorted(settings.app.budgets),
            "default_budget_preset": settings.default_budget_preset,
            # heuristic confidence thresholds from config/confidence.yaml (dashboard settings slider default)
            "confidence_thresholds": dict(settings.app.confidence.threshold),
            "knobs": {"max_cost_usd": [0.0001, 0.01], "deadline_ms": [1000, 60000],
                      "lambda": [settings.app.router.cost_penalty_min, settings.app.router.cost_penalty_max]},
        }

    @app.post("/plan")
    def plan(req: RouteRequest) -> JSONResponse:
        if (bad := rejected(req)) is not None:
            return bad
        if req.audio_b64:     # a dry run makes no model call, so it cannot transcribe
            return _json(error_payload("bad_request", ErrorType.plan_needs_text,
                                       "The planning preview needs text. Audio is transcribed when you Route."), 400)
        # With memory on, the dry run READS routing memory (never writes) to show what it would change.
        result = dry_run(req.text, req.image_b64, settings=settings, prices=router.prices, probe=router.probe,
                         budget_preset=req.budget_preset, confidence_threshold=req.confidence_threshold,
                         request_id=req.request_id, memory=router.memory_for(req),
                         use_memory_override=req.use_memory, cost_penalty=req.cost_penalty,
                         max_cost_usd=req.max_cost_usd, deadline_ms=req.deadline_ms)
        return _json(result)

    @app.post("/plan/live")
    def plan_live(request: Request, req: PlanLiveRequest) -> JSONResponse:
        """$0 preview: never calls a model. Its own limit: 15 per second per client."""
        out = live_preview(request, req)
        return out if isinstance(out, JSONResponse) else _json(out)

    @app.post("/ui/preview")
    def ui_preview(request: Request, req: PlanLiveRequest) -> JSONResponse:
        """Final Prompt 4 redesign: /plan/live drawn in the dashboard's design (same limit, same $0)."""
        out = live_preview(request, req)
        if isinstance(out, JSONResponse):
            return out
        if out.get("empty"):
            return _json({"empty": True})
        from dashboard import web_render
        return _json(web_render.preview_view(req.text, out, ui_models(), req.has_image))

    @app.get("/ui/status")
    def ui_status() -> JSONResponse:
        """The dashboard's status strip (API, REAL/MOCK, providers, demo count), from /health only: never a key."""
        from dashboard import web_render
        return _json({"html": web_render.csp_safe(web_render.status_strip_html(health_payload()))})

    def ui_models() -> dict[str, str]:
        from dashboard.viewmodel import role_models
        return role_models(health_payload())

    def live_preview(request: Request, req: PlanLiveRequest) -> dict | JSONResponse:
        if not live_rate.allow(client_id(request, pd.trust_proxy)):
            return _json(error_payload("rate_limit", ErrorType.too_fast,
                                       f"/plan/live: at most {LIVE_PLAN_PER_SECOND} previews per second",
                                       retry_after_s=1.0, limit=LIVE_PLAN_PER_SECOND), 429)
        if req.budget_preset is not None and req.budget_preset not in settings.app.budgets:
            detail = f"unknown budget_preset {req.budget_preset!r}; use one of {sorted(settings.app.budgets)}"
            return _json(error_payload("bad_request", ErrorType.invalid_request, detail), 422)
        if (why := lambda_refused(req.budget_preset, req.lambda_)) is not None:
            return _json(error_payload("bad_request", ErrorType.invalid_request, why), 422)
        # Routing memory is NOT read here: with 5,000 records the lookup alone pushed p95 to ~108 ms (target 30 ms).
        return live_plan(req, settings=settings, prices=router.prices, probe=router.probe,
                         planner=router.planner, memory=None, priors=priors,
                         router_model=try_router_model(router.planner))

    @app.post("/route")
    def route(request: Request, req: RouteRequest) -> JSONResponse:
        if (bad := rejected(req)) is not None:
            return bad
        if (gate := code_gate(request)) is not None:
            return gate
        return answer(request, req, Mode.adaptive, lambda h: router.route(req, view_token_sha256=h))

    @app.post("/baseline")
    def baseline(request: Request, req: RouteRequest, mode: Mode = Query(Mode.baseline_strong)) -> JSONResponse:
        if mode in (Mode.adaptive, Mode.adaptive_memory):
            return _json(error_payload("bad_request", ErrorType.invalid_request,
                                       "mode must be baseline_strong, baseline_medium or baseline_small"), 400)
        if (bad := rejected(req)) is not None:
            return bad
        if (gate := code_gate(request)) is not None:
            return gate
        return answer(request, req, mode, lambda h: router.baseline(req, mode, view_token_sha256=h))

    @app.post("/route/stream")
    async def route_stream(request: Request, req: RouteRequest, mode: str = Query("adaptive")) -> Response:
        """Server-Sent Events for one run (adaptive, or baseline_strong for the race page)."""
        if mode not in {m.value for m in STREAM_MODES}:
            return _json(error_payload("bad_request", ErrorType.invalid_request,
                                       "mode must be adaptive or baseline_strong"), 400)
        if (bad := rejected(req)) is not None:
            return bad
        if (gate := code_gate(request)) is not None:
            return gate
        m = Mode(mode)
        if req.request_id is None:
            req = req.model_copy(update={"request_id": f"req_{uuid.uuid4().hex[:10]}"})
        if not streams.try_open():
            return refusal(ErrorType.demo_busy, f"demo limit: {streams.limit} live streams open at once; "
                                                "please try again in a moment", 5.0, pd.max_requests_per_day)
        handed_over = False
        try:
            started = time.perf_counter()
            token = new_view_token()
            key, hit = from_cache(req, m, token, started)
            if hit is not None:
                return StreamingResponse(_cached_events(req, m, hit), media_type="text/event-stream",
                                         headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
            refused, refund = admit(request)
            if refused is not None:
                return refused
            q: queue.Queue = queue.Queue()

            def work() -> None:
                try:
                    h = token_hash(token)
                    trace = (router.route(req, on_event=q.put, view_token_sha256=h) if m == Mode.adaptive
                             else router.baseline(req, m, on_event=q.put, view_token_sha256=h))
                    q.put(("final", finish(trace, key, token)))    # cache + ops even if the browser left
                except (InputError, ConfigError, ValueError) as exc:
                    refund()
                    q.put(("error", exc))
                except Exception as exc:  # noqa: BLE001 - becomes one error event, never a stack trace
                    log.exception("stream worker failed")
                    q.put(("error", exc))
                finally:
                    streams.close()

            threading.Thread(target=work, name=f"stream-{req.request_id}", daemon=True).start()
            handed_over = True
            return StreamingResponse(_live_events(request, q), media_type="text/event-stream",
                                     headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})
        finally:
            if not handed_over:
                streams.close()

    async def _cached_events(req: RouteRequest, mode: Mode, body: dict):
        yield sse(0, EventType.run_started.value, {"mode": mode.value, "request_id": body["request_id"],
                                                   "mock": settings.mock, "cached": True})
        yield sse(1, EventType.final.value, body)

    async def _live_events(request: Request, q: queue.Queue):
        t0 = last = time.monotonic()
        seq = -1
        while True:
            if await request.is_disconnected():
                return                    # the browser left: stop sending (the worker still writes the trace)
            if time.monotonic() - t0 > app.state.stream_timeout_s:
                body = error_payload("timeout", ErrorType.timeout,
                                     f"the live stream closed after {app.state.stream_timeout_s:g} s; the run "
                                     "may still finish and its trace will be saved")
                yield sse(seq + 1, EventType.error.value, {"status_code": 504, **body})
                return
            try:
                item = await asyncio.to_thread(q.get, True, 0.25)
            except queue.Empty:
                if time.monotonic() - last >= app.state.stream_heartbeat_s:
                    last = time.monotonic()
                    yield ": heartbeat\n\n"
                continue
            last = time.monotonic()
            if isinstance(item, RunEvent):
                seq = item.seq
                yield sse(item.seq, item.type.value, item.data)
                continue
            kind, payload = item
            if kind == "final":
                yield sse(seq + 1, EventType.final.value, payload)
            else:
                body, status = error_body(payload)
                yield sse(seq + 1, EventType.error.value, {"status_code": status, **body})
            return

    proof_cache = ProofCache()

    @app.get("/proof")
    def proof(router: str | None = None) -> JSONResponse:
        """The PROOF page's data, read only from results/final-1 and a router run (default: the newest of
        router-2 / router-1; ?router=router-1 for the older one). Only those names are accepted."""
        if router is not None and router not in ROUTER_RUNS:
            return _json(error_payload("bad_request", ErrorType.invalid_request,
                                       f"router must be one of: {', '.join(ROUTER_RUNS)}"), 400)
        return _json(proof_cache.get(router))

    @app.get("/ops/live")
    def ops_live() -> JSONResponse:
        """Since-restart totals only: never prompt text, images, audio or answers."""
        return _json({**ops.snapshot(provider_status()), "mock": settings.mock, "policy": settings.policy})

    @app.get("/traces")
    def traces(limit: int = Query(20, ge=1, le=200), ids: str | None = Query(None, max_length=8000)) -> JSONResponse:
        """ids=a,b: only those requests. Public demo: ONLY the ids asked for (a visitor sees their own requests).
        Public API: the list is off (404); open one trace with its view token."""
        if public_api:
            return _json(error_payload("not_found", ErrorType.not_found, "the trace list is off on the public API"),
                         404)
        wanted = {i for i in (ids or "").split(",") if i.strip()} if ids is not None else None
        if public and wanted is None:
            wanted = set()
        if wanted is None:
            return _json({"traces": tracer.recent(limit)})
        if not wanted:
            return _json({"traces": []})
        found = [rec for rec in tracer.recent(1000) if rec.get("request_id") in wanted]
        return _json({"traces": found[:limit]})

    @app.get("/traces/{request_id}")
    def trace(request_id: str, token: str | None = Query(None, max_length=64)) -> JSONResponse:
        rec = tracer.find(request_id)
        if rec is not None and public_api and not token_ok(token, rec.get("view_token_sha256")):
            rec = None                    # same answer as "no such trace": nothing to probe
        if rec is None:
            return _json(error_payload("not_found", ErrorType.not_found, f"no trace with request_id {request_id!r}"),
                         404)
        rec = {k: v for k, v in rec.items() if k != "view_token_sha256"}
        return _json({"trace": rec})

    @app.get("/memory/stats")
    def memory_stats() -> JSONResponse:
        stats = router.memory.stats()
        if public_api:                    # counts only (no file path, no ignored-line details)
            stats = {k: stats[k] for k in ("records", "per_task_type", "per_first_tier", "escalated",
                                           "skip_aheads_applied", "step_downs_applied") if k in stats}
        return _json({"enabled": settings.app.memory.enabled, **stats,
                      "note": "learned only from NeuroRoute's own runtime signals (confidence, acceptance, "
                              "escalation, cost, latency); never from benchmark labels"})

    @app.post("/memory/reset")
    def memory_reset(confirm: bool = Query(False)) -> JSONResponse:
        if public_api:    # an admin action: not even visible on the public API
            return _json(error_payload("not_found", ErrorType.not_found, "not found"), 404)
        if public:        # an admin action: never from the public link
            return _json(error_payload("forbidden", ErrorType.demo_admin_off,
                                       "/memory/reset is turned off when NEUROROUTE_PUBLIC_DEMO=true"), 403)
        if not confirm:
            return _json({"error": "bad_request",
                          "detail": "this deletes every routing-memory record; call again with ?confirm=true"}, 400)
        return _json({"deleted_records": router.memory.reset(), "store": router.memory.label})

    # ------------------------------------------------------------ Final Prompt 7: traffic replay ($0)
    replay_limit = ReplayLimiter() if public else None

    @app.post("/replay/estimate")
    async def replay_estimate(request: Request,
                              format: str | None = Query(None, pattern="^(csv|jsonl)$"),
                              monthly_volume: int = Query(DEFAULT_MONTHLY_VOLUME, ge=1, le=1_000_000_000),
                              budget_preset: str | None = Query(None, max_length=32),
                              lam: float | None = Query(None, alias="lambda", ge=0.0, le=1e6)) -> JSONResponse:
        """Body = the CSV / JSONL file itself (max 1 MB, 2,000 prompts). Plans every prompt, calls NO model, keeps
        the file in memory only (never a file, trace, ops record, cache entry or log line with prompt text)."""
        if budget_preset is not None and budget_preset not in settings.app.budgets:
            return _json(error_payload("bad_request", ErrorType.invalid_request,
                                       f"unknown budget_preset {budget_preset!r}; use one of "
                                       f"{sorted(settings.app.budgets)}"), 400)
        if (why := lambda_refused(budget_preset, lam)) is not None:
            return _json(error_payload("bad_request", ErrorType.invalid_request, why), 400)
        declared = request.headers.get("content-length")
        if declared and declared.isdigit() and int(declared) > MAX_REPLAY_BYTES:
            return _json(error_payload("bad_input", ErrorType.invalid_request,
                                       f"the file is {int(declared):,} bytes; the limit is {MAX_REPLAY_BYTES:,} "
                                       "bytes (1 MB)", limit=MAX_REPLAY_BYTES), 413)
        body = bytearray()
        async for chunk in request.stream():
            body += chunk
            if len(body) > MAX_REPLAY_BYTES:
                return _json(error_payload("bad_input", ErrorType.invalid_request,
                                           f"the file is larger than {MAX_REPLAY_BYTES:,} bytes (1 MB)",
                                           limit=MAX_REPLAY_BYTES), 413)
        try:
            prompts, blank = parse_traffic(bytes(body), format)
        except ReplayError as exc:            # the message never contains prompt text
            return _json(error_payload("bad_input", ErrorType.invalid_request, str(exc), limit=exc.limit),
                         exc.status)
        finally:
            del body
        if replay_limit is not None:          # public: 3 uploads per hour per visitor (bad files don't count)
            wait = replay_limit.try_acquire(client_id(request, pd.trust_proxy))
            if wait is not None:
                return refusal(ErrorType.client_busy,
                               f"traffic replay: at most {REPLAY_PER_HOUR} uploads per hour per visitor", wait,
                               REPLAY_PER_HOUR)
        model = try_router_model(router.planner)
        if model is None:
            return _json(error_payload("configuration", ErrorType.config_error,
                                       "the traffic replay needs the learned router's model file (models/router/)"),
                         503)
        out = await run_in_threadpool(replay, prompts, settings=settings, prices=router.prices, probe=router.probe,
                                      planner=router.planner, model=model, budget_preset=budget_preset, lam=lam,
                                      monthly_volume=monthly_volume, blank=blank, max_chars=max_chars)
        out["mock"] = settings.mock
        return _json(out)

    example_cache: dict[str, Any] = {}
    example_lock = threading.Lock()

    @app.get("/replay/example")
    def replay_example() -> JSONResponse:
        """The built-in demo of the replay: 12 fixed synthetic questions, planned ONCE per server start ($0, no model
        call), then served from memory. Not an upload, so it never uses a visitor's 3-per-hour replay slots."""
        with example_lock:
            if "body" not in example_cache:
                model = try_router_model(router.planner)
                if model is None:
                    return _json(error_payload("configuration", ErrorType.config_error,
                                               "the traffic replay needs the learned router's model file "
                                               "(models/router/)"), 503)
                out = replay(list(EXAMPLE_PROMPTS), settings=settings, prices=router.prices, probe=router.probe,
                             planner=router.planner, model=model, max_chars=max_chars)
                out.update(example=True, example_label=EXAMPLE_LABEL, example_note=EXAMPLE_NOTE, mock=settings.mock)
                example_cache["body"] = out
        return _json(example_cache["body"])

    # ------------------------------------------------------------ Final Prompt 7: OpenAI-compatible endpoint
    def v1_error(payload: dict, status: int, wait: float | None = None) -> JSONResponse:
        resp = _json(payload, status)
        if wait:
            resp.headers["Retry-After"] = str(max(1, round(wait)))
        return resp

    def v1_gate(request: Request) -> JSONResponse | None:
        """Public API: the access code must come as the Bearer token (no code configured -> refused). A WRONG
        token uses one of the visitor's per-minute slots, so the code can't be guessed quickly."""
        if not public_api:
            return None
        code = pd.access_code.get_secret_value() if pd.access_code is not None else None
        token = oa.bearer(request.headers.get("authorization"))
        if oa.bearer_ok(token, code):
            return None
        if token and clients is not None:
            r = clients.try_acquire(client_id(request, pd.trust_proxy))
            if r is not None:
                kind, wait, limit = r
                return v1_error(oa.openai_error("per-visitor limit (wrong access codes count too)", kind.value,
                                                kind="rate_limit_error"), 429, wait)
        return v1_error(oa.openai_error("this server needs its access code as the API key "
                                        "(Authorization: Bearer <code>)", "access_code_required",
                                        kind="authentication_error"), 401)

    @app.get("/v1/models")
    def v1_models(request: Request) -> JSONResponse:
        if (gate := v1_gate(request)) is not None:
            return gate
        return _json(oa.models_list())

    @app.post("/v1/chat/completions")
    async def v1_chat(request: Request) -> Response:
        if (gate := v1_gate(request)) is not None:
            return gate
        try:
            raw = await request.json()
        except (ValueError, UnicodeDecodeError):
            return v1_error(oa.openai_error("the request body is not valid JSON", "invalid_json"), 400)
        try:
            creq = oa.ChatRequest.model_validate(raw)
            text = oa.question_of(creq)
            lam = oa.parse_lambda(request.headers.get("x-neuroroute-lambda"))
        except oa.ChatInputError as exc:
            return v1_error(oa.openai_error(str(exc), exc.code, param=exc.param), exc.status)
        except ValidationError as exc:
            detail = "; ".join(f"{'.'.join(str(x) for x in e.get('loc', ()))}: {e.get('msg', '')}"
                               for e in exc.errors(include_input=False))[:800]
            return v1_error(oa.openai_error(detail, "invalid_request"), 400)
        try:
            req = RouteRequest(text=text, cost_penalty=lam)
        except ValidationError as exc:
            too_long = any(e.get("type") == "string_too_long" for e in exc.errors(include_input=False))
            limit = next((e.get("ctx", {}).get("max_length") for e in exc.errors(include_input=False)
                          if e.get("type") == "string_too_long"), None)
            msg = (f"the question is {len(text)} characters; the limit is {limit}" if too_long
                   else "; ".join(str(e.get("msg", "")) for e in exc.errors(include_input=False)))
            return v1_error(oa.openai_error(msg, "input_too_long" if too_long else "invalid_request"), 400)
        if (bad := rejected(req)) is not None:
            return v1_error(oa.from_route_error(json.loads(bad.body), bad.status_code), bad.status_code)
        resp = await run_in_threadpool(answer, request, req, Mode.adaptive,
                                       lambda h: router.route(req, view_token_sha256=h))
        body = json.loads(resp.body)
        if resp.status_code != 200:
            wait = body.get("retry_after_s") or (body.get("error_info") or {}).get("retry_after_s")
            return v1_error(oa.from_route_error(body, resp.status_code), resp.status_code, wait)
        if body.get("final_answer") is None:      # never fabricate an answer after a failed call
            return v1_error(oa.from_route_error(body, 502), 502)
        out, headers = oa.completion(body)
        resp = _json(out)                         # key redaction, as every response
        resp.headers.update(headers)
        return resp

    # Final Prompt 4 redesign: the console's pages in the dashboard's design (formatting only, no model call)
    register_ui(app, models=ui_models, json_response=_json, error_payload=error_payload, trust_proxy=pd.trust_proxy)

    # Final Prompt 4: the web console. Mounted LAST, so every API route above keeps priority over a file name.
    if FONTS_DIR.is_dir():
        app.mount("/fonts", RevalidatedStaticFiles(directory=FONTS_DIR), name="fonts")
    if WEB_DIR.is_dir():
        app.mount("/", RevalidatedStaticFiles(directory=WEB_DIR, html=True), name="web")
    return app


app = create_app()
