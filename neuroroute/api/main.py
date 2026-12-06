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

Start (PowerShell, repo root):
  .\\.venv\\Scripts\\python.exe -m uvicorn neuroroute.api.main:app --port 8000
"""
from __future__ import annotations

import json
import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from neuroroute.adapters.factory import provider_status
from neuroroute.analysis.analyzer import InputError
from neuroroute.api.cache import AnswerCache, cache_key, cacheable, cached_trace
from neuroroute.api.demo_limits import DemoLimiter, apply_public_caps
from neuroroute.core.config import ConfigError, Settings, load_settings, worst_case_request_s
from neuroroute.core.errors import ErrorType, NoteType, age_text, error_info, note
from neuroroute.core.redact import install_log_redaction, redact, redact_obj
from neuroroute.core.config import OPTIONAL_ROLES
from neuroroute.core.schemas import CONFIDENCE_LABEL, EMPTY_REQUEST_MESSAGE, Mode, ModelRole, RouteRequest, Trace
from neuroroute.execution.graph import NeuroRouter
from neuroroute.observability.tracing import TraceLogger
from neuroroute.planning.planner import dry_run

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
    }


def zero_metrics(latency_ms: float) -> dict[str, Any]:
    """What a cache hit cost: no model ran."""
    return {"total_latency_ms": round(latency_ms, 1), "input_tokens": 0, "output_tokens": 0, "model_calls": 0,
            "models_invoked": [], "roles_invoked": [], "reasoning_tokens": None, "estimated_cost_usd": 0.0,
            "billed_cost_usd": 0.0, "cost_note": COST_NOTE + "; answered from the cache: no model call"}


def create_app(settings: Settings | None = None, *, router: NeuroRouter | None = None,
               trace_logger: TraceLogger | None = None, cache: AnswerCache | None = None,
               use_cache: bool = True, limiter: DemoLimiter | None = None) -> FastAPI:
    install_log_redaction()
    settings = settings or load_settings()
    public = settings.public_demo.enabled
    if public:                   # Session 3: smaller input caps on the public link (before the router is built)
        settings = apply_public_caps(settings)
    tracer = trace_logger or TraceLogger()
    router = router or NeuroRouter(settings, trace_logger=tracer)
    answer_cache = (cache or AnswerCache()) if use_cache else None
    demo = (limiter or DemoLimiter(settings.public_demo.max_requests_per_minute,
                                   settings.public_demo.max_requests_per_day)) if public else None
    app = FastAPI(title="NeuroRoute", version="0.4.0",
                  description="Adaptive inference router: per-request model/tool graphs with budgets and traces.")
    app.state.cache = answer_cache
    app.state.demo_limiter = demo
    max_chars = settings.app.analyzer.max_text_chars

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default 422 echoes the request body back unredacted (P7 bug). Return the field + message only.
        raw = exc.errors()
        errors = [{"loc": [str(x) for x in e.get("loc", ())], "msg": str(e.get("msg", ""))} for e in raw]
        detail = "; ".join(f"{'.'.join(e['loc'])}: {e['msg']}" for e in errors)
        # Empty input / too long: a clear 400 with the limit (no model is called).
        if raw and all(e.get("type") == "string_too_long" and tuple(e.get("loc", ()))[-1:] == ("text",) for e in raw):
            length = len(raw[0].get("input") or "") or None
            return _json({**error_payload("bad_input", ErrorType.input_too_long, detail, limit=max_chars,
                                          length=length), "errors": errors}, 400)
        if raw and all(EMPTY_REQUEST_MESSAGE in str(e.get("msg", "")) for e in raw):
            return _json({**error_payload("bad_input", ErrorType.input_empty, detail), "errors": errors}, 400)
        if any(e.get("type") == "json_invalid" for e in raw):
            detail = "the request body is not valid JSON"
        return _json({**error_payload("bad_request", ErrorType.invalid_request, detail), "errors": errors}, 422)

    @app.exception_handler(InputError)
    async def _bad_input(_: Request, exc: InputError) -> JSONResponse:
        reason = str(exc)
        # audio_not_configured is a server setup problem (like a missing key), not the caller's mistake
        status = 503 if exc.kind == ErrorType.audio_not_configured.value else 400
        return _json(error_payload("bad_input", exc.kind, reason, limit=exc.limit or max_chars, length=exc.length,
                                   reason=(reason[:1].upper() + reason[1:]).rstrip(".") + ".",
                                   limit_mb=round(settings.app.analyzer.max_image_bytes / 1_000_000, 1)), status)

    @app.exception_handler(ConfigError)
    async def _config(_: Request, exc: ConfigError) -> JSONResponse:
        return _json(error_payload("configuration", config_error_type(str(exc)), str(exc)), 503)

    @app.exception_handler(ValueError)
    async def _value(_: Request, exc: ValueError) -> JSONResponse:
        return _json(error_payload("bad_request", ErrorType.invalid_request, str(exc)), 400)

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
            if public and settings.policy == "learned":
                floor = router.planner.cost_penalty(req.budget_preset or settings.default_budget_preset, None)[0]
                if req.cost_penalty < floor:          # the public link may only ask for CHEAPER routing
                    detail = (f"on the public demo cost_penalty may not be below the preset's {floor:g} "
                              "(it can only make routing cheaper)")
                    return _json(error_payload("bad_request", ErrorType.invalid_request, detail), 400)
        if public and len(req.text) > max_chars:      # public cap (2000): refused before any work or count
            return _json(error_payload("bad_input", ErrorType.input_too_long,
                                       f"text is {len(req.text)} characters; the public demo limit is {max_chars}",
                                       limit=max_chars, length=len(req.text)), 400)
        return None

    @app.exception_handler(Exception)
    async def _unexpected(_: Request, exc: Exception) -> JSONResponse:
        # Never a raw stack trace to the client: a plain card + the redacted one-line error.
        log.exception("unexpected error")
        return _json(error_payload("internal", ErrorType.unknown, f"{type(exc).__name__}: {exc}"[:500]), 500)

    def answer(req: RouteRequest, mode: Mode, run) -> JSONResponse:
        """Run (or serve from the cache) one /route or /baseline request."""
        started = time.perf_counter()
        key = None
        if answer_cache is not None:
            use_memory = mode == Mode.adaptive and router.memory_for(req) is not None
            key = cache_key(req, mode.value, settings, use_memory=use_memory)
            hit = None if req.no_cache else answer_cache.get(key)
            if hit is not None:
                original, age = hit
                trace = cached_trace(original, age, req.request_id or f"req_{uuid.uuid4().hex[:10]}",
                                     datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
                                     (time.perf_counter() - started) * 1000)
                trace.notes = [note(NoteType.cached, f"from {original.request_id}", age=age_text(age)),
                               *[n for n in original.notes if n.type != NoteType.cached.value]]
                try:
                    tracer.write(trace)
                except OSError as exc:
                    log.warning("trace log: could not write cached trace %s: %s", trace.request_id, exc)
                    trace.notes.append(note(NoteType.trace_write_failed, f"{type(exc).__name__}: {exc}"))
                body = route_response(original)   # the original plan / nodes, for display (labelled as original)
                body.update({
                    "request_id": trace.request_id, "trace_id": trace.request_id, "cached": True,
                    "cache": {"original_request_id": original.request_id, "original_timestamp": original.timestamp,
                              "age_s": round(age, 1), "age_text": age_text(age)},
                    "original_metrics": body["metrics"],
                    "metrics": zero_metrics((time.perf_counter() - started) * 1000),
                    "notes": [n.model_dump() for n in trace.notes],
                })
                return _json(body)
        if demo is not None:      # public demo: one global count; a cache hit (above) never gets here
            refused = demo.try_acquire()
            if refused is not None:
                kind, wait = refused
                detail = (f"demo limit: {settings.public_demo.max_requests_per_minute} model-calling requests per "
                          "minute" if kind == ErrorType.demo_busy else
                          f"demo limit: {settings.public_demo.max_requests_per_day} requests per day")
                return _json(error_payload("demo_limit", kind, detail, retry_after_s=wait,
                                           limit=settings.public_demo.max_requests_per_day), 429)
        try:
            trace = run()
        except (InputError, ConfigError, ValueError):
            if demo is not None:
                demo.refund()     # refused before any model call: it does not count
            raise
        if key is not None and cacheable(trace, settings):
            answer_cache.put(key, trace)
        return _json(route_response(trace))

    @app.get("/health")
    def health() -> JSONResponse:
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
        return _json({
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
        })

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
                         use_memory_override=req.use_memory, cost_penalty=req.cost_penalty)
        return _json(result)

    @app.post("/route")
    def route(req: RouteRequest) -> JSONResponse:
        if (bad := rejected(req)) is not None:
            return bad
        return answer(req, Mode.adaptive, lambda: router.route(req))

    @app.post("/baseline")
    def baseline(req: RouteRequest, mode: Mode = Query(Mode.baseline_strong)) -> JSONResponse:
        if mode in (Mode.adaptive, Mode.adaptive_memory):
            return _json(error_payload("bad_request", ErrorType.invalid_request,
                                       "mode must be baseline_strong, baseline_medium or baseline_small"), 400)
        if (bad := rejected(req)) is not None:
            return bad
        return answer(req, mode, lambda: router.baseline(req, mode))

    @app.get("/traces")
    def traces(limit: int = Query(20, ge=1, le=200), ids: str | None = Query(None, max_length=8000)) -> JSONResponse:
        """ids=a,b: only those requests. Public demo: ONLY the ids asked for (a visitor sees their own requests)."""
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
    def trace(request_id: str) -> JSONResponse:
        rec = tracer.find(request_id)
        if rec is None:
            return _json(error_payload("not_found", ErrorType.not_found, f"no trace with request_id {request_id!r}"),
                         404)
        return _json({"trace": rec})

    @app.get("/memory/stats")
    def memory_stats() -> JSONResponse:
        return _json({"enabled": settings.app.memory.enabled, **router.memory.stats(),
                      "note": "learned only from NeuroRoute's own runtime signals (confidence, acceptance, "
                              "escalation, cost, latency); never from benchmark labels"})

    @app.post("/memory/reset")
    def memory_reset(confirm: bool = Query(False)) -> JSONResponse:
        if public:        # an admin action: never from the public link
            return _json(error_payload("forbidden", ErrorType.demo_admin_off,
                                       "/memory/reset is turned off when NEUROROUTE_PUBLIC_DEMO=true"), 403)
        if not confirm:
            return _json({"error": "bad_request",
                          "detail": "this deletes every routing-memory record; call again with ?confirm=true"}, 400)
        return _json({"deleted_records": router.memory.reset(), "store": router.memory.label})

    return app


app = create_app()
