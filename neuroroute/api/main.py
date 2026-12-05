"""NeuroRoute HTTP API (FastAPI).

  GET  /health                  roles, providers (key set yes/no - never the key), mode
  POST /plan                    dry run: analysis + complexity + plan, no model call
  POST /route                   adaptive routing: answer + plan + node results + metrics + trace id
  POST /baseline?mode=...       fixed pipeline (baseline_strong | baseline_medium | baseline_small)
  GET  /traces?limit=20         newest traces first
  GET  /traces/{request_id}     one recorded trace (dashboard: benchmark case -> its pathway)
  GET  /memory/stats            routing memory (P10): records, per task type, skip-aheads / step-downs applied
  POST /memory/reset?confirm=true   delete every routing-memory record of this mode (mock or real)

Start (PowerShell, repo root):
  .\\.venv\\Scripts\\python.exe -m uvicorn neuroroute.api.main:app --port 8000
"""
from __future__ import annotations

import json
from typing import Any

from fastapi import FastAPI, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from neuroroute.analysis.analyzer import InputError
from neuroroute.core.config import ConfigError, Settings, load_settings
from neuroroute.core.redact import install_log_redaction, redact_obj
from neuroroute.core.schemas import CONFIDENCE_LABEL, Mode, ModelRole, RouteRequest, Trace
from neuroroute.execution.graph import NeuroRouter
from neuroroute.observability.tracing import TraceLogger
from neuroroute.planning.planner import dry_run

COST_NOTE = "estimated cost at reference prices (config/pricing.yaml); free-tier calls are billed $0"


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
    }


def create_app(settings: Settings | None = None, *, router: NeuroRouter | None = None,
               trace_logger: TraceLogger | None = None) -> FastAPI:
    install_log_redaction()
    settings = settings or load_settings()
    tracer = trace_logger or TraceLogger()
    router = router or NeuroRouter(settings, trace_logger=tracer)
    app = FastAPI(title="NeuroRoute", version="0.4.0",
                  description="Adaptive inference router: per-request model/tool graphs with budgets and traces.")

    @app.exception_handler(RequestValidationError)
    async def _invalid(_: Request, exc: RequestValidationError) -> JSONResponse:
        # FastAPI's default 422 echoes the request body back unredacted (P7 bug). Return the field + message only.
        errors = [{"loc": [str(x) for x in e.get("loc", ())], "msg": str(e.get("msg", ""))} for e in exc.errors()]
        detail = "; ".join(f"{'.'.join(e['loc'])}: {e['msg']}" for e in errors)
        return _json({"error": "bad_request", "detail": detail, "errors": errors}, 422)

    @app.exception_handler(InputError)
    async def _bad_input(_: Request, exc: InputError) -> JSONResponse:
        return _json({"error": "bad_input", "detail": str(exc)}, 400)

    @app.exception_handler(ConfigError)
    async def _config(_: Request, exc: ConfigError) -> JSONResponse:
        return _json({"error": "configuration", "detail": str(exc)}, 503)

    @app.exception_handler(ValueError)
    async def _value(_: Request, exc: ValueError) -> JSONResponse:
        return _json({"error": "bad_request", "detail": str(exc)}, 400)

    @app.get("/health")
    def health() -> JSONResponse:
        roles = {}
        for role in ModelRole:
            rc = settings.roles[role]
            problems = [] if settings.mock else settings.role_problems(role)
            roles[role.value] = {"provider": rc.provider, "model": rc.model,
                                 "reasoning_effort": rc.reasoning_effort, "label": rc.label,
                                 "ready": not problems, "problems": problems}
        return _json({
            "status": "ok" if all(r["ready"] for r in roles.values()) else "degraded",
            "mode": "mock" if settings.mock else "real",
            "mock": settings.mock,
            "roles": roles,
            "providers": {name: {"key_set": pc.api_key is not None} for name, pc in settings.providers.items()},
            "escalation_enabled": settings.app.escalation.enabled,
            "memory_enabled": settings.app.memory.enabled,
            "retrieval": {"documents": router.retriever.doc_count, "chunks": len(router.retriever.chunks),
                          "relevance_threshold": settings.app.retrieval.relevance_threshold},
            "budget_presets": sorted(settings.app.budgets),
            "default_budget_preset": settings.default_budget_preset,
            # heuristic confidence thresholds from config/confidence.yaml (dashboard settings slider default)
            "confidence_thresholds": dict(settings.app.confidence.threshold),
        })

    @app.post("/plan")
    def plan(req: RouteRequest) -> JSONResponse:
        # With memory on, the dry run READS routing memory (never writes) to show what it would change.
        result = dry_run(req.text, req.image_b64, settings=settings, prices=router.prices, probe=router.probe,
                         budget_preset=req.budget_preset, confidence_threshold=req.confidence_threshold,
                         request_id=req.request_id, memory=router.memory_for(req),
                         use_memory_override=req.use_memory)
        return _json(result)

    @app.post("/route")
    def route(req: RouteRequest) -> JSONResponse:
        return _json(route_response(router.route(req)))

    @app.post("/baseline")
    def baseline(req: RouteRequest, mode: Mode = Query(Mode.baseline_strong)) -> JSONResponse:
        if mode in (Mode.adaptive, Mode.adaptive_memory):
            return _json({"error": "bad_request",
                          "detail": "mode must be baseline_strong, baseline_medium or baseline_small"}, 400)
        return _json(route_response(router.baseline(req, mode)))

    @app.get("/traces")
    def traces(limit: int = Query(20, ge=1, le=200)) -> JSONResponse:
        return _json({"traces": tracer.recent(limit)})

    @app.get("/traces/{request_id}")
    def trace(request_id: str) -> JSONResponse:
        rec = tracer.find(request_id)
        if rec is None:
            return _json({"error": "not_found", "detail": f"no trace with request_id {request_id!r}"}, 404)
        return _json({"trace": rec})

    @app.get("/memory/stats")
    def memory_stats() -> JSONResponse:
        return _json({"enabled": settings.app.memory.enabled, **router.memory.stats(),
                      "note": "learned only from NeuroRoute's own runtime signals (confidence, acceptance, "
                              "escalation, cost, latency); never from benchmark labels"})

    @app.post("/memory/reset")
    def memory_reset(confirm: bool = Query(False)) -> JSONResponse:
        if not confirm:
            return _json({"error": "bad_request",
                          "detail": "this deletes every routing-memory record; call again with ?confirm=true"}, 400)
        return _json({"deleted_records": router.memory.reset(), "store": router.memory.label})

    return app


app = create_app()
