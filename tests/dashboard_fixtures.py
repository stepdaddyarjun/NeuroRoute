"""Real API responses for dashboard tests: the 7 demo scenarios routed through the FastAPI app in MOCK mode
(in-process TestClient, no network), plus one fixed-pipeline response and the trace lines."""
from __future__ import annotations

import base64
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from neuroroute.api.main import create_app
from neuroroute.core.config import load_settings
from neuroroute.observability.tracing import TraceLogger
from scripts.demo_scenarios import SCENARIOS
from tests.conftest import env

ROOT = Path(__file__).resolve().parents[1]
_CACHE: dict = {}


def mock_responses() -> dict:
    if _CACHE:
        return _CACHE
    tracer = TraceLogger(Path(tempfile.mkdtemp()) / "traces")
    client = TestClient(create_app(load_settings(env()), trace_logger=tracer))
    handbook = next(t for n, t, _, _ in SCENARIOS if n == "handbook (2 docs)")
    out = {"health": client.get("/health").json(), "routes": {}}
    for name, text, image, preset in SCENARIOS:
        body = {"text": text or handbook}
        if image:
            body["image_b64"] = base64.b64encode((ROOT / "data" / "images" / image).read_bytes()).decode()
        if preset:
            body["budget_preset"] = preset
        r = client.post("/route", json=body)
        assert r.status_code == 200, r.text
        out["routes"][name] = r.json() | {"input_text": body["text"]}
    out["baseline"] = client.post("/baseline?mode=baseline_strong", json={"text": handbook}).json()
    out["traces"] = client.get("/traces?limit=50").json()["traces"]
    _CACHE.update(out)
    return _CACHE


# ---------------------------------------------------------------- benchmark files (test-only numbers)

def bench_summary(acc_a=0.9, acc_f=0.8, cost_a=0.0001, cost_f=0.0002, n=10, p50_a=500.0, p50_f=600.0) -> dict:
    """A small summary.json in the shape scripts/run_benchmark.py writes. Test-only values, never shown as results."""
    def mode(acc, cost, p50, per_cat_cost):
        return {"n": n, "accuracy": acc, "graded": n, "llm_judge_rows": 1, "avg_latency_ms": p50 * 1.5,
                "p50_latency_ms": p50, "p95_latency_ms": p50 * 4, "avg_estimated_cost_usd": cost,
                "total_billed_usd": 0, "per_category": {
                    "simple": {"accuracy": acc, "n": n // 2, "graded": n // 2, "avg_estimated_cost_usd": per_cat_cost[0],
                               "avg_latency_ms": p50},
                    "math": {"accuracy": acc, "n": n // 2, "graded": n // 2, "avg_estimated_cost_usd": per_cat_cost[1],
                             "avg_latency_ms": p50}}}
    a = mode(acc_a, cost_a, p50_a, (cost_a * 0.5, cost_a * 1.5))
    a.update({"escalation_rate": 0.1, "unnecessary_escalation_rate": 0.0})
    return {"run_id": "t", "mock": False, "paired_cases": n, "total_cases": n, "excluded_cases": {},
            "labels": {"cost": "estimated cost at reference prices", "oracle": "cheapest correct recorded mode per case"},
            "models": {"verifier": "judge/model"},
            "metrics": {"adaptive": a, "baseline_strong": mode(acc_f, cost_f, p50_f, (cost_f * 0.5, cost_f * 1.5)),
                        "baseline_small": mode(0.7, cost_a * 0.6, 400.0, (cost_a * 0.3, cost_a * 0.9)),
                        "oracle": mode(0.95, cost_a * 0.8, 450.0, (cost_a * 0.4, cost_a * 1.2))}}


def bench_row(case_id, mode, *, category="simple", correct=True, status="ok", escalated=False, pre=None,
              refused=False, latency=500.0, cost=0.0001, rid=None) -> dict:
    return {"case_id": case_id, "category": category, "mode": mode, "mock": False, "status": status,
            "request_id": rid or f"bm_{case_id}_{mode}", "input": f"question {case_id}", "image": None,
            "expected": ["x"], "grader": "contains_any", "judge_used": False, "answer": f"answer {case_id} {mode}",
            "correct": correct, "grade_detail": "found ['x']", "pre_escalation_correct": pre, "latency_ms": latency,
            "estimated_cost_usd": cost, "models": ["m/small"], "escalated": escalated, "escalation_refused": refused}


def write_run(root, run_id, *, mock=False, created="2026-12-01T00:00:00+00:00", summary=None, rows=None, audit=None):
    """results/<run_id>/ with run.json, summary.json, raw/results.jsonl (and AUDIT.md if given)."""
    import json as _json
    d = Path(root) / run_id
    (d / "raw").mkdir(parents=True, exist_ok=True)
    (d / "run.json").write_text(_json.dumps({"run_id": run_id, "created": created, "mock": mock,
                                             "models": {"small": "m/small"}}), encoding="utf-8")
    s = summary or bench_summary()
    s = {**s, "run_id": run_id, "mock": mock}
    (d / "summary.json").write_text(_json.dumps(s), encoding="utf-8")
    rows = rows if rows is not None else [bench_row("S01", m) for m in ("adaptive", "baseline_strong", "baseline_small")]
    (d / "raw" / "results.jsonl").write_text("\n".join(_json.dumps({**r, "mock": mock}) for r in rows), encoding="utf-8")
    if audit:
        (d / "AUDIT.md").write_text(audit, encoding="utf-8")
    return d
