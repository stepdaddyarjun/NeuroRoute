"""Benchmark runner: every case x every mode, one at a time, appended to results/<run>/raw/results.jsonl.

- Resume: a (case, mode) pair whose latest row has status "ok" is skipped. Failed pairs are run again.
- Never mixes mock and real rows: run.json records the mode of the run, and a mismatch is refused.
- A rate-limit failure (HTTP 429 / quota) stops the run cleanly. Run the same command again later to resume.
- Every number in a row is measured from the real trace; nothing is estimated after the fact except the grade.
- Infra failures (a model call failed) are recorded with status "error"/"rate_limited" and left out of the metrics,
  because they measure the provider, not the routing. They are counted and reported.
- P10: "adaptive" runs with routing memory OFF (no read, no write). "adaptive_memory" = adaptive with memory ON,
  learning online: cases run in file order and each request may use records written by EARLIER requests of the
  same run. Its memory file is per run (results/<run>/memory.jsonl) and starts EMPTY. Memory sees only runtime
  signals (confidence, acceptance, escalation, cost, latency), never the grade.
- Reliability session + Session 3: a benchmark ALWAYS runs with the answer cache OFF and provider fallback OFF, so
  published numbers stay comparable (every row is a fresh call to the configured model). run_benchmark FORCES both
  off whatever the env says (force_fair_conditions), checks it (assert_fair_conditions) and records cache=false,
  fallback=false in run.json.
"""
from __future__ import annotations

import base64
import json
import re
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable

from neuroroute.adapters.factory import create_adapter
from neuroroute.benchmark.dataset import IMAGES_DIR, Case, GraderName, source_name
from neuroroute.benchmark.graders import Grade, Judge, grade
from neuroroute.core.config import ConfigError, Settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import CHAT_ROLES, ModelRole, Mode, NodeStatus, NodeType, RouteRequest, Trace
from neuroroute.learning.memory import RoutingMemory, plan_tier
from neuroroute.planning.planner import dry_run

ALL_MODES = [Mode.adaptive, Mode.baseline_strong, Mode.baseline_medium, Mode.baseline_small]
RAW_FILE = Path("raw") / "results.jsonl"
RUN_FILE = "run.json"
MEMORY_FILE = "memory.jsonl"      # P10: the adaptive_memory mode's per-run routing memory
ADAPTIVE_MODES = {Mode.adaptive, Mode.adaptive_memory}
MODEL_NODES = {NodeType.llm_small, NodeType.llm_medium, NodeType.llm_strong, NodeType.vision, NodeType.verify}
_RATE_WORDS = ("429", "rate limit", "rate_limit", "too many requests", "quota")
_INFRA = re.compile(r"HTTP \d{3}|timeout|timed out|connection|rate.?limit|too many requests|quota", re.IGNORECASE)


class MixedRunError(RuntimeError):
    """Raised when a run directory already holds rows from the other mode (mock vs real)."""


class UnfairRunError(RuntimeError):
    """Raised when a benchmark would run with the answer cache or provider fallback switched on."""


def benchmark_settings(settings: Settings) -> Settings:
    """The settings a benchmark must use: provider fallback OFF (each row = the configured model, nothing else)."""
    return settings.model_copy(update={"fallback_enabled": False})


def force_fair_conditions(router, log: Callable[[str], None] = print) -> None:
    """Switch the answer cache and provider fallback OFF on this router, whatever .env says (NEUROROUTE_FALLBACK).
    Every part of the router that holds the settings gets the fallback-off copy."""
    if router.settings.fallback_enabled:
        log("Provider fallback switched OFF for this benchmark (each row must be the configured model).")
    fair = benchmark_settings(router.settings)
    for part in (router, getattr(router, "executor", None), getattr(router, "planner", None),
                 getattr(router, "escalator", None)):
        if part is not None and getattr(part, "settings", None) is not None:
            part.settings = fair
    if getattr(router, "answer_cache", None) is not None:
        log("Answer cache switched OFF for this benchmark.")
        router.answer_cache = None


def assert_fair_conditions(router) -> None:
    """Cache and fallback must both be off for a benchmark (published numbers stay comparable)."""
    for where, s in (("router", router.settings), ("executor", getattr(getattr(router, "executor", None),
                                                                        "settings", router.settings))):
        if s.fallback_enabled:
            raise UnfairRunError(f"provider fallback is ON ({where} settings): a benchmark must run with it off. "
                                 "Build the router with benchmark_settings(settings).")
    if getattr(router, "answer_cache", None) is not None:
        raise UnfairRunError("an answer cache is attached to the router: a benchmark must run without it")


def raw_path(out_dir: Path) -> Path:
    return Path(out_dir) / RAW_FILE


def read_rows(out_dir: Path) -> list[dict]:
    p = raw_path(out_dir)
    if not p.is_file():
        return []
    return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]


def latest_rows(rows: Iterable[dict]) -> dict[tuple[str, str], dict]:
    """The last row written for every (case_id, mode) pair."""
    out: dict[tuple[str, str], dict] = {}
    for r in rows:
        out[(r["case_id"], r["mode"])] = r
    return out


def check_run_dir(out_dir: Path, mock: bool) -> None:
    """Refuse to mix mock and real rows in one run directory."""
    out_dir = Path(out_dir)
    run_file = out_dir / RUN_FILE
    if run_file.is_file():
        meta = json.loads(run_file.read_text(encoding="utf-8"))
        if bool(meta.get("mock")) != mock:
            raise MixedRunError(f"{out_dir} is a {'MOCK' if meta.get('mock') else 'REAL'} run; this run is "
                                f"{'MOCK' if mock else 'REAL'}. Use a new --out directory: mock and real rows "
                                "are never mixed.")
    mixed = {bool(r.get("mock")) for r in read_rows(out_dir)}
    if mixed and mixed != {mock}:
        raise MixedRunError(f"{raw_path(out_dir)} holds {'mock' if True in mixed else 'real'} rows; refusing to "
                            f"add {'mock' if mock else 'real'} rows.")


def _paths(cases_path: Path | list[Path]) -> list[Path]:
    return [Path(p) for p in cases_path] if isinstance(cases_path, (list, tuple)) else [Path(cases_path)]


def write_run_meta(out_dir: Path, settings: Settings, cases_path: Path | list[Path], modes: list[Mode],
                   case_order: list[str] | None = None) -> dict:
    out_dir = Path(out_dir)
    run_file = out_dir / RUN_FILE
    meta = json.loads(run_file.read_text(encoding="utf-8")) if run_file.is_file() else {
        "run_id": out_dir.name, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mock": settings.mock}
    meta.update({
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        # P11: several case files; "cases_file" kept (the first file) for readers written before P11
        "cases_file": str(_paths(cases_path)[0]),
        "cases_files": sorted(set(meta.get("cases_files", [])) | {str(p) for p in _paths(cases_path)}),
        "sources": sorted(set(meta.get("sources", [])) | {source_name(p) for p in _paths(cases_path)}),
        "modes": sorted(set(meta.get("modes", [])) | {m.value for m in modes}),
        "models": {r.value: settings.model_for(r) for r in CHAT_ROLES},
        "reasoning_effort": {r.value: settings.roles[r].reasoning_effort for r in CHAT_ROLES},
        "role_labels": {r.value: settings.label_for(r) for r in CHAT_ROLES},
        "judge": f"llm_judge uses the VERIFIER_LLM role ({settings.model_for(ModelRole.verifier)})",
        "prices": PriceTable.load(settings.pricing_path).snapshot([settings.model_for(r) for r in CHAT_ROLES],
                                                                  settings.pricing_path),
        "labels": {"cost": "estimated cost at reference prices",
                   "confidence": "heuristic confidence (not a calibrated probability)"},
        # reliability session: every row is a fresh call to the configured model (asserted in run_benchmark)
        "cache": False,
        "fallback": settings.fallback_enabled,      # always False: run_benchmark forces it off first
    })
    if case_order:
        meta["case_order"] = case_order
    out_dir.mkdir(parents=True, exist_ok=True)
    run_file.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def make_judge(settings: Settings) -> Judge:
    """llm_judge model = VERIFIER_LLM. In mock mode its reply is not valid JSON -> grade None (never a fake pass)."""
    adapter = create_adapter(ModelRole.verifier, settings)
    return lambda messages: adapter.complete(messages, max_tokens=512, temperature=0.0)


def _request(case: Case, mode: Mode) -> RouteRequest:
    img = base64.b64encode((IMAGES_DIR / case.image).read_bytes()).decode() if case.image else None
    return RouteRequest(text=case.input, image_b64=img,
                        request_id=f"bm_{case.id}_{mode.value}_{uuid.uuid4().hex[:6]}",
                        use_memory=(mode == Mode.adaptive_memory) if mode in ADAPTIVE_MODES else None)


def infra_status(trace: Trace) -> tuple[str, str | None]:
    """ok | rate_limited | error. Only PROVIDER failures count (HTTP errors, timeouts, connection problems): they
    measure the provider, not the router. A model that answers with nothing, or a calculator that rejects its
    input, is system behaviour: status ok, graded like any other answer (an empty answer is wrong)."""
    failed = [r for r in trace.node_results if r.type in MODEL_NODES and r.status == NodeStatus.failed
              and _INFRA.search(r.error or r.reason or "")]
    if not failed:
        return "ok", None
    msg = "; ".join(f"{r.node_id} {r.type.value}: {r.error or r.reason}" for r in failed)[:500]
    if any(w in (r.error or r.reason or "").lower() for r in failed for w in _RATE_WORDS):
        return "rate_limited", msg
    return "error", msg


def build_row(case: Case, mode: Mode, trace: Trace, final: Grade, pre: Grade | None, status: str,
              status_detail: str | None, source: str | None = None) -> dict:
    first = trace.attempts[0] if trace.attempts else None
    mem = trace.initial_plan.memory if trace.initial_plan else None
    verdicts = [("missing" if a.verifier_verdict is None else a.verifier_verdict) for a in trace.attempts
                if a.verifier_ran]
    judge_tokens = final.judge_input_tokens + final.judge_output_tokens + (
        (pre.judge_input_tokens + pre.judge_output_tokens) if pre else 0)
    return {
        "case_id": case.id, "source": source, "category": case.category.value, "mode": mode.value, "mock": trace.mock,
        "status": status, "status_detail": status_detail,
        "request_id": trace.request_id, "timestamp": trace.timestamp,
        "input": case.input, "image": case.image, "expected": case.expected, "grader": case.grader.value,
        "judge_used": final.judge_used,
        "answer": trace.final_answer, "correct": final.correct, "grade_detail": final.detail,
        "pre_escalation_answer": first.answer if (first and trace.escalation_count) else None,
        "pre_escalation_correct": pre.correct if pre else None,
        "pre_escalation_detail": pre.detail if pre else None,
        "latency_ms": trace.total_latency_ms, "input_tokens": trace.input_tokens, "output_tokens": trace.output_tokens,
        "reasoning_tokens": trace.reasoning_tokens,
        "estimated_cost_usd": trace.estimated_cost_usd, "billed_cost_usd": trace.billed_cost_usd,
        "model_calls": trace.budget.model_calls_used if trace.budget else None,
        "models": trace.models_invoked, "roles": trace.roles_invoked,
        "planned": ",".join(n.type.value for n in trace.initial_plan.nodes) if trace.initial_plan else None,
        "complexity": trace.complexity.category.value if trace.complexity else None,
        "complexity_score": trace.complexity.score if trace.complexity else None,
        "escalated": trace.escalation_count > 0,
        "escalation_refused": bool(trace.escalations) and trace.escalation_count == 0,
        "escalation_signals": [s for e in trace.escalations for s in e.failed_signals],
        "confidence": trace.confidence,
        # P11 confidence quality: the FIRST pass (before any escalation), its confidence and that answer's grade
        "first_confidence": first.confidence if first else None,
        "first_accepted": first.accepted if first else None,
        "first_correct": (pre.correct if pre else None) if trace.escalation_count else final.correct,
        "low_confidence": trace.low_confidence, "abstained": trace.abstained,
        "termination": trace.termination_reason.value, "verifier_verdicts": verdicts,
        "truncated": any(r.truncated for r in trace.node_results),
        "judge_tokens": judge_tokens, "judge_model": final.judge_model,
        # P10 routing memory (None when memory was off for this request)
        "first_tier": plan_tier(trace.initial_plan) if trace.initial_plan else None,
        "memory_influence": mem.model_dump(mode="json") if mem else None,
        "memory_changed_plan": bool(mem and mem.changed_plan) if mode == Mode.adaptive_memory else None,
    }


def run_case(router, case: Case, mode: Mode, judge: Judge | None, memory: RoutingMemory | None = None,
             source: str | None = None) -> dict:
    req = _request(case, mode)
    if mode == Mode.adaptive_memory:
        if memory is None:
            raise ValueError("adaptive_memory needs the run's memory store")
        trace = router.route(req, memory=memory)
    elif mode == Mode.adaptive:
        trace = router.route(req)                # use_memory=False in the request: no read, no write
    else:
        trace = router.baseline(req, mode)
    status, detail = infra_status(trace)
    if status != "ok":      # a failed model call measures the provider, not the router: never graded
        final = Grade(correct=None, grader=case.grader.value, detail=f"NOT GRADED: {status}",
                      judge_used=case.grader == GraderName.llm_judge)
        return build_row(case, mode, trace, final, None, status, detail, source)
    final = grade(case, trace.final_answer, abstained=trace.abstained, judge=judge)
    pre = None
    if trace.escalation_count and trace.attempts and status == "ok":
        pre = grade(case, trace.attempts[0].answer, judge=judge)
    return build_row(case, mode, trace, final, pre, status, detail, source)


def regrade(out_dir: Path, cases: list[Case]) -> dict:
    """Re-grade stored answers with the CURRENT deterministic graders (after a grader fix). No model call.
    llm_judge rows and non-ok rows are kept as they are. Changed rows get regraded_from=<old grade>."""
    by_id = {c.id: c for c in cases}
    rows = read_rows(out_dir)
    changed = 0
    for r in rows:
        case = by_id.get(r["case_id"])
        if case is None or r.get("status") != "ok" or case.grader == GraderName.llm_judge:
            continue
        g = grade(case, r.get("answer"), abstained=bool(r.get("abstained")))
        if r.get("pre_escalation_answer") is not None:
            r["pre_escalation_correct"] = grade(case, r["pre_escalation_answer"]).correct
            if "first_correct" in r:
                r["first_correct"] = r["pre_escalation_correct"]
        elif "first_correct" in r and not r.get("escalated"):
            r["first_correct"] = g.correct
        if g.correct != r.get("correct"):
            r["regraded_from"] = r.get("correct")
            changed += 1
        r["correct"], r["grade_detail"] = g.correct, g.detail
    raw_path(out_dir).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    return {"rows": len(rows), "changed": changed}


def estimate_calls(router, cases: list[Case], modes: list[Mode]) -> dict:
    """Pre-run estimate from the planner's dry run (no model call). Adaptive: planned calls, and the worst case
    if every request escalates once (about 2x). Judge calls: llm_judge cases (+1 when an escalation is graded)."""
    lo = hi = 0
    for case in cases:
        img = base64.b64encode((IMAGES_DIR / case.image).read_bytes()).decode() if case.image else None
        judge_calls = 1 if case.grader == GraderName.llm_judge else 0
        for mode in modes:
            if mode in ADAPTIVE_MODES:
                plan = dry_run(case.input, img, settings=router.settings, prices=router.prices,
                               probe=router.probe).plan
                n = plan.estimate.model_calls
                lo += n + judge_calls
                hi += 2 * n + 2 * judge_calls
            else:
                lo += 1 + judge_calls
                hi += 1 + judge_calls
    return {"min_calls": lo, "max_calls": hi}


def run_benchmark(router, cases: list[Case], modes: list[Mode], out_dir: Path, *, cases_path: Path | list[Path],
                  sources: dict[str, str] | None = None, judge: Judge | None = None, pause_s: float = 0.0,
                  log: Callable[[str], None] = print) -> dict:
    """sources: {case_id: "dev" | "heldout" | ...}; default = the source name of the (single) cases file."""
    force_fair_conditions(router, log)   # cache OFF and fallback OFF, whatever the env says ...
    assert_fair_conditions(router)       # ... and checked
    settings: Settings = router.settings
    out_dir = Path(out_dir)
    check_run_dir(out_dir, settings.mock)
    if sources is None:
        paths = _paths(cases_path)
        if len(paths) != 1:
            raise ValueError("several case files need sources={case_id: source}")
        sources = {c.id: source_name(paths[0]) for c in cases}
    write_run_meta(out_dir, settings, cases_path, modes, case_order=[c.id for c in cases])
    done = {k for k, r in latest_rows(read_rows(out_dir)).items() if r["status"] == "ok"}
    raw = raw_path(out_dir)
    raw.parent.mkdir(parents=True, exist_ok=True)

    memory = None
    if Mode.adaptive_memory in modes:
        memory = RoutingMemory(out_dir / MEMORY_FILE, mock=settings.mock, cfg=settings.app.memory,
                               label=f"run {out_dir.name}")
        if not any(k[1] == Mode.adaptive_memory.value for k in latest_rows(read_rows(out_dir))):
            memory.reset()       # a new adaptive_memory run starts with an EMPTY memory (a resume keeps it)
    todo = [(c, m) for c in cases for m in modes if (c.id, m.value) not in done]
    log(f"{len(cases) * len(modes) - len(todo)} pairs already done (skipped); {len(todo)} to run.")
    counts = {"ok": 0, "error": 0, "rate_limited": 0}
    stopped = None
    for i, (case, mode) in enumerate(todo, 1):
        try:
            row = run_case(router, case, mode, judge, memory, sources.get(case.id))
        except ConfigError:
            raise                       # missing key/model: a hard error, never a silent fallback
        except Exception as exc:        # noqa: BLE001 - recorded as an error row, never as an answer
            row = {"case_id": case.id, "source": sources.get(case.id), "category": case.category.value, "mode": mode.value, "mock": settings.mock,
                   "status": "error", "status_detail": f"{type(exc).__name__}: {exc}"[:500],
                   "input": case.input, "grader": case.grader.value, "answer": None, "correct": None}
        with raw.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
        counts[row["status"]] = counts.get(row["status"], 0) + 1
        grade_txt = {True: "correct", False: "WRONG", None: "ungraded"}[row.get("correct")]
        log(f"[{i}/{len(todo)}] {case.id} {mode.value:15s} {row['status']:12s} {grade_txt:9s} "
            f"{(row.get('latency_ms') or 0) / 1000:5.1f}s  {row.get('status_detail') or row.get('grade_detail') or ''}"[:200])
        if row["status"] == "rate_limited":
            stopped = "rate limit reached: run the same command again later to resume"
            log("STOPPED: " + stopped)
            break
        if pause_s and i < len(todo):
            time.sleep(pause_s)
    return {"ran": sum(counts.values()), "counts": counts, "stopped": stopped}
