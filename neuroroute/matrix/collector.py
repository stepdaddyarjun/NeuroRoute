"""The outcome-matrix collector: for each question, what small, medium and strong each answered, and was it right.

One "tier outcome" (identical for every tier):
1. Build the v1 plan (the rule-based planner, routing memory off).
2. Keep its tools. Retrieval runs locally ONCE per question; every tier gets the same context (cached).
3. FORCE every model step of the plan to the tier's model (llm_small / llm_medium / llm_strong), verification OFF,
   no escalation. Same system prompts (the executor's), same answer format (the question carries it).
4. Record answer (redacted), grade, tokens in/out/reasoning, estimated cost, latency, finish_reason, effort
   retries and errors. On the SMALL row only: the verifier's verdict on the small answer (1 call).

Rows go to <out>/raw.jsonl, one per (question, tier). Only finished tiers are written (a provider failure goes to
<out>/errors.jsonl and is retried on --resume), so the file never holds two rows for the same (question, tier).
"""
from __future__ import annotations

import hashlib
import json
import uuid
from collections.abc import Callable, Iterable
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from neuroroute.adapters.factory import create_adapter
from neuroroute.analysis.analyzer import analyze
from neuroroute.analysis.estimator import estimate
from neuroroute.components.calculator import make_component as make_calculator
from neuroroute.components.retrieval import Retriever
from neuroroute.core.config import Settings
from neuroroute.core.errors import ErrorType
from neuroroute.core.pricing import PriceTable
from neuroroute.core.redact import redact
from neuroroute.core.schemas import (BudgetAllocation, CallStatus, ExecutionPlan, LLMCallResult, ModelRole,
                                     NodeStatus, NodeType, RoutingDecision)
from neuroroute.evaluation.verifier import parse_verdict, verifier_messages
from neuroroute.execution.executor import Executor, NodeOutput
from neuroroute.matrix.graders import grade_matrix
from neuroroute.matrix.quota import QuotaGuard, QuotaStop
from neuroroute.matrix.sources import MatrixQuestion
from neuroroute.planning.budget import BudgetManager
from neuroroute.planning.planner import Planner, validate_plan

TIERS = ("small", "medium", "strong")
TIER_NODE = {"small": NodeType.llm_small, "medium": NodeType.llm_medium, "strong": NodeType.llm_strong}
TIER_ROLE = {"small": ModelRole.small, "medium": ModelRole.medium, "strong": ModelRole.strong}
LLM_TYPES = set(TIER_NODE.values())
PROTOCOL = "forced_tier_v1"
# A generous allocation: the matrix measures what each MODEL can do, so the request budget must never cut a tier
# short. (Routing budgets are a separate question, answered by the router, not by this table.)
MATRIX_BUDGET = BudgetAllocation(preset="matrix", max_model_calls=6, max_escalations=0, max_total_tokens=40_000,
                                 max_cost_usd=0.05, latency_deadline_ms=180_000)
# Provider / harness failures: the tier is NOT an outcome of the model. Retried on --resume, never graded.
INFRA_ERRORS = {ErrorType.rate_limited, ErrorType.quota_exhausted, ErrorType.timeout, ErrorType.provider_down,
                ErrorType.missing_key, ErrorType.invalid_key, ErrorType.config_error, ErrorType.model_not_found,
                ErrorType.bad_request, ErrorType.budget_exhausted, ErrorType.deadline_exceeded}
INFRA_VALUES = {e.value for e in INFRA_ERRORS}
RATE_RETRIES = 2           # a per-minute 429 on a tier: wait, then try the tier again (up to 2 more times)


def sha(obj: Any) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def now_utc() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ---------------------------------------------------------------- forcing a tier

def force_tier(plan: ExecutionPlan, tier: str, estimate_nodes: Callable | None = None) -> ExecutionPlan:
    """The v1 plan with every llm_* node set to the tier's node type and every verify node removed."""
    if tier not in TIER_NODE:
        raise ValueError(f"unknown tier {tier!r}")
    data = plan.model_dump(mode="json")
    verify_ids = {n["id"] for n in data["nodes"] if n["type"] == NodeType.verify.value}
    nodes = []
    for n in data["nodes"]:
        if n["id"] in verify_ids:
            continue
        if n["type"] in {t.value for t in LLM_TYPES}:
            n["type"] = TIER_NODE[tier].value
        n["depends_on"] = [d for d in n["depends_on"] if d not in verify_ids]
        nodes.append(n)
    answer = data["answer_node"]
    if answer in verify_ids:
        vnode = next(n for n in plan.nodes if n.id == answer)
        answer = next(d for d in vnode.depends_on if d not in verify_ids)
    data.update(nodes=nodes, answer_node=answer, verification_required=False, plan_id=f"pl_{uuid.uuid4().hex[:8]}",
                amends_plan_id=None, budget=MATRIX_BUDGET.model_dump(mode="json"))
    data["routing_decisions"] = [*data["routing_decisions"], RoutingDecision(
        decision="matrix_forced_tier", choice=tier,
        reason="outcome matrix: every model step forced to this tier, verification off, no escalation"
    ).model_dump(mode="json")]
    forced = validate_plan(data)
    if estimate_nodes is not None:
        forced = forced.model_copy(update={"estimate": estimate_nodes(forced.nodes)})
    return forced


def planned(plan: ExecutionPlan) -> str:
    return ",".join(n.type.value for n in plan.nodes)


# ---------------------------------------------------------------- recording every model call

class _Recorder:
    """Wraps the adapter factory: every model call is recorded (role, model, prompt hash, result), the per-minute
    token window is respected BEFORE the call, and the daily counter is fed AFTER it."""

    def __init__(self, settings: Settings, quota: QuotaGuard, base_factory: Callable = create_adapter) -> None:
        self.settings = settings
        self.quota = quota
        self.base = base_factory
        self.calls: list[dict] = []
        self.output_seen: dict[str, list[int]] = {}

    def factory(self, role: ModelRole, settings: Settings):
        inner = self.base(role, settings)
        if hasattr(inner, "header_hook") and not getattr(inner, "mock", False):
            inner.header_hook = self.quota.note_headers
        rec = self

        class _Wrapped:
            def __init__(self) -> None:
                self.role, self.model = getattr(inner, "role", role), getattr(inner, "model", "")
                self.mock = getattr(inner, "mock", False)

            def complete(self, messages, **kw) -> LLMCallResult:
                model = self.model
                rec.quota.wait_for_minute(model, rec.estimate(role, model, messages))
                r = inner.complete(messages, **kw)
                rec.quota.record(r.model or model, r.input_tokens + r.output_tokens)
                rec.output_seen.setdefault(r.model or model, []).append(r.output_tokens)
                rec.calls.append({"role": role.value, "model": r.model, "prompt_sha": sha(messages),
                                  "status": r.status.value, "finish_reason": r.finish_reason,
                                  "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                                  "reasoning_tokens": r.reasoning_tokens, "latency_ms": r.latency_ms,
                                  "retried_reason": r.retried_reason, "error_type": r.error_type,
                                  "error": redact(r.error) if r.error else None,
                                  "retry_after_s": r.retry_after_s, "reasoning_effort": r.reasoning_effort})
                return r

        return _Wrapped()

    def estimate(self, role: ModelRole, model: str, messages: list) -> int:
        """Tokens the next call will probably use: its input (~4 chars per token) + the largest output seen so far
        for this model (before any call: half its output-token limit)."""
        chars = sum(len(json.dumps(m.get("content", ""), ensure_ascii=False)) for m in messages)
        seen = self.output_seen.get(model)
        out = max(seen) if seen else self.settings.app.adapter.max_tokens_for(role.value) // 2
        return chars // 4 + 20 + out


class _CachedRetrieval:
    """Retrieval runs once per question: every tier gets the very same context."""

    def __init__(self, retriever: Retriever) -> None:
        self.retriever = retriever
        self.cache: dict[tuple, NodeOutput] = {}
        self.runs = 0

    def component(self, node, analysis, outputs) -> NodeOutput:
        key = (analysis.text, int(node.params.get("top_k", 3)))
        if key not in self.cache:
            self.runs += 1
            self.cache[key] = self.retriever.component(node, analysis, outputs)
        return self.cache[key].model_copy(deep=True)


# ---------------------------------------------------------------- the collector

def read_raw(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def done_keys(rows: Iterable[dict]) -> set[tuple[str, str]]:
    return {(r["question_id"], r["tier"]) for r in rows}


def append_row(path: Path, row: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def check_out_file(path: Path, mock: bool, resume: bool) -> set[tuple[str, str]]:
    """Mock and real rows are never mixed; an existing file needs --resume (no silent duplicates)."""
    rows = read_raw(path)
    if not rows:
        return set()
    if not resume:
        raise FileExistsError(f"{path} already has {len(rows)} rows: use --resume (rows already there are skipped)")
    collected = [r for r in rows if r.get("protocol") == PROTOCOL]
    if collected and any(bool(r.get("mock")) != mock for r in collected):
        raise ValueError(f"{path} holds {'real' if mock else 'mock'} rows; mock and real are never mixed")
    return done_keys(rows)


class MatrixCollector:
    def __init__(self, settings: Settings, *, out_dir: Path, quota: QuotaGuard, split_of: dict[str, str],
                 run_id: str, verifier: bool = True, prices: PriceTable | None = None,
                 base_factory: Callable = create_adapter, log: Callable[[str], None] = print) -> None:
        self.settings = settings
        self.out_dir = Path(out_dir)
        self.raw_path = self.out_dir / "raw.jsonl"
        self.errors_path = self.out_dir / "errors.jsonl"
        self.quota = quota
        self.split_of = split_of
        self.run_id = run_id
        self.verifier_on = verifier
        self.prices = prices or PriceTable.load(settings.pricing_path)
        self.log = log
        self.retrieval = _CachedRetrieval(Retriever.from_dir(settings.app.retrieval))
        self.recorder = _Recorder(settings, quota, base_factory)
        self.planner = Planner(settings, self.prices)
        self.executor = Executor(settings, self.prices, self.recorder.factory,
                                 {NodeType.retrieve: self.retrieval.component,
                                  NodeType.calculator: make_calculator(settings.app.calculator)})
        self.verifier_skipped_reason: str | None = None

    # ------------------------------------------------------------ models
    def model_of(self, role: ModelRole) -> str:
        return self.settings.roles[role].model

    def answer_models(self) -> list[str]:
        return sorted({self.model_of(TIER_ROLE[t]) for t in TIERS})

    # ------------------------------------------------------------ one question
    def plan_v1(self, q: MatrixQuestion):
        if q.image:
            raise ValueError(f"{q.id}: image questions are not collected (only final-1 vision rows, converted)")
        analysis = analyze(q.input, None, settings=self.settings.app.analyzer)
        est = estimate(analysis, self.settings.app.estimator, self.retrieval.retriever)
        plan = self.planner.plan(analysis, est, request_id=f"mx_{q.id}", memory=None)
        return analysis, est, plan

    def run_tier(self, q: MatrixQuestion, analysis, est, plan: ExecutionPlan, tier: str) -> dict:
        forced = force_tier(plan, tier, self.planner.estimate_nodes)
        start_calls = len(self.recorder.calls)
        result = self.executor.run(forced, analysis, BudgetManager(forced.budget, self.prices))
        calls = self.recorder.calls[start_calls:]
        model_results = [r for r in result.node_results if r.type in LLM_TYPES]
        infra = [r for r in model_results if r.status == NodeStatus.failed and r.error_type in INFRA_VALUES]
        ctx = next((o for k, o in self.retrieval.cache.items() if k[0] == analysis.text), None)
        answer = result.answer
        grade = grade_matrix(q.model_dump(), answer)
        reasoning = [c["reasoning_tokens"] for c in calls if c["reasoning_tokens"] is not None]
        return {
            "question_id": q.id, "source": q.source, "stratum": q.stratum, "split": self.split_of.get(q.id),
            "tier": tier, "protocol": PROTOCOL, "run_id": self.run_id, "mock": self.settings.mock,
            "timestamp": now_utc(),
            "status": "error" if infra else "ok",
            "error_type": infra[0].error_type if infra else None,
            "model": self.model_of(TIER_ROLE[tier]),
            "reasoning_effort": self.settings.roles[TIER_ROLE[tier]].reasoning_effort,
            "answer": redact(answer) if answer else answer,
            "correct": None if infra else grade.correct, "grader": grade.grader, "grade_detail": grade.detail,
            "needs_audit": grade.needs_audit or q.needs_audit,
            "input_tokens": sum(c["input_tokens"] for c in calls),
            "output_tokens": sum(c["output_tokens"] for c in calls),
            "reasoning_tokens": sum(reasoning) if reasoning else None,
            "estimated_cost_usd": round(sum(r.cost_usd for r in model_results), 8),
            "latency_ms": round(sum(c["latency_ms"] for c in calls), 1),
            "model_calls": len(calls),
            "finish_reasons": [c["finish_reason"] for c in calls],
            "effort_retries": sum(1 for c in calls if c["retried_reason"]),
            "truncated": any(r.truncated for r in model_results),
            "errors": [f"{r.node_id} {r.error_type}: {r.error}" for r in model_results if r.status == NodeStatus.failed],
            "prompt_sha": calls[0]["prompt_sha"] if calls else None,
            "prompt_shas": [c["prompt_sha"] for c in calls],
            "context_sha": sha(ctx.data.get("context", "")) if ctx is not None else None,
            "v1_planned": planned(plan), "v1_category": est.category.value, "v1_score": est.score,
            "forced_planned": planned(forced), "tier_insensitive": False,
            "verifier": None,
        }

    def run_verifier(self, q: MatrixQuestion, analysis, answer: str | None) -> dict | None:
        """Verifier verdict on the SMALL answer (1 call). Skipped when its own daily counter gets tight."""
        if not self.verifier_on:
            return {"status": "off"}
        model = self.model_of(ModelRole.verifier)
        t = self.quota.threshold(model)
        if t is not None and self.quota.used(model) >= t:
            self.verifier_skipped_reason = f"{model} reached {self.quota.stop_fraction:.0%} of its daily tokens"
            return {"status": "skipped", "reason": self.verifier_skipped_reason}
        if not answer:
            return {"status": "skipped", "reason": "no small answer to verify"}
        ctx = next((o for k, o in self.retrieval.cache.items() if k[0] == analysis.text), None)
        evidence = ctx.data.get("context") if ctx is not None and ctx.data.get("relevant") else None
        adapter = self.recorder.factory(ModelRole.verifier, self.settings)
        r = adapter.complete(verifier_messages(analysis.text, answer, evidence))
        cost = self.prices.reference_cost(r.model, r.input_tokens, r.output_tokens)[0]
        v = parse_verdict(r.text) if r.status == CallStatus.ok else None
        return {"status": r.status.value, "model": r.model, "verdict": v.verdict.value if v and v.verdict else None,
                "issues": v.issues if v else [], "parse_error": v.parse_error if v else redact(r.error or ""),
                "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                "estimated_cost_usd": round(cost, 8), "latency_ms": r.latency_ms}

    def _tier_with_retries(self, q, analysis, est, plan, tier) -> dict | None:
        for attempt in range(RATE_RETRIES + 1):
            self.quota.check(self.answer_models())
            row = self.run_tier(q, analysis, est, plan, tier)
            if row["status"] == "ok":
                self.quota.success()
                return row
            if row["error_type"] == ErrorType.quota_exhausted.value:
                self._error(q, tier, row)
                raise QuotaStop(f"the provider says the daily limit is used up ({row['errors'][:1]})")
            if row["error_type"] == ErrorType.rate_limited.value and attempt < RATE_RETRIES:
                wait = 60.0
                self.log(f"  {q.id} {tier}: per-minute limit hit, waiting {wait:.0f}s, then trying again")
                self.quota.sleep(wait)
                continue
            self._error(q, tier, row)
            self.quota.error()
            return None
        return None

    def _error(self, q: MatrixQuestion, tier: str, row: dict) -> None:
        append_row(self.errors_path, {k: row[k] for k in ("question_id", "tier", "timestamp", "error_type",
                                                           "errors", "model", "mock", "run_id")})

    def collect(self, questions: list[MatrixQuestion], *, done: set[tuple[str, str]],
                max_questions: int | None = None) -> dict:
        """Question by question: small (+ verifier), medium, strong. Stops cleanly on the quota guard."""
        finished, stopped = 0, None
        for q in questions:
            todo = [t for t in TIERS if (q.id, t) not in done]
            if not todo:
                continue
            if max_questions is not None and finished >= max_questions:
                break
            try:
                self.quota.check(self.answer_models())
                analysis, est, plan = self.plan_v1(q)
                for tier in todo:
                    row = self._tier_with_retries(q, analysis, est, plan, tier)
                    if row is None:
                        continue
                    if tier == "small":
                        row["verifier"] = self.run_verifier(q, analysis, row["answer"])
                    append_row(self.raw_path, row)
                    done.add((q.id, tier))
                    mark = {True: "right", False: "wrong", None: "-"}[row["correct"]]
                    self.log(f"  {q.id:<34} {tier:<6} {mark:<5} {row['input_tokens'] + row['output_tokens']:>5} tok "
                             f"{row['latency_ms'] / 1000:5.1f}s")
                finished += 1
            except QuotaStop as stop:
                stopped = str(stop)
                self.log(f"STOPPED cleanly: {stopped}")
                break
        return {"questions_finished": finished, "stopped": stopped, "quota": self.quota.summary(),
                "waited_for_minute_limit_s": round(self.quota.waited_s, 1),
                "retrieval_runs": self.retrieval.runs, "verifier_skipped": self.verifier_skipped_reason}


# ---------------------------------------------------------------- final-1 rows (converted, not re-run)

BASELINE_TIER = {"baseline_small": "small", "baseline_medium": "medium", "baseline_strong": "strong"}


def final1_rows(results_path: Path, split_of: dict[str, str], run_meta: dict) -> list[dict]:
    """final-1's always-small / always-medium / always-strong rows as matrix rows. Correctness is COPIED (final-1's
    graders, hand-audited 10/10); nothing is re-run or re-graded. Their protocol differs from forced_tier_v1:
    the fixed pipeline (retrieve top-k -> one model), and image cases ran the VISION model for every tier."""
    latest: dict[tuple[str, str], dict] = {}
    for line in Path(results_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["mode"] not in BASELINE_TIER:
            continue
        key = (r["case_id"], r["mode"])
        prev = latest.get(key)
        if prev is None or (r["status"] == "ok") >= (prev["status"] == "ok"):
            latest[key] = r
    out = []
    for (case_id, mode), r in sorted(latest.items()):
        tier = BASELINE_TIER[mode]
        qid = f"f1-{case_id}"
        out.append({
            "question_id": qid, "source": "final1", "stratum": f"{r.get('source')}:{r['category']}",
            "split": split_of.get(qid), "tier": tier, "protocol": "final1_baseline", "run_id": "final-1",
            "mock": bool(r["mock"]), "timestamp": r["timestamp"], "status": r["status"],
            "error_type": None if r["status"] == "ok" else r["status"],
            "model": (r.get("models") or [None])[0],
            "reasoning_effort": run_meta.get("reasoning_effort", {}).get("vision" if r.get("image") else tier),
            "answer": redact(r["answer"]) if r.get("answer") else r.get("answer"),
            "correct": r["correct"], "grader": r["grader"], "grade_detail": r.get("grade_detail"),
            "needs_audit": r["grader"] == "llm_judge",
            "input_tokens": r.get("input_tokens"), "output_tokens": r.get("output_tokens"),
            "reasoning_tokens": r.get("reasoning_tokens"), "estimated_cost_usd": r.get("estimated_cost_usd"),
            "latency_ms": r.get("latency_ms"), "model_calls": r.get("model_calls"),
            "finish_reasons": None, "effort_retries": None, "truncated": r.get("truncated"),
            "errors": [r["status_detail"]] if r.get("status_detail") else [],
            "prompt_sha": None, "prompt_shas": None, "context_sha": None,
            "v1_planned": None, "v1_category": r.get("complexity"), "v1_score": r.get("complexity_score"),
            "forced_planned": r.get("planned"), "tier_insensitive": bool(r.get("image")),
            "verifier": None,
        })
    return out
