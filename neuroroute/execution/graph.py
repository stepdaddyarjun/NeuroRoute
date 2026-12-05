"""Outer lifecycle with LangGraph:  analyze -> plan -> execute -> evaluate -> (escalate -> execute) | finalize.

LangGraph only drives this outer loop. The plan itself is run by the plain-Python Executor.

Components: retrieve = BM25 over data/docs (index built once at startup), calculator = safe ast
evaluator, vision = VISION_LLM (the only node that sees images), verify = VERIFIER_LLM.

P4:
- evaluate = heuristic confidence (evaluation/confidence.py), NOT a calibrated probability.
- the conditional edge after evaluate is the escalation decision: accepted -> finalize; otherwise the
  escalation controller (evaluation/escalation.py) builds ONE amended plan if a fix exists and the budget
  can pay for it. Hard cap: 1 escalation (plus a loop guard and a LangGraph recursion limit).
- finalize picks the best answer (highest confidence) and the termination reason. If no answer exists,
  the final answer is an abstain message (never invented content).

P10 routing memory: when memory is on for a request (settings memory.enabled, or the request's use_memory),
the plan step READS it (similar past requests may move the starting tier) and finalize WRITES one record AFTER
the trace is written. With memory off, it is neither read nor written. Baselines never touch it.
"""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from neuroroute.adapters.factory import create_adapter
from neuroroute.analysis.analyzer import analyze
from neuroroute.analysis.estimator import RetrievalProbe, estimate
from neuroroute.components.calculator import make_component as make_calculator
from neuroroute.components.retrieval import Retriever
from neuroroute.core.config import ConfigError, Settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import (CONFIDENCE_LABEL, AttemptRecord, BudgetAllocation, ComplexityEstimate, ConfidenceReport,
                                     Condition, EscalationRecord, ExecutionPlan, InputAnalysis, LLMTask, Mode,
                                     NodeStatus, NodeType, PlanComplexity, PlanNode, RouteRequest, RoutingDecision,
                                     StoppingCondition, TerminationReason, Trace)
from neuroroute.evaluation.confidence import ConfidenceEvaluator
from neuroroute.evaluation.escalation import HARD_MAX_ESCALATIONS, EscalationController
from neuroroute.execution.executor import AdapterFactory, ExecutionResult, Executor
from neuroroute.learning.memory import RoutingMemory
from neuroroute.observability.tracing import TraceLogger
from neuroroute.planning.budget import BudgetManager
from neuroroute.planning.planner import Planner
from neuroroute.planning.registry import spec


ABSTAIN_MESSAGE = ("NeuroRoute could not produce an answer for this request ({reason}). "
                   "No answer is better than an invented one - {hint}.")
ABSTAIN_HINTS = {   # what the user can do about it, by termination reason
    "budget_exhausted": "please raise the budget",
    "deadline_exceeded": "please raise the latency deadline",
    "unrecoverable_error": "every model call failed (see the error field); please try again later",
}
ABSTAIN_HINT_DEFAULT = "please try again or raise the budget"
log = logging.getLogger(__name__)
RECURSION_LIMIT = 25      # LangGraph safety net on top of the 1-escalation cap
# Fixed pipelines: always retrieve -> this answer node (VISION_LLM for images).
BASELINE_NODE = {Mode.baseline_strong: NodeType.llm_strong, Mode.baseline_medium: NodeType.llm_medium,
                 Mode.baseline_small: NodeType.llm_small}


class RouteState(TypedDict, total=False):
    request: RouteRequest
    mode: Mode
    started: float
    analysis: InputAnalysis
    estimate: ComplexityEstimate
    initial_plan: ExecutionPlan
    plan: ExecutionPlan                 # the plan to execute next (initial or amended)
    amended_plan: ExecutionPlan | None
    budget: BudgetManager
    executions: list[ExecutionResult]
    evaluation: dict[str, Any]                 # baselines only (no confidence loop)
    evaluations: list[ConfidenceReport]        # one per execution (original, amended)
    escalation_count: int
    escalations: list[EscalationRecord]
    stop: TerminationReason | None             # set by the escalate node when it refuses to escalate
    memory: RoutingMemory | None               # P10: None = memory off for this request (no read, no write)
    trace: Trace


class NeuroRouter:
    def __init__(self, settings: Settings, *, prices: PriceTable | None = None,
                 trace_logger: TraceLogger | None = None, adapter_factory: AdapterFactory = create_adapter,
                 probe: RetrievalProbe | None = None, retriever: Retriever | None = None,
                 memory: RoutingMemory | None = None) -> None:
        self.settings = settings
        # P10: data/memory/mock.jsonl or real.jsonl (by settings.mock). Opened lazily; nothing is read here.
        self.memory = memory or RoutingMemory.for_settings(settings)
        self.prices = prices or PriceTable.load(settings.pricing_path)
        self.tracer = trace_logger or TraceLogger()
        # The BM25 index is built ONCE here (at app startup) and reused for every request.
        self.retriever = retriever or Retriever.from_dir(settings.app.retrieval)
        self.probe = probe or self.retriever          # real BM25 probe for the estimator
        self.planner = Planner(settings, self.prices)
        components = {
            NodeType.retrieve: self.retriever.component,
            NodeType.calculator: make_calculator(settings.app.calculator),
        }
        self.executor = Executor(settings, self.prices, adapter_factory, components)
        self.evaluator = ConfidenceEvaluator(settings.app.confidence)
        self.escalator = EscalationController(settings, self.planner)
        self.graph = self._build_graph()

    # ------------------------------------------------------------ graph wiring
    def _build_graph(self):
        g = StateGraph(RouteState)
        g.add_node("analyze", self._analyze)
        g.add_node("plan", self._plan)
        g.add_node("execute", self._execute)
        g.add_node("evaluate", self._evaluate)
        g.add_node("escalate", self._escalate)
        g.add_node("finalize", self._finalize)
        g.add_edge(START, "analyze")
        g.add_edge("analyze", "plan")
        g.add_edge("plan", "execute")
        g.add_edge("execute", "evaluate")
        g.add_conditional_edges("evaluate", self.after_evaluate, {"escalate": "escalate", "finalize": "finalize"})
        g.add_conditional_edges("escalate", self.after_escalate, {"execute": "execute", "finalize": "finalize"})
        g.add_edge("finalize", END)
        return g.compile()

    def after_evaluate(self, state: RouteState) -> str:
        """The escalation edge: escalate only when the answer was not accepted AND escalation is still possible.
        Budget is NOT checked here - the escalate node prices the amended plan and refuses if it can't pay."""
        report = state["evaluations"][-1]
        if report.accepted:
            return "finalize"
        if not self.settings.app.escalation.enabled:
            return "finalize"
        if state["executions"][-1].stopped_reason:            # budget/deadline ran out mid-plan
            return "finalize"
        cap = min(HARD_MAX_ESCALATIONS, state["initial_plan"].budget.max_escalations)
        if state.get("escalation_count", 0) >= cap:
            return "finalize"
        return "escalate"

    @staticmethod
    def after_escalate(state: RouteState) -> str:
        """Run the amended plan once; otherwise finalize. Loop guard: never more executions than 1 + cap."""
        if state.get("stop") is not None:
            return "finalize"
        if len(state.get("executions", [])) > HARD_MAX_ESCALATIONS:
            return "finalize"
        return "execute"

    # ------------------------------------------------------------ nodes
    def _analyze(self, state: RouteState) -> dict:
        req = state["request"]
        a = analyze(req.text, req.image_b64, settings=self.settings.app.analyzer)
        return {"analysis": a, "estimate": estimate(a, self.settings.app.estimator, self.probe)}

    def _preflight(self, plan: ExecutionPlan) -> None:
        """With mock off, fail early and clearly if a model the plan needs has no key/model configured."""
        if self.settings.mock:
            return
        problems: list[str] = []
        for node in plan.nodes:
            role = spec(node.type).role
            if role is not None:
                problems += [p for p in self.settings.role_problems(role) if p not in problems]
        if problems:
            raise ConfigError("; ".join(problems))

    def _plan(self, state: RouteState) -> dict:
        req = state["request"]
        plan = self.planner.plan(state["analysis"], state["estimate"], request_id=req.request_id,
                                 budget_preset=req.budget_preset, confidence_threshold=req.confidence_threshold,
                                 memory=state.get("memory"), use_memory_override=req.use_memory)
        self._preflight(plan)
        return {"plan": plan, "initial_plan": plan, "amended_plan": None,
                "budget": BudgetManager(plan.budget, self.prices), "executions": [], "evaluations": [],
                "escalation_count": 0, "escalations": [], "stop": None}

    def _execute(self, state: RouteState) -> dict:
        result = self.executor.run(state["plan"], state["analysis"], state["budget"])
        return {"executions": [*state.get("executions", []), result]}

    def _evaluate(self, state: RouteState) -> dict:
        report = self.evaluator.evaluate(state["plan"], state["executions"][-1], state["analysis"].text)
        return {"evaluations": [*state.get("evaluations", []), report]}

    def _escalate(self, state: RouteState) -> dict:
        decision = self.escalator.decide(state["plan"], state["executions"][-1], state["evaluations"][-1],
                                         state["budget"], state.get("escalation_count", 0))
        update: dict[str, Any] = {"escalations": [*state.get("escalations", []), decision.record]}
        if decision.amended_plan is None:
            update["stop"] = decision.termination
            return update
        state["budget"].record_escalation()
        update.update({"plan": decision.amended_plan, "amended_plan": decision.amended_plan,
                       "escalation_count": state.get("escalation_count", 0) + 1})
        return update

    @staticmethod
    def _best(execs: list[ExecutionResult], reports: list[ConfidenceReport]) -> int | None:
        """Index of the execution whose answer we return: accepted first, then highest confidence, then latest."""
        scored = [(i, r) for i, (e, r) in enumerate(zip(execs, reports)) if e.answer is not None]
        if not scored:
            return None
        return max(scored, key=lambda ir: (ir[1].accepted, ir[1].score or 0.0, ir[0]))[0]

    @staticmethod
    def _termination(state: RouteState, best: int | None) -> TerminationReason:
        execs = state["executions"]
        reports = state.get("evaluations", [])
        if best is not None and reports and reports[best].accepted:
            return TerminationReason.confidence_met
        if execs and execs[-1].stopped_reason:
            return (TerminationReason.deadline_exceeded if "latency" in execs[-1].stopped_reason
                    else TerminationReason.budget_exhausted)
        if state.get("stop") is not None:
            return state["stop"]
        if best is None:        # no attempt produced any answer (e.g. every call timed out): say so, even
            return TerminationReason.unrecoverable_error   # after an escalation (P7 bug: was "max escalations")
        if state.get("escalation_count", 0) >= 1:
            return TerminationReason.max_escalations_reached
        return TerminationReason.no_fix_available          # escalation switched off in settings

    def _finalize(self, state: RouteState) -> dict:
        mode = state.get("mode", Mode.adaptive)
        execs = state.get("executions", [])
        snap = state["budget"].snapshot()
        reports = state.get("evaluations", [])
        adaptive = mode == Mode.adaptive

        if adaptive:
            best = self._best(execs, reports)
            reason = self._termination(state, best)
            chosen = execs[best] if best is not None else None
            report = reports[best] if best is not None else (reports[-1] if reports else None)
            accepted = bool(report and report.accepted)
        else:
            chosen = execs[-1] if execs else None
            report = None
            accepted = bool(chosen and chosen.answer is not None)
            if chosen and chosen.stopped_reason:
                reason = (TerminationReason.deadline_exceeded if "latency" in chosen.stopped_reason
                          else TerminationReason.budget_exhausted)
            elif chosen is None or chosen.answer is None:
                reason = TerminationReason.unrecoverable_error
            else:
                reason = TerminationReason.baseline_complete

        node_results = [r for e in execs for r in e.node_results]
        error = None
        answer = chosen.answer if chosen else None
        abstained = False
        if answer is None:
            errors = [f"{r.node_id} {r.type.value}: {r.error or r.reason}" for r in node_results
                      if r.status in (NodeStatus.failed, NodeStatus.not_implemented)
                      or (r.status == NodeStatus.skipped and "budget" in r.reason)]
            error = "no answer produced" + (" - " + "; ".join(errors) if errors else "")
            if adaptive:
                abstained = True
                answer = ABSTAIN_MESSAGE.format(reason=reason.value.replace("_", " "),
                                                hint=ABSTAIN_HINTS.get(reason.value, ABSTAIN_HINT_DEFAULT))

        models: list[str] = []
        labels: list[str] = []
        for e in execs:
            models += [m for m in e.models_invoked if m not in models]
            labels += [m for m in e.roles_invoked if m not in labels]
        reported = [r.reasoning_tokens for r in node_results if r.reasoning_tokens is not None]

        if adaptive:
            signals: dict[str, Any] = {
                "label": CONFIDENCE_LABEL,
                "evaluation": report.model_dump(mode="json") if report else None,
                "evaluations": [r.model_dump(mode="json") for r in reports]}
        else:
            signals = {"evaluation": state.get("evaluation", {})}

        attempts = []
        for i, e in enumerate(execs):
            rep = reports[i] if adaptive and i < len(reports) else None
            verify = [d for nid, d in e.node_data.items()
                      if any(r.node_id == nid and r.type == NodeType.verify and r.status == NodeStatus.executed
                             for r in e.node_results)]
            attempts.append(AttemptRecord(
                plan_id=e.plan_id, answer=e.answer, confidence=rep.score if rep else None,
                accepted=rep.accepted if rep else None,
                verifier_verdict=verify[-1].get("verdict") if verify else None, verifier_ran=bool(verify)))

        executed: list[str] = []
        for i, e in enumerate(execs):
            prefix = "" if i == 0 else f"{e.plan_id}:"     # amended-plan nodes are prefixed with their plan id
            executed += [prefix + r.node_id for r in e.node_results if r.status == NodeStatus.executed]

        trace = Trace(
            request_id=state["initial_plan"].request_id,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            mode=mode, mock=self.settings.mock, input_text=state["analysis"].text, has_image=state["analysis"].has_image,
            overrides=state["initial_plan"].overrides,
            complexity=state["estimate"] if adaptive else None,
            initial_plan=state["initial_plan"], amended_plan=state.get("amended_plan"),
            nodes_selected=[n.id for n in state["initial_plan"].nodes],
            nodes_executed=executed, node_results=node_results, models_invoked=models, roles_invoked=labels,
            input_tokens=snap.input_tokens_used, output_tokens=snap.output_tokens_used,
            reasoning_tokens=sum(reported) if reported else None,
            total_latency_ms=round((time.perf_counter() - state["started"]) * 1000, 1),
            estimated_cost_usd=snap.estimated_cost_usd, billed_cost_usd=snap.billed_cost_usd,
            confidence=report.score if report else None, confidence_signals=signals,
            escalation_count=state.get("escalation_count", 0), escalations=state.get("escalations", []),
            attempts=attempts, final_answer=answer, final_answer_plan_id=chosen.plan_id if chosen and not abstained else None,
            abstained=abstained, low_confidence=adaptive and not accepted,
            termination_reason=reason, budget=snap, error=error,
        )
        self.tracer.write(trace)
        memory = state.get("memory")
        if adaptive and memory is not None:       # P10: after the trace is written; failed requests are skipped
            try:
                memory.remember(trace)
            except OSError as exc:                # the answer is already final; a disk problem must not lose it
                log.warning("routing memory: could not write %s: %s", memory.path, exc)
        return {"trace": trace}

    # ------------------------------------------------------------ public API
    def memory_for(self, req: RouteRequest, memory: RoutingMemory | None = None) -> RoutingMemory | None:
        """The memory store this request uses, or None when memory is off for it."""
        use = req.use_memory if req.use_memory is not None else self.settings.app.memory.enabled
        return (memory or self.memory) if use else None

    def route(self, req: RouteRequest, *, memory: RoutingMemory | None = None) -> Trace:
        """Adaptive routing. `memory` replaces the default store (the benchmark's per-run file)."""
        state = self.graph.invoke({"request": req, "mode": Mode.adaptive, "started": time.perf_counter(),
                                   "memory": self.memory_for(req, memory)},
                                  config={"recursion_limit": RECURSION_LIMIT})
        return state["trace"]

    def baseline_plan(self, mode: Mode, analysis: InputAnalysis, est: ComplexityEstimate, req: RouteRequest) -> ExecutionPlan:
        """Fixed pipeline: always retrieve top-k -> STRONG_LLM (VISION_LLM for images); no tool/verifier/escalation.
        baseline_medium / baseline_small are the same with MEDIUM_LLM / SMALL_LLM."""
        cfg = self.settings.app
        preset = req.budget_preset or self.settings.default_budget_preset
        if preset not in cfg.budgets:
            raise ConfigError(f"unknown budget preset {preset!r}; use one of {sorted(cfg.budgets)}")
        if analysis.has_image:
            answer_type = NodeType.vision
        else:
            answer_type = BASELINE_NODE[mode]
        nodes = [
            PlanNode(id="n1", type=NodeType.retrieve, params={"top_k": cfg.planner.retrieval_top_k["default"]}),
            PlanNode(id="n2", type=answer_type, depends_on=["n1"], condition=Condition.always,
                     params={"task": LLMTask.answer, "use_context_from": "n1"}),
        ]
        return ExecutionPlan(
            plan_id=f"pl_{uuid.uuid4().hex[:8]}", request_id=req.request_id or f"req_{uuid.uuid4().hex[:10]}",
            mode=mode, complexity=PlanComplexity(score=est.score, category=est.category, task_type=est.task_type),
            routing_decisions=[RoutingDecision(
                decision="mode", choice=mode.value,
                reason=f"fixed pipeline: always retrieve top-k -> {answer_type.value}; no tool, verifier or escalation")],
            nodes=nodes, answer_node="n2",
            budget=BudgetAllocation(preset=preset, **cfg.budgets[preset].model_dump()),
            estimate=self.planner.estimate_nodes(nodes), verification_required=False,
            confidence_threshold=cfg.confidence.threshold_for("default"),
            overrides={"budget_preset": req.budget_preset} if req.budget_preset else {},
            stopping_conditions=[StoppingCondition.budget_exhausted, StoppingCondition.unrecoverable_error],
        )

    def baseline(self, req: RouteRequest, mode: Mode) -> Trace:
        if mode in (Mode.adaptive, Mode.adaptive_memory):
            raise ValueError("baseline mode must be one of " + ", ".join(m.value for m in BASELINE_NODE))
        state: RouteState = {"request": req, "mode": mode, "started": time.perf_counter()}
        state.update(self._analyze(state))
        plan = self.baseline_plan(mode, state["analysis"], state["estimate"], req)
        self._preflight(plan)
        state.update({"plan": plan, "initial_plan": plan, "amended_plan": None,
                      "budget": BudgetManager(plan.budget, self.prices), "executions": [],
                      "escalation_count": 0, "escalations": []})
        state.update(self._execute(state))
        state["evaluation"] = {"accepted": state["executions"][-1].answer is not None,
                               "reason": "fixed pipeline: no confidence check, no escalation"}
        state.update(self._finalize(state))
        return state["trace"]
