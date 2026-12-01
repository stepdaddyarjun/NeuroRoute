"""Outer lifecycle with LangGraph:  analyze -> plan -> execute -> evaluate -> (escalate -> execute) | finalize.

LangGraph only drives this outer loop. The plan itself is run by the plain-Python Executor.

Components (P3): retrieve = BM25 over data/docs (index built once at startup), calculator = safe ast
evaluator, vision = VISION_LLM (the only node that sees images). verify arrives in P4.

P2 status:
- evaluate is a PLACEHOLDER that accepts every answer (heuristic confidence arrives in P4).
- the escalate edge is wired but switched off by config (settings.yaml: escalation.enabled=false).
  Even when switched on, the escalate node is a stub until P4 (it records why and finalizes).
"""
from __future__ import annotations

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
from neuroroute.core.schemas import (BudgetAllocation, ComplexityEstimate, Condition, EscalationRecord, ExecutionPlan,
                                     InputAnalysis, LLMTask, Mode, NodeStatus, NodeType, PlanComplexity, PlanNode,
                                     RouteRequest, RoutingDecision, StoppingCondition, TerminationReason, Trace)
from neuroroute.execution.executor import AdapterFactory, ExecutionResult, Executor
from neuroroute.observability.tracing import TraceLogger
from neuroroute.planning.budget import BudgetManager
from neuroroute.planning.planner import Planner
from neuroroute.planning.registry import spec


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
    evaluation: dict[str, Any]
    escalation_count: int
    escalations: list[EscalationRecord]
    trace: Trace


class NeuroRouter:
    def __init__(self, settings: Settings, *, prices: PriceTable | None = None,
                 trace_logger: TraceLogger | None = None, adapter_factory: AdapterFactory = create_adapter,
                 probe: RetrievalProbe | None = None, retriever: Retriever | None = None) -> None:
        self.settings = settings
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
        ev = state.get("evaluation", {})
        if ev.get("accepted"):
            return "finalize"
        if not self.settings.app.escalation.enabled:
            return "finalize"
        if state["executions"][-1].stopped_reason:            # budget already gone
            return "finalize"
        if state.get("escalation_count", 0) >= state["initial_plan"].budget.max_escalations:
            return "finalize"
        return "escalate"

    @staticmethod
    def after_escalate(state: RouteState) -> str:
        """P4 sets an amended plan to run; without one (P2 stub) we finalize."""
        return "execute" if state.get("amended_plan") is not None else "finalize"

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
                                 budget_preset=req.budget_preset, confidence_threshold=req.confidence_threshold)
        self._preflight(plan)
        return {"plan": plan, "initial_plan": plan, "amended_plan": None,
                "budget": BudgetManager(plan.budget, self.prices), "executions": [],
                "escalation_count": 0, "escalations": []}

    def _execute(self, state: RouteState) -> dict:
        result = self.executor.run(state["plan"], state["analysis"], state["budget"])
        return {"executions": [*state.get("executions", []), result]}

    def _evaluate(self, state: RouteState) -> dict:
        last = state["executions"][-1]
        if last.stopped_reason:
            return {"evaluation": {"placeholder": True, "accepted": False, "reason": last.stopped_reason}}
        if last.answer is None:
            return {"evaluation": {"placeholder": True, "accepted": False, "reason": "no node produced an answer"}}
        return {"evaluation": {"placeholder": True, "accepted": True,
                               "reason": "P2 placeholder: every answer is accepted; heuristic confidence arrives in P4"}}

    def _escalate(self, state: RouteState) -> dict:
        record = EscalationRecord(failed_signals=[state["evaluation"].get("reason", "unknown")], action="none",
                                  affordable=False, reason="escalation controller arrives in P4")
        return {"escalations": [*state.get("escalations", []), record]}

    def _finalize(self, state: RouteState) -> dict:
        mode = state.get("mode", Mode.adaptive)
        execs = state.get("executions", [])
        last = execs[-1] if execs else None
        budget = state["budget"]
        snap = budget.snapshot()
        accepted = state.get("evaluation", {}).get("accepted", False)

        if last and last.stopped_reason:
            reason = (TerminationReason.deadline_exceeded if "latency" in last.stopped_reason
                      else TerminationReason.budget_exhausted)
        elif last is None or last.answer is None:
            reason = TerminationReason.unrecoverable_error
        elif mode != Mode.adaptive:
            reason = TerminationReason.baseline_complete
        else:
            reason = TerminationReason.accepted_placeholder

        node_results = [r for e in execs for r in e.node_results]
        error = None
        if last is None or last.answer is None:
            errors = [f"{r.node_id} {r.type.value}: {r.error or r.reason}" for r in node_results
                      if r.status in (NodeStatus.failed, NodeStatus.not_implemented)]
            error = "no answer produced" + (" - " + "; ".join(errors) if errors else "")

        models: list[str] = []
        for e in execs:
            models += [m for m in e.models_invoked if m not in models]

        req = state["request"]
        trace = Trace(
            request_id=state["initial_plan"].request_id,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            mode=mode, mock=self.settings.mock, input_text=state["analysis"].text, has_image=state["analysis"].has_image,
            overrides=state["initial_plan"].overrides,
            complexity=state["estimate"] if mode == Mode.adaptive else None,
            initial_plan=state["initial_plan"], amended_plan=state.get("amended_plan"),
            nodes_selected=[n.id for n in state["initial_plan"].nodes],
            nodes_executed=[r.node_id for r in node_results if r.status == NodeStatus.executed],
            node_results=node_results, models_invoked=models,
            input_tokens=snap.input_tokens_used, output_tokens=snap.output_tokens_used,
            total_latency_ms=round((time.perf_counter() - state["started"]) * 1000, 1),
            estimated_cost_usd=snap.estimated_cost_usd, billed_cost_usd=snap.billed_cost_usd,
            confidence=None, confidence_signals={"evaluation": state.get("evaluation", {})},
            escalation_count=state.get("escalation_count", 0), escalations=state.get("escalations", []),
            final_answer=last.answer if last else None,
            low_confidence=bool(last and last.answer is not None and not accepted and mode == Mode.adaptive),
            termination_reason=reason, budget=snap, error=error,
        )
        self.tracer.write(trace)
        return {"trace": trace}

    # ------------------------------------------------------------ public API
    def route(self, req: RouteRequest) -> Trace:
        state = self.graph.invoke({"request": req, "mode": Mode.adaptive, "started": time.perf_counter()})
        return state["trace"]

    def baseline_plan(self, mode: Mode, analysis: InputAnalysis, est: ComplexityEstimate, req: RouteRequest) -> ExecutionPlan:
        """Fixed pipeline: always retrieve top-k -> STRONG_LLM (VISION_LLM for images); no tool/verifier/escalation.
        baseline_small is the same with SMALL_LLM."""
        cfg = self.settings.app
        preset = req.budget_preset or self.settings.default_budget_preset
        if preset not in cfg.budgets:
            raise ConfigError(f"unknown budget preset {preset!r}; use one of {sorted(cfg.budgets)}")
        if analysis.has_image:
            answer_type = NodeType.vision
        else:
            answer_type = NodeType.llm_strong if mode == Mode.baseline_strong else NodeType.llm_small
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
            confidence_threshold=cfg.planner.confidence_threshold["default"],
            overrides={"budget_preset": req.budget_preset} if req.budget_preset else {},
            stopping_conditions=[StoppingCondition.budget_exhausted, StoppingCondition.unrecoverable_error],
        )

    def baseline(self, req: RouteRequest, mode: Mode) -> Trace:
        if mode == Mode.adaptive:
            raise ValueError("baseline mode must be baseline_strong or baseline_small")
        state: RouteState = {"request": req, "mode": mode, "started": time.perf_counter()}
        state.update(self._analyze(state))
        plan = self.baseline_plan(mode, state["analysis"], state["estimate"], req)
        self._preflight(plan)
        state.update({"plan": plan, "initial_plan": plan, "amended_plan": None,
                      "budget": BudgetManager(plan.budget, self.prices), "executions": [],
                      "escalation_count": 0, "escalations": []})
        state.update(self._execute(state))
        state["evaluation"] = {"placeholder": True, "accepted": state["executions"][-1].answer is not None,
                               "reason": "baselines have no confidence check"}
        state.update(self._finalize(state))
        return state["trace"]
