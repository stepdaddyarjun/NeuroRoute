"""DAG executor: runs one ExecutionPlan, node by node, in topological order.

Rules (simple words):
- Nodes run in dependency order (topological sort). Every node gets a NodeResult, even if skipped.
- A node whose condition is false is SKIPPED (e.g. the fallback branch when the main branch can run).
- A node that needs an input which did not execute (e.g. the calculator without an expression) is SKIPPED.
- Before every model call the budget is checked. If the call can't be afforded, execution STOPS and
  every remaining node is recorded as skipped ("budget exhausted").
- Each node runs inside try/except. A failure is recorded as FAILED with the error. We never replace
  a failed call with invented text.
- vision is a model node: the ONLY node that ever receives the image (decision 8).
- retrieve / calculator are components plugged in by the router (P3); without one they return
  "not_implemented".
- verify (P4) calls VERIFIER_LLM with the question, the answer and the evidence (retrieved context or the
  calculator result) and parses {"verdict", "issues"} strictly. Invalid JSON = verdict missing, never a pass.
- transcribe (Session 2) ran in the analyze step, before planning. Here its recorded result is only re-emitted as
  node n0 (no second call, no second charge). A plan with a transcribe node for a request without audio is refused.
"""
from __future__ import annotations

from collections.abc import Callable

from pydantic import BaseModel, ConfigDict, Field

from neuroroute.adapters.base import ModelAdapter, RetryGuard, build_messages
from neuroroute.adapters.factory import create_adapter
from neuroroute.core.config import Settings, model_label
from neuroroute.core.errors import ErrorType
from neuroroute.core.events import NULL_EMITTER, EventEmitter, EventType, node_payload
from neuroroute.core.pricing import PriceTable
from neuroroute.core.redact import redact
from neuroroute.core.schemas import (EMPTY_ANSWER_ERROR, LLM_NODE_TYPES, RETRIED_EMPTY_AFTER_REASONING, CallStatus,
                                     Condition, ExecutionPlan, InputAnalysis, LLMCallResult, LLMTask,
                                     ModelRole, NodeResult, NodeStatus, NodeType, PlanEstimate, PlanNode)
from neuroroute.evaluation.verifier import parse_verdict, verifier_messages
from neuroroute.execution import prompts
from neuroroute.planning.budget import BudgetManager
from neuroroute.planning.registry import estimate_call, spec

AdapterFactory = Callable[[ModelRole, Settings], ModelAdapter]

STUB_PHASE = {
    NodeType.retrieve: "P3 (not configured)", NodeType.calculator: "P3 (not configured)",
}

# Nodes that call a model. Only `vision` may carry an image.
MODEL_NODE_TYPES = LLM_NODE_TYPES | {NodeType.vision, NodeType.verify}


class NodeOutput(BaseModel):
    """What a node hands to the nodes after it."""
    model_config = ConfigDict(extra="forbid")
    status: NodeStatus
    text: str | None = None
    data: dict = Field(default_factory=dict)   # e.g. retrieval: {"relevant": bool, "context": str}


class ExecutionResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    plan_id: str
    node_results: list[NodeResult]
    answer: str | None
    answer_node: str | None
    models_invoked: list[str]
    roles_invoked: list[str] = Field(default_factory=list)   # model + effort labels (display)
    stopped_reason: str | None = None   # set when execution stopped early (budget / deadline)
    # data of every executed node (retrieval scores, calculator result, verdict, ...) for the confidence check.
    # The retrieved context text itself is left out (it is large and already summarised in node_results).
    node_data: dict[str, dict] = Field(default_factory=dict)

    @property
    def executed(self) -> list[str]:
        return [r.node_id for r in self.node_results if r.status == NodeStatus.executed]


def _summary(text: str | None, limit: int = 200) -> str:
    if not text:
        return ""
    text = " ".join(text.split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


# A non-LLM component: (node, analysis, outputs so far) -> NodeOutput. P3/P4 plug real ones in here.
Component = Callable[[PlanNode, InputAnalysis, dict[str, "NodeOutput"]], "NodeOutput"]


class BudgetGuard:
    """Asked by an adapter right BEFORE it sends an extra request (never after):

    - guard(first, max_tokens): the empty-answer retry. The first request is not charged yet, so: can the budget pay
      for the first request (what it really used) PLUS one more with the same prompt and up to max_tokens of output?
    - guard.fallback(first, backup_model, input_tokens, max_tokens) (Session 3): the main provider failed (busy /
      down); can the budget pay for what the failed side used PLUS one request to the backup model, priced at the
      BACKUP's reference price? input_tokens is an estimate when the failed side reported none.

    None = yes; otherwise the reasons (the extra request is then NOT sent)."""

    def __init__(self, budget: BudgetManager) -> None:
        self.budget = budget

    def __call__(self, first: LLMCallResult, max_tokens: int) -> str | None:
        prices = self.budget.prices
        spent = prices.reference_cost(first.model, first.input_tokens, first.output_tokens)[0]
        retry = prices.reference_cost(first.model, first.input_tokens, max_tokens)[0]
        afford = self.budget.can_afford(PlanEstimate(
            model_calls=first.requests + 1, input_tokens=2 * first.input_tokens,
            output_tokens=first.output_tokens + max_tokens, cost_usd=spent + retry))
        return None if afford.ok else "; ".join(afford.reasons)

    def fallback(self, first: LLMCallResult, backup_model: str, input_tokens: int, max_tokens: int) -> str | None:
        prices = self.budget.prices
        spent = prices.reference_cost(first.model, first.input_tokens, first.output_tokens)[0]
        backup = prices.reference_cost(backup_model, input_tokens, max_tokens)[0]
        afford = self.budget.can_afford(PlanEstimate(
            model_calls=first.requests + 1, input_tokens=first.input_tokens + input_tokens,
            output_tokens=first.output_tokens + max_tokens, cost_usd=spent + backup))
        return None if afford.ok else "; ".join(afford.reasons)


class _EmittingList(list):
    """The executor's node-result list: every appended result is also sent as an event (skipped -> node_skipped,
    anything else -> node_finished). With the null emitter it is a plain list."""

    def __init__(self, emit: EventEmitter, plan_id: str) -> None:
        super().__init__()
        self.emit, self.plan_id = emit, plan_id

    def append(self, result: NodeResult) -> None:  # type: ignore[override]
        super().append(result)
        kind = EventType.node_skipped if result.status == NodeStatus.skipped else EventType.node_finished
        self.emit(kind, {"plan_id": self.plan_id, **node_payload(result)})


class Executor:
    def __init__(self, settings: Settings, prices: PriceTable,
                 adapter_factory: AdapterFactory = create_adapter,
                 components: dict[NodeType, Component] | None = None) -> None:
        self.settings = settings
        self.prices = prices
        self.adapter_factory = adapter_factory
        self.components = dict(components or {})

    # ------------------------------------------------------------ conditions / inputs
    @staticmethod
    def _nearest(plan: ExecutionPlan, node: PlanNode, node_type: NodeType) -> str | None:
        """Closest ancestor of the given type (breadth-first over dependencies)."""
        seen: set[str] = set()
        frontier = list(node.depends_on)
        while frontier:
            nxt: list[str] = []
            for nid in frontier:
                if nid in seen:
                    continue
                seen.add(nid)
                if plan.node(nid).type == node_type:
                    return nid
                nxt.extend(plan.node(nid).depends_on)
            frontier = nxt
        return None

    def _condition(self, plan: ExecutionPlan, node: PlanNode, outputs: dict[str, NodeOutput]) -> tuple[bool, str]:
        c = node.condition
        if c == Condition.always:
            return True, "always"
        if c in (Condition.if_retrieval_relevant, Condition.if_retrieval_not_relevant):
            rid = self._nearest(plan, node, NodeType.retrieve)
            out = outputs.get(rid) if rid else None
            relevant = bool(out and out.status == NodeStatus.executed and out.data.get("relevant"))
            why = f"retrieve {rid}: {out.status.value if out else 'missing'}, relevant={relevant}"
            return (relevant if c == Condition.if_retrieval_relevant else not relevant), why
        if c in (Condition.if_tool_succeeded, Condition.if_tool_failed):
            cid = self._nearest(plan, node, NodeType.calculator)
            out = outputs.get(cid) if cid else None
            ok = bool(out and out.status == NodeStatus.executed)
            why = f"calculator {cid}: {out.status.value if out else 'missing'}"
            return (ok if c == Condition.if_tool_succeeded else not ok), why
        return False, f"unknown condition {c}"   # unreachable: Condition is an enum

    @staticmethod
    def _missing_inputs(node: PlanNode, outputs: dict[str, NodeOutput]) -> str | None:
        """Inputs a node cannot run without. Retrieval context is optional (the answer goes without it)."""
        def ok(nid: str | None) -> bool:
            return nid is not None and outputs.get(nid) is not None and outputs[nid].status == NodeStatus.executed

        if node.type == NodeType.calculator and node.params.get("expression") is None \
                and not ok(node.params.get("expression_from")):
            return f"expression source {node.params.get('expression_from')} did not execute"
        if node.params.get("task") == LLMTask.phrase_tool_result and not ok(node.params.get("tool_result_from")):
            return f"tool result {node.params.get('tool_result_from')} not available"
        if node.type == NodeType.verify and not any(ok(d) and outputs[d].text for d in node.depends_on):
            return "no answer to verify (no answer node executed)"
        return None

    # ------------------------------------------------------------ model nodes
    def _verify_inputs(self, plan: ExecutionPlan, node: PlanNode,
                       outputs: dict[str, NodeOutput]) -> tuple[str, str, str]:
        """(answer node id, answer text, evidence) for a verify node."""
        answer_id = next(d for d in node.depends_on
                         if outputs.get(d) and outputs[d].status == NodeStatus.executed and outputs[d].text)
        evidence: list[str] = []
        ctx = outputs.get(node.params.get("evidence_from") or "")
        if ctx and ctx.status == NodeStatus.executed and ctx.data.get("relevant") and ctx.data.get("context"):
            evidence.append(ctx.data["context"])
        calc_id = self._nearest(plan, plan.node(answer_id), NodeType.calculator)
        calc = outputs.get(calc_id) if calc_id else None
        if calc and calc.status == NodeStatus.executed and calc.data.get("result") is not None:
            evidence.append(f"Calculator (exact arithmetic): {calc.data.get('expression')} = {calc.data['result']}")
        return answer_id, outputs[answer_id].text or "", "\n\n".join(evidence)

    def _messages(self, node: PlanNode, analysis: InputAnalysis, outputs: dict[str, NodeOutput]) -> list[dict]:
        task = node.params.get("task", LLMTask.answer)
        if task == LLMTask.extract_expression:
            system = prompts.EXTRACT_EXPRESSION_SYSTEM
            ctx = outputs.get(node.params.get("use_context_from") or "")
            if ctx and ctx.status == NodeStatus.executed and ctx.data.get("relevant") and ctx.data.get("context"):
                system += prompts.EXTRACT_CONTEXT_SUFFIX.format(context=ctx.data["context"])
            return build_messages(analysis.text, system=system)
        if task == LLMTask.phrase_tool_result:
            result = outputs[node.params["tool_result_from"]].text
            return build_messages(analysis.text, system=prompts.PHRASE_TOOL_RESULT_SYSTEM.format(result=result))
        if task == LLMTask.answer_general:
            # P9 pathway repair: the retrieved documents were about another topic -> no context at all
            return build_messages(analysis.text or "(the user sent only an image)",
                                  system=prompts.GENERAL_KNOWLEDGE_SYSTEM)
        ctx_id = node.params.get("use_context_from")
        ctx = outputs.get(ctx_id) if ctx_id else None
        if ctx and ctx.status == NodeStatus.executed and ctx.data.get("relevant") and ctx.data.get("context"):
            system = prompts.ANSWER_WITH_CONTEXT_SYSTEM.format(context=ctx.data["context"])
        else:
            system = prompts.ANSWER_SYSTEM
        if node.type == NodeType.vision:
            if not analysis.image_data_url:
                raise ValueError("vision node has no image to look at")
            return build_messages(analysis.text or "Describe this image.", system=system,
                                  image_data_url=analysis.image_data_url)
        # Text-only nodes: the image is NEVER attached (guard_image in the adapter is a second safety net).
        return build_messages(analysis.text or "(the user sent only an image)", system=system)

    @staticmethod
    def _retry_guard(budget: BudgetManager) -> RetryGuard:
        """Budget check for the adapter's empty-answer retry AND (Session 3) for a provider fallback."""
        return BudgetGuard(budget)

    def _run_model(self, node: PlanNode, analysis: InputAnalysis, outputs: dict[str, NodeOutput],
                   budget: BudgetManager, plan: ExecutionPlan | None = None) -> tuple[NodeResult, NodeOutput]:
        role = spec(node.type).role
        assert role is not None
        adapter = self.adapter_factory(role, self.settings)
        verified = None
        if node.type == NodeType.verify:
            assert plan is not None
            verified, answer_text, evidence = self._verify_inputs(plan, node, outputs)
            messages = verifier_messages(analysis.text, answer_text, evidence)
        else:
            messages = self._messages(node, analysis, outputs)
        result = adapter.complete(messages, max_tokens=node.params.get("max_tokens"),
                                  retry_guard=self._retry_guard(budget))
        cost = budget.charge(result)
        # A reasoning-effort retry: price each request on its own, so the trace shows what each one cost.
        def priced(attempts):
            return [a.model_copy(update={"cost_usd": round(budget.prices.reference_cost(
                a.model or result.model, a.input_tokens, a.output_tokens)[0], 8)}) for a in attempts]

        effort_attempts = priced(result.effort_attempts)
        common = dict(node_id=node.id, type=node.type, model=result.model,
                      model_label=model_label(result.model, result.reasoning_effort),
                      reasoning_effort=result.reasoning_effort, input_tokens=result.input_tokens,
                      output_tokens=result.output_tokens, reasoning_tokens=result.reasoning_tokens,
                      latency_ms=result.latency_ms, cost_usd=round(cost, 8),
                      retried_reason=result.retried_reason, effort_attempts=effort_attempts,
                      retry_after_s=result.retry_after_s, fallback_from=result.fallback_from,
                      fallback_to=result.fallback_to, fallback_reason=result.fallback_reason,
                      fallback_attempts=priced(result.fallback_attempts))
        retry_note = ""
        if result.retried_reason == RETRIED_EMPTY_AFTER_REASONING and len(effort_attempts) == 2:
            a, b = effort_attempts
            retry_note = (f" - retried at lower reasoning effort: {a.reasoning_effort} returned an empty answer "
                          f"(all {a.output_tokens} output tokens spent on hidden reasoning), "
                          f"retry at {b.reasoning_effort} "
                          + ("answered" if result.status == CallStatus.ok and result.text
                             else "was empty too" if b.empty else f"failed ({b.error})"))
        elif result.error_type == ErrorType.budget_exhausted.value and result.finish_reason == "length":
            retry_note = (f" - empty answer (all {result.output_tokens} output tokens spent on hidden reasoning); "
                          f"retry at lower reasoning effort NOT sent: it would go over the budget")
        if result.fallback_from:
            retry_note += (f" - main provider {result.fallback_from} failed ({result.fallback_reason}); backup "
                           f"{result.fallback_to} " + ("answered" if result.status == CallStatus.ok and result.text
                                                       else "failed too"))
        if node.type == NodeType.verify and result.status == CallStatus.ok:
            v = parse_verdict(result.text)
            if v.verdict is None:
                reason = f"verifier signal MISSING ({v.parse_error}) - not counted as a pass"
            else:
                reason = f"verifier checked {verified}: {v.verdict.value}"
                if v.issues:
                    reason += f" - issues: {'; '.join(v.issues)[:300]}"
            reason += retry_note
            return (NodeResult(status=NodeStatus.executed, reason=reason, output_summary=_summary(result.text),
                               **common),
                    NodeOutput(status=NodeStatus.executed, text=result.text,
                               data={"verdict": v.verdict.value if v.verdict else None, "issues": v.issues,
                                     "parse_error": v.parse_error, "verified_node": verified}))
        if result.status == CallStatus.ok and result.text:
            reason = f"{role.value} model answered"
            if result.truncated:
                reason += " - TRUNCATED: hit the output-token limit, answer is cut off"
            reason += retry_note
            return (NodeResult(status=NodeStatus.executed, reason=reason, truncated=result.truncated,
                               output_summary=_summary(result.text), **common),
                    NodeOutput(status=NodeStatus.executed, text=result.text, data={"truncated": result.truncated}))
        error = result.error or EMPTY_ANSWER_ERROR
        if result.error_type:
            error_type = result.error_type
        elif result.finish_reason == "length":    # every output token went to hidden reasoning (retried or not)
            error_type = ErrorType.empty_after_reasoning.value
        else:                                     # the call worked but the reply had no text
            error_type = ErrorType.bad_response.value
        return (NodeResult(status=NodeStatus.failed, reason="model call failed" + retry_note, error=redact(error),
                           error_type=error_type, **common),
                NodeOutput(status=NodeStatus.failed))

    # ------------------------------------------------------------ main loop
    def run(self, plan: ExecutionPlan, analysis: InputAnalysis, budget: BudgetManager,
            emit: EventEmitter | None = None) -> ExecutionResult:
        """emit (Final Prompt 3, optional): node_started / node_finished / node_skipped events, live."""
        emit = emit or NULL_EMITTER
        outputs: dict[str, NodeOutput] = {}
        results = _EmittingList(emit, plan.plan_id)
        models: list[str] = []
        labels: list[str] = []
        stopped: str | None = None
        if any(n.type == NodeType.transcribe for n in plan.nodes) and analysis.transcription is None:
            raise ValueError("invalid plan: a transcribe node is allowed only when the request has audio")

        for node_id in plan.order():
            node = plan.node(node_id)

            if node.type == NodeType.transcribe:      # already ran in the analyze step: record it, never re-run
                t = analysis.transcription
                assert t is not None
                rec = t.model_copy(update={"node_id": node.id})
                results.append(rec)
                outputs[node.id] = NodeOutput(status=rec.status, text=analysis.transcript or None)
                if rec.model and rec.model not in models:
                    models.append(rec.model)
                if rec.model_label and rec.model_label not in labels:
                    labels.append(rec.model_label)
                continue

            if stopped:
                results.append(NodeResult(node_id=node.id, type=node.type, status=NodeStatus.skipped,
                                          reason=f"execution stopped: {stopped}"))
                outputs[node.id] = NodeOutput(status=NodeStatus.skipped)
                continue

            run_it, why = self._condition(plan, node, outputs)
            if not run_it:
                results.append(NodeResult(node_id=node.id, type=node.type, status=NodeStatus.skipped,
                                          reason=f"condition {node.condition.value} is false ({why})"))
                outputs[node.id] = NodeOutput(status=NodeStatus.skipped)
                continue

            missing = self._missing_inputs(node, outputs)
            if missing:
                results.append(NodeResult(node_id=node.id, type=node.type, status=NodeStatus.skipped,
                                          reason=f"missing input: {missing}"))
                outputs[node.id] = NodeOutput(status=NodeStatus.skipped)
                continue

            if node.type in self.components:          # non-model component (retrieve, calculator, ...)
                emit(EventType.node_started, {"plan_id": plan.plan_id, "node_id": node.id, "type": node.type.value})
                try:
                    output = self.components[node.type](node, analysis, outputs)
                    result = NodeResult(node_id=node.id, type=node.type, status=output.status,
                                        reason=output.data.get("reason") or f"{node.type.value} component ran",
                                        error=output.data.get("error"),
                                        output_summary=_summary(output.text or ""))
                except Exception as exc:  # noqa: BLE001
                    output = NodeOutput(status=NodeStatus.failed)
                    result = NodeResult(node_id=node.id, type=node.type, status=NodeStatus.failed,
                                        reason="component raised an error",
                                        error=redact(f"{type(exc).__name__}: {exc}")[:500])
                results.append(result)
                outputs[node.id] = output
                continue

            if node.type in STUB_PHASE:
                phase = STUB_PHASE[node.type]
                results.append(NodeResult(node_id=node.id, type=node.type, status=NodeStatus.not_implemented,
                                          reason=f"{node.type.value} component arrives in {phase}"))
                outputs[node.id] = NodeOutput(status=NodeStatus.not_implemented)
                continue

            # Budget check BEFORE every model call.
            ctx_ref = node.params.get("use_context_from")
            ctx_tokens = (plan.node(ctx_ref).params.get("top_k", 0) * self.settings.app.planner.context_tokens_per_chunk
                          if ctx_ref else 0)
            call = estimate_call(node.type, self.settings, self.prices, task=node.params.get("task"),
                                 context_tokens=ctx_tokens)
            afford = budget.can_afford(PlanEstimate(model_calls=1, input_tokens=call.input_tokens,
                                                    output_tokens=call.output_tokens, cost_usd=call.cost_usd))
            if not afford.ok:
                stopped = "budget exhausted - " + "; ".join(afford.reasons)
                results.append(NodeResult(node_id=node.id, type=node.type, status=NodeStatus.skipped,
                                          reason=stopped))
                outputs[node.id] = NodeOutput(status=NodeStatus.skipped)
                continue

            emit(EventType.node_started, {"plan_id": plan.plan_id, "node_id": node.id, "type": node.type.value,
                                          "role": spec(node.type).role.value if spec(node.type).role else None})
            try:
                if node.type not in MODEL_NODE_TYPES:
                    raise RuntimeError(f"no runner registered for {node.type.value}")
                result, output = self._run_model(node, analysis, outputs, budget, plan)
            except Exception as exc:  # noqa: BLE001 - recorded, never hidden, never replaced with invented text
                result = NodeResult(node_id=node.id, type=node.type, status=NodeStatus.failed,
                                    reason="node raised an error", error=redact(f"{type(exc).__name__}: {exc}")[:500],
                                    error_type=ErrorType.unknown.value)
                output = NodeOutput(status=NodeStatus.failed)
            results.append(result)
            outputs[node.id] = output
            if result.model and result.model not in models:
                models.append(result.model)
            if result.model_label and result.model_label not in labels:
                labels.append(result.model_label)

        answer, answer_node = self._resolve_answer(plan, outputs)
        node_data = {nid: {k: v for k, v in out.data.items() if k != "context"}
                     for nid, out in outputs.items() if out.status == NodeStatus.executed}
        return ExecutionResult(plan_id=plan.plan_id, node_results=list(results), answer=answer, answer_node=answer_node,
                               models_invoked=models, roles_invoked=labels, stopped_reason=stopped, node_data=node_data)

    @staticmethod
    def _resolve_answer(plan: ExecutionPlan, outputs: dict[str, NodeOutput]) -> tuple[str | None, str | None]:
        """The plan's answer_node if it produced text; otherwise the last executed answer-producing node."""
        def answers(nid: str) -> bool:
            n = plan.node(nid)
            out = outputs.get(nid)
            if out is None or out.status != NodeStatus.executed or not out.text:
                return False
            if n.type == NodeType.calculator:        # P9 fast path: "<expression> = <result>" is the answer
                return bool(n.params.get("answer_template"))
            return (n.type in (LLM_NODE_TYPES | {NodeType.vision})
                    and n.params.get("task") != LLMTask.extract_expression)

        if answers(plan.answer_node):
            return outputs[plan.answer_node].text, plan.answer_node
        for nid in reversed(plan.order()):
            if answers(nid):
                return outputs[nid].text, nid
        return None, None
