"""Escalation controller (decision 11): failed signals -> fix -> budget check -> amended plan.

Steps, in plain words:
1. Look at the failed confidence signals.
2. Choose fixes:
   - a text answer goes ONE tier up (small -> medium -> strong); serious failures (verifier said
     "unsupported", or a high_risk request) jump straight to strong, because only 1 escalation is allowed
   - retrieval missed part of the question / was weak / the answer hedged -> widen retrieval (bigger top_k)
   - math: the expression is extracted again by a stronger model
   - high_risk without a verifier -> add one (a verifier that was planned is kept)
   - P9 pathway repair: the answer hedged because "the context does not contain it" AND retrieval relevance
     was below retrieval_relevance_full -> drop the context, answer from general knowledge at the SAME tier
     (recorded as a "pathway_repair" routing decision). With high relevance the fixes above apply.
   - P9 fast path (bare expression): nothing to fix, the calculator is deterministic -> no_fix_available
3. Price the amended plan and ask the budget manager. If it can't pay: an optional verifier is dropped
   first; if it still can't pay, we stop (termination_reason="budget_exhausted", low confidence).
4. Return the amended plan. The original plan is never changed - both go into the trace.
   Session 2: an amended plan never contains the transcribe node: the transcript is reused, never re-transcribed.
A loop guard refuses an amended plan that is identical to the plan that just ran.
"""
from __future__ import annotations

import uuid

from pydantic import BaseModel, ConfigDict

from neuroroute.core.config import Settings
from neuroroute.core.schemas import (ComplexityCategory, ConfidenceReport, Condition, EscalationRecord,
                                     ExecutionPlan, LLMTask, NodeType, PlanEstimate, PlanNode, RoutingDecision,
                                     TerminationReason)
from neuroroute.execution.executor import ExecutionResult
from neuroroute.planning.budget import BudgetManager
from neuroroute.planning.planner import Planner, _Builder, validate_plan
from neuroroute.planning.registry import TEXT_TIERS, tier_up

HARD_MAX_ESCALATIONS = 1   # MVP rule, independent of the budget preset

RETRIEVAL_SIGNALS = {"retrieval_parts", "retrieval_relevance", "hedging", "verifier", "verifier_missing"}


class EscalationDecision(BaseModel):
    model_config = ConfigDict(extra="forbid")
    record: EscalationRecord
    amended_plan: ExecutionPlan | None = None
    termination: TerminationReason | None = None    # set when we do NOT escalate


def plan_signature(plan: ExecutionPlan) -> tuple:
    """What a plan would actually do (ids and plan_id ignored) - used by the loop guard.
    Session 2: the transcribe node is left out. It already ran; an amended plan never repeats it (the transcript
    is reused), so it must not make two otherwise identical plans look different."""
    by_id = {n.id: n for n in plan.nodes}
    skip = NodeType.transcribe
    return tuple((n.type.value, tuple(sorted(by_id[d].type.value for d in n.depends_on if by_id[d].type != skip)),
                  n.condition.value,
                  tuple(sorted((k, str(v)) for k, v in n.params.items()
                               if k not in {"use_context_from", "tool_result_from", "expression_from",
                                            "evidence_from"})))
                 for n in plan.nodes if n.type != skip)


class EscalationController:
    def __init__(self, settings: Settings, planner: Planner) -> None:
        self.settings = settings
        self.planner = planner

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _answer_tier(plan: ExecutionPlan, execution: ExecutionResult) -> NodeType:
        node = plan.node(execution.answer_node or plan.answer_node)
        if node.type in TEXT_TIERS and node.params.get("task") != LLMTask.phrase_tool_result:
            return node.type
        # answer node failed or is the "phrase the tool result" step: use the strongest text tier in the plan
        tiers = [n.type for n in plan.nodes if n.type in TEXT_TIERS]
        return max(tiers, key=TEXT_TIERS.index) if tiers else NodeType.llm_small

    def context_miss(self, plan: ExecutionPlan, execution: ExecutionResult, report: ConfidenceReport
                     ) -> RoutingDecision | None:
        """P9 pathway repair. The answer hedged BECAUSE of the context ("the provided context does not contain
        ...") and retrieval relevance was below retrieval_relevance_full: the documents were about another
        topic (e.g. a general question that shares the word "policy" with a Kestrel document). A bigger model
        with the same off-topic context would refuse again, so the fix is to drop the context and answer from
        general knowledge at the SAME tier. Returns the routing decision, or None when the rule does not apply.
        Not applied when retrieval_parts failed (then the documents DO have the missing part: widen instead)
        or to vision/calculator plans."""
        failed = set(report.failed_signals)
        types = {n.type for n in plan.nodes}
        retrieve = next((n for n in plan.nodes if n.type == NodeType.retrieve), None)
        if retrieve is None or "hedging" not in failed or "retrieval_parts" in failed \
                or types & {NodeType.vision, NodeType.calculator}:
            return None
        cfg = self.settings.app.confidence
        answer = (execution.answer or "").lower()
        hits = [p for p in cfg.context_miss_phrases if p in answer]
        relevance = execution.node_data.get(retrieve.id, {}).get("relevance")
        if not hits or relevance is None or float(relevance) >= cfg.retrieval_relevance_full:
            return None
        tier = self._answer_tier(plan, execution)
        return RoutingDecision(
            decision="pathway_repair", choice=f"drop context: answer from general knowledge at the same tier "
                                              f"({tier.value})",
            reason=f"the answer said the context lacks the answer ({hits[0]!r}) and retrieval relevance "
                   f"{float(relevance):.2f} < retrieval_relevance_full {cfg.retrieval_relevance_full}: the "
                   f"documents are about another topic, so a bigger model with the same context would not help")

    def _build(self, plan: ExecutionPlan, execution: ExecutionResult, report: ConfidenceReport,
               target: NodeType | None = None) -> tuple[list[PlanNode], str, list[str]]:
        """target (Final Prompt 6, policy learned+voc only): the tier value of computation chose; None = the v1
        ladder (one tier up; serious -> strong)."""
        failed = set(report.failed_signals)
        cat = plan.complexity.category
        types = {n.type for n in plan.nodes}
        retrieve = next((n for n in plan.nodes if n.type == NodeType.retrieve), None)
        verdict = next((d.get("verdict") for nid, d in execution.node_data.items()
                        if plan.node(nid).type == NodeType.verify), None)
        serious = verdict == "unsupported" or cat == ComplexityCategory.high_risk
        fixes: list[str] = []

        repair = self.context_miss(plan, execution, report)
        if repair is not None:
            # P9: no retrieve node, same tier, general-knowledge prompt. A verifier (planned or required for
            # high_risk) is kept; it checks the answer without document evidence.
            b = _Builder()
            tier = target or self._answer_tier(plan, execution)
            answer = b.add(tier, task=LLMTask.answer_general)
            fixes.append(f"{repair.choice} ({repair.reason})")
            if NodeType.verify in types or cat == ComplexityCategory.high_risk:
                if NodeType.verify not in types:
                    fixes.append("add verifier (high_risk answer had no independent check)")
                b.add(NodeType.verify, [answer])
            return b.nodes, answer, fixes

        top_k = int(retrieve.params.get("top_k", 3)) if retrieve else 0
        widen_to = self.settings.app.escalation.widen_top_k
        if retrieve and failed & RETRIEVAL_SIGNALS and top_k < widen_to:
            why = sorted(failed & RETRIEVAL_SIGNALS)
            fixes.append(f"widen retrieval: top_k {top_k} -> {widen_to} (failed: {', '.join(why)})")
            top_k = widen_to

        verify = NodeType.verify in types or cat == ComplexityCategory.high_risk
        if verify and NodeType.verify not in types:
            fixes.append("add verifier (high_risk answer had no independent check)")

        b = _Builder()
        rid = b.add(NodeType.retrieve, top_k=top_k) if retrieve else None
        deps = [rid] if rid else []

        if NodeType.vision in types:
            # Only one vision model exists, so the tier cannot go up; retrieval/verifier fixes still apply.
            answer = b.add(NodeType.vision, deps, task=LLMTask.answer, use_context_from=rid)
            answer_ids = [answer]
        elif NodeType.calculator in types:
            extractor = next(n.type for n in plan.nodes if n.params.get("task") == LLMTask.extract_expression)
            new_extractor = target or (NodeType.llm_strong if serious else tier_up(extractor))
            if new_extractor != extractor:
                why = " (value of computation)" if target else ""
                fixes.append(f"math: expression extraction {extractor.value} -> {new_extractor.value}{why}")
            extract = b.add(new_extractor, deps, task=LLMTask.extract_expression, use_context_from=rid)
            calc = b.add(NodeType.calculator, [extract], expression_from=extract)
            answer = b.add(new_extractor, [calc], Condition.if_tool_succeeded,
                           task=LLMTask.phrase_tool_result, tool_result_from=calc)
            fallback = b.add(NodeType.llm_strong, [calc], Condition.if_tool_failed, task=LLMTask.answer,
                             use_context_from=rid)
            answer_ids = [answer, fallback]
        else:
            old = self._answer_tier(plan, execution)
            new = target or (NodeType.llm_strong if serious else tier_up(old))
            if new != old:
                why = ("value of computation" if target else
                       "serious failure -> straight to strong" if serious and tier_up(old) != new else "one tier up")
                fixes.append(f"model {old.value} -> {new.value} ({why})")
            # With retrieval: the context is used when the relevance gate passes, otherwise the model answers alone.
            answer = b.add(new, deps, task=LLMTask.answer, use_context_from=rid)
            answer_ids = [answer]

        if verify:
            b.add(NodeType.verify, answer_ids, evidence_from=rid)
        return b.nodes, answer_ids[0], fixes

    def _amended(self, plan: ExecutionPlan, nodes: list[PlanNode], answer: str, est: PlanEstimate,
                 report: ConfidenceReport, action: str, repair: RoutingDecision | None = None) -> ExecutionPlan:
        decisions = [
            RoutingDecision(decision="escalation", choice=action,
                            reason=f"confidence {report.score if report.score is not None else 'n/a'} "
                                   f"(threshold {report.threshold}); failed signals: "
                                   f"{', '.join(report.failed_signals) or 'none'}"),
            *([repair] if repair is not None else []),
            RoutingDecision(decision="budget", choice=plan.budget.preset,
                            reason=f"amended plan estimate {est.model_calls} calls, "
                                   f"~{est.input_tokens + est.output_tokens} tokens, ~${est.cost_usd:.6f} at "
                                   f"reference prices; fits the remaining budget"),
        ]
        return validate_plan(ExecutionPlan(
            plan_id=f"pl_{uuid.uuid4().hex[:8]}", request_id=plan.request_id, amends_plan_id=plan.plan_id,
            mode=plan.mode, complexity=plan.complexity, routing_decisions=decisions, nodes=nodes,
            answer_node=answer, budget=plan.budget, estimate=est,
            verification_required=any(n.type == NodeType.verify for n in nodes),
            confidence_threshold=plan.confidence_threshold, overrides=plan.overrides,
            stopping_conditions=plan.stopping_conditions))

    # ------------------------------------------------------------ main entry
    def decide(self, plan: ExecutionPlan, execution: ExecutionResult, report: ConfidenceReport,
               budget: BudgetManager, escalations_used: int, target_tier: NodeType | None = None
               ) -> EscalationDecision:
        """target_tier: Final Prompt 6 (policy learned+voc): escalate the answering model to this tier instead of the
        v1 ladder. Every other step (loop guard, budget check, verifier rules) is the same."""
        failed = list(report.failed_signals) or [f"score {report.score} < threshold {report.threshold}"]

        def refuse(action: str, reason: str, termination: TerminationReason, affordable: bool = False,
                   **extra) -> EscalationDecision:
            return EscalationDecision(record=EscalationRecord(failed_signals=failed, action=action,
                                                              affordable=affordable, reason=reason,
                                                              from_plan_id=plan.plan_id, **extra),
                                      termination=termination)

        cap = min(HARD_MAX_ESCALATIONS, plan.budget.max_escalations)
        if escalations_used >= cap or not budget.can_escalate().ok:
            return refuse("none", f"escalation limit reached ({escalations_used}/{cap})",
                          TerminationReason.max_escalations_reached)

        bare = next((n for n in plan.nodes if n.type == NodeType.calculator and n.params.get("expression")), None)
        if bare is not None:
            # P9 fast path: the calculator read the user's own expression. Its result (or its error, e.g.
            # division by zero) is deterministic, and there is no extraction step a stronger model could redo.
            return refuse("none", f"bare expression {bare.params['expression']!r}: the calculator result is "
                                  "deterministic and there is no extraction step to retry, so escalating "
                                  "cannot change it", TerminationReason.no_fix_available)

        nodes, answer, fixes = self._build(plan, execution, report, target_tier)
        candidate =validate_plan(plan.model_copy(update={"nodes": nodes, "answer_node": answer,
                                                          "verification_required": any(
                                                              n.type == NodeType.verify for n in nodes)}))
        if not fixes or plan_signature(candidate) == plan_signature(plan):
            return refuse("none", "loop guard: no fix would change the plan (already at the strongest model "
                                  "and widest retrieval for this request)", TerminationReason.no_fix_available)

        est = self.planner.estimate_nodes(nodes)
        afford = budget.can_afford(est)
        if not afford.ok and plan.complexity.category != ComplexityCategory.high_risk \
                and any(n.type == NodeType.verify for n in nodes):
            slim = [n for n in nodes if n.type != NodeType.verify]
            slim_est = self.planner.estimate_nodes(slim)
            if budget.can_afford(slim_est).ok:
                nodes, est, afford = slim, slim_est, budget.can_afford(slim_est)
                fixes.append("optional verifier dropped to fit the remaining budget")
        action = "; ".join(fixes)
        if not afford.ok:
            return refuse(action, "budget exhausted: the remaining budget cannot pay for the amended plan "
                                  f"({'; '.join(afford.reasons)})", TerminationReason.budget_exhausted,
                          fixes=fixes, estimate=est, budget_problems=afford.reasons)

        amended = self._amended(plan, nodes, answer, est, report, action,
                                self.context_miss(plan, execution, report))
        return EscalationDecision(record=EscalationRecord(
            failed_signals=failed, action=action, affordable=True, fixes=fixes, estimate=est,
            reason=f"escalating once ({len(fixes)} fix{'es' if len(fixes) != 1 else ''}, budget OK)", from_plan_id=plan.plan_id, amended_plan_id=amended.plan_id),
            amended_plan=amended)
