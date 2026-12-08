"""Learned confidence + VoC for a LIVE answer (Final Prompt 6). No model call.

The evidence is built with the same functions as in training (learning/evidence.py), from what the running system
has: the answer, its node results (cut off? effort retry?), the retrieved passages (BM25 re-run: deterministic, the
same chunks the model saw) and the learned router's p_t. The "live" model variant never uses a verifier verdict or a
second sample, so nothing here pays for extra calls.

Policy learned+voc: the result DECIDES (escalate or stop). Any other policy: it is attached as information only, and
any failure is logged and ignored (it can never block an answer).
"""
from __future__ import annotations

from neuroroute.core.schemas import (ComplexityCategory, ConfidenceReason, ExecutionPlan, LearnedConfidence, LLMTask,
                                     NodeStatus, NodeType, VoCCandidateRecord, VoCRecord)
from neuroroute.learning import evidence as ev

TEXT_TIER = {NodeType.llm_small: "small", NodeType.llm_medium: "medium", NodeType.llm_strong: "strong"}


def answer_tier(plan: ExecutionPlan, execution) -> str | None:
    """The tier of the model that made the answer (for a math plan: the expression-extraction tier, as in the
    matrix where every model step had one tier). None = not a text-tier answer (vision, bare arithmetic, none)."""
    if execution.answer is None or not execution.answer_node:
        return None
    node = plan.node(execution.answer_node)
    if node.type in TEXT_TIER and node.params.get("task") != LLMTask.phrase_tool_result:
        return TEXT_TIER[node.type]
    extract = next((n for n in plan.nodes if n.params.get("task") == LLMTask.extract_expression), None)
    if extract is not None and extract.type in TEXT_TIER:
        return TEXT_TIER[extract.type]
    return TEXT_TIER.get(node.type)


def voc_applies(plan: ExecutionPlan, analysis, bare: bool) -> tuple[bool, str]:
    if plan.complexity.category == ComplexityCategory.high_risk:
        return False, "high_risk: the rule-based verification and v1 escalation stay"
    if analysis.has_image or any(n.type == NodeType.vision for n in plan.nodes):
        return False, "image: only one vision model, no tier to escalate to"
    if bare:
        return False, "bare arithmetic: the calculator's result cannot be improved by a bigger model"
    return True, ""


class LiveScorer:
    def __init__(self, settings, planner, retriever) -> None:
        self.settings = settings
        self.planner = planner
        self.retriever = retriever
        self.hedges = list(settings.app.confidence.hedge_phrases)

    def _context(self, plan: ExecutionPlan, execution, text: str) -> str | None:
        rid = next((n for n in plan.nodes if n.type == NodeType.retrieve), None)
        if rid is None:
            return None
        data = execution.node_data.get(rid.id) or {}
        if not data.get("relevant"):
            return None
        result = self.retriever.retrieve(text, int(data.get("top_k") or rid.params.get("top_k", 3)))
        return self.retriever.build_context(result) or None

    def score(self, plan: ExecutionPlan, execution, analysis, est, *, decides: bool):
        """(LearnedConfidence, router prediction, tier) or (None, None, None) when it does not apply."""
        from neuroroute.components.calculator import bare_expression
        from neuroroute.learning.router_model import feature_vector
        tier = answer_tier(plan, execution)
        if tier is None:
            return None, None, None
        bundle = self.planner.confidence_bundle()
        model = bundle.live
        router = self.planner.router()
        bare = bare_expression(analysis.text) is not None
        pred = router.predict(analysis.text, feature_vector(est, analysis, bare), est.category.value)
        node = next((r for r in execution.node_results if r.node_id == execution.answer_node), None)
        executed = [r for r in execution.node_results if r.status == NodeStatus.executed and r.type in TEXT_TIER]
        f = ev.features(question=analysis.text, answer=execution.answer, tier=tier, p_t=pred.p[tier],
                        truncated=bool(node and node.truncated),
                        effort_retry=any(r.retried_reason for r in executed),
                        context=self._context(plan, execution, analysis.text), verifier=None, consistent=None,
                        hedge_phrases=self.hedges)
        p = model.predict_one(f)
        reasons = [ConfidenceReason(**r) for r in model.explain(f)]
        lc = LearnedConfidence(model_id=bundle.data_hash[:12], variant=model.variant, tier=tier,
                               probability=round(p, 4), prior_p=round(pred.p[tier], 4), reasons=reasons,
                               decides=decides)
        return lc, pred, tier

    def voc(self, analysis, tier: str, q: float, pred, *, preset: str, requested: float | None,
            decides: bool) -> VoCRecord:
        from neuroroute.learning.voc import VoCModel
        bundle = self.planner.confidence_bundle()
        lam, source = self.planner.voc_cost_penalty(preset, requested)
        d = VoCModel(self.planner.router(), m=bundle.meta.get("voc_m")).decide(
            text=analysis.text, tier=tier, q=q, lam=lam, pred=pred)
        return VoCRecord(from_tier=tier, q=round(q, 4), cost_penalty=lam, lambda_source=source, choice=d.choice,
                         escalate=d.choice is not None, sentence=d.sentence, neighbours=d.neighbours,
                         candidates=[VoCCandidateRecord(**{k: round(v, 8) if isinstance(v, float) else v
                                                           for k, v in c.__dict__.items()}) for c in d.candidates],
                         decides=decides)
