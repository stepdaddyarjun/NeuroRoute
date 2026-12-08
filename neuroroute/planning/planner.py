"""Deterministic planner: (complexity estimate + budget) -> validated ExecutionPlan.

Policy in plain words:
- Image input          -> [retrieve ->] vision  (only the vision node ever sees the image)
- Bare arithmetic      -> calculator reads the expression itself and its answer is "<expression> = <result>"
  (P9 fast path: no extraction call, no phrasing call); if it fails, a medium+ model answers
- Math / word problem  -> [retrieve ->] llm_small extracts {"expression"} -> calculator ->
                          llm_small phrases the result   (if the tool succeeded)
                          or a stronger model answers     (if the tool failed)
- Needs documents      -> retrieve -> tier model with context (if relevant)
                                   -> one tier up without context (if not relevant)
                          high_risk/complex: retrieve -> strong model (always)
- Otherwise            -> a single tier model
- Tier by category: trivial/simple -> small, moderate -> medium, complex/high_risk -> strong
- Verification for high_risk (always) and complex (only if the budget allows)
- P10 routing memory (optional): after the rule-based tier and BEFORE the budget fit, similar past requests
  may move the starting tier one step (learning/memory.py has the policy). The budget fit always wins.
- Final Prompt 2, policy "learned" (NEUROROUTE_POLICY=learned): after the rule tier and BEFORE the budget fit, the
  learned router (learning/router_model.py) picks the ANSWERING tier: argmax_t p_t - lambda * c_t. Rules still win:
  images and bare arithmetic are never changed, high_risk -> strong + verify, code tasks keep their floor; tools
  (retrieve, calculator, vision, transcribe) and the verifier are planned by the rules; routing memory is not read
  under this policy (one learned layer at a time). The budget fit has the last word. Policy "v1" is unchanged.
- If the plan's estimated cost doesn't fit the budget: drop optional verification, then step the
  model down a tier (never for high_risk). Every choice is written to routing_decisions.
- Session 2, audio: the recording was already transcribed in the analyze step (the estimator needs text). The plan
  starts with node "n0" (transcribe, already executed, priced at its real billed seconds) and every first node
  depends on it; from there the plan is exactly the plan for the same text. If nothing usable was heard (no
  speech, transcription failed, too long), the plan is ONLY n0: no model runs after it.
"""
from __future__ import annotations

import uuid

from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, ValidationError

from neuroroute.analysis.analyzer import analyze
from neuroroute.analysis.estimator import RetrievalProbe, estimate
from neuroroute.components.calculator import bare_expression
from neuroroute.core.config import ConfigError, Settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import (FALLBACK_CONDITIONS, TRANSCRIBE_NODE_ID, BudgetAllocation, ComplexityCategory,
                                     ComplexityEstimate, Condition, ExecutionPlan, InputAnalysis, LLMTask, Modality,
                                     LearnedInfluence, NodeStatus, NodeType, PlanComplexity, PlanEstimate, PlanNode,
                                     RoutingDecision, StoppingCondition, TaskType)
from neuroroute.planning.registry import TEXT_TIERS, estimate_call, max_tier, spec, tier_down, tier_up

if TYPE_CHECKING:
    from neuroroute.learning.memory import RoutingMemory
    from neuroroute.learning.router_model import RouterModel

_TIER_NODE = {"small": NodeType.llm_small, "medium": NodeType.llm_medium, "strong": NodeType.llm_strong}
_NODE_TIER = {v: k for k, v in _TIER_NODE.items()}

STOPPING_CONDITIONS = [StoppingCondition.confidence_met, StoppingCondition.max_escalations_reached,
                       StoppingCondition.budget_exhausted, StoppingCondition.deadline_exceeded,
                       StoppingCondition.unrecoverable_error]


class PlanValidationError(ValueError):
    """A plan broke a rule (unknown type, cycle, missing dependency, ...). Holds readable messages."""

    def __init__(self, problems: list[str]) -> None:
        self.problems = problems
        super().__init__("invalid plan: " + "; ".join(problems))


def validate_plan(data: dict | ExecutionPlan) -> ExecutionPlan:
    """Validate a plan (e.g. an amended plan or one loaded from JSON). Raises PlanValidationError."""
    try:
        return ExecutionPlan.model_validate(data if isinstance(data, dict) else data.model_dump())
    except ValidationError as exc:
        problems = []
        for err in exc.errors():
            where = ".".join(str(p) for p in err["loc"]) or "plan"
            problems.append(f"{where}: {err['msg'].removeprefix('Value error, ')}")
        raise PlanValidationError(problems) from None


def effective_allocation(base: BudgetAllocation, max_cost_usd: float | None = None,
                         deadline_ms: int | None = None) -> BudgetAllocation:
    """Final Prompt 3 knobs: the effective budget is the SMALLER of the preset and the knob, so a knob can only
    tighten a budget, never loosen it. No knob -> the preset unchanged (routing unchanged)."""
    update: dict = {}
    if max_cost_usd is not None and max_cost_usd < base.max_cost_usd:
        update["max_cost_usd"] = float(max_cost_usd)
    if deadline_ms is not None and deadline_ms < base.latency_deadline_ms:
        update["latency_deadline_ms"] = int(deadline_ms)
    return base.model_copy(update=update) if update else base


def knob_overrides(max_cost_usd: float | None, deadline_ms: int | None) -> dict[str, float]:
    out: dict[str, float] = {}
    if max_cost_usd is not None:
        out["max_cost_usd"] = float(max_cost_usd)
    if deadline_ms is not None:
        out["deadline_ms"] = float(deadline_ms)
    return out


class _Builder:
    def __init__(self, analysis: InputAnalysis | None = None) -> None:
        """With an audio analysis, the builder starts with n0 (transcribe) and every node added without
        dependencies depends on it (the transcript is the input of the whole plan)."""
        self.nodes: list[PlanNode] = []
        self.root: str | None = None
        if analysis is not None and analysis.transcription is not None:
            self.nodes.append(transcribe_node(analysis))
            self.root = TRANSCRIBE_NODE_ID

    def add(self, node_type: NodeType, depends_on: list[str] | None = None,
            condition: Condition = Condition.always, **params: object) -> str:
        node_id = f"n{len(self.nodes) + (0 if self.root else 1)}"
        deps = depends_on or ([self.root] if self.root else [])
        self.nodes.append(PlanNode(id=node_id, type=node_type, depends_on=deps,
                                   condition=condition, params={k: v for k, v in params.items() if v is not None}))
        return node_id


def transcribe_node(analysis: InputAnalysis) -> PlanNode:
    """Node n0 of an audio plan: already executed in the analyze step; params carry what it cost."""
    t = analysis.transcription
    assert t is not None
    audio = t.audio
    return PlanNode(id=TRANSCRIBE_NODE_ID, type=NodeType.transcribe,
                    params={"billed_s": audio.billed_s if audio else 0.0,
                            "audio_format": audio.audio_format if audio else None})


def audio_decision(analysis: InputAnalysis) -> RoutingDecision | None:
    """The routing decision that says audio was heard (or why the request stops here)."""
    t = analysis.transcription
    if t is None:
        return None
    a = t.audio
    if t.status != NodeStatus.executed:
        return RoutingDecision(decision="audio", choice="stop after transcribe",
                               reason=f"{t.error or t.reason}: no model runs after it")
    secs = f"{a.duration_s:.1f} s audio, billed {a.billed_s:g} s" if a else "audio"
    return RoutingDecision(decision="audio", choice="transcribe first",
                           reason=f"audio detected -> transcribed first ({secs}, {a.word_count if a else 0} words), "
                                  "then routed as text")


class Planner:
    def __init__(self, settings: Settings, prices: PriceTable, router: "RouterModel | None" = None) -> None:
        self.settings = settings
        self.cfg = settings.app.planner
        self.prices = prices
        self._router = router          # policy "learned": loaded from router.model_file on first use
        self._bundle = None            # Final Prompt 6: confidence model (router.confidence_model_file), lazily

    # ------------------------------------------------------------ learned router (Final Prompt 2)
    def router(self) -> "RouterModel":
        if self._router is None:
            from neuroroute.core.config import ROOT
            from neuroroute.learning.router_model import load_router
            mf = self.settings.app.router.model_file
            if not mf or not (ROOT / mf).is_file():
                raise ConfigError(f"policy learned: router model file {mf!r} not found "
                                  "(build it with scripts/train_router.py)")
            self._router = load_router(ROOT / mf)
        return self._router

    def confidence_bundle(self):
        """Final Prompt 6: the learned-confidence models (JSON). Raises ConfigError when the file is missing."""
        if self._bundle is None:
            from neuroroute.core.config import ROOT
            from neuroroute.learning.confidence_model import load_bundle
            cf = self.settings.app.router.confidence_model_file
            if not cf or not (ROOT / cf).is_file():
                raise ConfigError(f"confidence model file {cf!r} not found (build it with "
                                  "scripts/train_confidence.py)")
            self._bundle = load_bundle(ROOT / cf)
        return self._bundle

    def has_confidence_model(self) -> bool:
        from neuroroute.core.config import ROOT
        cf = self.settings.app.router.confidence_model_file
        return bool(cf) and (ROOT / cf).is_file()

    def voc_cost_penalty(self, preset: str, requested: float | None) -> tuple[float, str]:
        """lambda for the learned+voc policy: the request's, else the confidence bundle's dev-chosen preset (ONE
        lambda for the router and VoC, as written in the promotion rule)."""
        rc = self.settings.app.router
        if requested is not None:
            if not rc.cost_penalty_min <= requested <= rc.cost_penalty_max:
                raise ValueError(f"cost_penalty must be between {rc.cost_penalty_min:g} and "
                                 f"{rc.cost_penalty_max:g} (per US dollar)")
            return float(requested), "request"
        presets = self.confidence_bundle().meta.get("lambda_presets") or {}
        if preset in presets:
            return float(presets[preset]), f"preset {preset} (learned+voc, chosen on dev)"
        return float(presets["normal"]), f"preset normal (no lambda for preset {preset})"

    def cost_penalty(self, preset: str, requested: float | None) -> tuple[float, str]:
        if self.settings.policy == "learned+voc":
            return self.voc_cost_penalty(preset, requested)
        rc = self.settings.app.router
        if requested is not None:
            if not rc.cost_penalty_min <= requested <= rc.cost_penalty_max:
                raise ValueError(f"cost_penalty must be between {rc.cost_penalty_min:g} and "
                                 f"{rc.cost_penalty_max:g} (per US dollar)")
            return float(requested), "request"
        presets = self.router().lambda_presets
        if preset in presets:
            return presets[preset], f"preset {preset}"
        return presets["normal"], f"preset normal (no lambda for preset {preset})"

    def _learned(self, analysis: InputAnalysis, est: ComplexityEstimate, rule_tier: NodeType | None, *,
                 has_image: bool, bare: bool, preset: str, requested: float | None) -> LearnedInfluence:
        from neuroroute.learning.router_model import choose_tier, feature_vector, guarded_tier
        model = self.router()
        lam, source = self.cost_penalty(preset, requested)
        base = {"model_id": model.data_hash[:12], "cost_penalty": lam, "lambda_source": source,
                "rule_tier": _NODE_TIER.get(rule_tier) if rule_tier is not None else None}
        if has_image or bare or rule_tier is None:
            _, why = guarded_tier("small", category=est.category.value, has_image=has_image, bare=bare,
                                  code_task=False)
            return LearnedInfluence(applied=False, reason=why, **base)
        pred = model.predict(analysis.text, feature_vector(est, analysis, bare), est.category.value)
        choice = choose_tier(pred.p, pred.c, lam)
        guarded, why = guarded_tier(choice, category=est.category.value, has_image=False, bare=False,
                                    code_task=est.task_type == TaskType.code_tool,
                                    code_min_tier=_NODE_TIER[self.cfg.code_min_tier])
        nb = pred.neighbours[:5]
        return LearnedInfluence(
            applied=True, learned_tier=choice, guarded_tier=guarded, reason=why,
            p={t: round(v, 4) for t, v in pred.p.items()}, c={t: round(v, 8) for t, v in pred.c.items()},
            neighbours=[i for i, _ in nb], neighbour_similarity=[round(s, 3) for _, s in nb],
            cost_source=pred.cost_source, **base)

    # ------------------------------------------------------------ estimates
    def estimate_nodes(self, nodes: list[PlanNode]) -> PlanEstimate:
        """Cost of the primary path (fallback branches are excluded: they run only if the primary fails)."""
        calls = tin = tout = 0
        cost = 0.0
        known = True
        top_k = {n.id: n.params.get("top_k", 0) for n in nodes if n.type == NodeType.retrieve}
        for n in nodes:
            if spec(n.type).role is None or n.condition in FALLBACK_CONDITIONS:
                continue
            ctx_ref = n.params.get("use_context_from") or n.params.get("evidence_from")
            ctx = top_k.get(ctx_ref, 0) * self.cfg.context_tokens_per_chunk if ctx_ref else 0
            call = estimate_call(n.type, self.settings, self.prices, task=n.params.get("task"), context_tokens=ctx,
                                 billed_s=n.params.get("billed_s"))
            calls += 1
            tin += call.input_tokens
            tout += call.output_tokens
            cost += call.cost_usd
            known = known and call.price_known
        return PlanEstimate(model_calls=calls, input_tokens=tin, output_tokens=tout,
                            cost_usd=round(cost, 8), prices_known=known)

    @staticmethod
    def fits(est: PlanEstimate, budget: BudgetAllocation) -> list[str]:
        problems = []
        if est.model_calls > budget.max_model_calls:
            problems.append(f"{est.model_calls} calls > {budget.max_model_calls}")
        if est.input_tokens + est.output_tokens > budget.max_total_tokens:
            problems.append(f"~{est.input_tokens + est.output_tokens} tokens > {budget.max_total_tokens}")
        if est.cost_usd > budget.max_cost_usd:
            problems.append(f"~${est.cost_usd:.6f} > ${budget.max_cost_usd}")
        return problems

    # ------------------------------------------------------------ graph shapes
    def _build(self, analysis: InputAnalysis, est: ComplexityEstimate, tier: NodeType,
               verify: bool, top_k: int, math_tier: NodeType = NodeType.llm_small) -> tuple[list[PlanNode], str]:
        b = _Builder(analysis)
        retrieve_id: str | None = None
        answer_ids: list[str] = []

        if Modality.image in est.modalities:
            if est.needs_retrieval:
                retrieve_id = b.add(NodeType.retrieve, top_k=top_k)
            answer = b.add(NodeType.vision, [retrieve_id] if retrieve_id else [],
                           task=LLMTask.answer, use_context_from=retrieve_id)
            answer_ids = [answer]
        elif (bare := bare_expression(analysis.text)) is not None:
            # P9 fast path: the input IS the expression -> no extract_expression call; on success the
            # calculator's template is the answer -> no phrasing call. 0 model calls when the tool succeeds.
            calc = b.add(NodeType.calculator, expression=bare, answer_template=True)
            fallback = b.add(max_tier(tier, NodeType.llm_medium), [calc], Condition.if_tool_failed,
                             task=LLMTask.answer)
            answer_ids = [calc, fallback]
        elif est.needs_tool:
            # Math. If the numbers live in our documents ("price of 3 KR-7 arms"), retrieve first and let the
            # extraction step read the context.
            if est.needs_retrieval:
                retrieve_id = b.add(NodeType.retrieve, top_k=top_k)
            # math_tier is llm_small unless routing memory learned that similar extractions need more (P10).
            extract = b.add(math_tier, [retrieve_id] if retrieve_id else [],
                            task=LLMTask.extract_expression, use_context_from=retrieve_id)
            calc = b.add(NodeType.calculator, [extract], expression_from=extract)
            answer = b.add(math_tier, [calc], Condition.if_tool_succeeded,
                           task=LLMTask.phrase_tool_result, tool_result_from=calc)
            fallback = b.add(max_tier(max_tier(tier, NodeType.llm_medium), math_tier), [calc],
                             Condition.if_tool_failed, task=LLMTask.answer)
            answer_ids = [answer, fallback]
        elif est.needs_retrieval:
            retrieve_id = b.add(NodeType.retrieve, top_k=top_k)
            if tier == NodeType.llm_strong:
                answer = b.add(tier, [retrieve_id], task=LLMTask.answer, use_context_from=retrieve_id)
                answer_ids = [answer]
            else:
                answer = b.add(tier, [retrieve_id], Condition.if_retrieval_relevant,
                               task=LLMTask.answer, use_context_from=retrieve_id)
                fallback = b.add(tier_up(tier), [retrieve_id], Condition.if_retrieval_not_relevant,
                                 task=LLMTask.answer)
                answer_ids = [answer, fallback]
        else:
            answer = b.add(tier, task=LLMTask.answer)
            answer_ids = [answer]

        if verify:
            # Depends on every possible answer node, so it runs after whichever one executed.
            b.add(NodeType.verify, answer_ids, evidence_from=retrieve_id)
        return b.nodes, answer_ids[0]

    def _fit(self, analysis: InputAnalysis, est: ComplexityEstimate, tier: NodeType, math_tier: NodeType,
             verify: bool, top_k: int, budget: BudgetAllocation) -> dict:
        """Build the plan and fit it to the budget: drop an optional verifier, then step the model down a tier
        (never for high_risk or images). For a math plan a raised extraction tier is stepped down first."""
        cat = est.category
        has_image = Modality.image in est.modalities
        math_plan = est.needs_tool and not has_image and bare_expression(analysis.text) is None
        nodes, answer = self._build(analysis, est, tier, verify, top_k, math_tier)
        plan_est = self.estimate_nodes(nodes)
        problems = self.fits(plan_est, budget)
        v_note: str | None = None
        notes: list[str] = []
        if problems and verify and cat != ComplexityCategory.high_risk:
            verify = False
            v_note = f"verifier dropped to fit the {budget.preset} budget ({'; '.join(problems)})"
            nodes, answer = self._build(analysis, est, tier, verify, top_k, math_tier)
            plan_est = self.estimate_nodes(nodes)
            problems = self.fits(plan_est, budget)
        while problems and cat != ComplexityCategory.high_risk and not has_image:
            if math_plan and math_tier != NodeType.llm_small:
                lower = tier_down(math_tier)
                notes.append(f"stepped expression extraction {math_tier.value} -> {lower.value} "
                             f"({'; '.join(problems)})")
                math_tier = lower
            elif tier != NodeType.llm_small:
                lower = tier_down(tier)
                notes.append(f"stepped {tier.value} -> {lower.value} ({'; '.join(problems)})")
                tier = lower
            else:
                break
            nodes, answer = self._build(analysis, est, tier, verify, top_k, math_tier)
            plan_est = self.estimate_nodes(nodes)
            problems = self.fits(plan_est, budget)
        return {"nodes": nodes, "answer": answer, "estimate": plan_est, "problems": problems, "verify": verify,
                "verify_note": v_note, "notes": notes, "tier": tier, "math_tier": math_tier}

    # ------------------------------------------------------------ main entry
    def plan(self, analysis: InputAnalysis, est: ComplexityEstimate, *, request_id: str | None = None,
             budget_preset: str | None = None, confidence_threshold: float | None = None,
             memory: "RoutingMemory | None" = None, use_memory_override: bool | None = None,
             cost_penalty: float | None = None, max_cost_usd: float | None = None,
             deadline_ms: int | None = None) -> ExecutionPlan:
        """memory=None: routing memory is neither read nor written for this plan (plan.memory stays None).
        cost_penalty: lambda for policy "learned" (None = the budget preset's lambda); ignored under v1."""
        budgets = self.settings.app.budgets
        preset = budget_preset or self.settings.default_budget_preset
        if preset not in budgets:
            raise ConfigError(f"unknown budget preset {preset!r}; use one of {sorted(budgets)}")
        budget = effective_allocation(BudgetAllocation(preset=preset, **budgets[preset].model_dump()),
                                      max_cost_usd, deadline_ms)

        overrides: dict[str, str | float] = {}
        if budget_preset is not None and budget_preset != self.settings.default_budget_preset:
            overrides["budget_preset"] = budget_preset
        overrides.update(knob_overrides(max_cost_usd, deadline_ms))
        threshold = self.settings.app.confidence.threshold_for(est.category.value)
        if confidence_threshold is not None:
            if not 0.0 <= confidence_threshold <= 1.0:
                raise ValueError("confidence_threshold must be between 0 and 1")
            overrides["confidence_threshold"] = confidence_threshold
            threshold = confidence_threshold
        if use_memory_override is not None:
            overrides["use_memory"] = "on" if use_memory_override else "off"
        policy = self.settings.policy
        if cost_penalty is not None:
            overrides["cost_penalty"] = float(cost_penalty)
            if policy in ("learned", "learned+voc"):
                self.cost_penalty(preset, cost_penalty)          # range check before any work

        t = analysis.transcription
        if t is not None and t.status != NodeStatus.executed:
            # Session 2: nothing usable was heard. The plan is only n0; the request stops after it.
            nodes = [transcribe_node(analysis)]
            plan_est = self.estimate_nodes(nodes)
            decision = audio_decision(analysis)
            assert decision is not None
            return ExecutionPlan(
                plan_id=f"pl_{uuid.uuid4().hex[:8]}", request_id=request_id or f"req_{uuid.uuid4().hex[:10]}",
                complexity=PlanComplexity(score=est.score, category=est.category, task_type=est.task_type),
                routing_decisions=[decision], nodes=nodes, answer_node=TRANSCRIBE_NODE_ID, budget=budget,
                estimate=plan_est, verification_required=False, confidence_threshold=threshold,
                overrides=overrides, stopping_conditions=STOPPING_CONDITIONS)

        decisions: list[RoutingDecision] = []
        cat = est.category
        has_image = Modality.image in est.modalities
        bare = None if has_image else bare_expression(analysis.text)

        # Model tier
        tier = self.cfg.tiers[cat]
        tier_reason = f"category {cat.value} -> {tier.value} (tier table)"
        if est.task_type == TaskType.code_tool and TEXT_TIERS.index(tier) < TEXT_TIERS.index(self.cfg.code_min_tier):
            tier = self.cfg.code_min_tier
            tier_reason += f"; raised to {tier.value} for a code task"
        retrieval_feat = next((f for f in est.features if f.name == "retrieval"), None)
        decisions.append(RoutingDecision(
            decision="retrieval", choice="retrieve" if est.needs_retrieval else "skip",
            reason=retrieval_feat.evidence if retrieval_feat else
            f"no document wording and BM25 probe {est.retrieval_probe:.2f} below gate"))
        if bare is not None:
            decisions.append(RoutingDecision(decision="tool", choice="calculator",
                                             reason=f"bare arithmetic expression {bare!r}"))
        else:
            decisions.append(RoutingDecision(
                decision="tool", choice="calculator" if est.needs_tool and not has_image else "skip",
                reason="numbers + math wording/expression" if est.needs_tool else "no math or calculation markers"))

        # Verification
        verify = est.needs_verification
        if cat == ComplexityCategory.high_risk:
            v_reason = "high_risk always requires an independent verifier"
        elif verify:
            v_reason = f"{cat.value}: verifier planned (optional, dropped first if budget is short)"
        else:
            v_reason = f"{cat.value}, not high-stakes: no verifier needed"

        top_k = self.cfg.retrieval_top_k.get(cat.value, self.cfg.retrieval_top_k["default"])
        math_plan = est.needs_tool and not has_image and bare is None
        math_tier = NodeType.llm_small

        # Final Prompt 2, policy "learned": the learned router picks the answering tier (rules still win).
        learned_info = None
        if policy in ("learned", "learned+voc"):
            rule_tier = None if (has_image or bare is not None) else (math_tier if math_plan else tier)
            learned_info = self._learned(analysis, est, rule_tier, has_image=has_image, bare=bare is not None,
                                    preset=preset, requested=cost_penalty)
            if learned_info.applied and learned_info.guarded_tier is not None:
                new = _TIER_NODE[learned_info.guarded_tier]
                if math_plan:
                    math_tier = new
                elif new != tier:
                    tier_reason += f"; learned router: {tier.value} -> {new.value}"
                    tier = new
            memory = None              # one learned layer at a time: routing memory is not read under this policy

        # P10 routing memory: may move the starting tier one step, BEFORE the budget fit (which always wins).
        influence = None
        rule_text_tier = tier
        if memory is not None:
            from neuroroute.learning.memory import decide
            if has_image:
                not_applicable, rule_tier = "image plans have one vision model; memory never changes them", None
            elif bare is not None:
                not_applicable, rule_tier = "bare arithmetic makes no model call; nothing to move", None
            else:
                not_applicable, rule_tier = None, (math_tier if math_plan else tier)
            neighbours, facts = memory.lookup(analysis.text, est.task_type, has_image)
            new_tier, influence = decide(
                rule_tier, neighbours, facts, store=memory.label, cfg=memory.cfg, not_applicable=not_applicable,
                category=cat, task_type=est.task_type, has_verifier=verify, code_min_tier=self.cfg.code_min_tier)
            if new_tier is not None:
                if math_plan:
                    math_tier = new_tier
                else:
                    tier_reason += f"; memory {influence.action}: {tier.value} -> {new_tier.value}"
                    tier = new_tier

        fit = self._fit(analysis, est, tier, math_tier, verify, top_k, budget)
        nodes, answer, plan_est, problems = fit["nodes"], fit["answer"], fit["estimate"], fit["problems"]
        verify, tier, math_tier = fit["verify"], fit["tier"], fit["math_tier"]
        if fit["verify_note"]:
            v_reason = fit["verify_note"]
        if fit["notes"]:
            tier_reason += "; " + "; ".join(fit["notes"])
        if learned_info is not None:
            if learned_info.applied:
                planned_tier = _NODE_TIER[math_tier if math_plan else tier]
                learned_info = learned_info.model_copy(update={"planned_tier": planned_tier})
                lam = learned_info.cost_penalty
                scores = ", ".join(f"{t} p={learned_info.p[t]:.2f} c=${learned_info.c[t]:.6f}"
                                   for t in learned_info.p)
                choice = f"{learned_info.rule_tier} -> {learned_info.planned_tier}"
                reason = (f"argmax p_t - lambda*c_t, lambda={lam:g}/USD ({learned_info.lambda_source}): {scores}; "
                          f"learned {learned_info.learned_tier}; {learned_info.reason}")
                if learned_info.planned_tier != learned_info.guarded_tier:
                    reason += f"; the budget fit then planned {learned_info.planned_tier}"
                near = ", ".join(learned_info.neighbours) or "none (prior only)"
                reason += (f"; nearest training questions: {near}"
                           " (p_t is a model estimate, not a calibrated probability)")
            else:
                choice, reason = "rules", learned_info.reason
            decisions.append(RoutingDecision(decision="learned_router", choice=choice, reason=reason))
            decisions.append(RoutingDecision(decision="memory", choice="not read",
                                             reason="policy learned: routing memory is not read (one learned "
                                                    "layer at a time)"))

        if influence is not None:
            if influence.rule_tier is not None:
                planned = math_tier if math_plan else tier
                changed = False
                if influence.memory_tier is not None:     # the same plan without memory, for comparison
                    base = self._fit(analysis, est, rule_text_tier, NodeType.llm_small, est.needs_verification,
                                     top_k, budget)
                    changed = [n.model_dump() for n in base["nodes"]] != [n.model_dump() for n in nodes]
                influence = influence.model_copy(update={"planned_tier": planned.value, "changed_plan": changed})
            choice = (f"{influence.action}: {influence.rule_tier} -> {influence.memory_tier}"
                      if influence.memory_tier else "no change")
            reason = influence.reason
            if influence.memory_tier and not influence.changed_plan:
                choice += " (undone by the budget fit)"
                reason += f"; the budget fit then planned {influence.planned_tier}, so the plan did not change"
            decisions.append(RoutingDecision(decision="memory", choice=choice, reason=reason))

        if has_image:
            model_decision = RoutingDecision(decision="model", choice="vision",
                                             reason="image input: only VISION_LLM may receive images")
        elif bare is not None:
            fb = max_tier(tier, NodeType.llm_medium).value
            model_decision = RoutingDecision(
                decision="model", choice="calculator only",
                reason=f"bare arithmetic: no model call when the calculator succeeds; if it fails, {fb} answers")
            decisions.append(RoutingDecision(
                decision="fast_path", choice="skip extract_expression",
                reason=f"input is only numbers/operators/parentheses/allowed functions after stripping "
                       f"'what is', 'calculate', '=' and '?': the calculator reads {bare!r} directly "
                       f"(saves the LLM extraction call)"))
            decisions.append(RoutingDecision(
                decision="fast_path", choice="template answer",
                reason="bare computation: on success the answer is '<expression> = <result>' "
                       "(saves the LLM phrasing call)"))
        elif est.needs_tool:
            fb = max_tier(max_tier(tier, NodeType.llm_medium), math_tier).value
            mem_note = " (tier from routing memory)" if math_tier != NodeType.llm_small else ""
            model_decision = RoutingDecision(
                decision="model", choice=f"{math_tier.value} + calculator",
                reason=f"math detected: {math_tier.value}{mem_note} extracts the expression, the calculator computes "
                       f"it; if the tool fails, {fb} answers directly")
        else:
            model_decision = RoutingDecision(decision="model", choice=tier.value, reason=tier_reason)
        decisions.insert(0, model_decision)
        if (audio := audio_decision(analysis)) is not None:
            decisions.insert(0, audio)

        decisions.append(RoutingDecision(decision="verification", choice="verify" if verify else "skip",
                                         reason=v_reason))
        budget_reason = (f"preset {preset}{' (request override)' if 'budget_preset' in overrides else ''}: "
                         f"plan estimate {plan_est.model_calls} calls, "
                         f"~{plan_est.input_tokens + plan_est.output_tokens} tokens, "
                         f"~${plan_est.cost_usd:.6f} at reference prices")
        if problems:
            budget_reason += f"; STILL OVER BUDGET ({'; '.join(problems)}) - runtime budget checks will stop early"
        if not plan_est.prices_known:
            budget_reason += "; some model prices unknown (default price used)"
        decisions.append(RoutingDecision(decision="budget", choice=preset, reason=budget_reason))

        return ExecutionPlan(
            plan_id=f"pl_{uuid.uuid4().hex[:8]}",
            request_id=request_id or f"req_{uuid.uuid4().hex[:10]}",
            complexity=PlanComplexity(score=est.score, category=cat, task_type=est.task_type),
            routing_decisions=decisions, nodes=nodes, answer_node=answer, budget=budget,
            estimate=plan_est, verification_required=verify, confidence_threshold=threshold,
            overrides=overrides, stopping_conditions=STOPPING_CONDITIONS, memory=influence,
            policy=policy, learned=learned_info,
        )


class DryRunResult(BaseModel):
    model_config = ConfigDict(extra="forbid")
    analysis: InputAnalysis
    estimate: ComplexityEstimate
    plan: ExecutionPlan
    model_calls_made: int = 0
    note: str = "dry run: plan only, no model was called"


def dry_run(text: str, image_b64: str | None = None, *, settings: Settings, prices: PriceTable | None = None,
            probe: RetrievalProbe | None = None, budget_preset: str | None = None,
            confidence_threshold: float | None = None, request_id: str | None = None,
            memory: "RoutingMemory | None" = None, use_memory_override: bool | None = None,
            cost_penalty: float | None = None, max_cost_usd: float | None = None,
            deadline_ms: int | None = None) -> DryRunResult:
    """Analyze -> estimate -> plan, without calling any model. With `memory`, routing memory is READ (never
    written) so the dry run shows what memory would change."""
    prices = prices or PriceTable.load(settings.pricing_path)
    analysis = analyze(text, image_b64, settings=settings.app.analyzer)
    est = estimate(analysis, settings.app.estimator, probe)
    plan = Planner(settings, prices).plan(analysis, est, request_id=request_id, budget_preset=budget_preset,
                                          confidence_threshold=confidence_threshold, memory=memory,
                                          use_memory_override=use_memory_override, cost_penalty=cost_penalty,
                                          max_cost_usd=max_cost_usd, deadline_ms=deadline_ms)
    return DryRunResult(analysis=analysis, estimate=est, plan=plan)
