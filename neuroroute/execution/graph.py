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

Reliability session: finalize also attaches
- error_info when no answer was produced: a plain title / explanation / what to try (core/errors.py), from the
  failed node's error type (a provider error wins over a budget stop, because it is the real cause);
- notes for an answer that worked but is worth a remark: retried with less thinking, answered by the backup
  model, cut off, not verified, no matching documents, calculator failed, stronger model failed, budget stop;
- a trace-log or routing-memory problem never blocks the answer: it is logged and becomes a note.

Session 2, audio: the analyze step checks the recording (format, size, WAV length: no call yet), asks the budget
whether ONE transcription fits (1 model call + its cost at reference prices), transcribes it with the AUDIO role and
charges it. The router then works on typed text + "\n\n" + transcript, exactly as if it had been typed. If nothing
usable was heard (no speech, transcription failed, too long, budget refused) the request stops right there: the plan
is only n0, no model runs after it, and termination_reason says why. Escalation reuses the transcript. Baselines
transcribe too (their own call), so Compare stays like-for-like. The audio bytes are never stored anywhere.
"""
from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, timezone
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph

from neuroroute.adapters.factory import create_adapter, create_audio_adapter
from neuroroute.analysis.analyzer import InputError, analyze, decode_image
from neuroroute.analysis.audio import decode_audio
from neuroroute.analysis.estimator import RetrievalProbe, estimate
from neuroroute.components.calculator import make_component as make_calculator
from neuroroute.components.retrieval import Retriever
from neuroroute.core.config import ConfigError, Settings, short_model_name
from neuroroute.core.errors import (FALLBACK_WHY, ErrorType, NoteType, error_info, note, provider_name)
from neuroroute.core.events import NULL_EMITTER, EventEmitter, EventType, OnEvent
from neuroroute.core.redact import redact
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import (CONFIDENCE_LABEL, LLM_NODE_TYPES, RETRIED_EMPTY_AFTER_REASONING,
                                     TRANSCRIBE_NODE_ID, AttemptRecord, AudioNodeInfo, BudgetAllocation,
                                     BudgetSnapshot, CallStatus, ComplexityEstimate, ConfidenceReport, Condition,
                                     ErrorInfo, EscalationRecord, ExecutionPlan, InputAnalysis, LLMTask, Mode,
                                     ModelRole, Note, NodeResult, NodeStatus, NodeType, PlanComplexity, PlanEstimate,
                                     RouteRequest, RoutingDecision, StopDecision, StopRule, StoppingCondition,
                                     TerminationReason, Trace)
from neuroroute.evaluation.confidence import ConfidenceEvaluator
from neuroroute.evaluation.escalation import HARD_MAX_ESCALATIONS, EscalationController
from neuroroute.execution.executor import AdapterFactory, ExecutionResult, Executor
from neuroroute.learning.live_confidence import LiveScorer, voc_applies
from neuroroute.learning.memory import RoutingMemory
from neuroroute.observability.tracing import TraceLogger
from neuroroute.planning.budget import BudgetManager
from neuroroute.planning.planner import (Planner, _Builder, audio_decision, effective_allocation, knob_overrides,
                                         transcribe_node)
from neuroroute.planning.registry import spec


ABSTAIN_MESSAGE = ("NeuroRoute could not produce an answer for this request ({reason}). "
                   "No answer is better than an invented one - {hint}.")
ABSTAIN_HINTS = {   # what the user can do about it, by termination reason
    "budget_exhausted": "please raise the budget",
    "deadline_exceeded": "please raise the latency deadline",
    "unrecoverable_error": "every model call failed (see the error field); please try again later",
    "empty_transcript": "no speech was heard in the recording; please record again closer to the microphone",
    "audio_too_long": "the recording is longer than allowed; please ask a shorter question",
}
# Transcription errors that keep their own (more useful) card; any other failure is "transcription_failed".
KEEP_TRANSCRIBE_ERRORS = {ErrorType.rate_limited.value, ErrorType.quota_exhausted.value, ErrorType.invalid_key.value,
                          ErrorType.model_not_found.value, ErrorType.missing_key.value}
ABSTAIN_HINT_DEFAULT = "please try again or raise the budget"
log = logging.getLogger(__name__)
RECURSION_LIMIT = 25      # LangGraph safety net on top of the 1-escalation cap
_TIER_NODE = {"small": NodeType.llm_small, "medium": NodeType.llm_medium, "strong": NodeType.llm_strong}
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
    notes: list[Note]                          # reliability: e.g. "routing memory was unavailable"
    audio_stop: TerminationReason | None       # Session 2: nothing usable was heard -> stop after n0
    emit: EventEmitter                         # Final Prompt 3: live run events (the null emitter = off)
    view_token_sha256: str | None              # Final Prompt 3: hash of the response's view token (public API)
    trace: Trace


ANSWER_NODE_TYPES = LLM_NODE_TYPES | {NodeType.vision}


def failure_info(node_results: list[NodeResult], reason: TerminationReason, budget: BudgetSnapshot | None,
                 error: str | None) -> ErrorInfo:
    """Why no answer was produced, in plain words. A failed model call (rate limit, timeout, bad key, ...) is the
    real cause even when the budget then refused an escalation, so it wins; then budget / deadline; else unknown."""
    failed = [r for r in node_results if r.status == NodeStatus.failed and r.error_type]
    failed.sort(key=lambda r: r.type in ANSWER_NODE_TYPES)       # answer nodes last = preferred
    if failed:
        r = failed[-1]
        return error_info(r.error_type or ErrorType.unknown, f"{r.node_id} {r.type.value}: {r.error or r.reason}",
                          retry_after_s=r.retry_after_s)
    stop_detail = "; ".join(budget.exhausted_reasons) if budget and budget.exhausted_reasons else (error or "")
    if reason == TerminationReason.budget_exhausted:
        return error_info(ErrorType.budget_exhausted, stop_detail)
    if reason == TerminationReason.deadline_exceeded:
        return error_info(ErrorType.deadline_exceeded, stop_detail)
    return error_info(ErrorType.unknown, error or reason.value)


def _steps(n: int) -> str:
    return f"{n} step" if n == 1 else f"{n} steps"


def _bar(score: float | None, threshold: float) -> str:
    if score is None:
        return f"there is no answer to score against the {threshold:.2f} bar"
    word = "above" if score > threshold else ("at" if score == threshold else "below")
    return f"confidence {score:.2f} is {word} the {threshold:.2f} bar"


def stop_decision(reason: TerminationReason, *, adaptive: bool, score: float | None, threshold: float | None,
                  verdict: str | None, steps: int, escalations: int, max_escalations: int,
                  budget: BudgetSnapshot | None, budget_problems: list[str],
                  voc_sentence: str | None = None) -> StopDecision:
    """Final Prompt 3 stop ledger: the termination reason the existing logic already chose, explained with the
    numbers behind it. Pure bookkeeping: it never changes what the router did."""
    th = threshold if threshold is not None else 0.0
    nums: dict = {"confidence": score, "threshold": threshold, "steps": steps, "escalations": escalations,
                  "max_escalations": max_escalations, "verifier_verdict": verdict}
    if budget is not None:
        a = budget.allocation
        nums.update({"estimated_cost_usd": budget.estimated_cost_usd, "max_cost_usd": a.max_cost_usd,
                     "model_calls_used": budget.model_calls_used, "max_model_calls": a.max_model_calls,
                     "elapsed_ms": round(budget.elapsed_ms, 1), "deadline_ms": a.latency_deadline_ms})
    R = TerminationReason
    if reason == R.confidence_met:
        if verdict == "supported":
            rule = StopRule.verified
            text = f"Stopped: the verifier supported the answer and {_bar(score, th)} after {_steps(steps)}."
        else:
            rule = StopRule.confident_enough
            text = f"Stopped: {_bar(score, th)} after {_steps(steps)}."
    elif reason == R.max_escalations_reached:
        rule = StopRule.max_escalations_reached
        plural = "escalation was" if max_escalations == 1 else "escalations were"
        text = (f"Stopped: {_bar(score, th)}, and the {max_escalations} allowed {plural} already used "
                f"({_steps(steps)}).")
    elif reason == R.budget_exhausted:
        rule = StopRule.budget_exhausted
        why = "; ".join(budget_problems) if budget_problems else "no budget left"
        used = (f"; ${budget.estimated_cost_usd:.6f} of ${budget.allocation.max_cost_usd:g} and "
                f"{budget.model_calls_used} of {budget.allocation.max_model_calls} model calls used"
                if budget is not None else "")
        text = f"Stopped: the budget could not pay for the next step ({why}){used}."
    elif reason == R.deadline_exceeded:
        rule = StopRule.deadline_reached
        text = (f"Stopped: the time limit of {budget.allocation.latency_deadline_ms / 1000:.1f} s was reached "
                f"({budget.elapsed_ms / 1000:.1f} s used)." if budget is not None
                else "Stopped: the time limit was reached.")
    elif reason == R.not_worth_escalating:          # Final Prompt 6 (policy learned+voc)
        rule = StopRule.not_worth_it
        text = f"Stopped: {voc_sentence or 'a higher tier would not be worth its cost at this setting.'}"
    elif reason == R.no_fix_available:
        rule = StopRule.no_better_option
        text = f"Stopped: {_bar(score, th)}, but no escalation step could change anything."
    elif reason == R.baseline_complete:
        rule = StopRule.fixed_pipeline
        text = "Stopped: the fixed pipeline ran its one plan; it has no confidence check."
    else:
        rule = StopRule.error
        text = {R.unrecoverable_error: "Stopped: every model call failed, so there is no answer (see the error).",
                R.empty_transcript: "Stopped: no speech was heard in the recording, so no model ran after it.",
                R.audio_too_long: "Stopped: the recording is longer than allowed, so no model ran after it.",
                }.get(reason, f"Stopped: {reason.value.replace('_', ' ')}.")
    if not adaptive and rule in (StopRule.confident_enough, StopRule.verified):
        rule = StopRule.fixed_pipeline       # defensive: baselines never use the confidence rules
    return StopDecision(rule=rule, termination_reason=reason.value, sentence=text, numbers=nums)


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
        self.scorer = LiveScorer(settings, self.planner, self.retriever)    # Final Prompt 6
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
        emit = state.get("emit") or NULL_EMITTER
        cap = min(HARD_MAX_ESCALATIONS, state["initial_plan"].budget.max_escalations)
        why = None
        voc = report.voc if report.voc is not None and report.voc.decides else None   # Final Prompt 6
        if voc is None and report.accepted:
            why = "answer accepted"
        elif voc is not None and not voc.escalate:
            why = f"value of computation: {voc.sentence}"
        elif state.get("audio_stop") is not None:
            why = "nothing usable was heard in the recording"
        elif not self.settings.app.escalation.enabled:
            why = "escalation is switched off in the settings"
        elif state["executions"][-1].stopped_reason:            # budget/deadline ran out mid-plan
            why = f"execution stopped early: {state['executions'][-1].stopped_reason}"
        elif state.get("escalation_count", 0) >= cap:
            why = f"the {cap} allowed escalation(s) already used"
        if why is not None:
            emit(EventType.escalation_decision, {"escalate": False, "reason": why,
                                                 "escalations_used": state.get("escalation_count", 0),
                                                 "max_escalations": cap})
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
        if req.audio_b64:
            out = self._analyze_audio(req)
        else:
            a = analyze(req.text, req.image_b64, settings=self.settings.app.analyzer)
            out = {"analysis": a, "estimate": estimate(a, self.settings.app.estimator, self.probe)}
        self._emit_analysis(state.get("emit") or NULL_EMITTER, out["analysis"], out["estimate"])
        return out

    @staticmethod
    def _emit_analysis(emit: EventEmitter, a: InputAnalysis, est: ComplexityEstimate) -> None:
        """Counts and categories only: never the prompt text."""
        if not emit.active:
            return
        emit(EventType.analysis, {"modalities": [m.value for m in a.modalities], "has_image": a.has_image,
                                  "has_audio": a.has_audio, "word_count": a.word_count,
                                  "sub_question_count": a.sub_question_count,
                                  "transcribed": a.transcription is not None})
        emit(EventType.estimate, {"score": est.score, "category": est.category.value,
                                  "task_type": est.task_type.value, "needs_retrieval": est.needs_retrieval,
                                  "needs_tool": est.needs_tool, "needs_verification": est.needs_verification,
                                  "retrieval_probe": est.retrieval_probe,
                                  "features": [{"name": f.name, "weight": f.weight} for f in est.features],
                                  "reasons": est.reasons})

    def allocation(self, req: RouteRequest) -> BudgetAllocation:
        cfg = self.settings.app
        preset = req.budget_preset or self.settings.default_budget_preset
        if preset not in cfg.budgets:
            raise ConfigError(f"unknown budget preset {preset!r}; use one of {sorted(cfg.budgets)}")
        return effective_allocation(BudgetAllocation(preset=preset, **cfg.budgets[preset].model_dump()),
                                    req.max_cost_usd, req.deadline_ms)

    def _analyze_audio(self, req: RouteRequest) -> dict:
        """Session 2: check -> budget check -> transcribe -> analyze the text. Returns the analysis, the estimate,
        the budget (the transcription is already charged to it) and audio_stop when the request must stop here."""
        cfg, an = self.settings.app.audio, self.settings.app.analyzer
        typed = (req.text or "").strip()
        # Everything that can be refused for free is refused BEFORE the (paid) transcription.
        if len(typed) > an.max_text_chars:
            raise InputError(f"text is {len(typed)} characters; the limit is {an.max_text_chars}",
                             kind="input_too_long", limit=an.max_text_chars, length=len(typed))
        if req.image_b64:
            decode_image(req.image_b64, an.max_image_bytes)
        audio = decode_audio(req.audio_b64 or "", req.audio_format, cfg)
        if problems := self.settings.audio_problems():
            raise InputError("voice input is not set up on this server: " + "; ".join(problems),
                             kind="audio_not_configured")
        budget = BudgetManager(self.allocation(req), self.prices)
        model = self.settings.model_for(ModelRole.audio)
        price, _ = self.prices.audio_lookup(model)
        guess_s = self.prices.billed_seconds(model, audio.duration_s if audio.duration_s is not None
                                             else cfg.max_seconds)
        afford = budget.can_afford(PlanEstimate(model_calls=1, input_tokens=0, output_tokens=0,
                                                cost_usd=self.prices.audio_reference_cost(model, guess_s)[0]))
        info = AudioNodeInfo(audio_format=audio.fmt, audio_bytes=audio.size, duration_s=audio.duration_s or 0.0)
        stop: TerminationReason | None = None
        transcript = ""
        if not afford.ok:
            reason = "budget exhausted - " + "; ".join(afford.reasons)
            node = NodeResult(node_id=TRANSCRIBE_NODE_ID, type=NodeType.transcribe, status=NodeStatus.skipped,
                              reason=reason, model=model, audio=info)
            stop = TerminationReason.budget_exhausted
        else:
            r = create_audio_adapter(self.settings).transcribe(
                audio.data, audio.filename, audio.fmt, no_speech_prob=cfg.no_speech_prob,
                min_billed_s=price.min_billed_s, language=cfg.language)
            cost = budget.charge_transcription(r)
            text = (r.text or "").strip()
            words = len(text.split())
            info = info.model_copy(update={"duration_s": r.duration_s, "billed_s": r.billed_s, "word_count": words,
                                           "no_speech": r.no_speech, "transcript": redact(text)})
            common = dict(node_id=TRANSCRIBE_NODE_ID, type=NodeType.transcribe, model=r.model,
                          model_label=short_model_name(r.model), latency_ms=r.latency_ms, cost_usd=round(cost, 8),
                          retry_after_s=r.retry_after_s, output_summary=redact(" ".join(text.split())[:200]),
                          audio=info)
            if r.status != CallStatus.ok:
                kind = r.error_type if r.error_type in KEEP_TRANSCRIBE_ERRORS else ErrorType.transcription_failed.value
                node = NodeResult(status=NodeStatus.failed, reason="transcription failed", error=redact(r.error or ""),
                                  error_type=kind, **common)
                stop = TerminationReason.unrecoverable_error
            elif r.no_speech:
                node = NodeResult(status=NodeStatus.failed, reason="no speech heard: no model runs after it",
                                  error=f"empty transcript ({r.segments} segments; silent or too quiet)",
                                  error_type=ErrorType.empty_transcript.value, **common)
                stop = TerminationReason.empty_transcript
            elif audio.duration_s is None and r.duration_s > cfg.max_seconds:
                node = NodeResult(status=NodeStatus.failed, reason="recording too long: no model runs after it",
                                  error=f"the recording is {r.duration_s:.1f} s long; the limit is "
                                        f"{cfg.max_seconds:g} s", error_type=ErrorType.audio_too_long.value, **common)
                stop = TerminationReason.audio_too_long
            else:
                node = NodeResult(status=NodeStatus.executed,
                                  reason=f"heard {words} words in {r.duration_s:.1f} s of audio "
                                         f"(billed {r.billed_s:g} s) - routed as text from here", **common)
                transcript = text
        routed = "\n\n".join(t for t in (typed, transcript) if t)
        a = analyze(routed, req.image_b64, settings=an, has_audio=True, typed_text=typed,
                    transcript=transcript or None)
        a.transcription = node
        return {"analysis": a, "estimate": estimate(a, self.settings.app.estimator, self.probe), "budget": budget,
                "audio_stop": stop}

    def _preflight(self, plan: ExecutionPlan) -> None:
        """With mock off, fail early and clearly if a model the plan needs has no key/model configured."""
        if self.settings.mock:
            return
        problems: list[str] = []
        for node in plan.nodes:
            role = spec(node.type).role
            if role is not None:
                if role == ModelRole.vision and self.settings.role_problems(role):
                    raise InputError("this request has an image, but the vision model (VISION_LLM) is not set up: "
                                     + "; ".join(self.settings.role_problems(role)), kind="image_invalid")
                problems += [p for p in self.settings.role_problems(role) if p not in problems]
        if problems:
            raise ConfigError("; ".join(problems))

    def _plan(self, state: RouteState) -> dict:
        req = state["request"]
        notes = list(state.get("notes") or [])
        memory = state.get("memory")

        def make(mem: RoutingMemory | None) -> ExecutionPlan:
            return self.planner.plan(state["analysis"], state["estimate"], request_id=req.request_id,
                                     budget_preset=req.budget_preset, confidence_threshold=req.confidence_threshold,
                                     memory=mem, use_memory_override=req.use_memory, cost_penalty=req.cost_penalty,
                                     max_cost_usd=req.max_cost_usd, deadline_ms=req.deadline_ms)
        try:
            plan = make(memory)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            if memory is None:
                raise
            # A broken / unreadable memory file must not block the answer: plan without it, and say so.
            log.warning("routing memory: could not read %s: %s", memory.path, exc)
            notes.append(note(NoteType.memory_unavailable, f"{type(exc).__name__}: {exc}"))
            memory = None
            plan = make(None)
        self._preflight(plan)
        (state.get("emit") or NULL_EMITTER)(EventType.plan, {"plan": plan.model_dump(mode="json")})
        budget = state.get("budget") or BudgetManager(plan.budget, self.prices)   # audio: transcription charged
        return {"plan": plan, "initial_plan": plan, "amended_plan": None, "memory": memory, "notes": notes,
                "budget": budget, "executions": [], "evaluations": [],
                "escalation_count": 0, "escalations": [], "stop": None}

    def _execute(self, state: RouteState) -> dict:
        result = self.executor.run(state["plan"], state["analysis"], state["budget"], state.get("emit"))
        return {"executions": [*state.get("executions", []), result]}

    def _evaluate(self, state: RouteState) -> dict:
        report = self.evaluator.evaluate(state["plan"], state["executions"][-1], state["analysis"].text)
        report = self._with_learned(state, report)
        (state.get("emit") or NULL_EMITTER)(EventType.confidence, {
            "plan_id": report.plan_id, "score": report.score, "threshold": report.threshold,
            "accepted": report.accepted, "failed_signals": report.failed_signals,
            "blocking_failures": report.blocking_failures, "label": report.label,
            "learned": report.learned.model_dump(mode="json") if report.learned else None,
            "voc": report.voc.model_dump(mode="json") if report.voc else None})
        return {"evaluations": [*state.get("evaluations", []), report]}

    def _with_learned(self, state: RouteState, report: ConfidenceReport) -> ConfidenceReport:
        """Final Prompt 6: attach the learned confidence (and, when an escalation is still possible, the VoC
        arithmetic) to the v1 report. Policy learned+voc: they DECIDE (high_risk, images and bare arithmetic keep
        the v1 rules). Other policies: information only, and only when the model file exists; a failure there is
        logged and ignored, so it can never block an answer."""
        decides = self.settings.policy == "learned+voc"
        if not decides and not self.planner.has_confidence_model():
            return report
        if state.get("mode", Mode.adaptive) != Mode.adaptive or state.get("audio_stop") is not None:
            return report
        try:
            from neuroroute.components.calculator import bare_expression
            plan, ex, analysis = state["plan"], state["executions"][-1], state["analysis"]
            applies, _ = voc_applies(plan, analysis, bare_expression(analysis.text) is not None)
            lc, pred, tier = self.scorer.score(plan, ex, analysis, state["estimate"], decides=decides and applies)
            if lc is None:
                return report
            cap = min(HARD_MAX_ESCALATIONS, state["initial_plan"].budget.max_escalations)
            voc = None
            if applies and state.get("escalation_count", 0) < cap:
                voc = self.scorer.voc(analysis, tier, lc.probability, pred, preset=plan.budget.preset,
                                      requested=state["request"].cost_penalty, decides=decides)
            return report.model_copy(update={"learned": lc, "voc": voc})
        except Exception as exc:   # noqa: BLE001 - information only under v1 / learned
            if decides:
                raise
            log.warning("learned confidence (information only) failed: %s: %s", type(exc).__name__, exc)
            return report

    def _escalate(self, state: RouteState) -> dict:
        voc = state["evaluations"][-1].voc
        target = (_TIER_NODE[voc.choice] if voc is not None and voc.decides and voc.choice else None)
        decision = self.escalator.decide(state["plan"], state["executions"][-1], state["evaluations"][-1],
                                         state["budget"], state.get("escalation_count", 0), target_tier=target)
        update: dict[str, Any] = {"escalations": [*state.get("escalations", []), decision.record]}
        (state.get("emit") or NULL_EMITTER)(EventType.escalation_decision, {
            "escalate": decision.amended_plan is not None, **decision.record.model_dump(mode="json"),
            "amended_plan": decision.amended_plan.model_dump(mode="json") if decision.amended_plan else None})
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
        if reports and reports[0].voc is not None and reports[0].voc.decides:
            # Final Prompt 6 (learned+voc): the answer with the higher learned confidence (ties: the later one)
            return max(scored, key=lambda ir: (ir[1].learned.probability if ir[1].learned else -1.0, ir[0]))[0]
        return max(scored, key=lambda ir: (ir[1].accepted, ir[1].score or 0.0, ir[0]))[0]

    @staticmethod
    def _termination(state: RouteState, best: int | None) -> TerminationReason:
        execs = state["executions"]
        reports = state.get("evaluations", [])
        if state.get("audio_stop") is not None:
            return state["audio_stop"]
        first_voc = reports[0].voc if reports else None
        if (best is not None and first_voc is not None and first_voc.decides and not first_voc.escalate
                and state.get("escalation_count", 0) == 0 and not (execs and execs[-1].stopped_reason)):
            return TerminationReason.not_worth_escalating       # Final Prompt 6: VoC (not the heuristic) said stop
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

    @staticmethod
    def _notes(state: RouteState, chosen: ExecutionResult | None, reason: TerminationReason) -> list[Note]:
        """Small remarks on an answer that worked (never alarming; the answer itself stays as it is)."""
        notes = list(state.get("notes") or [])
        execs = state.get("executions", [])
        if chosen is None or chosen.answer is None:
            return notes
        plan = state["amended_plan"] if (state.get("amended_plan") is not None
                                         and chosen.plan_id == state["amended_plan"].plan_id) else state["initial_plan"]
        by_id = {r.node_id: r for r in chosen.node_results}
        executed = [r for r in chosen.node_results if r.status == NodeStatus.executed]
        if any(r.retried_reason == RETRIED_EMPTY_AFTER_REASONING for r in executed):
            r = next(r for r in executed if r.retried_reason == RETRIED_EMPTY_AFTER_REASONING)
            efforts = " -> ".join(a.reasoning_effort or "default" for a in r.effort_attempts)
            notes.append(note(NoteType.retried_lower_effort, f"{r.node_id}: {efforts}"))
        for r in executed:
            if r.fallback_from:
                notes.append(note(NoteType.fallback_used, f"{r.node_id}: {r.fallback_from} -> {r.fallback_to}",
                                  to=provider_name(r.fallback_to), frm=provider_name(r.fallback_from),
                                  why=FALLBACK_WHY.get(r.fallback_reason or "", "unavailable")))
        answer_result = by_id.get(chosen.answer_node or "")
        if answer_result is not None and answer_result.truncated:
            notes.append(note(NoteType.truncated, f"{answer_result.node_id}: finish_reason length"))
        for n in plan.nodes:
            r = by_id.get(n.id)
            if r is None:
                continue
            if n.type == NodeType.verify and not chosen.node_data.get(n.id, {}).get("verdict"):
                notes.append(note(NoteType.not_verified, f"{n.id}: {r.error or r.reason}"))
            elif n.type == NodeType.retrieve and (r.status == NodeStatus.failed or (
                    r.status == NodeStatus.executed and not chosen.node_data.get(n.id, {}).get("relevant"))):
                notes.append(note(NoteType.retrieval_empty, f"{n.id}: {r.error or r.reason}"))
            elif n.type == NodeType.calculator and r.status == NodeStatus.failed:
                notes.append(note(NoteType.calculator_failed, f"{n.id}: {r.error or r.reason}"))
        if len(execs) > 1 and chosen is execs[0] and execs[-1].answer is None:
            info = failure_info(execs[-1].node_results, reason, None, execs[-1].stopped_reason)
            notes.append(note(NoteType.escalation_failed, info.detail, reason=info.title))
        elif reason == TerminationReason.budget_exhausted:
            esc = state.get("escalations") or []
            why = (esc[-1].budget_problems or [esc[-1].reason]) if esc else [chosen.stopped_reason or "budget"]
            notes.append(note(NoteType.budget_exhausted, "; ".join(why),
                              reason="the cost limit was reached"))
        return notes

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
            if reports and reports[0].voc is not None and reports[0].voc.decides and report and report.learned:
                # Final Prompt 6 (learned+voc): "low confidence" = the deciding (learned) confidence is under the bar
                accepted = report.learned.probability >= report.threshold and not report.blocking_failures
        else:
            chosen = execs[-1] if execs else None
            report = None
            accepted = bool(chosen and chosen.answer is not None)
            if state.get("audio_stop") is not None:
                reason = state["audio_stop"]
            elif chosen and chosen.stopped_reason:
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

        best_i = next((i for i, e in enumerate(execs) if e is chosen), None)
        if adaptive:
            problems = list(state["escalations"][-1].budget_problems) if state.get("escalations") else []
        else:
            problems = []
        if not problems:
            problems = list(snap.exhausted_reasons) or ([chosen.stopped_reason] if chosen and chosen.stopped_reason
                                                        else [])
        decision = stop_decision(
            reason, adaptive=adaptive, score=report.score if report else None,
            threshold=report.threshold if report else None,
            verdict=attempts[best_i].verifier_verdict if best_i is not None else None, steps=len(execs),
            escalations=state.get("escalation_count", 0),
            max_escalations=min(HARD_MAX_ESCALATIONS, state["initial_plan"].budget.max_escalations),
            budget=snap, budget_problems=problems,
            voc_sentence=reports[0].voc.sentence if adaptive and reports and reports[0].voc else None)
        (state.get("emit") or NULL_EMITTER)(EventType.stop, decision.model_dump(mode="json"))

        trace = Trace(
            request_id=state["initial_plan"].request_id,
            timestamp=datetime.now(timezone.utc).isoformat(timespec="milliseconds"),
            mode=mode, mock=self.settings.mock, input_text=state["analysis"].text, has_image=state["analysis"].has_image,
            has_audio=state["analysis"].has_audio,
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
            error_info=failure_info(node_results, reason, snap, error) if chosen is None or chosen.answer is None
            else None,
            notes=self._notes(state, chosen, reason),
            stop_decision=decision, view_token_sha256=state.get("view_token_sha256"),
        )
        try:
            self.tracer.write(trace)
        except OSError as exc:                    # never block the answer on the trace log
            log.warning("trace log: could not write trace %s: %s", trace.request_id, exc)
            trace.notes.append(note(NoteType.trace_write_failed, f"{type(exc).__name__}: {exc}"))
        memory = state.get("memory")
        if adaptive and memory is not None:       # P10: after the trace is written; failed requests are skipped
            try:
                memory.remember(trace)
            except (OSError, ValueError) as exc:  # the answer is already final; a disk problem must not lose it
                log.warning("routing memory: could not write %s: %s", memory.path, exc)
                trace.notes.append(note(NoteType.memory_unavailable, f"{type(exc).__name__}: {exc}"))
        return {"trace": trace}

    # ------------------------------------------------------------ public API
    def memory_for(self, req: RouteRequest, memory: RoutingMemory | None = None) -> RoutingMemory | None:
        """The memory store this request uses, or None when memory is off for it."""
        use = req.use_memory if req.use_memory is not None else self.settings.app.memory.enabled
        return (memory or self.memory) if use else None

    def route(self, req: RouteRequest, *, memory: RoutingMemory | None = None,
              on_event: OnEvent | None = None, view_token_sha256: str | None = None) -> Trace:
        """Adaptive routing. `memory` replaces the default store (the benchmark's per-run file).
        on_event (Final Prompt 3, optional): receives the run's RunEvents live; None = nothing changes."""
        started = time.perf_counter()
        emit = EventEmitter(on_event, started=started)
        emit(EventType.run_started, {"mode": Mode.adaptive.value, "request_id": req.request_id,
                                     "mock": self.settings.mock, "policy": self.settings.policy})
        try:
            state = self.graph.invoke({"request": req, "mode": Mode.adaptive, "started": started,
                                       "memory": self.memory_for(req, memory), "emit": emit,
                                       "view_token_sha256": view_token_sha256},
                                      config={"recursion_limit": RECURSION_LIMIT})
        except Exception as exc:
            emit(EventType.error, {"error_type": type(exc).__name__, "detail": redact(str(exc))[:500]})
            raise
        return state["trace"]

    def baseline_plan(self, mode: Mode, analysis: InputAnalysis, est: ComplexityEstimate, req: RouteRequest) -> ExecutionPlan:
        """Fixed pipeline: always retrieve top-k -> STRONG_LLM (VISION_LLM for images); no tool/verifier/escalation.
        baseline_medium / baseline_small are the same with MEDIUM_LLM / SMALL_LLM."""
        cfg = self.settings.app
        budget = self.allocation(req)
        preset = budget.preset
        if analysis.has_image:
            answer_type = NodeType.vision
        else:
            answer_type = BASELINE_NODE[mode]
        decisions = [RoutingDecision(
            decision="mode", choice=mode.value,
            reason=f"fixed pipeline: always retrieve top-k -> {answer_type.value}; no tool, verifier or escalation")]
        t = analysis.transcription
        if t is not None and t.status != NodeStatus.executed:       # Session 2: nothing usable was heard
            nodes, answer = [transcribe_node(analysis)], TRANSCRIBE_NODE_ID
        else:
            b = _Builder(analysis)       # audio: n0 transcribe first (the fixed pipeline transcribes too)
            rid = b.add(NodeType.retrieve, top_k=cfg.planner.retrieval_top_k["default"])
            answer = b.add(answer_type, [rid], Condition.always, task=LLMTask.answer, use_context_from=rid)
            nodes = b.nodes
        if (audio := audio_decision(analysis)) is not None:
            decisions.append(audio)
        return ExecutionPlan(
            plan_id=f"pl_{uuid.uuid4().hex[:8]}", request_id=req.request_id or f"req_{uuid.uuid4().hex[:10]}",
            mode=mode, complexity=PlanComplexity(score=est.score, category=est.category, task_type=est.task_type),
            routing_decisions=decisions, nodes=nodes, answer_node=answer, budget=budget,
            estimate=self.planner.estimate_nodes(nodes), verification_required=False,
            confidence_threshold=cfg.confidence.threshold_for("default"),
            overrides={**({"budget_preset": req.budget_preset} if req.budget_preset else {}),
                       **knob_overrides(req.max_cost_usd, req.deadline_ms)},
            stopping_conditions=[StoppingCondition.budget_exhausted, StoppingCondition.unrecoverable_error],
        )

    def baseline(self, req: RouteRequest, mode: Mode, *, on_event: OnEvent | None = None,
                 view_token_sha256: str | None = None) -> Trace:
        if mode in (Mode.adaptive, Mode.adaptive_memory):
            raise ValueError("baseline mode must be one of " + ", ".join(m.value for m in BASELINE_NODE))
        started = time.perf_counter()
        emit = EventEmitter(on_event, started=started)
        emit(EventType.run_started, {"mode": mode.value, "request_id": req.request_id, "mock": self.settings.mock,
                                     "policy": "fixed pipeline"})
        try:
            return self._baseline(req, mode, started, emit, view_token_sha256)
        except Exception as exc:
            emit(EventType.error, {"error_type": type(exc).__name__, "detail": redact(str(exc))[:500]})
            raise

    def _baseline(self, req: RouteRequest, mode: Mode, started: float, emit: EventEmitter,
                  view_token_sha256: str | None = None) -> Trace:
        state: RouteState = {"request": req, "mode": mode, "started": started, "emit": emit,
                             "view_token_sha256": view_token_sha256}
        state.update(self._analyze(state))
        plan = self.baseline_plan(mode, state["analysis"], state["estimate"], req)
        self._preflight(plan)
        emit(EventType.plan, {"plan": plan.model_dump(mode="json")})
        state.update({"plan": plan, "initial_plan": plan, "amended_plan": None,
                      "budget": state.get("budget") or BudgetManager(plan.budget, self.prices), "executions": [],
                      "escalation_count": 0, "escalations": []})
        state.update(self._execute(state))
        state["evaluation"] = {"accepted": state["executions"][-1].answer is not None,
                               "reason": "fixed pipeline: no confidence check, no escalation"}
        state.update(self._finalize(state))
        return state["trace"]
