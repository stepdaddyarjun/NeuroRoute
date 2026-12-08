"""POST /plan/live (Final Prompt 3): the $0 instant plan preview the website asks for on every keystroke.

NO model is ever called here: it runs only the analyzer, the rule-based estimator (with the local BM25 probe), the
planner (without routing memory) and, when its model file exists, the learned
router's prediction. Output:
- score, category, reasons, and for each fired feature the character SPANS of the words that fired it;
- the plan: nodes, edges, layers (nodes in the same layer can run in parallel). Routing memory is NOT read (speed:
  with 5,000 records the lookup took the p95 to ~108 ms, the target is 30 ms); when the request is sent, similar past
  requests may still move the tier by one step (the response says so in memory_note);
- estimated cost (planner token estimates x reference prices) and estimated latency (sum of per-call p50s from
  config/latency_priors.yaml, measured in final-1) for this plan AND for always-strong;
- budget_feasible + a plain sentence when the budget can't cover a safe answer;
- the learned router's view (p_t, c_t, chosen tier, lambda, the 3 nearest TRAINING questions with their real per-tier
  outcomes). Under the default policy v1 this panel is information only: routing uses the rules.
Every number here is an ESTIMATE, labelled as such. User text never leaves this function (the neighbours shown are
dataset questions from the training split, never user text).
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import yaml
from pydantic import AliasChoices, BaseModel, ConfigDict, Field

from neuroroute.analysis.analyzer import _NUMBER, _SUBQ_JOINER, MARKERS, analyze
from neuroroute.analysis.estimator import RetrievalProbe, estimate
from neuroroute.components.calculator import bare_expression
from neuroroute.core.config import ROOT, ConfigError, Settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import (FALLBACK_CONDITIONS, TRANSCRIBE_NODE_ID, AudioNodeInfo, ComplexityCategory,
                                     ComplexityEstimate, Condition, FeatureHit, InputAnalysis, LLMTask, Modality,
                                     ModelRole, NodeResult, NodeStatus, NodeType, PlanNode, TaskType)
from neuroroute.planning.planner import Planner, _Builder

LATENCY_PRIORS_PATH = ROOT / "config" / "latency_priors.yaml"
MAX_LIVE_CHARS = 2000
ESTIMATE_LABEL = "estimated (planner token estimates x reference prices; latency = sum of final-1 per-call p50s)"

# feature name -> analyzer marker patterns whose matches fired it
FEATURE_MARKERS: dict[str, tuple[str, ...]] = {
    "math": ("math_expression", "math_word"),
    "multi_step": ("multi_step",), "multi_step_extra": ("multi_step",),
    "high_stakes_domain": ("high_stakes_domain",), "high_stakes_intent": ("high_stakes_intent",),
    "code": ("code",), "generative_task": ("generative_task",), "ambiguity": ("ambiguity",),
    "retrieval": ("document",),
}


class PlanLiveRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    text: str = Field(default="", max_length=MAX_LIVE_CHARS)
    has_image: bool = False
    has_audio: bool = False
    budget_preset: str | None = Field(default=None, max_length=32)
    max_cost_usd: float | None = Field(default=None, ge=0.0001, le=0.01)
    deadline_ms: int | None = Field(default=None, ge=1000, le=60000)
    lambda_: float | None = Field(default=None, ge=0.0, le=100000.0,
                                  validation_alias=AliasChoices("lambda", "cost_penalty"), serialization_alias="lambda")


def load_latency_priors(path: Path = LATENCY_PRIORS_PATH) -> dict[str, dict]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    return dict(data.get("node_types") or {})


# ---------------------------------------------------------------- spans

def _spans(pattern: re.Pattern[str], text: str) -> list[tuple[int, int]]:
    out = []
    for m in pattern.finditer(text):
        raw = m.group(0)
        lead = len(raw) - len(raw.lstrip())
        end = m.end() - (len(raw) - len(raw.rstrip()))
        if end > m.start() + lead:
            out.append((m.start() + lead, end))
    return out


def feature_spans(text: str, features: list[FeatureHit], offset: int = 0) -> list[FeatureHit]:
    """Each fired feature with the [start, end) character positions of the words that fired it (in the text the
    analyzer saw; `offset` shifts them back into the caller's original text)."""
    out = []
    for f in features:
        spans: list[tuple[int, int]] = []
        for name in FEATURE_MARKERS.get(f.name, ()):
            spans += _spans(MARKERS[name], text)
        if f.name == "many_numbers":
            spans += _spans(_NUMBER, text)
        elif f.name == "several_questions":
            spans += [(m.start(), m.end()) for m in re.finditer(r"\?", text)] + _spans(_SUBQ_JOINER, text)
        spans = sorted({(s + offset, e + offset) for s, e in spans})
        out.append(f.model_copy(update={"spans": spans}))
    return out


# ---------------------------------------------------------------- plan shape helpers

def layers(nodes: list[PlanNode]) -> list[list[str]]:
    depth: dict[str, int] = {}
    by_id = {n.id: n for n in nodes}

    def d(nid: str) -> int:
        if nid not in depth:
            deps = by_id[nid].depends_on
            depth[nid] = 0 if not deps else 1 + max(d(x) for x in deps)
        return depth[nid]

    for n in nodes:
        d(n.id)
    out: list[list[str]] = [[] for _ in range(max(depth.values()) + 1)] if depth else []
    for n in nodes:
        out[depth[n.id]].append(n.id)
    return out


def edges(nodes: list[PlanNode]) -> list[dict[str, str]]:
    return [{"from": dep, "to": n.id, "condition": n.condition.value} for n in nodes for dep in n.depends_on]


def latency_estimate(nodes: list[PlanNode], priors: dict[str, dict]) -> dict[str, Any]:
    """Sum of p50 per call along the primary path (fallback branches excluded), from final-1 measurements."""
    total = 0.0
    missing: list[str] = []
    for n in nodes:
        if n.condition in FALLBACK_CONDITIONS or n.type == NodeType.transcribe:
            continue
        p = priors.get(n.type.value)
        if p is None:
            missing.append(n.type.value)
            continue
        total += float(p.get("p50_ms", 0.0))
    return {"p50_ms": round(total, 1), "missing_priors": sorted(set(missing))}


def _preview_analysis(text: str, has_image: bool, has_audio: bool, settings: Settings,
                      prices: PriceTable) -> InputAnalysis:
    an = settings.app.analyzer
    if text:
        a = analyze(text, None, settings=an)
    else:
        a = InputAnalysis(text="", modalities=[], word_count=0, sub_question_count=0)
    update: dict[str, Any] = {}
    if has_image:
        update.update(has_image=True, image_mime="image (not sent yet)", modalities=[*a.modalities, Modality.image])
    if has_audio:
        model = settings.roles[ModelRole.audio].model
        billed = prices.billed_seconds(model, 0.0)
        node = NodeResult(node_id=TRANSCRIBE_NODE_ID, type=NodeType.transcribe, status=NodeStatus.executed,
                          reason="preview: the recording is transcribed when you send it",
                          audio=AudioNodeInfo(audio_format="unknown", billed_s=billed))
        update.update(has_audio=True, typed_text=text, modalities=[*update.get("modalities", a.modalities),
                                                                   Modality.audio])
        a = a.model_copy(update=update)
        a.transcription = node
        return a
    return a.model_copy(update=update) if update else a


def always_strong_nodes(analysis: InputAnalysis, settings: Settings) -> list[PlanNode]:
    """The fixed strong pipeline's nodes (same shape as /baseline?mode=baseline_strong)."""
    b = _Builder(analysis)
    rid = b.add(NodeType.retrieve, top_k=settings.app.planner.retrieval_top_k["default"])
    b.add(NodeType.vision if analysis.has_image else NodeType.llm_strong, [rid], Condition.always,
          task=LLMTask.answer, use_context_from=rid)
    return b.nodes


# ---------------------------------------------------------------- learned panel

def learned_panel(model, analysis: InputAnalysis, est: ComplexityEstimate, *, lam: float | None, preset: str,
                  policy: str, code_min_tier: str, presets: dict[str, float] | None = None) -> dict[str, Any]:
    from neuroroute.learning.router_model import TIERS, choose_tier, feature_vector, guarded_tier
    bare = bare_expression(analysis.text) is not None if not analysis.has_image else False
    used = policy in ("learned", "learned+voc")
    info: dict[str, Any] = {"model_id": model.data_hash[:12], "used_for_routing": used,
                            "note": ("p_t is a model estimate, not a calibrated probability; experimental "
                                     "(not promoted) - routing uses " + ("this" if used else "the v1 rules"))}
    if lam is None:
        presets = presets or model.lambda_presets
        lam_v, src = (presets[preset], f"preset {preset}") if preset in presets else (presets["normal"], "preset normal")
    else:
        lam_v, src = float(lam), "request"
    info.update({"lambda": lam_v, "lambda_source": src})
    if analysis.has_image or bare or not analysis.text:
        _, why = guarded_tier("small", category=est.category.value, has_image=analysis.has_image, bare=bare,
                              code_task=False)
        info.update({"applicable": False, "reason": why if analysis.text or analysis.has_image else "no text yet"})
        return info
    pred = model.predict(analysis.text, feature_vector(est, analysis, bare), est.category.value)
    chosen = choose_tier(pred.p, pred.c, lam_v)
    guarded, why = guarded_tier(chosen, category=est.category.value, has_image=False, bare=False,
                                code_task=est.task_type == TaskType.code_tool, code_min_tier=code_min_tier)
    items = {it.id: it for it in model.items}
    near = []
    for item_id, sim in pred.neighbours[:3]:
        it = items[item_id]
        near.append({"id": it.id, "question": it.text, "similarity": round(sim, 3), "split": "train",
                     "outcomes": {t: {"correct": bool(it.correct[t]),
                                      "estimated_cost_usd": round(model.cost_of(t, it.tokens_in[t],
                                                                                it.tokens_out[t]), 8)}
                                  for t in TIERS}})
    info.update({"applicable": True, "p": {t: round(v, 4) for t, v in pred.p.items()},
                 "c": {t: round(v, 8) for t, v in pred.c.items()}, "chosen_tier": chosen,
                 "guarded_tier": guarded, "reason": why, "cost_source": pred.cost_source, "neighbours": near})
    return info


# ---------------------------------------------------------------- the preview

def live_plan(req: PlanLiveRequest, *, settings: Settings, prices: PriceTable, probe: RetrievalProbe,
              planner: Planner, memory=None, priors: dict[str, dict], router_model=None) -> dict[str, Any]:
    raw = req.text
    text = raw.strip()
    offset = len(raw) - len(raw.lstrip())
    if not text and not req.has_image and not req.has_audio:
        return {"empty": True, "model_calls_made": 0, "note": "type a question to see the plan"}
    preset = req.budget_preset or settings.default_budget_preset
    if preset not in settings.app.budgets:
        raise ValueError(f"unknown budget_preset {preset!r}; use one of {sorted(settings.app.budgets)}")
    analysis = _preview_analysis(text, req.has_image, req.has_audio, settings, prices)
    est = estimate(analysis, settings.app.estimator, probe)
    feats = feature_spans(text, est.features, offset)
    plan = planner.plan(analysis, est, budget_preset=req.budget_preset, memory=memory,
                        cost_penalty=req.lambda_, max_cost_usd=req.max_cost_usd, deadline_ms=req.deadline_ms)
    strong_nodes = always_strong_nodes(analysis, settings)
    strong_est = planner.estimate_nodes(strong_nodes)
    lat = latency_estimate(plan.nodes, priors)
    strong_lat = latency_estimate(strong_nodes, priors)

    b = plan.budget
    problems = planner.fits(plan.estimate, b)
    feasible = not problems
    high_risk = est.category == ComplexityCategory.high_risk
    if feasible:
        line = (f"The budget covers this plan: ~${plan.estimate.cost_usd:.6f} of ${b.max_cost_usd:g}, "
                f"{plan.estimate.model_calls} of {b.max_model_calls} model calls (estimated).")
    elif high_risk:
        line = (f"This budget can't cover a safe answer: a high-risk question needs the strong model plus a verifier "
                f"(~${plan.estimate.cost_usd:.6f}, {plan.estimate.model_calls} calls; {'; '.join(problems)}). "
                "NeuroRoute will not skip the verifier: it stops when the budget runs out and marks the answer "
                "low confidence.")
    else:
        line = (f"This budget can't cover the whole plan ({'; '.join(problems)}); NeuroRoute will stop early when "
                "it runs out and say so.")
    deadline_ok = lat["p50_ms"] <= b.latency_deadline_ms
    if not deadline_ok:
        line += (f" The estimated time (~{lat['p50_ms'] / 1000:.1f} s) is over the {b.latency_deadline_ms / 1000:g} s "
                 "deadline.")

    learned = None
    if router_model is not None:
        presets = (planner.confidence_bundle().meta.get("lambda_presets")
                   if settings.policy == "learned+voc" else None)   # Final Prompt 6: one lambda for router + VoC
        learned = learned_panel(router_model, analysis, est, lam=req.lambda_, preset=preset, presets=presets,
                                policy=settings.policy, code_min_tier=settings.app.planner.code_min_tier.value
                                .removeprefix("llm_"))
    return {
        "model_calls_made": 0,
        "score": est.score, "category": est.category.value, "task_type": est.task_type.value,
        "reasons": est.reasons, "uncertainty_flags": est.uncertainty_flags,
        "features": [f.model_dump(mode="json") for f in feats],
        "needs": {"retrieval": est.needs_retrieval, "tool": est.needs_tool,
                  "verification": plan.verification_required, "retrieval_probe": est.retrieval_probe},
        "plan": {"policy": plan.policy, "nodes": [n.model_dump(mode="json") for n in plan.nodes],
                 "edges": edges(plan.nodes), "layers": layers(plan.nodes), "answer_node": plan.answer_node,
                 "routing_decisions": [d.model_dump() for d in plan.routing_decisions],
                 "confidence_threshold": plan.confidence_threshold, "overrides": plan.overrides},
        "budget": b.model_dump(),
        "estimate": {
            "label": ESTIMATE_LABEL,
            "plan": {"cost_usd": plan.estimate.cost_usd, "model_calls": plan.estimate.model_calls,
                     "tokens": plan.estimate.input_tokens + plan.estimate.output_tokens,
                     "latency_p50_ms": lat["p50_ms"], "prices_known": plan.estimate.prices_known},
            "always_strong": {"cost_usd": strong_est.cost_usd, "model_calls": strong_est.model_calls,
                              "tokens": strong_est.input_tokens + strong_est.output_tokens,
                              "latency_p50_ms": strong_lat["p50_ms"], "nodes": [n.type.value for n in strong_nodes]},
            "missing_latency_priors": sorted(set(lat["missing_priors"] + strong_lat["missing_priors"])),
        },
        "budget_feasible": feasible, "deadline_ok_estimated": deadline_ok, "budget_line": line,
        "learned": learned,
        "memory_note": ("routing memory is not read in this preview; when you send, similar past requests may move "
                        "the tier by one step" if settings.app.memory.enabled and settings.policy == "v1" else None),
        "audio_note": ("audio: the transcript is not known until you send it; the plan shown is for the typed text"
                       if req.has_audio else None),
    }


def try_router_model(planner: Planner):
    """The learned router model if its file exists, else None (the preview then has no learned panel)."""
    try:
        return planner.router()
    except (ConfigError, OSError, ValueError):
        return None
