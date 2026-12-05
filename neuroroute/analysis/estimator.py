"""Rule-based complexity estimator. NO model calls.

How it works (simple version):
1. Each feature that fires (image, math, multi-step, high-stakes, code, ...) adds its weight
   from config/settings.yaml. The total is clipped to [0, 1].
2. The score maps to trivial / simple / moderate / complex. "high_risk" is decided by a rule:
   a high-stakes domain word PLUS an advice/decision phrase (or an already-complex request).
3. Every fired feature becomes a human-readable reason, so you can see WHY.
Length is only a weak feature: a long but easy question stays easy.
"""
from __future__ import annotations

from collections.abc import Callable

from neuroroute.core.config import EstimatorSettings
from neuroroute.core.schemas import (ComplexityCategory, ComplexityEstimate, FeatureHit, InputAnalysis,
                                     Modality, TaskType)

# A retrieval probe is any function: query -> normalised [0, 1] score of how well the local
# corpus matches it (cheap, no LLM). P3 plugs in the BM25 version.
RetrievalProbe = Callable[[str], float]


def null_probe(query: str) -> float:
    """Used until the BM25 index exists (P3). Always 0: retrieval then relies on document wording."""
    return 0.0


null_probe.available = False  # type: ignore[attr-defined]  # lets the estimator know there is no corpus yet


def _ev(hits: list[str], limit: int = 4) -> str:
    return ", ".join(f"'{h}'" for h in hits[:limit])


def _is_math(a: InputAnalysis) -> bool:
    m = a.markers
    if "math_expression" in m:
        return True
    return "math_word" in m and "numbers" in m


def estimate(analysis: InputAnalysis, settings: EstimatorSettings,
             probe: RetrievalProbe | None = None) -> ComplexityEstimate:
    probe = probe or null_probe
    w = settings.weights
    m = analysis.markers
    feats: list[FeatureHit] = []
    flags: list[str] = []

    def hit(name: str, weight: float, evidence: str) -> None:
        feats.append(FeatureHit(name=name, weight=round(weight, 3), evidence=evidence))

    has_image = Modality.image in analysis.modalities
    is_math = _is_math(analysis)
    is_code = "code" in m
    multi = "multi_step" in m
    domain = "high_stakes_domain" in m
    intent = "high_stakes_intent" in m

    if has_image:
        hit("image", w["image"], f"image input ({analysis.image_mime}, {analysis.image_bytes} bytes)")
    if is_math:
        hit("math", w["math"], _ev(m.get("math_expression", []) + m.get("math_word", [])))
    if len(m.get("numbers", [])) >= settings.many_numbers_count:
        hit("many_numbers", w["many_numbers"], f"{len(m['numbers'])} numbers")
    if multi:
        hit("multi_step", w["multi_step"], _ev(m["multi_step"]))
        if len(m["multi_step"]) >= 2:
            hit("multi_step_extra", w["multi_step_extra"], f"{len(m['multi_step'])} different multi-step markers")
    if analysis.sub_question_count > 1:
        extra = min(w["extra_question"] * (analysis.sub_question_count - 1), w["extra_question_cap"])
        hit("several_questions", extra, f"{analysis.sub_question_count} sub-questions")
    if domain:
        hit("high_stakes_domain", w["high_stakes_domain"], _ev(m["high_stakes_domain"]))
    if domain and intent:
        hit("high_stakes_intent", w["high_stakes_intent"], _ev(m["high_stakes_intent"]))
    if is_code:
        hit("code", w["code"], _ev(m["code"]))
    if "generative_task" in m:
        # P9: open-ended generation (checklist, steps, plan, email) is never trivial. The weight equals the
        # trivial bound, so this feature alone lands the request in "simple".
        hit("generative_task", w["generative_task"], _ev(m["generative_task"]))
    if "ambiguity" in m:
        hit("ambiguity", w["ambiguity"], _ev(m["ambiguity"]))
        flags.append(f"vague wording: {_ev(m['ambiguity'])}")

    # Retrieval: cheap BM25 probe against the local corpus, plus document-style wording.
    probe_score = max(0.0, min(1.0, float(probe(analysis.text)) if analysis.text else 0.0))
    doc_words = m.get("document", [])
    corpus = getattr(probe, "available", True)
    if corpus:   # real BM25 probe (P3+): the probe decides
        needs_retrieval = bool(analysis.text) and probe_score >= settings.retrieval_probe_gate
    else:        # no corpus loaded: fall back to document-style wording
        needs_retrieval = bool(analysis.text) and bool(doc_words)
    if needs_retrieval:
        why = (f"BM25 probe {probe_score:.2f} >= gate {settings.retrieval_probe_gate}"
               if probe_score >= settings.retrieval_probe_gate else f"document wording {_ev(doc_words)}")
        hit("retrieval", w["retrieval"], why)
    if corpus and doc_words and not needs_retrieval:
        flags.append(f"document-style wording {_ev(doc_words)} but the local documents scored low "
                     f"(probe {probe_score:.2f}) - no retrieval")

    if analysis.word_count >= settings.length_very_long_words:
        hit("length", w["length_very_long"], f"{analysis.word_count} words (weak signal)")
    elif analysis.word_count >= settings.length_long_words:
        hit("length", w["length_long"], f"{analysis.word_count} words (weak signal)")

    score = round(min(1.0, sum(f.weight for f in feats)), 3)

    # Category
    b = settings.category_bounds
    if score < b["trivial"]:
        category = ComplexityCategory.trivial
    elif score < b["simple"]:
        category = ComplexityCategory.simple
    elif score < b["moderate"]:
        category = ComplexityCategory.moderate
    else:
        category = ComplexityCategory.complex
    floor_note = None
    if "generative_task" in m and category == ComplexityCategory.trivial:
        # guarantee even if the weight is lowered in settings.yaml
        category = ComplexityCategory.simple
        floor_note = "generative task: raised from trivial to simple (floor)"
    high_risk = domain and (intent or category == ComplexityCategory.complex)
    if high_risk:
        category = ComplexityCategory.high_risk

    # Task type (first matching rule wins)
    if has_image:
        task = TaskType.image_understanding
    elif is_code:
        task = TaskType.code_tool
    elif is_math:
        task = TaskType.mathematical_reasoning
    elif needs_retrieval:
        task = TaskType.document_query
    elif multi or analysis.sub_question_count > 1:
        task = TaskType.complex_multi_step
    elif "greeting" in m and analysis.word_count <= 8:
        task = TaskType.general_conversation
    elif "knowledge" in m:
        task = TaskType.knowledge_intensive
    else:
        task = TaskType.factual_query

    needs_tool = is_math
    needs_verification = category in (ComplexityCategory.high_risk, ComplexityCategory.complex)

    reasons = [f"{f.name.replace('_', ' ')} (+{f.weight:.2f}): {f.evidence}" for f in feats]
    if not feats:
        reasons.append("no complexity features fired" + (" (greeting)" if "greeting" in m else ""))
    if domain and not high_risk:
        reasons.append("high-stakes word present but no advice/decision request -> not high_risk")
    reasons.append(f"score {score:.2f} -> {category.value}")
    if floor_note:
        reasons.append(floor_note)
    if high_risk:
        reasons.append("high_risk: high-stakes domain + advice/decision request -> verification required")
    if analysis.word_count >= settings.length_long_words and score < b["moderate"]:
        reasons.append("long input but few complexity markers: length alone does not make it hard")

    return ComplexityEstimate(
        score=score, category=category, task_type=task, modalities=analysis.modalities,
        needs_retrieval=needs_retrieval, needs_tool=needs_tool, needs_verification=needs_verification,
        retrieval_probe=round(probe_score, 3), features=feats, reasons=reasons, uncertainty_flags=flags,
    )
