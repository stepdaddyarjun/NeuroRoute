"""Confidence evaluator (decision 10): a weighted HEURISTIC score - not a calibrated probability.

Signals (weights, threshold and phrases in config/confidence.yaml):
  output_validity        answer is non-empty and not cut off by the token limit
  hedging                answer does not say "I don't know" / "the context does not contain ..."
  answer_overlap         share of the question's key words that appear in the answer
  retrieval_relevance    BM25 relevance-gate score of the retrieved chunks
  retrieval_parts        every sub-question of a multi-part question was found by retrieval
  tool_success           the calculator computed a result
  tool_result_in_answer  the final answer contains the calculator's number
  verifier               VERIFIER_LLM verdict (supported / unsure / unsupported)

Signals that don't apply to this request (no tool, no retrieval, ...) are listed but not scored, and the
remaining weights are re-normalised. The LLM's own self-reported confidence is NOT used.
Accepted = score >= threshold AND no blocking signal failed.
"""
from __future__ import annotations

import re

from neuroroute.components.retrieval import _NUMBER, tokenize
from neuroroute.core.config import ConfidenceSettings
from neuroroute.core.schemas import (ComplexityCategory, ConfidenceReport, ExecutionPlan, NodeStatus, NodeType,
                                     SignalResult)
from neuroroute.execution.executor import ExecutionResult

MOCK_PREFIX = "[MOCK]"
_NUM_IN_TEXT = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def _numbers(text: str) -> list[float]:
    out = []
    for m in _NUM_IN_TEXT.findall(text):
        try:
            out.append(float(m.replace(",", "")))
        except ValueError:
            continue
    return out


def number_in_text(result: str, text: str) -> bool:
    """Does the answer contain the calculator result (allowing normal rounding, e.g. 5636.359 -> 5636.36)?"""
    try:
        target = float(result.replace(",", ""))
    except ValueError:
        return result in text
    tol = max(0.006, abs(target) * 0.0005)
    return any(abs(n - target) <= tol for n in _numbers(text))


class ConfidenceEvaluator:
    def __init__(self, cfg: ConfidenceSettings) -> None:
        self.cfg = cfg

    def _signal(self, name: str, value: float | None, detail: str, *, passed: bool | None = None) -> SignalResult:
        weight = self.cfg.weights.get(name, 0.0)
        if value is None:
            return SignalResult(name=name, applies=False, weight=weight, detail=detail,
                                blocking=name in self.cfg.blocking)
        value = round(min(1.0, max(0.0, value)), 3)
        ok = value >= self.cfg.fail_below if passed is None else passed
        return SignalResult(name=name, applies=True, value=value, weight=weight, passed=ok, detail=detail,
                            blocking=name in self.cfg.blocking)

    def evaluate(self, plan: ExecutionPlan, execution: ExecutionResult, question: str) -> ConfidenceReport:
        cfg = self.cfg
        category = plan.complexity.category
        threshold = plan.confidence_threshold
        answer = execution.answer
        by_type: dict[NodeType, list[str]] = {}
        for n in plan.nodes:
            by_type.setdefault(n.type, []).append(n.id)
        status = {r.node_id: r for r in execution.node_results}
        data = execution.node_data
        signals: list[SignalResult] = []
        extra_failures: list[str] = []

        if answer is None:
            why = execution.stopped_reason or "no answer node produced text (all answer calls failed or were skipped)"
            return ConfidenceReport(plan_id=plan.plan_id, score=None, threshold=threshold, accepted=False,
                                    signals=[], failed_signals=["no_answer"], blocking_failures=["no_answer"],
                                    reason=f"no answer: {why}")

        body = answer.removeprefix(MOCK_PREFIX).strip() if answer.startswith(MOCK_PREFIX) else answer.strip()
        lower = body.lower()

        # 1. output validity
        answer_result = status.get(execution.answer_node or "")
        if not body:
            signals.append(self._signal("output_validity", 0.0, "empty answer"))
        elif answer_result is not None and answer_result.truncated:
            signals.append(self._signal("output_validity", 0.3, "answer was cut off by the output-token limit"))
        else:
            signals.append(self._signal("output_validity", 1.0, "non-empty, complete answer"))

        # 2. hedging
        hits = [p for p in cfg.hedge_phrases if p in lower]
        signals.append(self._signal("hedging", 0.0 if hits else 1.0,
                                    f"answer says: {hits}" if hits else "no 'I don't know' / 'not in context' wording"))

        # 3. answer overlap
        terms = [t for t in dict.fromkeys(tokenize(question)) if not _NUMBER.fullmatch(t)]
        if len(terms) >= cfg.overlap_min_terms:
            answer_terms = set(tokenize(body))
            found = [t for t in terms if t in answer_terms]
            frac = len(found) / len(terms)
            signals.append(self._signal("answer_overlap", frac / cfg.overlap_full,
                                        f"{len(found)}/{len(terms)} question key words in the answer"))
        else:
            signals.append(self._signal("answer_overlap", None, f"question has < {cfg.overlap_min_terms} key words"))

        # 4-5. retrieval
        retrieved = [nid for nid in by_type.get(NodeType.retrieve, []) if nid in data]
        if retrieved:
            d = data[retrieved[-1]]
            rel = float(d.get("relevance", 0.0))
            signals.append(self._signal("retrieval_relevance", rel / cfg.retrieval_relevance_full,
                                        f"relevance {rel:.2f} (top_k {d.get('top_k')}, "
                                        f"{'relevant' if d.get('relevant') else 'NOT relevant'})"))
            parts = d.get("parts") or []
            if parts:
                missed = [p["part"] for p in parts if p.get("missed")]
                covered = len(parts) - len(missed)
                detail = (f"MISSED {missed}: the top {d.get('top_k')} chunks do not cover "
                          f"{'it' if len(missed) == 1 else 'them'}, the top {parts[0].get('wide_k')} do"
                          if missed else f"all {len(parts)} sub-questions found in the retrieved chunks")
                signals.append(self._signal("retrieval_parts", covered / len(parts), detail, passed=not missed))
            else:
                signals.append(self._signal("retrieval_parts", None, "single-part question"))
        else:
            signals.append(self._signal("retrieval_relevance", None, "no retrieval in this plan"))
            signals.append(self._signal("retrieval_parts", None, "no retrieval in this plan"))

        # 6-7. calculator
        calc_ids = by_type.get(NodeType.calculator, [])
        calc = status.get(calc_ids[0]) if calc_ids else None
        stopped = calc is not None and calc.status == NodeStatus.skipped and "execution stopped" in calc.reason
        if calc is None or stopped:
            signals.append(self._signal("tool_success", None, "no calculator in this plan" if calc is None
                                        else "execution stopped before the calculator"))
            signals.append(self._signal("tool_result_in_answer", None, "no tool result"))
        elif calc.status == NodeStatus.executed:
            result = str(data.get(calc.node_id, {}).get("result", ""))
            signals.append(self._signal("tool_success", 1.0, f"calculator: {calc.reason}"))
            ok = number_in_text(result, body)
            signals.append(self._signal("tool_result_in_answer", 1.0 if ok else 0.0,
                                        f"answer {'contains' if ok else 'does NOT contain'} the result {result}"))
        else:
            signals.append(self._signal("tool_success", 0.0,
                                        f"calculator {calc.status.value}: {calc.error or calc.reason}"))
            signals.append(self._signal("tool_result_in_answer", None, "no tool result"))

        # 8. verifier
        verify_ids = by_type.get(NodeType.verify, [])
        must_support = category.value in cfg.verifier_must_support
        if not verify_ids:
            signals.append(self._signal("verifier", None, "no verifier in this plan"))
        else:
            vid = verify_ids[0]
            vd = data.get(vid)
            verdict = vd.get("verdict") if vd else None
            if verdict is None:
                r = status.get(vid)
                why = (vd or {}).get("parse_error") or (r.error or r.reason if r else "verify node did not run")
                # Reliability session: a verifier that could not run LOWERS confidence (scored like "unsure"),
                # but it is never counted as a pass (passed=None: neither pass nor a blocking fail on its own).
                missing = self._signal("verifier", cfg.verifier_values["unsure"],
                                       f"verdict MISSING ({why}) - scored as unsure (lowers confidence), "
                                       "never counted as a pass")
                signals.append(missing.model_copy(update={"passed": None}))
                if must_support:
                    extra_failures.append("verifier_missing")
            else:
                value = cfg.verifier_values[verdict]
                issues = vd.get("issues") or []
                passed = verdict == "supported" if must_support else value >= cfg.fail_below
                detail = f"verdict {verdict}" + (f"; issues: {'; '.join(issues)[:200]}" if issues else "")
                if must_support and verdict != "supported":
                    detail += f" ({category.value}: the verifier must say supported)"
                signals.append(self._signal("verifier", value, detail, passed=passed))

        applied = [s for s in signals if s.applies]
        total_w = sum(s.weight for s in applied)
        score = round(sum(s.weight * (s.value or 0.0) for s in applied) / total_w, 3) if total_w > 0 else 0.0
        failed = [s.name for s in applied if s.passed is False] + extra_failures
        blocking = [s.name for s in applied if s.passed is False and s.blocking] + extra_failures
        accepted = score >= threshold and not blocking

        if accepted:
            reason = f"accepted: {score:.2f} >= threshold {threshold:.2f}, no blocking signal failed"
        else:
            bits = []
            if score < threshold:
                bits.append(f"{score:.2f} < threshold {threshold:.2f}")
            if blocking:
                bits.append(f"blocking signal(s) failed: {', '.join(blocking)}")
            reason = "not accepted: " + "; ".join(bits)
        if category == ComplexityCategory.high_risk and "verifier_missing" in extra_failures:
            reason += " (high_risk answers need a verifier verdict)"
        return ConfidenceReport(plan_id=plan.plan_id, score=score, threshold=threshold, accepted=accepted,
                                signals=signals, failed_signals=failed, blocking_failures=blocking, reason=reason)
