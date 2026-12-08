"""Self-consistency samples (Final Prompt 6): ONE extra SMALL answer at temperature 0.7 for chosen questions.

The second answer is made exactly like the stored small answer (same plan, same prompts, same retrieval), only the
temperature differs (the stored answers used the configured 0.2). The learned confidence's feature is "the two
small answers agree" (learning/evidence.answers_agree). The second answer is also graded, for information only.

It reuses the outcome-matrix collector: the same quota guard (own daily counter, 60% stop, per-minute wait, stop
after 5 errors in a row, stop on a real per-day 429), provider fallback OFF, mock unless --real.
Rows go to <out>/consistency.jsonl; a question already there (ok) is skipped on --resume.
"""
from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from neuroroute.adapters.factory import create_adapter
from neuroroute.core.config import Settings
from neuroroute.core.schemas import Condition, LLMTask, ModelRole, NodeType
from neuroroute.matrix.collector import MatrixCollector, append_row, read_raw
from neuroroute.matrix.graders import GRADERS
from neuroroute.matrix.quota import QuotaGuard, QuotaStop
from neuroroute.matrix.sources import MatrixQuestion

TEMPERATURE = 0.7
SAMPLE = "small_t0.7"
FILE = "consistency.jsonl"


def temperature_factory(temperature: float = TEMPERATURE, base: Callable = create_adapter) -> Callable:
    """An adapter factory whose adapters always use this temperature (everything else unchanged)."""
    def factory(role: ModelRole, settings: Settings):
        adapter = base(role, settings)
        original = adapter.complete

        def complete(messages, **kw):
            kw["temperature"] = temperature
            return original(messages, **kw)
        adapter.complete = complete
        return adapter
    return factory


def stored_small_rows(raw_path: Path) -> dict[str, dict]:
    """question id -> the stored small row (latest). Used for its protocol and prompt hash, not its grade."""
    out: dict[str, dict] = {}
    for r in read_raw(raw_path):
        if r.get("tier") != "small" or r.get("status") != "ok":
            continue
        cur = out.get(r["question_id"])
        if cur is None or r["timestamp"] >= cur["timestamp"]:
            out[r["question_id"]] = r
    return out


def complete_ids(raw_path: Path) -> set[str]:
    have: dict[str, set[str]] = {}
    for r in read_raw(raw_path):
        if r.get("status") == "ok":
            have.setdefault(r["question_id"], set()).add(r["tier"])
    return {q for q, t in have.items() if t >= {"small", "medium", "strong"}}


def done_ids(path: Path, mock: bool) -> set[str]:
    rows = read_raw(path)
    if any(bool(r.get("mock")) != mock for r in rows):
        raise ValueError(f"{path} holds {'real' if mock else 'mock'} rows; mock and real are never mixed")
    return {r["question_id"] for r in rows if r.get("status") == "ok"}


class ConsistencyCollector:
    def __init__(self, settings: Settings, *, out_dir: Path, quota: QuotaGuard, split_of: dict[str, str],
                 base_factory: Callable = create_adapter, log: Callable[[str], None] = print) -> None:
        self.settings = settings
        self.out_path = Path(out_dir) / FILE
        self.log = log
        self.mc = MatrixCollector(settings, out_dir=out_dir, quota=quota, split_of=split_of, run_id=Path(out_dir).name,
                                  verifier=False, base_factory=temperature_factory(TEMPERATURE, base_factory), log=log)
        # the second sample never writes to raw.jsonl / errors.jsonl of the matrix
        self.mc.errors_path = Path(out_dir) / "consistency_errors.jsonl"

    def small_plan(self, q: MatrixQuestion, protocol: str):
        """The plan the stored small answer came from (before force_tier, which the collector applies)."""
        from neuroroute.planning.planner import _Builder, validate_plan
        analysis, est, plan = self.mc.plan_v1(q)
        if protocol == "final1_baseline":
            b = _Builder(analysis)
            rid = b.add(NodeType.retrieve, top_k=self.settings.app.planner.retrieval_top_k["default"])
            ans = b.add(NodeType.llm_small, [rid], Condition.always, task=LLMTask.answer, use_context_from=rid)
            data = plan.model_dump(mode="json")
            data.update(nodes=[n.model_dump(mode="json") for n in b.nodes], answer_node=ans,
                        verification_required=False)
            plan = validate_plan(data)
        return analysis, est, plan

    def planned_calls(self, q: MatrixQuestion, protocol: str) -> int:
        from neuroroute.matrix.collector import force_tier
        _, _, plan = self.small_plan(q, protocol)
        return sum(1 for n in force_tier(plan, "small").nodes if n.type.value.startswith("llm_"))

    def collect(self, questions: list[MatrixQuestion], stored: dict[str, dict], done: set[str]) -> dict:
        finished, stopped = 0, None
        for q in questions:
            if q.id in done:
                continue
            row0 = stored[q.id]
            # final-1 questions were graded by the benchmark's graders (copied, not re-graded). The second sample's
            # grade is information only, so those are left ungraded instead of guessing a matrix grader.
            ungraded = q.grader not in GRADERS
            qq = q.model_copy(update={"grader": "non_refusal", "expected": None}) if ungraded else q
            try:
                self.mc.quota.check(self.mc.answer_models())
                analysis, est, plan = self.small_plan(qq, row0["protocol"])
                row = self.mc._tier_with_retries(qq, analysis, est, plan, "small")
            except QuotaStop as stop:
                stopped = str(stop)
                self.log(f"STOPPED cleanly: {stopped}")
                break
            if row is None:
                continue
            if ungraded:
                row.update(correct=None, grader=q.grader, needs_audit=False,
                           grade_detail="not graded: final-1 benchmark grader (information only)")
            row.update(protocol=row0["protocol"], sample=SAMPLE, temperature=TEMPERATURE,
                       same_prompt_as_stored=(row["prompt_sha"] == row0.get("prompt_sha")
                                              if row0.get("prompt_sha") else None),
                       stored_row_timestamp=row0["timestamp"])
            for k in ("verifier", "tier_insensitive"):
                row.pop(k, None)
            append_row(self.out_path, row)
            done.add(q.id)
            finished += 1
            mark = {True: "right", False: "wrong", None: "-"}[row["correct"]]
            self.log(f"  {q.id:<34} small@{TEMPERATURE} {mark:<5} {row['input_tokens'] + row['output_tokens']:>5} tok "
                     f"{row['latency_ms'] / 1000:5.1f}s")
        return {"questions_finished": finished, "stopped": stopped, "quota": self.mc.quota.summary(),
                "waited_for_minute_limit_s": round(self.mc.quota.waited_s, 1)}


def summary_line(path: Path) -> str:
    rows = read_raw(path)
    ok = [r for r in rows if r.get("status") == "ok"]
    return json.dumps({"rows": len(rows), "ok": len(ok), "calls": sum(r.get("model_calls") or 0 for r in ok),
                       "estimated_cost_usd": round(sum(r.get("estimated_cost_usd") or 0 for r in ok), 6)})
