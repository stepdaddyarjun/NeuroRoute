"""Final Prompt 8: the live end-to-end check (results/final-2).

20 questions from the outcome matrix's frozen TEST split (stratified by source, seed 2026, text only) are run
through the FULL live system (the default policy, escalation and verification on) AND through always-strong. Then
the live results are compared with what the replay predicted for the same 20 questions:
- results/cascade-1/frontier.json -> "v1_fixed": the v1 tier + v1's fixed escalation, replayed from real matrix rows
- results/router-2/frontier.json  -> the v1 tier without escalation
- results/matrix-1/raw.jsonl      -> the real strong row (always-strong) and per-tier latencies

Same rules as the benchmark runner: answer cache OFF, provider fallback OFF, mock and real never mixed, resume skips
(question, mode) pairs that already have an "ok" row. Same daily quota guard as Prompt 1 (QuotaGuard: our own daily
token counter, stop at 60%, wait for the 8K tokens/min window, stop after 5 errors in a row, stop on a real "per day"
429). New: abort when more than 20% of the model calls of this run failed (checked from the 5th call on).

Graders: matrix questions use the matrix graders (what the replay used); final-1 questions use their original
final-1 case and benchmark grader. Graders get fixed after the hand audit; answers never do.
"""
from __future__ import annotations

import json
import random
import time
import uuid
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean, median
from typing import Callable

from neuroroute.benchmark.dataset import Case, load_sources
from neuroroute.benchmark.graders import Judge, grade
from neuroroute.benchmark.runner import assert_fair_conditions, check_run_dir, force_fair_conditions, infra_status
from neuroroute.core.config import ConfigError, Settings
from neuroroute.core.errors import ErrorType
from neuroroute.core.redact import redact
from neuroroute.core.schemas import Condition, ModelRole, Mode, RouteRequest
from neuroroute.matrix.collector import _Recorder
from neuroroute.matrix.graders import grade_matrix
from neuroroute.matrix.quota import QuotaGuard, QuotaStop
from neuroroute.matrix.sources import MatrixQuestion, load_questions
from neuroroute.matrix.splits import evaluate_on_test
from neuroroute.planning.planner import dry_run

ROOT = Path(__file__).resolve().parents[2]
SEED = 2026
N_CASES = 20
MODES = (Mode.adaptive, Mode.baseline_strong)
ROWS_FILE = "rows.jsonl"
RUN_FILE = "run.json"
MAX_FAIL_SHARE = 0.20
MIN_CALLS_FOR_ABORT = 5
RATE_RETRIES = 2
RATE_WAIT_S = 60.0
DISAGREE_CASES = 2          # live vs replay: more than this many cases graded differently -> flagged
DISAGREE_COST = 0.15        # live vs replay: mean cost differs by more than 15% -> flagged


class AbortRun(Exception):
    """Too many failed calls: the run stops (resume later with the same command)."""


# ---------------------------------------------------------------- which 20 questions

def pick_cases(questions: list[MatrixQuestion], test_ids: list[str], replay_ids: set[str], n: int = N_CASES,
               seed: int = SEED) -> list[MatrixQuestion]:
    """n TEST questions, stratified by source (largest remainder, at least 1 per source), text only, and only
    questions the replay has (so live and replay compare the same questions). Deterministic for a seed."""
    by_id = {q.id: q for q in questions}
    pool = [by_id[i] for i in sorted(test_ids) if i in by_id and not by_id[i].image and i in replay_ids]
    by_src: dict[str, list[str]] = defaultdict(list)
    for q in pool:
        by_src[q.source].append(q.id)
    if n > len(pool):
        raise ValueError(f"asked for {n} questions, only {len(pool)} text TEST questions with a replay")
    share = {s: n * len(v) / len(pool) for s, v in by_src.items()}
    quota = {s: max(1, int(x)) for s, x in share.items()}
    order = sorted(by_src, key=lambda s: (-(share[s] - int(share[s])), s))
    i = 0
    while sum(quota.values()) < n:
        quota[order[i % len(order)]] += 1
        i += 1
    while sum(quota.values()) > n:                       # only when many sources got the forced minimum of 1
        biggest = max(quota, key=lambda s: (quota[s], s))
        quota[biggest] -= 1
    rng = random.Random(seed)
    chosen: list[str] = []
    for s in sorted(by_src):
        chosen += sorted(rng.sample(sorted(by_src[s]), quota[s]))
    return [by_id[i] for i in chosen]


def final1_case(q: MatrixQuestion, cases: dict[str, Case]) -> Case | None:
    """The original final-1 case of an f1- question (graded with its own final-1 grader), else None."""
    if q.graded_by != "final-1":
        return None
    return cases.get(q.id.removeprefix("f1-"))


def load_final1_cases(root: Path = ROOT) -> dict[str, Case]:
    cases, _ = load_sources([root / "data" / "eval" / "cases.jsonl", root / "data" / "eval" / "heldout.jsonl"])
    return {c.id: c for c in cases}


# ---------------------------------------------------------------- rows

def read_rows(out_dir: Path) -> list[dict]:
    p = Path(out_dir) / ROWS_FILE
    if not p.is_file():
        return []
    return [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]


def latest(rows: list[dict]) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    for r in rows:
        out[(r["question_id"], r["mode"])] = r
    return out


def check_rows_mode(out_dir: Path, mock: bool) -> None:
    """Mock and real rows are never mixed (run.json AND the rows file are checked)."""
    check_run_dir(out_dir, mock)
    kinds = {bool(r.get("mock")) for r in read_rows(out_dir)}
    if kinds and kinds != {mock}:
        from neuroroute.benchmark.runner import MixedRunError
        raise MixedRunError(f"{Path(out_dir) / ROWS_FILE} holds {'mock' if True in kinds else 'real'} rows; "
                            f"refusing to add {'mock' if mock else 'real'} rows")


def grade_answer(q: MatrixQuestion, case: Case | None, answer: str | None, abstained: bool,
                 judge: Judge | None) -> tuple[bool | None, str, str]:
    if case is not None:
        g = grade(case, answer, abstained=abstained, judge=judge)
        return g.correct, g.grader, g.detail
    g = grade_matrix(q.model_dump(), answer)
    return g.correct, g.grader, g.detail


def build_row(q: MatrixQuestion, mode: Mode, trace, status: str, detail: str | None, correct, grader: str,
              grade_detail: str, calls: list[dict]) -> dict:
    plan = trace.initial_plan
    return {
        "question_id": q.id, "source": q.source, "mode": mode.value, "mock": trace.mock,
        "policy": getattr(plan, "policy", None) if plan else None,
        "status": status, "status_detail": detail, "request_id": trace.request_id, "timestamp": trace.timestamp,
        "input": q.input, "expected": q.expected, "grader": grader,
        "answer": redact(trace.final_answer) if trace.final_answer else trace.final_answer,
        "correct": correct, "grade_detail": grade_detail,
        "planned": ",".join(n.type.value for n in plan.nodes) if plan else None,
        "complexity": trace.complexity.category.value if trace.complexity else None,
        "escalated": trace.escalation_count > 0,
        "termination": trace.termination_reason.value, "abstained": trace.abstained,
        "latency_ms": trace.total_latency_ms,
        "input_tokens": trace.input_tokens, "output_tokens": trace.output_tokens,
        "estimated_cost_usd": trace.estimated_cost_usd, "billed_cost_usd": trace.billed_cost_usd,
        "model_calls": len(calls), "models": trace.models_invoked, "roles": trace.roles_invoked,
        "failed_calls": sum(1 for c in calls if c["status"] != "ok"),
        "error_types": sorted({c["error_type"] for c in calls if c.get("error_type")}),
    }


# ---------------------------------------------------------------- the run

class LiveCheck:
    """Runs the 20 questions x 2 modes with the quota guard and the 20% abort rule."""

    def __init__(self, router_factory: Callable, settings: Settings, *, out_dir: Path, quota: QuotaGuard,
                 judge: Judge | None = None, base_factory: Callable | None = None, pause_s: float = 0.0,
                 log: Callable[[str], None] = print, sleep: Callable[[float], None] = time.sleep,
                 modes: tuple[Mode, ...] = MODES) -> None:
        from neuroroute.adapters.factory import create_adapter
        self.modes = tuple(modes)
        self.settings = settings
        self.out_dir = Path(out_dir)
        self.quota = quota
        self.recorder = _Recorder(settings, quota, base_factory or create_adapter)
        self.router = router_factory(settings, self.recorder.factory)
        force_fair_conditions(self.router, log)      # answer cache OFF, provider fallback OFF ...
        assert_fair_conditions(self.router)          # ... and checked
        self.judge = judge
        self.pause_s = pause_s
        self.log = log
        self._sleep = sleep

    def judge_through_guard(self) -> Judge:
        """llm_judge calls go through the same recorder (quota + call count)."""
        adapter = self.recorder.factory(ModelRole.verifier, self.router.settings)
        return lambda messages: adapter.complete(messages, max_tokens=512, temperature=0.0)

    def fail_share(self) -> tuple[int, int]:
        calls = self.recorder.calls
        return sum(1 for c in calls if c["status"] != "ok"), len(calls)

    def check_abort(self) -> None:
        failed, total = self.fail_share()
        if total >= MIN_CALLS_FOR_ABORT and failed / total > MAX_FAIL_SHARE:
            raise AbortRun(f"{failed} of {total} model calls failed (> {MAX_FAIL_SHARE:.0%})")

    def run_one(self, q: MatrixQuestion, case: Case | None, mode: Mode) -> dict:
        for attempt in range(RATE_RETRIES + 1):
            self.quota.check()
            start = len(self.recorder.calls)
            req = RouteRequest(text=q.input, request_id=f"f2_{q.id}_{mode.value}_{uuid.uuid4().hex[:6]}",
                               use_memory=False if mode == Mode.adaptive else None)
            trace = self.router.route(req) if mode == Mode.adaptive else self.router.baseline(req, mode)
            status, detail = infra_status(trace)
            calls_req = self.recorder.calls[start:]
            types = {c.get("error_type") for c in calls_req}
            if status == "ok":
                correct, grader, gdetail = grade_answer(q, case, trace.final_answer, trace.abstained,
                                                        self.judge)
                self.quota.success()
            else:
                correct, grader, gdetail = None, (case.grader.value if case else q.grader), f"NOT GRADED: {status}"
            row = build_row(q, mode, trace, status, detail, correct, grader, gdetail, self.recorder.calls[start:])
            if ErrorType.quota_exhausted.value in types:
                self._append(row)
                raise QuotaStop(f"the provider says the daily limit is used up ({detail})")
            if status == "rate_limited" and attempt < RATE_RETRIES:
                self.log(f"  {q.id} {mode.value}: per-minute limit hit, waiting {RATE_WAIT_S:.0f}s, then again")
                self._append(row)
                self.quota.sleep(RATE_WAIT_S)
                continue
            if status != "ok":
                self.quota.error()
            return row
        return row

    def _append(self, row: dict) -> None:
        p = self.out_dir / ROWS_FILE
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "a", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")

    def run(self, picked: list[MatrixQuestion], cases: dict[str, Case]) -> dict:
        check_rows_mode(self.out_dir, self.settings.mock)
        done = {k for k, r in latest(read_rows(self.out_dir)).items() if r["status"] == "ok"}
        todo = [(q, m) for q in picked for m in self.modes if (q.id, m.value) not in done]
        self.log(f"{len(picked) * len(self.modes) - len(todo)} pairs already done (skipped); {len(todo)} to run.")
        if self.judge is None and any(final1_case(q, cases) and final1_case(q, cases).grader.value == "llm_judge"
                                      for q, _ in todo):
            self.judge = self.judge_through_guard()
        stopped, counts = None, defaultdict(int)
        for i, (q, mode) in enumerate(todo, 1):
            try:
                row = self.run_one(q, final1_case(q, cases), mode)
            except ConfigError:
                raise
            except QuotaStop as stop:
                stopped = f"quota guard: {stop}"
                break
            self._append(row)
            counts[row["status"]] += 1
            mark = {True: "right", False: "WRONG", None: "-"}[row["correct"]]
            self.log(f"[{i}/{len(todo)}] {q.id:<30} {mode.value:<15} {row['status']:<12} {mark:<5} "
                     f"{row['model_calls']} calls {(row['latency_ms'] or 0) / 1000:5.1f}s")
            try:
                self.check_abort()
            except AbortRun as exc:
                stopped = f"ABORTED: {exc}"
                break
            if self.pause_s and i < len(todo):
                self._sleep(self.pause_s)
        if stopped:
            self.log("STOPPED: " + stopped + " (run the same command with --resume to continue)")
        failed, total = self.fail_share()
        return {"ran": sum(counts.values()), "counts": dict(counts), "stopped": stopped,
                "calls_this_session": total, "failed_calls_this_session": failed,
                "calls_by_model": _count_by(self.recorder.calls, "model"),
                "quota": self.quota.summary(), "waited_for_minute_limit_s": round(self.quota.waited_s, 1)}


def regrade(out_dir: Path, picked: list[MatrixQuestion], cases: dict[str, Case]) -> dict:
    """Re-grade the stored answers with the CURRENT graders (after a grader fix). No model call. llm_judge rows and
    rows that are not ok are kept. A changed row gets regraded_from = its old grade. Answers are never changed."""
    by_id = {q.id: q for q in picked}
    rows = read_rows(out_dir)
    changed = []
    for r in rows:
        q = by_id.get(r["question_id"])
        if q is None or r.get("status") != "ok":
            continue
        case = final1_case(q, cases)
        if case is not None and case.grader.value == "llm_judge":
            continue
        correct, _, detail = grade_answer(q, case, r.get("answer"), bool(r.get("abstained")), None)
        if correct != r.get("correct"):
            r["regraded_from"] = r.get("correct")
            changed.append(f"{r['question_id']} {r['mode']}: {r.get('correct')} -> {correct}")
        r["correct"], r["grade_detail"] = correct, detail
    (Path(out_dir) / ROWS_FILE).write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows),
                                           encoding="utf-8", newline="\n")
    return {"rows": len(rows), "changed": changed}

def _count_by(calls: list[dict], key: str) -> dict[str, int]:
    out: dict[str, int] = defaultdict(int)
    for c in calls:
        out[str(c.get(key))] += 1
    return dict(sorted(out.items()))


def planned_calls(router, picked: list[MatrixQuestion], modes: tuple[Mode, ...] = MODES) -> dict:
    """Planner dry run (no model call): planned calls of the live system per question + 1 per always-strong row.
    Worst case: every live request escalates once (about 2x) and every conditional fallback fires."""
    per, lo, hi = {}, 0, 0
    for q in picked:
        plan = dry_run(q.input, None, settings=router.settings, prices=router.prices, probe=router.probe).plan
        n = plan.estimate.model_calls
        fallbacks = sum(1 for nd in plan.nodes if nd.condition != Condition.always and nd.type.value.startswith("llm_"))
        per[q.id] = {"planned": ",".join(nd.type.value for nd in plan.nodes), "calls": n}
        live = Mode.adaptive in modes
        strong = 1 if Mode.baseline_strong in modes else 0
        lo += (n if live else 0) + strong
        hi += (2 * (n + fallbacks) if live else 0) + strong
    return {"min_calls": lo, "max_calls": hi, "per_question": per}


# ---------------------------------------------------------------- comparison with the replay

def _matrix_rows(path: Path) -> dict[tuple[str, str], dict]:
    out: dict[tuple[str, str], dict] = {}
    if not path.is_file():
        return out
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            if r.get("status") == "ok" and not r.get("mock"):
                out[(r["question_id"], r["tier"])] = r
    return out


def _acc(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(sum(1 for x in xs if x) / len(xs), 4) if xs else None


def _mean(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(mean(xs), 8) if xs else None


def _median(xs: list) -> float | None:
    xs = [x for x in xs if x is not None]
    return round(median(xs), 1) if xs else None


def compare(rows: list[dict], picked_ids: list[str], *, cascade: dict, router2: dict,
            matrix: dict[tuple[str, str], dict]) -> dict:
    """Live (rows) vs replay for the same questions. Only questions with an ok live row in BOTH modes count."""
    last = latest(rows)
    casc = {q["id"]: q for q in cascade.get("questions", [])}
    r2 = {q["id"]: q for q in router2.get("questions", [])}
    per = []
    for qid in picked_ids:
        a, s = last.get((qid, "adaptive")), last.get((qid, "baseline_strong"))
        a = a if (a and a["status"] == "ok") else None
        s = s if (s and s["status"] == "ok") else None
        if a is None and s is None:
            continue
        fixed = casc.get(qid, {}).get("outcomes", {}).get("v1_fixed", {})
        v1_tier = r2.get(qid, {}).get("v1_tier")
        tiers_run = [t for t in (fixed.get("start"), fixed.get("escalated_to")) if t]
        lat = [matrix.get((qid, t), {}).get("latency_ms") for t in tiers_run]
        strong_m = matrix.get((qid, "strong"), {})
        per.append({
            "question_id": qid, "source": (a or s)["source"],
            "live": ({"correct": a["correct"], "cost": a["estimated_cost_usd"], "latency_ms": a["latency_ms"],
                      "planned": a["planned"], "escalated": a["escalated"], "calls": a["model_calls"]} if a else
                     {"correct": None, "cost": None, "latency_ms": None, "planned": None, "escalated": None,
                      "calls": None}),
            "replay_v1_fixed": {"correct": fixed.get("correct"), "cost": fixed.get("cost"),
                                "latency_ms": sum(lat) if lat and None not in lat else None,
                                "start": fixed.get("start"), "escalated_to": fixed.get("escalated_to")},
            "replay_v1_no_escalation": {"tier": v1_tier,
                                        "correct": r2.get(qid, {}).get("tiers", {}).get(v1_tier, {}).get("correct"),
                                        "cost": r2.get(qid, {}).get("tiers", {}).get(v1_tier, {}).get("cost")},
            "live_strong": ({"correct": s["correct"], "cost": s["estimated_cost_usd"], "latency_ms": s["latency_ms"]}
                            if s else {"correct": None, "cost": None, "latency_ms": None}),
            "replay_strong": {"correct": strong_m.get("correct"), "cost": strong_m.get("estimated_cost_usd"),
                              "latency_ms": strong_m.get("latency_ms")},
        })

    def block(key: str) -> dict:
        live_key = "live_strong" if key in ("live_strong", "replay_strong") else "live"
        rows_ = [p for p in per if p[live_key]["correct"] is not None]      # the questions this live mode ran
        return {"n": len(rows_), "accuracy": _acc([p[key]["correct"] for p in rows_]),
                "correct": sum(1 for p in rows_ if p[key]["correct"]),
                "mean_cost_usd": _mean([p[key].get("cost") for p in rows_]),
                "median_latency_ms": _median([p[key].get("latency_ms") for p in rows_])}

    out = {"n": len(per), "picked": len(picked_ids),
           "cost_note": "estimated cost at reference prices (config/pricing.yaml); billed $0 on the Groq free tier",
           "latency_note": "live = wall time of the whole request; replay = sum of the real matrix rows' latencies "
                           "of the tiers the replay ran (measured on other days, other load)",
           "replay_note": "replay v1_fixed = results/cascade-1/frontier.json (v1 tier + v1 fixed escalation from "
                          "real matrix rows; verifier and calculator signals are not in the replay); live adds the "
                          "verifier/calculator and the real escalation decision",
           "summary": {k: block(k) for k in ("live", "replay_v1_fixed", "replay_v1_no_escalation", "live_strong",
                                             "replay_strong")},
           "per_question": per}
    for live_key, rep_key, name in (("live", "replay_v1_fixed", "default_policy"),
                                    ("live_strong", "replay_strong", "always_strong")):
        diff_cases = [p["question_id"] for p in per
                      if p[live_key]["correct"] is not None and p[rep_key]["correct"] is not None
                      and bool(p[live_key]["correct"]) != bool(p[rep_key]["correct"])]
        lc, rc = out["summary"][live_key]["mean_cost_usd"], out["summary"][rep_key]["mean_cost_usd"]
        cost_rel = round((lc - rc) / rc, 4) if (lc is not None and rc) else None
        out[f"disagreement_{name}"] = {
            "cases_graded_differently": diff_cases, "n_cases": len(diff_cases),
            "cost_relative_difference": cost_rel,
            "flag_cases": len(diff_cases) > DISAGREE_CASES,
            "flag_cost": cost_rel is not None and abs(cost_rel) > DISAGREE_COST,
        }
    return out


def write_run_meta(out_dir: Path, settings: Settings, picked: list[MatrixQuestion], estimate: dict,
                   modes: tuple[Mode, ...] = MODES) -> dict:
    p = Path(out_dir) / RUN_FILE
    meta = json.loads(p.read_text(encoding="utf-8")) if p.is_file() else {
        "run_id": Path(out_dir).name, "created": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "mock": settings.mock}
    meta.update({
        "updated": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "what": "Final Prompt 8 live end-to-end check: 20 TEST questions x " + ", ".join(m.value for m in modes),
        "policy": settings.policy, "default_policy": settings.app.router.default_policy,
        "seed": SEED, "questions": [q.id for q in picked],
        "per_source": {s: sum(1 for q in picked if q.source == s) for s in sorted({q.source for q in picked})},
        "modes": [m.value for m in modes],
        "role_labels": {r.value: settings.label_for(r) for r in (ModelRole.small, ModelRole.medium,
                                                                 ModelRole.strong, ModelRole.verifier)},
        "models": {r.value: settings.model_for(r) for r in (ModelRole.small, ModelRole.medium, ModelRole.strong,
                                                             ModelRole.verifier)},
        "estimate": {k: estimate[k] for k in ("min_calls", "max_calls")},
        "cache": False, "fallback": False,
        "abort_rule": f"stop if more than {MAX_FAIL_SHARE:.0%} of the model calls failed (from call "
                      f"{MIN_CALLS_FOR_ABORT} on)",
        "labels": {"cost": "estimated cost at reference prices"},
    })
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(meta, indent=2), encoding="utf-8", newline="\n")
    return meta


def load_picked(root: Path = ROOT) -> list[MatrixQuestion]:
    """The 20 questions (needs the replay frontier files)."""
    cascade = json.loads((root / "results" / "cascade-1" / "frontier.json").read_text(encoding="utf-8"))
    replay_ids = {q["id"] for q in cascade["questions"]}
    return pick_cases(load_questions(), evaluate_on_test(), replay_ids)


# ---------------------------------------------------------------- Markdown files

def _pct(x) -> str:
    return "-" if x is None else f"{100 * x:.1f}%"


def _usd(x) -> str:
    return "-" if x is None else f"${x:.7f}"


def _ms(x) -> str:
    return "-" if x is None else f"{x / 1000:.1f} s"


def compare_markdown(cmp: dict, mock: bool) -> str:
    s = cmp["summary"]
    head = "MOCK RUN: these are mock answers, not real results.\n\n" if mock else ""
    lines = [f"# Live end-to-end check vs replay ({cmp['n']} of {cmp['picked']} questions with a live row)",
             "", head + f"Cost: {cmp['cost_note']}.", "", f"Latency: {cmp['latency_note']}.", "",
             f"Replay: {cmp['replay_note']}.", "",
             "| | accuracy | correct | mean cost / question | median latency |", "|---|---|---|---|---|"]
    names = {"live": "LIVE default policy (full system)", "replay_v1_fixed": "replay: v1 tier + fixed escalation",
             "replay_v1_no_escalation": "replay: v1 tier, no escalation", "live_strong": "LIVE always-strong",
             "replay_strong": "replay: always-strong (matrix row)"}
    for k, label in names.items():
        b = s[k]
        lines.append(f"| {label} | {_pct(b['accuracy'])} | {b['correct']} | {_usd(b['mean_cost_usd'])} | "
                     f"{_ms(b['median_latency_ms'])} |")
    lines.append("")
    for name in ("default_policy", "always_strong"):
        d = cmp[f"disagreement_{name}"]
        flag = d["flag_cases"] or d["flag_cost"]
        rel = "-" if d["cost_relative_difference"] is None else f"{100 * d['cost_relative_difference']:+.1f}%"
        lines.append(f"- **{name}**: {d['n_cases']} case(s) graded differently from the replay "
                     f"({', '.join(d['cases_graded_differently']) or 'none'}); mean cost live vs replay {rel}. "
                     + ("**FLAGGED (more than 2 cases or 15% cost): see the explanation in PROGRESS.md.**" if flag
                        else "Within the limits (2 cases, 15% cost)."))
    lines += ["", "## Per question", "",
              "| question | source | live plan | escalated | live | replay | live $ | replay $ | strong live | strong replay |",
              "|---|---|---|---|---|---|---|---|---|---|"]
    mark = {True: "right", False: "wrong", None: "-"}
    for p in cmp["per_question"]:
        lv, rp, sl, sr = p["live"], p["replay_v1_fixed"], p["live_strong"], p["replay_strong"]
        rp_path = rp["start"] + (f">{rp['escalated_to']}" if rp["escalated_to"] else "") if rp["start"] else "-"
        lines.append(f"| {p['question_id']} | {p['source']} | {lv['planned']} | {'yes' if lv['escalated'] else 'no'} "
                     f"| {mark[lv['correct']]} | {mark[rp['correct']]} ({rp_path}) | {_usd(lv['cost'])} | "
                     f"{_usd(rp['cost'])} | {mark[sl['correct']]} | {mark[sr['correct']]} |")
    return "\n".join(lines) + "\n"


def audit_markdown(rows: list[dict], picked_ids: list[str], mock: bool) -> str:
    last = latest(rows)
    out = ["# Hand audit: the 20 live answers (default policy) + the always-strong answers", "",
           ("MOCK RUN: mock answers, nothing to audit.\n" if mock else ""),
           "Judge the ANSWER, not the grader. If a grade is wrong, the GRADER is fixed (and logged below); "
           "answers are never changed.", "", "## Grader-fix log", "", "(none yet)", ""]
    for qid in picked_ids:
        for mode in ("adaptive", "baseline_strong"):
            r = last.get((qid, mode))
            if not r:
                continue
            mark = {True: "RIGHT", False: "WRONG", None: "NOT GRADED"}[r["correct"]]
            out += [f"## {qid} · {mode} · {mark}", "",
                    f"- grader: `{r['grader']}` · expected: `{json.dumps(r['expected'], ensure_ascii=False)}` · "
                    f"detail: {r['grade_detail']}",
                    f"- plan: `{r['planned']}` · escalated: {r['escalated']} · status: {r['status']}", "",
                    "Question:", "", "> " + (r["input"] or "").replace("\n", "\n> "), "",
                    "Answer:", "", "> " + (r["answer"] or "(no answer)").replace("\n", "\n> "), "",
                    "Your verdict: ______", ""]
    return "\n".join(out)


__all__ = ["AbortRun", "LiveCheck", "compare", "load_final1_cases", "load_picked", "pick_cases", "planned_calls",
           "read_rows", "write_run_meta", "compare_markdown", "audit_markdown", "regrade"]
