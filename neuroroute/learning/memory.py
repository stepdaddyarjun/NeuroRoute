"""Routing memory (P10): NeuroRoute learns its STARTING tier from its own finished requests.

It only uses what the router itself saw at runtime: the first-pass heuristic confidence, whether the answer was
accepted, whether an escalation happened and what it changed, cost and latency. It never sees benchmark labels
(the grade of an answer), so it can learn online, in production, with no answer key.

Store
  One JSON line per finished ADAPTIVE request: data/memory/real.jsonl or data/memory/mock.jsonl (never mixed;
  a line whose `mock` flag does not match the store is ignored). Baselines, requests with memory off and failed
  requests (a model call failed, no answer, deadline) never write. Oldest records are dropped past max_records.

Lookup
  BM25 (rank-bm25's BM25Plus, delta=0) over the stored, normalised query texts, with a SMOOTHED IDF
  log((N + idf_prior_records + 1) / df): stable when a few records share a topic, plain BM25 IDF when N is large. Similarity in [0, 1] = min(forward, backward):
    forward  = BM25 score / sum of the IDF of the new query's words (as in retrieval: about the score of a record
               that holds every query word once; words memory has never seen count with the highest IDF)
    backward = IDF-weighted share of the RECORD's words that also appear in the new query
  so a short record inside a long question (or the other way round) is not "similar". Candidates must have the
  same task_type and has_image. Top k with similarity >= min_similarity.

Policy (planner, after the rule-based tier, BEFORE the budget fit; the budget fit always wins)
  The "memory tier" is the tier an escalation would move: the answer model of a text / RAG plan, or the
  expression-extraction model of a math word problem. Image plans (one vision model) and bare arithmetic
  (0 model calls) are consulted but never changed.
  SKIP-AHEAD to T+1: >= min_support similar records started at the same tier T, escalated with ONE fix only - the
    one-tier bump - and were accepted at T+1, and no similar record was accepted at T on its first pass.
    Why "only the tier bump": if the escalation also widened retrieval (or repaired the pathway), we cannot tell
    which fix helped, and starting one tier up without that other fix would probably fail again.
  STEP-DOWN to T-1: >= min_support similar records started at T-1 and were accepted on their first pass with
    confidence >= step_down_min_confidence, and no similar record at T-1 failed its first pass (escalated or not).
    Never for high_risk, image input, plans with a verifier, or below code_min_tier for a code task.
  Both possible at once = conflicting evidence = no change. At most +/-1 tier. Memory never adds or removes
  retrieval, the calculator or the verifier.
"""
from __future__ import annotations

import json
import math
import os
import threading
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, ValidationError
from rank_bm25 import BM25Plus

from neuroroute.components.retrieval import tokenize
from neuroroute.core.config import ROOT, MemorySettings, Settings
from neuroroute.core.redact import redact
from neuroroute.core.schemas import (EMPTY_ANSWER_ERROR, ComplexityCategory, ExecutionPlan, LLMTask, MemoryInfluence,
                                     MemoryNeighbour,
                                     Mode, NodeStatus, NodeType, TaskType, TerminationReason, Trace)
from neuroroute.planning.registry import TEXT_TIERS, tier_down, tier_up

MODEL_NODES = {NodeType.llm_small, NodeType.llm_medium, NodeType.llm_strong, NodeType.vision, NodeType.verify}
FAILED_TERMINATIONS = {TerminationReason.unrecoverable_error, TerminationReason.deadline_exceeded}
MAX_QUERY_CHARS = 2000


class MemoryRecord(BaseModel):
    """One finished adaptive request, as NeuroRoute saw it at runtime (no grade, no expected answer)."""
    model_config = ConfigDict(extra="forbid")
    memory_id: str                       # = the trace's request id
    created_at: str
    mock: bool
    query: str                           # normalised: lowercase, single spaces, key-like strings redacted
    category: ComplexityCategory
    task_type: TaskType
    has_image: bool
    first_tier: str                      # memory tier of the first plan (llm_small / ... / vision / calculator)
    first_confidence: float | None = None
    first_accepted: bool | None = None
    escalated: bool = False
    escalation_action: str | None = None
    escalation_kind: str | None = None   # tier_only | tier_plus_other | pathway_repair | other
    final_tier: str
    final_accepted: bool
    termination_reason: TerminationReason
    cost_usd: float                      # estimated cost at reference prices
    latency_ms: float
    memory_influence: dict[str, Any] | None = None   # what memory changed for THIS request (compact)


# ---------------------------------------------------------------- helpers

def normalise_query(text: str) -> str:
    return redact(" ".join((text or "").lower().split()))[:MAX_QUERY_CHARS]


def plan_tier(plan: ExecutionPlan) -> str:
    """The tier memory talks about: vision / calculator (bare arithmetic) / the extraction model of a math plan /
    the answer model (for a RAG plan: the 'context is relevant' branch, i.e. the tier the planner chose)."""
    types = {n.type for n in plan.nodes}
    if NodeType.vision in types:
        return NodeType.vision.value
    if any(n.type == NodeType.calculator and n.params.get("expression") for n in plan.nodes):
        return "calculator"
    extract = next((n for n in plan.nodes if n.params.get("task") == LLMTask.extract_expression), None)
    if extract is not None:
        return extract.type.value
    return plan.node(plan.answer_node).type.value


def escalation_kind(fixes: list[str]) -> str | None:
    """Classify what an escalation changed, from its fix list (escalation.py writes these)."""
    if not fixes:
        return None
    if any(f.startswith("drop context") for f in fixes):
        return "pathway_repair"
    tier = [f for f in fixes if f.startswith("model ") or f.startswith("math: expression extraction")]
    other = [f for f in fixes if f not in tier]
    if tier and not other:
        return "tier_only"
    return "tier_plus_other" if tier else "other"


def not_recordable(trace: Trace) -> str | None:
    """Why this trace must NOT be written to memory (None = it may be written)."""
    if trace.mode != Mode.adaptive:
        return f"mode {trace.mode.value}: only adaptive requests are remembered"
    if trace.initial_plan is None or trace.complexity is None:
        return "no plan"
    if trace.abstained or trace.final_answer is None:
        return "no answer was produced"
    if trace.termination_reason in FAILED_TERMINATIONS:
        return f"failed request ({trace.termination_reason.value})"
    # P12: an EMPTY answer (the call worked, the model returned no text, e.g. it spent its whole output budget on
    # hidden reasoning) is a real outcome of that tier, like a hedge, so it may be remembered. Found in a real demo:
    # gpt-oss-20b spent 510 of 512 tokens reasoning, the medium model then answered.
    failed = [r for r in trace.node_results if r.type in MODEL_NODES and r.status == NodeStatus.failed
              and r.error != EMPTY_ANSWER_ERROR]
    if failed:
        # A provider error (HTTP 500, timeout) says nothing about which tier the request needs.
        return f"a model call failed ({failed[0].node_id} {failed[0].type.value})"
    return None


def record_from_trace(trace: Trace) -> MemoryRecord | None:
    if not_recordable(trace) is not None:
        return None
    first = trace.attempts[0] if trace.attempts else None
    first_tier = plan_tier(trace.initial_plan)
    escalated = trace.escalation_count > 0 and trace.amended_plan is not None
    final_tier = first_tier
    if escalated and trace.final_answer_plan_id == trace.amended_plan.plan_id:
        final_tier = plan_tier(trace.amended_plan)
    esc = trace.escalations[-1] if escalated and trace.escalations else None
    mem = trace.initial_plan.memory
    return MemoryRecord(
        memory_id=trace.request_id, created_at=trace.timestamp, mock=trace.mock,
        query=normalise_query(trace.input_text), category=trace.complexity.category,
        task_type=trace.complexity.task_type, has_image=trace.has_image,
        first_tier=first_tier, first_confidence=first.confidence if first else None,
        first_accepted=first.accepted if first else None, escalated=escalated,
        escalation_action=esc.action if esc else None, escalation_kind=escalation_kind(esc.fixes) if esc else None,
        final_tier=final_tier, final_accepted=not trace.low_confidence,
        termination_reason=trace.termination_reason, cost_usd=trace.estimated_cost_usd,
        latency_ms=trace.total_latency_ms,
        memory_influence=None if mem is None else {
            "action": mem.action, "rule_tier": mem.rule_tier, "memory_tier": mem.memory_tier,
            "planned_tier": mem.planned_tier, "changed_plan": mem.changed_plan, "support_ids": mem.support_ids},
    )


# ---------------------------------------------------------------- similarity index

class _Index:
    """BM25 over the stored query texts. Built lazily; rebuilt when the store file changes."""

    def __init__(self, records: list[MemoryRecord], idf_prior: int = 100) -> None:
        self.records: list[MemoryRecord] = []
        self.tokens: list[list[str]] = []
        for r in records:
            toks = tokenize(r.query)
            if toks:                       # a record with no content words can never be similar
                self.records.append(r)
                self.tokens.append(toks)
        self.bm25 = BM25Plus(self.tokens, delta=0) if self.tokens else None
        # Smoothed IDF = log((N + prior + 1) / df). Plain BM25 IDF comes from the records alone: when a few records
        # share a topic, their shared words ("tcp", "udp") get almost no weight and one rare word dominates, so the
        # SAME two questions looked less similar after each new record on that topic (0.80 -> 0.63 -> 0.48 in the
        # P10 real demo). The prior acts like `prior` extra records that contain none of the words.
        n = len(self.tokens)
        self.max_idf = math.log(n + idf_prior + 1) if self.tokens else 0.0
        if self.bm25 is not None:
            df = Counter(t for toks in self.tokens for t in set(toks))
            self.bm25.idf = {t: math.log((n + idf_prior + 1) / c) for t, c in df.items()}

    def _idf(self, term: str) -> float:
        return self.bm25.idf.get(term, self.max_idf) if self.bm25 else 0.0

    def similarities(self, query: str) -> list[tuple[MemoryRecord, float]]:
        q = list(dict.fromkeys(tokenize(query)))
        if not q or self.bm25 is None:
            return []
        q_set = set(q)
        denom = sum(self._idf(t) for t in q)
        scores = self.bm25.get_scores(q)
        out = []
        for rec, toks, score in zip(self.records, self.tokens, scores):
            fwd = min(1.0, float(score) / denom) if denom > 0 else 0.0
            d = set(toks)
            d_w = sum(self._idf(t) for t in d)
            back = sum(self._idf(t) for t in d if t in q_set) / d_w if d_w > 0 else 0.0
            out.append((rec, round(max(0.0, min(fwd, back)), 4)))
        return out


def similarity(a: str, b: str) -> float:
    """Similarity of two texts with a one-record index (used by tests and the demo to check paraphrases)."""
    rec = MemoryRecord(memory_id="x", created_at="", mock=True, query=normalise_query(b),
                       category=ComplexityCategory.simple, task_type=TaskType.factual_query, has_image=False,
                       first_tier="llm_small", final_tier="llm_small", final_accepted=True,
                       termination_reason=TerminationReason.confidence_met, cost_usd=0, latency_ms=0)
    sims = _Index([rec], MemorySettings().idf_prior_records).similarities(normalise_query(a))
    return sims[0][1] if sims else 0.0


# ---------------------------------------------------------------- the store

def default_path(settings: Settings) -> Path:
    base = os.environ.get("NEUROROUTE_MEMORY_DIR")
    folder = Path(base) if base else (ROOT / settings.app.memory.dir)
    return folder / ("mock.jsonl" if settings.mock else "real.jsonl")


class RoutingMemory:
    def __init__(self, path: Path | str, *, mock: bool, cfg: MemorySettings, label: str | None = None) -> None:
        self.path = Path(path)
        self.mock = mock
        self.cfg = cfg
        self.label = label or ("mock" if mock else "real")
        self._lock = threading.Lock()
        self._stamp: tuple[int, int] | None = None     # (size, mtime_ns) of the file the index was built from
        self._records: list[MemoryRecord] = []
        self._index: _Index | None = None
        self.ignored = {"other_mode": 0, "invalid": 0}

    @classmethod
    def for_settings(cls, settings: Settings) -> "RoutingMemory":
        return cls(default_path(settings), mock=settings.mock, cfg=settings.app.memory)

    # ------------------------------------------------------------ load
    def _file_stamp(self) -> tuple[int, int] | None:
        try:
            st = self.path.stat()
        except FileNotFoundError:
            return None
        return st.st_size, st.st_mtime_ns

    def _load(self) -> None:
        """(Re)read the file when it changed since the last lookup. Called with the lock held."""
        stamp = self._file_stamp()
        if stamp == self._stamp and self._index is not None:
            return
        records: list[MemoryRecord] = []
        ignored = {"other_mode": 0, "invalid": 0}
        if stamp is not None:
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    rec = MemoryRecord.model_validate_json(line)
                except ValidationError:
                    ignored["invalid"] += 1
                    continue
                if rec.mock != self.mock:            # mock and real outcomes are never mixed
                    ignored["other_mode"] += 1
                    continue
                records.append(rec)
        self._records = records[-self.cfg.max_records:]
        self._index = _Index(self._records, self.cfg.idf_prior_records)
        self._stamp = stamp
        self.ignored = ignored

    def records(self) -> list[MemoryRecord]:
        with self._lock:
            self._load()
            return list(self._records)

    # ------------------------------------------------------------ write
    def append(self, record: MemoryRecord) -> None:
        if record.mock != self.mock:
            raise ValueError(f"refusing to write a {'mock' if record.mock else 'real'} record to the "
                             f"{'mock' if self.mock else 'real'} memory store {self.path}")
        line = json.dumps(record.model_dump(mode="json"), ensure_ascii=False)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with open(self.path, "a", encoding="utf-8") as fh:
                fh.write(line + "\n")
            lines = self.path.read_text(encoding="utf-8").splitlines()
            if len(lines) > self.cfg.max_records:        # cap: the oldest records are dropped
                kept = [ln for ln in lines if ln.strip()][-self.cfg.max_records:]
                self.path.write_text("".join(ln + "\n" for ln in kept), encoding="utf-8")

    def remember(self, trace: Trace) -> MemoryRecord | None:
        """Write one finished request (None when it must not be remembered, see not_recordable)."""
        rec = record_from_trace(trace)
        if rec is not None:
            self.append(rec)
        return rec

    def reset(self) -> int:
        """Delete every record. Returns how many there were."""
        with self._lock:
            self._load()
            n = len(self._records)
            if self.path.exists():
                self.path.unlink()
            self._stamp, self._records, self._index = None, [], None
            return n

    # ------------------------------------------------------------ read
    def lookup(self, query: str, task_type: TaskType, has_image: bool) -> tuple[list[MemoryNeighbour], dict]:
        """Top-k similar past requests (same task_type and has_image, similarity >= min_similarity).
        Also returns lookup facts for the reason text (records, candidates, best similarity)."""
        with self._lock:
            self._load()
            index = self._index
        sims = index.similarities(normalise_query(query)) if index else []
        cands = [(r, s) for r, s in sims if r.task_type == task_type and r.has_image == has_image]
        cands.sort(key=lambda rs: (-rs[1], rs[0].created_at))
        best = cands[0][1] if cands else None
        hits = [(r, s) for r, s in cands if s >= self.cfg.min_similarity][:self.cfg.top_k]
        nbs = [MemoryNeighbour(memory_id=r.memory_id, similarity=s, first_tier=r.first_tier,
                               first_accepted=r.first_accepted, first_confidence=r.first_confidence,
                               escalated=r.escalated, escalation_kind=r.escalation_kind, final_tier=r.final_tier,
                               final_accepted=r.final_accepted) for r, s in hits]
        return nbs, {"records": len(self._records), "candidates": len(cands), "best_similarity": best}

    def stats(self) -> dict:
        recs = self.records()
        applied = Counter(r.memory_influence.get("action") for r in recs
                          if r.memory_influence and r.memory_influence.get("changed_plan"))
        return {
            "store": self.label, "mock": self.mock, "path": _display_path(self.path), "records": len(recs),
            "per_task_type": dict(sorted(Counter(r.task_type.value for r in recs).items())),
            "per_first_tier": dict(sorted(Counter(r.first_tier for r in recs).items())),
            "escalated": sum(1 for r in recs if r.escalated),
            "skip_aheads_applied": applied.get("skip_ahead", 0),
            "step_downs_applied": applied.get("step_down", 0),
            "ignored_lines": dict(self.ignored),
            "max_records": self.cfg.max_records,
        }


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.name


# ---------------------------------------------------------------- policy

def describe(n: MemoryNeighbour) -> str:
    if n.escalated:
        how = (f"{n.first_tier} -> {n.final_tier} escalated ({n.escalation_kind}), "
               f"{'accepted' if n.final_accepted else 'NOT accepted'}")
    else:
        conf = f" {n.first_confidence:.2f}" if n.first_confidence is not None else ""
        how = f"{n.first_tier} {'accepted' if n.first_accepted else 'NOT accepted'}{conf} first time"
    return f"{n.memory_id} (sim {n.similarity:.2f}): {how}"


def decide(rule_tier: NodeType | None, neighbours: list[MemoryNeighbour], facts: dict, *, store: str,
           cfg: MemorySettings, not_applicable: str | None, category: ComplexityCategory, task_type: TaskType,
           has_verifier: bool, code_min_tier: NodeType) -> tuple[NodeType | None, MemoryInfluence]:
    """The memory policy. Returns (new tier or None for no change, the influence record for the plan)."""
    def result(reason: str, new: NodeType | None = None, action: str = "none",
               support: list[MemoryNeighbour] | None = None) -> tuple[NodeType | None, MemoryInfluence]:
        return new, MemoryInfluence(store=store, action=action, rule_tier=rule_tier.value if rule_tier else None,
                                    memory_tier=new.value if new else None, neighbours=neighbours,
                                    support_ids=[n.memory_id for n in support or []], reason=reason)

    head = f"memory ({store}, {facts.get('records', 0)} records)"
    if not neighbours:
        best = facts.get("best_similarity")
        why = (f"best similarity {best:.2f} < {cfg.min_similarity}" if best is not None
               else f"no record with task type {task_type.value}")
        return result(f"consulted {head}: no similar past request ({why}); no change")
    listing = "; ".join(describe(n) for n in neighbours)
    if not_applicable is not None or rule_tier is None:
        return result(f"consulted {head}: {len(neighbours)} similar [{listing}]; no change: {not_applicable}")

    k = cfg.min_support
    up = tier_up(rule_tier) if rule_tier != NodeType.llm_strong else None
    down = tier_down(rule_tier) if rule_tier != NodeType.llm_small else None
    T, U, D = rule_tier.value, up.value if up else None, down.value if down else None

    at_t = [n for n in neighbours if n.first_tier == T]
    skip_for = [n for n in at_t if n.escalated and n.escalation_kind == "tier_only" and n.final_tier == U
                and n.final_accepted] if up else []
    skip_against = [n for n in at_t if n.first_accepted]
    skip_mixed = [n for n in at_t if n.escalated and n.escalation_kind != "tier_only" and n.final_tier == U]
    at_d = [n for n in neighbours if n.first_tier == D] if down else []
    step_for = [n for n in at_d if n.first_accepted and (n.first_confidence or 0.0) >= cfg.step_down_min_confidence]
    step_against = [n for n in at_d if not n.first_accepted]

    step_block = None
    if down is not None:
        if category == ComplexityCategory.high_risk:
            step_block = "never step down a high_risk request"
        elif has_verifier:
            step_block = "never step down a plan with a verifier"
        elif task_type == TaskType.code_tool and TEXT_TIERS.index(down) < TEXT_TIERS.index(code_min_tier):
            step_block = f"code tasks never go below code_min_tier {code_min_tier.value}"

    skip_ok = up is not None and len(skip_for) >= k and not skip_against
    step_ok = down is not None and step_block is None and len(step_for) >= k and not step_against
    ids = lambda ns: ", ".join(n.memory_id for n in ns)    # noqa: E731

    if skip_ok and step_ok:
        return result(f"consulted {head}: conflicting evidence - {len(skip_for)} similar requests needed {U} "
                      f"but {len(step_for)} passed at {D} [{listing}]; no change")
    if skip_ok:
        return result(f"learned: {len(skip_for)} similar requests ({ids(skip_for)}) failed at {T} and passed at "
                      f"{U}; starting at {U} saves a call [{listing}]", up, "skip_ahead", skip_for)
    if step_ok:
        return result(f"learned: {len(step_for)} similar requests ({ids(step_for)}) were accepted first time at "
                      f"{D} with confidence >= {cfg.step_down_min_confidence} and none failed there; starting at "
                      f"{D} instead of {T} (cheaper) [{listing}]", down, "step_down", step_for)

    # Not enough (or conflicting) evidence: say exactly why.
    bits = []
    if up is not None and skip_for and skip_against:
        bits.append(f"conflicting evidence at {T}: {len(skip_for)} escalated to {U}, {len(skip_against)} accepted "
                    f"at {T}")
    elif up is not None and skip_for:
        bits.append(f"skip-ahead: {len(skip_for)} of {k} needed")
    if skip_mixed:
        bits.append(f"{len(skip_mixed)} escalated {T} -> {U} with more than the tier bump (e.g. wider retrieval), "
                    "so they do not show the tier alone was the fix")
    if down is not None and step_for:
        if step_block:
            bits.append(f"step-down blocked: {step_block}")
        elif step_against:
            bits.append(f"conflicting evidence at {D}: {len(step_for)} passed, {len(step_against)} failed")
        else:
            bits.append(f"step-down: {len(step_for)} of {k} needed")
    if not bits:
        bits.append(f"no similar request started at {T}" + (f" or {D}" if D else "")
                    + " with a usable outcome" if not (at_t or at_d) else "no pattern that supports a change")
    return result(f"consulted {head}, not enough support: {'; '.join(bits)} [{listing}]; no change")
