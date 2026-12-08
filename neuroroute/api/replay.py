"""POST /replay/estimate (Final Prompt 7): replay a team's traffic through the planner and project the bill. $0.

NO model is ever called. Every prompt goes through the same steps as the $0 preview (/plan/live): analyzer,
rule-based estimator (local BM25 probe), planner under the ACTIVE policy (no routing memory), plus the learned
router's prediction (p_t, c_t) for every tier.

Privacy: the uploaded file is read into memory, planned, and dropped. Nothing here writes a file, a trace, an ops
record, a cache entry or a log line containing prompt text (errors name a line number, never its content).

How the numbers are made (all ESTIMATES at reference prices, labelled as such):
- cost of one model call at tier t = the learned router's c_t for that prompt: kNN-weighted median REAL tokens of
  similar matrix questions x reference prices (category median when no neighbour is close).
- NeuroRoute's cost of a prompt = one c_t per text-model call in the plan's PRIMARY path (fallback / escalation
  branches excluded) + the planner's estimate for a verifier call. A bare-arithmetic prompt answered by the
  calculator alone costs $0.
- always-small / -medium / -strong = one call of that tier per prompt (the matrix's fixed pipelines).
- the 10th-90th percentile band: each call's c_t x (p10 / median) and (p90 / median) of the REAL per-question cost of
  that tier over the matrix training items (the token spread). The verifier has no band (not in the matrix).
- predicted accuracy = mean p_t of the tier each strategy uses; band = 95% bootstrap over the uploaded prompts. p_t
  is a model estimate, not a calibrated probability ("predicted", never "measured").
"""
from __future__ import annotations

import csv
import io
import json
import threading
import time
from collections import Counter, deque
from typing import Any, Callable

import numpy as np

from neuroroute.analysis.analyzer import analyze
from neuroroute.analysis.estimator import RetrievalProbe, estimate
from neuroroute.components.calculator import bare_expression
from neuroroute.core.config import Settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import FALLBACK_CONDITIONS, ComplexityCategory, NodeType
from neuroroute.planning.planner import Planner

MAX_REPLAY_BYTES = 1_000_000
MAX_REPLAY_PROMPTS = 2000
REPLAY_PER_HOUR = 3                 # public mode, per client
DEFAULT_MONTHLY_VOLUME = 100_000
BOOTSTRAP_RESAMPLES = 1000
BOOTSTRAP_SEED = 2026
TIERS = ("small", "medium", "strong")
LLM_TIER = {NodeType.llm_small: "small", NodeType.llm_medium: "medium", NodeType.llm_strong: "strong"}
TOOL_TYPES = (NodeType.retrieve, NodeType.calculator, NodeType.verify)
HIGH_RISK_FEATURES = ("high_stakes_domain", "high_stakes_intent")
COST_LABEL = "estimated at reference prices (config/pricing.yaml); free-tier calls are billed $0"
ACCURACY_LABEL = ("predicted from the learned router's p_t (a model estimate, not a calibrated probability, not "
                  "measured on your traffic)")
PRIVACY_NOTE = "processed in memory only: never written to disk, traces or logs; no model was called"
ROW_PROMPT_CHARS = 120


# GET /replay/example: a small built-in demo of the replay (synthetic questions written for this demo, planned once
# per server start, $0). It shows what a team's own file would produce, at a scale anyone can read.
EXAMPLE_LABEL = ("12 synthetic questions written for this demo. Your real traffic (up to 2,000 prompts) "
                 "produces this same report at scale.")
EXAMPLE_PROMPTS = (
    "Hi! Thanks for getting back to me.",
    "What are your support hours on weekends?",
    "What is 18% of 2,450?",
    "If I pay 49 dollars per month for 7 months, what do I pay in total?",
    "Explain who is eligible for parental leave and how long it lasts.",
    "What is the Scout's payload capacity and how many requests per minute does the standard API tier allow?",
    "Write a Python function that removes duplicates from a list while keeping the order.",
    "Compare TCP and UDP for a multiplayer game and recommend one.",
    "Summarise the travel expense policy in three bullet points.",
    "How do I export all my data as CSV?",
    "Translate 'your order has shipped' into Spanish.",
    "I think my account was hacked and someone used my credit card. What should I do right now?",
)
# The mix: 1 high-risk question in 12 (8%), close to the synthetic support-desk sample (10%). With 3 of 12 (25%) the
# example projected NeuroRoute MORE expensive than always-strong (each high-risk question gets strong + a verifier).
EXAMPLE_NOTE = ("The mix was chosen to show each kind of step: 1 of the 12 is high-risk (8%). Your bill depends on your "
                "own mix: every high-risk question gets the strong model plus a verifier, so a file with many of them "
                "can cost MORE than always-strong.")


class ReplayError(ValueError):
    """A file the replay can't use. The message NEVER contains prompt text (line numbers only)."""

    def __init__(self, message: str, status: int = 400, limit: int | None = None) -> None:
        super().__init__(message)
        self.status, self.limit = status, limit


class ReplayLimiter:
    """At most `limit` uploads per `window_s` per client (public mode: 3 per hour). Returns the wait in seconds."""

    def __init__(self, limit: int = REPLAY_PER_HOUR, window_s: float = 3600.0, *,
                 clock: Callable[[], float] = time.monotonic, max_clients: int = 10000) -> None:
        self.limit, self.window_s, self._clock, self.max_clients = limit, window_s, clock, max_clients
        self._calls: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def try_acquire(self, client: str) -> float | None:
        """None = allowed (and counted); else seconds until the next upload is allowed."""
        with self._lock:
            now = self._clock()
            if len(self._calls) > self.max_clients:
                self._calls = {c: w for c, w in self._calls.items() if w and now - w[-1] < self.window_s}
            w = self._calls.setdefault(client, deque())
            while w and now - w[0] >= self.window_s:
                w.popleft()
            if len(w) >= self.limit:
                return max(1.0, self.window_s - (now - w[0]))
            w.append(now)
            return None


# ---------------------------------------------------------------- parsing (in memory)

def detect_format(text: str, hint: str | None) -> str:
    if hint in ("csv", "jsonl"):
        return hint
    first = text.lstrip()[:1]
    return "jsonl" if first in ("{", '"') else "csv"


def parse_traffic(body: bytes, fmt: str | None = None) -> tuple[list[str], int]:
    """(prompts, blank rows skipped). CSV needs a column named "prompt"; JSONL lines are {"prompt": "..."} objects
    or plain JSON strings. Raises ReplayError (no prompt text in the message)."""
    if len(body) > MAX_REPLAY_BYTES:
        raise ReplayError(f"the file is {len(body):,} bytes; the limit is {MAX_REPLAY_BYTES:,} bytes (1 MB)", 413,
                          MAX_REPLAY_BYTES)
    try:
        text = body.decode("utf-8-sig")
    except UnicodeDecodeError:
        raise ReplayError("the file is not UTF-8 text (save it as UTF-8 CSV or JSONL)") from None
    if not text.strip():
        raise ReplayError("the file is empty")
    kind = detect_format(text, fmt)
    prompts: list[str] = []
    blank = 0

    def add(p: str) -> None:
        nonlocal blank
        if not p.strip():
            blank += 1
            return
        prompts.append(p)
        if len(prompts) > MAX_REPLAY_PROMPTS:
            raise ReplayError(f"the file has more than {MAX_REPLAY_PROMPTS:,} prompts; the limit is "
                              f"{MAX_REPLAY_PROMPTS:,}", 413, MAX_REPLAY_PROMPTS)

    if kind == "jsonl":
        for no, line in enumerate(text.splitlines(), start=1):
            if not line.strip():
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                raise ReplayError(f"JSONL line {no} is not valid JSON") from None
            if isinstance(obj, str):
                add(obj)
            elif isinstance(obj, dict) and isinstance(obj.get("prompt"), str):
                add(obj["prompt"])
            else:
                raise ReplayError(f'JSONL line {no} needs a "prompt" text field (or be a JSON string)')
    else:
        try:
            reader = csv.reader(io.StringIO(text, newline=""))
            header = next(reader, None)
            cols = [(h or "").strip().lower() for h in (header or [])]
            if "prompt" not in cols:
                raise ReplayError('the CSV needs a header row with a column named "prompt"')
            at = cols.index("prompt")
            for row in reader:
                if not row:
                    continue
                add(row[at] if at < len(row) else "")
        except csv.Error:
            raise ReplayError("the CSV could not be read (check the quotes)") from None
    if not prompts:
        raise ReplayError("the file has no non-empty prompts")
    return prompts, blank


# ---------------------------------------------------------------- matrix token spread

def tier_spread(model) -> dict[str, dict[str, float]]:
    """Per tier: p10 / median / p90 of the REAL per-question cost over the router's training items."""
    out = {}
    for t in TIERS:
        costs = np.asarray([model.cost_of(t, it.tokens_in[t], it.tokens_out[t]) for it in model.items], dtype=float)
        p10, med, p90 = (float(np.percentile(costs, q)) for q in (10, 50, 90))
        out[t] = {"p10_usd": p10, "median_usd": med, "p90_usd": p90,
                  "low_ratio": p10 / med if med > 0 else 1.0, "high_ratio": p90 / med if med > 0 else 1.0,
                  "items": int(len(costs))}
    return out


def _bootstrap(values: list[float]) -> tuple[float, float, float] | None:
    if not values:
        return None
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = v[rng.integers(0, len(v), size=(BOOTSTRAP_RESAMPLES, len(v)))].mean(axis=1)
    return float(v.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# ---------------------------------------------------------------- the replay

def _plan_one(text: str, *, settings: Settings, probe: RetrievalProbe, planner: Planner, model, verify_usd: float,
              budget_preset: str | None, lam: float | None) -> dict[str, Any]:
    from neuroroute.api.live_plan import feature_spans
    from neuroroute.learning.router_model import feature_vector
    analysis = analyze(text, None, settings=settings.app.analyzer)
    est = estimate(analysis, settings.app.estimator, probe)
    plan = planner.plan(analysis, est, budget_preset=budget_preset, cost_penalty=lam)
    primary = [n for n in plan.nodes if n.condition not in FALLBACK_CONDITIONS]
    calls = [LLM_TIER[n.type] for n in primary if n.type in LLM_TIER]
    tier = max(calls, key=TIERS.index) if calls else "tool_only"
    tools = sorted({n.type.value for n in primary if n.type in TOOL_TYPES})
    high_risk = est.category == ComplexityCategory.high_risk
    triggers: list[str] = []
    if high_risk:
        hits = [f for f in feature_spans(text, est.features) if f.name in HIGH_RISK_FEATURES]
        triggers = sorted({text[s:e].lower() for f in hits for s, e in f.spans})
    bare = bare_expression(analysis.text) is not None
    pred = model.predict(analysis.text, feature_vector(est, analysis, bare), est.category.value)
    n_verify = sum(1 for n in primary if n.type == NodeType.verify)
    return {"tier": tier, "calls": calls, "tools": tools, "high_risk": high_risk, "triggers": triggers,
            "category": est.category.value, "score": est.score, "policy": plan.policy,
            "p": pred.p, "c": pred.c, "verify_usd": verify_usd * n_verify, "model_calls": len(calls) + n_verify}


def replay(prompts: list[str], *, settings: Settings, prices: PriceTable, probe: RetrievalProbe, planner: Planner,
           model, budget_preset: str | None = None, lam: float | None = None,
           monthly_volume: int = DEFAULT_MONTHLY_VOLUME, blank: int = 0, max_chars: int | None = None,
           ) -> dict[str, Any]:
    """Plan every prompt ($0) and project the bill. `model` = the learned router (needed for p_t and c_t)."""
    started = time.perf_counter()
    max_chars = max_chars or settings.app.analyzer.max_text_chars
    from neuroroute.planning.registry import estimate_call
    verify_usd = estimate_call(NodeType.verify, settings, prices).cost_usd
    spread = tier_spread(model)
    planned: list[dict[str, Any]] = []
    rows: list[dict[str, Any]] = []
    too_long = failed = 0
    for i, raw in enumerate(prompts):
        text = raw.strip()
        if len(text) > max_chars:
            too_long += 1
            rows.append({"index": i, "status": "skipped_too_long", "prompt": text[:ROW_PROMPT_CHARS]})
            continue
        try:
            r = _plan_one(text, settings=settings, probe=probe, planner=planner, model=model, verify_usd=verify_usd,
                          budget_preset=budget_preset, lam=lam)
        except Exception:  # noqa: BLE001 - one bad prompt must not stop the replay; its text is never logged
            failed += 1
            rows.append({"index": i, "status": "failed", "prompt": text[:ROW_PROMPT_CHARS]})
            continue
        point = sum(r["c"][t] for t in r["calls"]) + r["verify_usd"]
        low = sum(r["c"][t] * spread[t]["low_ratio"] for t in r["calls"]) + r["verify_usd"]
        high = sum(r["c"][t] * spread[t]["high_ratio"] for t in r["calls"]) + r["verify_usd"]
        r.update(cost=point, cost_low=low, cost_high=high)
        planned.append(r)
        rows.append({"index": i, "status": "planned", "prompt": text[:ROW_PROMPT_CHARS], "tier": r["tier"],
                     "category": r["category"], "score": round(r["score"], 3), "tools": r["tools"],
                     "high_risk": r["high_risk"], "triggers": r["triggers"], "model_calls": r["model_calls"],
                     "estimated_cost_usd": round(point, 8),
                     "p_correct_predicted": (round(r["p"][r["tier"]], 4) if r["tier"] in TIERS else None)})
    n = len(planned)
    per_k = 1000.0 / n if n else 0.0

    def strategy(name: str, costs: list[tuple[float, float, float]], ps: list[float], note: str) -> dict[str, Any]:
        tot = [sum(c[k] for c in costs) * per_k for k in range(3)]
        acc = _bootstrap(ps)
        return {"name": name, "note": note,
                "cost_per_1000_usd": round(tot[0], 6), "cost_per_1000_p10_usd": round(tot[1], 6),
                "cost_per_1000_p90_usd": round(tot[2], 6),
                "monthly_usd": round(tot[0] * monthly_volume / 1000, 2),
                "monthly_p10_usd": round(tot[1] * monthly_volume / 1000, 2),
                "monthly_p90_usd": round(tot[2] * monthly_volume / 1000, 2),
                "predicted_accuracy": None if acc is None else {
                    "mean": round(acc[0], 4), "ci95_low": round(acc[1], 4), "ci95_high": round(acc[2], 4),
                    "n": len(ps)}}

    policy = planned[0]["policy"] if planned else settings.policy
    strategies = [strategy(
        "neuroroute", [(r["cost"], r["cost_low"], r["cost_high"]) for r in planned],
        [r["p"][r["tier"]] for r in planned if r["tier"] in TIERS],
        f"active policy {settings.policy}; primary path only (escalations not included); calculator-only prompts $0, "
        "excluded from the accuracy mean")]
    for t in TIERS:
        sp = spread[t]
        strategies.append(strategy(
            f"always_{t}", [(r["c"][t], r["c"][t] * sp["low_ratio"], r["c"][t] * sp["high_ratio"]) for r in planned],
            [r["p"][t] for r in planned], f"one {t} call per prompt"))
    ours = strategies[0]
    ours["verifier_cost_per_1000_usd"] = round(sum(r["verify_usd"] for r in planned) * per_k, 6)
    for s in strategies[1:]:
        diff = s["monthly_usd"] - ours["monthly_usd"]
        s["neuroroute_saving_monthly_usd"] = round(diff, 2)
        s["neuroroute_saving_pct"] = round(100 * diff / s["monthly_usd"], 1) if s["monthly_usd"] > 0 else None
        s["saving_sentence"] = (f"NeuroRoute is estimated ${diff:,.2f}/month cheaper than {s['name'].replace('_', ' ')}"
                                if diff > 0 else
                                f"NeuroRoute is estimated ${-diff:,.2f}/month MORE expensive than "
                                f"{s['name'].replace('_', ' ')}" if diff < 0 else
                                f"No estimated difference vs {s['name'].replace('_', ' ')}")

    tier_mix = Counter(r["tier"] for r in planned)
    cat_mix = Counter(r["category"] for r in planned)
    tools = Counter(t for r in planned for t in r["tools"])
    trig = Counter(w for r in planned for w in r["triggers"])
    hr = sum(1 for r in planned if r["high_risk"])
    return {
        "model_calls_made": 0,
        "privacy": PRIVACY_NOTE,
        "policy": policy,
        "lambda": lam,
        "budget_preset": budget_preset or settings.default_budget_preset,
        "counts": {"uploaded": len(prompts) + blank, "planned": n, "blank_skipped": blank,
                   "too_long_skipped": too_long, "failed": failed, "max_chars": max_chars},
        "tier_mix": {k: tier_mix.get(k, 0) for k in (*TIERS, "tool_only")},
        "category_mix": dict(sorted(cat_mix.items())),
        "tools_used": {t.value: tools.get(t.value, 0) for t in TOOL_TYPES},
        "high_risk": {"count": hr, "share": round(hr / n, 4) if n else 0.0,
                      "trigger_words": [{"word": w, "count": c} for w, c in trig.most_common(15)]},
        "monthly_volume": monthly_volume,
        "strategies": strategies,
        "labels": {"cost": COST_LABEL, "accuracy": ACCURACY_LABEL,
                   "band": "10th-90th percentile band from the real per-question token spread of each tier in the "
                           "outcome matrix (training items)"},
        "cost_spread": {t: {k: (round(v, 8) if isinstance(v, float) else v) for k, v in s.items()}
                         for t, s in spread.items()},
        "router_model_id": model.data_hash[:12],
        "rows": rows,
        "elapsed_ms": round((time.perf_counter() - started) * 1000, 1),
    }
