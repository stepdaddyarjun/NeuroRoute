"""Build neuroroute/web/story/facts.json: every number the STORY page shows, read from the real files (Prompt 4b).

  .\\.venv\\Scripts\\python.exe scripts\\build_story_facts.py              # reads results/, counts tests, writes facts.json
  .\\.venv\\Scripts\\python.exe scripts\\build_story_facts.py --no-pytest  # skip the test count (that fact is then left out)

Rules (the page depends on them):
- No number is typed here. Each fact = {value, unit, label, source, kind}; kind is "real", "estimated" or "mock".
- A file that is missing or has no such field -> the fact is LEFT OUT (listed under "missing"), never replaced by a
  guess. The page hides a stat whose fact is missing.
- No model call. The lambda example uses the $0 /plan/live preview in mock mode (no network, no .env read).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "neuroroute" / "web" / "story" / "facts.json"

FINAL1 = "results/final-1/summary.json"
FINAL1_RAW = "results/final-1/raw/results.jsonl"
FINAL1_PLANS = "data/matrix/final1_plans.jsonl"
MATRIX = "results/matrix-1/summary.json"
OVERHEAD = "results/overhead.json"
LOAD = "results/load-1/summary.json"
CASCADE = "results/cascade-1/metrics.json"
ROUTER_RUNS = ("router-2", "router-1")          # newest first; the story shows the newest that exists
SETTINGS = "config/settings.yaml"
CONFIG_PY = "neuroroute/core/config.py"
SCHEMAS_PY = "neuroroute/core/schemas.py"

# The candidate questions for the lambda slider (chapter 6). Text only, no numbers about results: the FIRST one
# whose learned-router choice changes across the official lambda sweep is used, and the file says so.
LAMBDA_CANDIDATES = (
    "Explain why the sky looks blue during the day but red at sunset.",
    "Compare the main trade-offs between microservices and a monolith for a small team.",
    "What causes inflation, and how do central banks try to control it?",
    "Summarise the causes of the First World War in a few sentences.",
    "Why do some metals rust while others do not?",
)
CARDS_PER_CATEGORY = {"simple": 3, "factual": 4, "retrieval": 4, "math": 3, "vision": 3, "complex": 3}  # = 20 cards


class Facts:
    """Collects facts; a value of None means 'missing' and is recorded, never stored."""

    def __init__(self) -> None:
        self.facts: dict[str, dict[str, Any]] = {}
        self.series: dict[str, dict[str, Any]] = {}
        self.missing: dict[str, str] = {}

    def add(self, key: str, value: Any, unit: str, label: str, source: str, kind: str, note: str | None = None) -> None:
        assert kind in ("real", "estimated", "mock"), kind
        if value is None or (isinstance(value, float) and value != value):
            self.missing[key] = f"no value in {source}"
            return
        f = {"value": value, "unit": unit, "label": label, "source": source, "kind": kind}
        if note:
            f["note"] = note
        self.facts[key] = f

    def add_series(self, key: str, data: Any, source: str, kind: str, label: str, note: str | None = None) -> None:
        assert kind in ("real", "estimated", "mock"), kind
        if not data:
            self.missing[key] = f"no data in {source}"
            return
        s = {"label": label, "source": source, "kind": kind, "data": data}
        if note:
            s["note"] = note
        self.series[key] = s

    def skip(self, prefix: str, why: str) -> None:
        self.missing[prefix] = why


def read_json(root: Path, rel: str) -> Any | None:
    p = root / rel
    if not p.is_file():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def read_jsonl(root: Path, rel: str) -> list[dict] | None:
    p = root / rel
    if not p.is_file():
        return None
    try:
        return [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    except (OSError, ValueError):
        return None


def dig(d: Any, *path: Any) -> Any:
    for k in path:
        if isinstance(d, dict) and k in d:
            d = d[k]
        elif isinstance(d, list) and isinstance(k, int) and -len(d) <= k < len(d):
            d = d[k]
        else:
            return None
    return d


def pct(x: Any) -> float | None:
    return None if x is None else round(100.0 * float(x), 1)


def times(x: Any, k: float, nd: int = 4) -> float | None:
    return None if x is None else round(float(x) * k, nd)


# ---------------------------------------------------------------- final-1 (the benchmark)

def final1(root: Path, F: Facts) -> None:
    s = read_json(root, FINAL1)
    if not isinstance(s, dict):
        F.skip("f1", f"{FINAL1} not found")
        return
    kind = "mock" if s.get("mock") else "real"
    ekind = "mock" if s.get("mock") else "estimated"
    m = s.get("metrics") or {}
    F.add("f1.cases", s.get("paired_cases"), "questions", "benchmark questions (final-1, paired)", FINAL1, kind)
    names = {"adaptive": "NeuroRoute", "baseline_strong": "always strong", "baseline_medium": "always medium",
             "baseline_small": "always small", "oracle": "oracle (best possible choice, computed afterwards)"}
    for mode, name in names.items():
        short = mode.replace("baseline_", "")
        F.add(f"f1.acc.{short}", pct(dig(m, mode, "accuracy")), "%", f"accuracy, {name}", FINAL1, kind)
        F.add(f"f1.cost.{short}", dig(m, mode, "avg_estimated_cost_usd"), "USD", f"cost per question, {name} "
              "(estimated at reference prices)", FINAL1, ekind)
        F.add(f"f1.per1000.{short}", times(dig(m, mode, "avg_estimated_cost_usd"), 1000), "USD",
              f"cost per 1,000 requests, {name} (estimated at reference prices, from final-1's per-question average)",
              FINAL1, ekind)
    a = m.get("adaptive") or {}
    F.add("f1.saving_vs_strong", round(a["cost_reduction_pct_vs_baseline_strong"], 1)
          if "cost_reduction_pct_vs_baseline_strong" in a else None, "%",
          "cost saved vs always-strong (estimated at reference prices)", FINAL1, ekind)
    F.add("f1.saving_vs_medium", round(a["cost_reduction_pct_vs_baseline_medium"], 1)
          if "cost_reduction_pct_vs_baseline_medium" in a else None, "%",
          "cost saved vs always-medium (estimated at reference prices)", FINAL1, ekind)
    F.add("f1.calls", round(a["avg_model_calls"], 2) if "avg_model_calls" in a else None, "calls",
          "model calls per request, NeuroRoute", FINAL1, kind)
    F.add("f1.escalations", a.get("escalations"), "escalations", "escalations in 64 requests", FINAL1, kind)
    F.add("f1.escalation_fixed", a.get("escalation_fixed_answer"), "answers", "escalations that fixed the answer",
          FINAL1, kind)
    F.add("f1.billed", a.get("total_billed_usd"), "USD", "billed (Groq free tier)", FINAL1, kind)
    F.add("f1.auroc", round(dig(s, "confidence_quality", "adaptive", "auroc"), 2)
          if dig(s, "confidence_quality", "adaptive", "auroc") is not None else None, "",
          "AUROC of the heuristic confidence (first pass; small sample)", FINAL1, kind)
    h = dig(s, "splits", "heldout")
    if isinstance(h, dict):
        hm = h.get("metrics") or {}
        F.add("f1.heldout.cases", h.get("paired_cases"), "questions", "frozen held-out questions", FINAL1, kind)
        F.add("f1.heldout.acc.adaptive", pct(dig(hm, "adaptive", "accuracy")), "%",
              "held-out accuracy, NeuroRoute", FINAL1, kind)
        F.add("f1.heldout.acc.strong", pct(dig(hm, "baseline_strong", "accuracy")), "%",
              "held-out accuracy, always strong", FINAL1, kind)
        sv = dig(hm, "adaptive", "cost_reduction_pct_vs_baseline_strong")
        F.add("f1.heldout.saving_vs_strong", None if sv is None else round(sv, 1), "%",
              "held-out cost saved vs always-strong (estimated at reference prices)", FINAL1, ekind)
    else:
        F.skip("f1.heldout", "no held-out split in final-1")
    lc = dig(s, "learning_curve", "final")
    if isinstance(lc, dict):
        F.add("f1.memory.plans_changed", lc.get("plans_changed"), "plans",
              "plans the routing memory changed in final-1", FINAL1, kind)


def final1_cards(root: Path, F: Facts) -> None:
    """Chapter 2: 20 REAL final-1 questions (the first few of each category, by case id) with their real routes."""
    rows = read_jsonl(root, FINAL1_RAW)
    if not rows:
        F.skip("cards", f"{FINAL1_RAW} not found")
        return
    by = {(r["case_id"], r["mode"]): r for r in rows if r.get("status") == "ok"}
    adaptive = sorted((r for r in rows if r.get("mode") == "adaptive" and r.get("status") == "ok"),
                      key=lambda r: r["case_id"])
    cards = []
    for cat, n in CARDS_PER_CATEGORY.items():
        for r in [r for r in adaptive if r.get("category") == cat][:n]:
            strong = by.get((r["case_id"], "baseline_strong"))
            if strong is None:
                continue
            text = " ".join(str(r.get("input") or "").split())
            cards.append({"id": r["case_id"], "category": cat,
                          "text": text if len(text) <= 60 else text[:57].rstrip() + "…",
                          "image": bool(r.get("image")),
                          "route": r.get("planned"), "first_tier": r.get("first_tier"),
                          "escalated": bool(r.get("escalated")),
                          "cost": r.get("estimated_cost_usd"), "cost_strong": strong.get("estimated_cost_usd"),
                          "correct": r.get("correct"), "correct_strong": strong.get("correct")})
    mock = any(r.get("mock") for r in rows)
    F.add_series("cards", cards, FINAL1_RAW, "mock" if mock else "estimated",
                 "20 real final-1 questions (the first of each category by case id), NeuroRoute's real route and "
                 "the estimated cost at reference prices of NeuroRoute vs always-strong",
                 note="accuracy flags are real graded outcomes; costs are estimated at reference prices")
    if cards and all(c["cost"] is not None and c["cost_strong"] is not None for c in cards):
        k = "mock" if mock else "estimated"
        F.add("cards.sum.adaptive", round(sum(c["cost"] for c in cards), 6), "USD",
              "these 20 questions, NeuroRoute (estimated at reference prices)", FINAL1_RAW, k)
        F.add("cards.sum.strong", round(sum(c["cost_strong"] for c in cards), 6), "USD",
              "these 20 questions, always strong (estimated at reference prices)", FINAL1_RAW, k)
        F.add("cards.n", len(cards), "questions", "questions shown", FINAL1_RAW, "real")


def pathways(root: Path, F: Facts) -> None:
    """Chapter 1: three real final-1 plans: a greeting, arithmetic with the calculator, a high-risk question."""
    rows = read_jsonl(root, FINAL1_PLANS)
    if not rows:
        F.skip("pathways", f"{FINAL1_PLANS} not found")
        return
    raw = read_jsonl(root, FINAL1_RAW) or []
    texts = {r["case_id"]: " ".join(str(r.get("input") or "").split()) for r in raw if r.get("mode") == "adaptive"}
    cats = {r["case_id"]: r.get("category") for r in raw if r.get("mode") == "adaptive"}
    picks: list[tuple[str, Callable[[dict], bool]]] = [
        ("greeting", lambda r: [n["type"] for n in r["nodes"]] == ["llm_small"] and cats.get(r["case_id"]) == "simple"),
        ("arithmetic", lambda r: [n["type"] for n in r["nodes"]][:3] == ["llm_small", "calculator", "llm_small"]),
        ("high-risk", lambda r: "verify" in [n["type"] for n in r["nodes"]]
         and "llm_strong" in [n["type"] for n in r["nodes"]]),
    ]
    out = []
    for name, ok in picks:
        r = next((r for r in sorted(rows, key=lambda r: r["case_id"]) if ok(r)), None)
        if r is not None:
            t = texts.get(r["case_id"], "")
            out.append({"kind": name, "case_id": r["case_id"], "text": t if len(t) <= 90 else t[:87].rstrip() + "…",
                        "nodes": [{"id": n["id"], "type": n["type"], "depends_on": n.get("depends_on", []),
                                   "condition": n.get("condition")} for n in r["nodes"]],
                        "answer_node": r.get("answer_node")})
    F.add_series("pathways", out, FINAL1_PLANS, "real", "three plans NeuroRoute really made in final-1")


# ---------------------------------------------------------------- the learned router (router-2 / router-1)

def router(root: Path, F: Facts) -> None:
    name = next((n for n in ROUTER_RUNS if (root / f"results/{n}/metrics.json").is_file()), None)
    if name is None:
        F.skip("r", "no results/router-*/metrics.json")
        return
    src = f"results/{name}/metrics.json"
    fsrc = f"results/{name}/frontier.json"
    m = read_json(root, src) or {}
    F.add("r.run", name, "", "learned-router evaluation run", src, "real")
    F.add("r.test_n", m.get("n_questions"), "questions", "TEST questions (never trained on)", src, "real")
    R = m.get("routers") or {}
    for key, name_ in (("kNN+prior (learned)", "learned"), ("v1 rules", "v1"), ("always-small", "small"),
                       ("always-medium", "medium"), ("always-strong", "strong"), ("oracle", "oracle")):
        F.add(f"r.acc.{name_}", pct(dig(R, key, "accuracy")), "%", f"TEST accuracy, {key}", src, "real")
        F.add(f"r.cost.{name_}", dig(R, key, "cost"), "USD", f"TEST cost per question, {key} (estimated at "
              "reference prices)", src, "estimated")
    pb = dig(m, "paired_bootstrap", "learned vs v1 rules")
    if isinstance(pb, dict):
        F.add("r.diff", round(pb["acc_diff_points"], 1), "points", "learned minus v1, accuracy points (TEST)", src,
              "real")
        F.add("r.ci_lo", round(pb["acc_ci95"][0], 1), "points", "95% CI lower bound, learned vs v1", src, "real")
        F.add("r.ci_hi", round(pb["acc_ci95"][1], 1), "points", "95% CI upper bound, learned vs v1", src, "real")
    F.add("r.promoted", dig(m, "promotion", "promote"), "", "learned router promoted to default", src, "real")
    og = m.get("oracle_gap_closed") or {}
    F.add("r.gap.v1", pct(og.get("v1 rules")), "%", "share of the gap to the oracle closed, v1 rules", src, "real")
    F.add("r.gap.learned", pct(og.get("kNN+prior (learned)")), "%",
          "share of the gap to the oracle closed, learned router", src, "real")
    F.add("r.lambda", round(m["lambda_chosen"], 1) if m.get("lambda_chosen") is not None else None, "per USD",
          "lambda chosen on dev", src, "real")
    sel = m.get("selection") or {}
    F.add("r.k", sel.get("k"), "neighbours", "k nearest neighbours (chosen by cross-validation)", src, "real")

    # learning curve: mean TEST accuracy per training fraction (5 seeds each)
    by: dict[float, list[dict]] = {}
    for p in m.get("learning_curve") or []:
        by.setdefault(p["fraction"], []).append(p)
    curve = [{"fraction": f, "n_train": ps[0]["n_train"],
              "accuracy": round(100 * statistics.fmean(p["accuracy"] for p in ps), 2),
              "cost": statistics.fmean(p["cost"] for p in ps), "seeds": len(ps)} for f, ps in sorted(by.items())]
    F.add_series("learning_curve", curve, src, "real",
                 "learned router: mean TEST accuracy vs size of the training set (seeds averaged)",
                 note="cost is estimated at reference prices")

    fr = read_json(root, fsrc)
    if isinstance(fr, dict):
        pts = [{"name": k, "accuracy": round(100 * v["accuracy"], 2), "cost": v["cost"]}
               for k, v in (fr.get("routers") or {}).items()
               if k in ("always-small", "always-medium", "always-strong", "v1 rules", "oracle", "kNN+prior (learned)")]
        sweep = [{"lambda": p["lambda"], "accuracy": round(100 * p["accuracy"], 2), "cost": p["cost"]}
                 for p in dig(fr, "sweeps", "blend") or []]
        F.add_series("frontier", {"points": pts, "sweep": sweep, "lambda_chosen": fr.get("lambda_chosen")}, fsrc,
                     "mock" if fr.get("mock") else "real",
                     "TEST accuracy vs cost per question: fixed pipelines, v1 rules, the oracle and the learned "
                     "router's lambda sweep", note=fr.get("cost_note"))
        if sweep:
            F.add("r.sweep_lambdas", sorted({p["lambda"] for p in sweep}), "per USD", "the official lambda grid",
                  fsrc, "real")


def cascade(root: Path, F: Facts) -> None:
    m = read_json(root, CASCADE)
    if not isinstance(m, dict):
        F.skip("c", f"{CASCADE} not found")
        return
    S = m.get("strategies") or {}
    F.add("c.acc.v1_fixed", pct(dig(S, "v1_fixed", "accuracy")), "%", "TEST accuracy, v1 + fixed escalation",
          CASCADE, "real")
    F.add("c.acc.learned_voc", pct(dig(S, "learned_voc", "accuracy")), "%",
          "TEST accuracy, learned router + value-of-computation escalation", CASCADE, "real")
    F.add("c.ci_lo", round(dig(m, "promotion", "ci_lower_points"), 1)
          if dig(m, "promotion", "ci_lower_points") is not None else None, "points",
          "95% CI lower bound, learned+VoC vs v1", CASCADE, "real")
    F.add("c.promoted", dig(m, "promotion", "promote"), "", "learned+VoC promoted to default", CASCADE, "real")


def matrix(root: Path, F: Facts) -> None:
    s = read_json(root, MATRIX)
    if not isinstance(s, dict):
        F.skip("mx", f"{MATRIX} not found")
        return
    kind = "mock" if s.get("mock") else "real"
    F.add("mx.questions", s.get("complete_questions"), "questions",
          "questions answered by all three tiers (the outcome matrix)", MATRIX, kind)
    F.add("mx.rows", s.get("rows"), "answers", "graded answers in the outcome matrix", MATRIX, kind)
    o = s.get("overall") or {}
    for t in ("small", "medium", "strong"):
        F.add(f"mx.acc.{t}", dig(o, "tiers", t, "accuracy_pct"), "%", f"accuracy, {t} model, all questions",
              MATRIX, kind)
    F.add("mx.acc.oracle", dig(o, "oracle", "accuracy_pct"), "%", "oracle accuracy (best tier per question)",
          MATRIX, kind)
    F.add("mx.small_only_wrong", o.get("small_fails_strong_right_pct"), "%",
          "questions where small was wrong but strong was right", MATRIX, kind)
    F.add("mx.small_right_strong_wrong", o.get("small_right_strong_fails_pct"), "%",
          "questions where small was right but strong was wrong", MATRIX, kind)


# ---------------------------------------------------------------- engineering

def overhead(root: Path, F: Facts) -> None:
    o = read_json(root, OVERHEAD)
    if not isinstance(o, dict):
        F.skip("oh", f"{OVERHEAD} not found")
        return
    d = dig(o, "memory", "0")
    note = "timed in mock mode with the network blocked; the timed code makes no model call"
    F.add("oh.p50", round(dig(d, "full_decision", "p50_ms"), 2) if dig(d, "full_decision", "p50_ms") else None,
          "ms", "router decision time, p50 (no model call)", OVERHEAD, "real", note)
    F.add("oh.p95", round(dig(d, "full_decision", "p95_ms"), 2) if dig(d, "full_decision", "p95_ms") else None,
          "ms", "router decision time, p95 (no model call)", OVERHEAD, "real", note)
    dps = dig(d, "decisions_per_second_one_core")
    F.add("oh.dps", None if dps is None else int(round(dps)), "decisions/s",
          "routing decisions per second on one core", OVERHEAD, "real", note)


def load(root: Path, F: Facts) -> None:
    s = read_json(root, LOAD)
    if not isinstance(s, dict):
        F.skip("load", f"{LOAD} not found")
        return
    kind = "mock" if s.get("mock") else "real"
    note = "mock model calls that sleep 300 +/- 100 ms; measures the router and server, not the models"
    lv = s.get("levels") or []
    F.add("load.max_clients", max((x["clients"] for x in lv), default=None), "clients",
          "most clients at once in the load test", LOAD, kind, note)
    F.add("load.requests", sum(x["requests"] for x in lv) if lv else None, "requests",
          "requests in the load test", LOAD, kind, note)
    F.add("load.errors", sum(x["errors"] for x in lv) if lv else None, "errors", "errors in the load test", LOAD,
          kind, note)
    F.add("load.max_rps", max((x["throughput_rps"] for x in lv), default=None), "req/s",
          "highest throughput, one process", LOAD, kind, note)
    one = next((x for x in lv if x["clients"] == 1), None)
    F.add("load.overhead_p50_1", dig(one, "router_overhead", "p50_ms"), "ms",
          "router overhead per request at 1 client, p50", LOAD, kind, note)
    F.add("load.knn_100k_p50", dig(s, "knn", "100000", "learned_router_knn", "p50_ms"), "ms",
          "learned-router kNN lookup over 100,000 records, p50", LOAD, kind,
          "synthetic records; measures lookup speed only")


def settings_facts(root: Path, F: Facts) -> None:
    import yaml
    p = root / SETTINGS
    if not p.is_file():
        F.skip("cfg", f"{SETTINGS} not found")
        return
    s = yaml.safe_load(p.read_text(encoding="utf-8")) or {}
    F.add("cfg.timeout", dig(s, "adapter", "timeout_s"), "s", "timeout per model call", SETTINGS, "real")
    F.add("cfg.retries", dig(s, "adapter", "max_retries"), "retries", "retries on 429 / 5xx (backoff, Retry-After)",
          SETTINGS, "real")
    b = s.get("budgets") or {}
    F.add("cfg.budgets", len(b) or None, "presets", "budget presets", SETTINGS, "real")
    F.add("cfg.max_escalations", dig(b, "normal", "max_escalations"), "escalation",
          "escalations allowed per request", SETTINGS, "real")
    F.add("cfg.max_calls", dig(b, "normal", "max_model_calls"), "calls", "model calls allowed (normal budget)",
          SETTINGS, "real")


def code_facts(root: Path, F: Facts) -> None:
    from neuroroute.core.config import PublicDemoSettings
    from neuroroute.core.schemas import NodeType
    if (root / SCHEMAS_PY).is_file():
        F.add("code.node_types", len(list(NodeType)), "node types", "node types in the strict registry", SCHEMAS_PY,
              "real")
    if (root / CONFIG_PY).is_file():
        pd = PublicDemoSettings()
        F.add("demo.per_minute", pd.max_requests_per_minute, "per min", "public demo: requests per minute, everyone",
              CONFIG_PY, "real")
        F.add("demo.per_day", pd.max_requests_per_day, "per day", "public demo: requests per day, everyone",
              CONFIG_PY, "real")
        F.add("demo.client_per_day", pd.client_per_day, "per day", "public API: requests per visitor per day",
              CONFIG_PY, "real")
        F.add("demo.max_chars", pd.max_text_chars, "characters", "public demo: longest question", CONFIG_PY, "real")


def test_count(root: Path, F: Facts) -> None:
    try:
        env = {**os.environ, "NEUROROUTE_MOCK": "true", "NEUROROUTE_SKIP_DOTENV": "1"}
        out = subprocess.run([sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider"],
                             cwd=root, capture_output=True, text=True, timeout=600, env=env).stdout
    except (OSError, subprocess.SubprocessError):
        out = ""
    m = re.search(r"(\d+) tests? collected", out)
    F.add("code.tests", int(m.group(1)) if m else None, "tests", "automated tests (pytest, mock mode, no network)",
          "pytest --collect-only", "real")


def lambda_example(root: Path, F: Facts) -> None:
    """p_t and c_t for one question, from the $0 /plan/live preview (mock mode, network not needed)."""
    try:
        import tempfile
        os.environ.setdefault("NEUROROUTE_MEMORY_DIR", tempfile.mkdtemp(prefix="nr-story-"))
        from fastapi.testclient import TestClient
        from neuroroute.api.main import create_app
        from neuroroute.core.config import load_settings
        from neuroroute.observability.tracing import TraceLogger
        from neuroroute.learning.router_model import choose_tier
        env = {"NEUROROUTE_MOCK": "true", "NEUROROUTE_POLICY": "v1"}
        for role, model, eff in (("SMALL", "openai/gpt-oss-20b", "low"), ("MEDIUM", "openai/gpt-oss-120b", "low"),
                                 ("STRONG", "openai/gpt-oss-120b", "high"), ("VISION", "qwen/qwen3.8-27b", "none"),
                                 ("VERIFIER", "qwen/qwen3.8-27b", "none")):
            env.update({f"{role}_LLM_PROVIDER": "groq", f"{role}_LLM_MODEL": model,
                        f"{role}_LLM_REASONING_EFFORT": eff})
        client = TestClient(create_app(load_settings(env), trace_logger=TraceLogger(Path(tempfile.mkdtemp()))))
        grid = (F.facts.get("r.sweep_lambdas") or {}).get("value") or [0.0, 100.0, 1000.0, 10000.0]
        for text in LAMBDA_CANDIDATES:
            r = client.post("/plan/live", json={"text": text})
            if r.status_code != 200:
                continue
            body = r.json()
            L = body.get("learned") or {}
            if body.get("model_calls_made") != 0 or not L.get("applicable"):
                continue
            tiers = {choose_tier(L["p"], L["c"], lam) for lam in grid}
            if len(tiers) >= 2:
                F.add_series("lambda_example", {"question": text, "category": body.get("category"),
                                                "p": L["p"], "c": L["c"], "lambda_default": L.get("lambda"),
                                                "model_id": L.get("model_id"), "grid": grid},
                             "POST /plan/live (learned panel; " + str(L.get("model_id")) + ")", "estimated",
                             "the learned router's p_t (model estimate, not calibrated) and c_t (estimated cost at "
                             "reference prices) for one question; first question of a fixed list whose choice "
                             "changes across the official lambda grid", note="no model call: /plan/live is $0")
                return
        F.skip("lambda_example", "no candidate question changed tier across the lambda grid")
    except Exception as exc:  # noqa: BLE001 - a missing router file etc. just hides the exhibit
        F.skip("lambda_example", f"preview unavailable: {type(exc).__name__}")


# ---------------------------------------------------------------- build

def build(root: Path = ROOT, *, count_tests: bool = True, with_lambda: bool = True) -> dict[str, Any]:
    F = Facts()
    final1(root, F)
    final1_cards(root, F)
    pathways(root, F)
    router(root, F)
    cascade(root, F)
    matrix(root, F)
    overhead(root, F)
    load(root, F)
    settings_facts(root, F)
    code_facts(root, F)
    if count_tests:
        test_count(root, F)
    else:
        F.skip("code.tests", "test count skipped (--no-pytest)")
    if with_lambda:
        lambda_example(root, F)
    return {"generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "note": "Every number on the STORY page comes from this file. Built by scripts/build_story_facts.py from "
                    "the files named in each 'source'. kind: real = measured / graded, estimated = estimated cost "
                    "at reference prices or a model estimate, mock = simulated models. Missing facts are left out.",
            "facts": F.facts, "series": F.series, "missing": F.missing}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-pytest", action="store_true", help="do not count the tests (that fact is left out)")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    data = build(ROOT, count_tests=not args.no_pytest)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote {args.out.relative_to(ROOT) if args.out.is_relative_to(ROOT) else args.out}: "
          f"{len(data['facts'])} facts, {len(data['series'])} series, {len(data['missing'])} missing")
    for k, why in data["missing"].items():
        print(f"  missing {k}: {why}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
