"""Final Prompt 4: the data behind the web console's PROOF page (GET /proof). READ ONLY.

Simple words: the PROOF page draws charts from results that already exist on disk. This module only OPENS those
files for reading; it never writes, never re-runs anything and never calls a model.

  results/final-1/summary.json         the final real benchmark (64 cases): one number block per pipeline
  results/<router run>/metrics.json     the learned router's test evaluation (if it exists)
  results/<router run>/frontier.json    per-question numbers + the lambda sweep (if it exists)
  results/cascade-1/metrics.json        Final Prompt 6: learned confidence + VoC escalation, headline parts only

Router runs (Final Prompt 5): router-2 (retrained after matrix batch 2) is shown by default, router-1 (Final Prompt 2)
stays available with ?router=router-1. Only the names in ROUTER_RUNS are accepted (no path from the request).

The final-1 summary is 240 KB, mostly per-case detail the page doesn't draw, so only its headline parts are sent.
The router files are sent whole (no prompt text in them: questions are ids only). Missing files -> None, never a
made-up number. The result is read once per process and kept (the files don't change while the server runs).
"""
from __future__ import annotations

import json
import threading
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
FINAL1_SUMMARY = Path("results/final-1/summary.json")
ROUTER_RUNS = ("router-2", "router-1")            # newest first; the first one that exists is the default
ROUTER_DIR = Path("results/router-1")             # kept for old imports
SUMMARY_KEYS = ("run_id", "mock", "labels", "models", "modes", "paired_cases", "total_cases", "excluded_cases")
METRIC_KEYS = ("n", "accuracy", "graded", "avg_latency_ms", "p50_latency_ms", "p95_latency_ms",
               "avg_estimated_cost_usd", "total_estimated_cost_usd", "total_billed_usd", "avg_model_calls",
               "escalation_rate", "escalations")


def _read_json(path: Path) -> Any | None:
    if not path.is_file():
        return None
    with path.open("r", encoding="utf-8") as f:          # read mode only
        return json.load(f)


def final1_headline(summary: dict[str, Any]) -> dict[str, Any]:
    out = {k: summary[k] for k in SUMMARY_KEYS if k in summary}
    out["metrics"] = {mode: {k: m[k] for k in METRIC_KEYS if k in m}
                      for mode, m in (summary.get("metrics") or {}).items()}
    out["source"] = FINAL1_SUMMARY.as_posix()
    return out


def _router_run(root: Path, name: str) -> dict[str, Any] | None:
    d = Path("results") / name
    metrics = _read_json(root / d / "metrics.json")
    frontier = _read_json(root / d / "frontier.json")
    if metrics is None or frontier is None:
        return None
    return {"name": name, "source": d.as_posix(), "metrics": metrics, "frontier": frontier}


def available_routers(root: Path = ROOT) -> list[str]:
    return [n for n in ROUTER_RUNS if (root / "results" / n / "metrics.json").is_file()
            and (root / "results" / n / "frontier.json").is_file()]


CASCADE_DIR = Path("results/cascade-1")            # Final Prompt 6: learned confidence + VoC escalation (test)
CASCADE_STRATEGIES = ("no_escalation", "v1_fixed", "v1_voc", "learned_voc", "learned_only", "always_escalate",
                      "oracle", "learned_voc_full")


def _rc(d: dict[str, Any]) -> dict[str, Any]:
    """A confidence block without its bootstrap internals: AUROC (+CI), ECE, Brier, AURC and the risk-coverage
    points (coverage, risk) for the chart."""
    rc = d.get("risk_coverage") or {}
    out = {k: d.get(k) for k in ("auroc", "ece", "brier", "n")}
    out["aurc"] = rc.get("aurc")
    out["base_risk"] = rc.get("base_risk")
    out["points"] = [[round(p["coverage"], 4), round(p["risk"], 4)] for p in rc.get("points") or []]
    if "vs_v1" in d:
        v = d["vs_v1"]
        out.update(auroc_ci=v.get("ci_a"), diff_vs_v1=v.get("diff"), diff_ci=v.get("ci_diff"))
    return out


def cascade_summary(root: Path = ROOT) -> dict[str, Any] | None:
    """Final Prompt 6: the headline parts of results/cascade-1/metrics.json (no per-question detail)."""
    m = _read_json(root / CASCADE_DIR / "metrics.json")
    if not isinstance(m, dict):
        return None
    cq = m.get("confidence_all_rows") or {}
    variants = cq.get("variants") or {}
    diffs = {}
    for name, d in (m.get("differences") or {}).items():
        diffs[name] = {k: {kk: vv for kk, vv in v.items() if kk != "cases"} for k, v in d.items()}
    return {
        "source": CASCADE_DIR.as_posix(), "label": m.get("label"), "n_questions": m.get("n_questions"),
        "second_samples": m.get("second_samples"), "test_look": m.get("test_look"), "lambda": m.get("lambda"),
        "lambda_v1_voc": m.get("lambda_v1_voc"), "confidence_label": m.get("confidence_label"),
        "confidence": {"n_rows": cq.get("n_rows"), "n_wrong": cq.get("n_wrong"),
                       "v1_heuristic": _rc(cq.get("v1_heuristic") or {}),
                       "variants": {k: _rc(v) for k, v in variants.items()}},
        "strategies": {k: {kk: v.get(kk) for kk in ("label", "accuracy", "cost", "escalation_rate", "n")}
                       for k, v in (m.get("strategies") or {}).items() if k in CASCADE_STRATEGIES},
        "compare": {k: v.get("vs_v1_fixed") for k, v in (m.get("compare") or {}).items()},
        "promotion": m.get("promotion"), "oracle_gap_closed": m.get("oracle_gap_closed"), "differences": diffs,
        "charts": [f"{CASCADE_DIR.as_posix()}/charts/{n}" for n in
                   ("cascade_risk_coverage.png", "cascade_reliability.png", "cascade_frontier.png")],
    }


def load_proof(root: Path = ROOT, router: str | None = None) -> dict[str, Any]:
    """router: one of ROUTER_RUNS, or None = the newest that exists. Unknown names raise ValueError."""
    if router is not None and router not in ROUTER_RUNS:
        raise ValueError(f"unknown router run {router!r}; use one of {list(ROUTER_RUNS)}")
    summary = _read_json(root / FINAL1_SUMMARY)
    available = available_routers(root)
    name = router or (available[0] if available else None)
    data = _router_run(root, name) if name else None
    return {
        "read_only": True,
        "note": "read from files on disk; nothing here was re-run. Costs are estimated cost at reference prices "
                "(real spend $0, Groq free tier). Accuracy numbers are real graded outcomes.",
        "final_1": final1_headline(summary) if isinstance(summary, dict) else None,
        "router": data,
        "router_name": name if data else None,
        "routers_available": available,
        "cascade": cascade_summary(root),
    }


class ProofCache:
    """load_proof() once per process and router run (thread-safe)."""

    def __init__(self, root: Path = ROOT) -> None:
        self.root = root
        self._data: dict[str | None, dict[str, Any]] = {}
        self._lock = threading.Lock()

    def get(self, router: str | None = None) -> dict[str, Any]:
        with self._lock:
            if router not in self._data:
                self._data[router] = load_proof(self.root, router)
            return self._data[router]
