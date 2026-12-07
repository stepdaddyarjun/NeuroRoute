"""Final Prompt 4: the data behind the web console's PROOF page (GET /proof). READ ONLY.

Simple words: the PROOF page draws charts from results that already exist on disk. This module only OPENS those
files for reading; it never writes, never re-runs anything and never calls a model.

  results/final-1/summary.json         the final real benchmark (64 cases): one number block per pipeline
  results/router-1/metrics.json         the learned router's test evaluation (if it exists)
  results/router-1/frontier.json        per-question numbers + the lambda sweep (if it exists)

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
ROUTER_DIR = Path("results/router-1")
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


def load_proof(root: Path = ROOT) -> dict[str, Any]:
    summary = _read_json(root / FINAL1_SUMMARY)
    metrics = _read_json(root / ROUTER_DIR / "metrics.json")
    frontier = _read_json(root / ROUTER_DIR / "frontier.json")
    router = None
    if metrics is not None and frontier is not None:
        router = {"source": ROUTER_DIR.as_posix(), "metrics": metrics, "frontier": frontier}
    return {
        "read_only": True,
        "note": "read from files on disk; nothing here was re-run. Costs are estimated cost at reference prices "
                "(real spend $0, Groq free tier). Accuracy numbers are real graded outcomes.",
        "final_1": final1_headline(summary) if isinstance(summary, dict) else None,
        "router_1": router,
    }


class ProofCache:
    """load_proof() once per process (thread-safe)."""

    def __init__(self, root: Path = ROOT) -> None:
        self.root = root
        self._data: dict[str, Any] | None = None
        self._lock = threading.Lock()

    def get(self) -> dict[str, Any]:
        with self._lock:
            if self._data is None:
                self._data = load_proof(self.root)
            return self._data
