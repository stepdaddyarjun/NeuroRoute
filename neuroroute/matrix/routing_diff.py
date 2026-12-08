"""Rebuild the plan for each of the 64 final-1 cases with the CURRENT code and compare it with final-1.

Two references (both from final-1, never edited):
- results/final-1/raw/results.jsonl: every adaptive row has `planned` (the node types in order) and `first_tier`.
- data/matrix/final1_plans.jsonl: the full initial plans (ids, types, dependencies, conditions, answer node),
  copied ONCE from the local trace files (data/traces/ is not in git) with `--snapshot`.

The settings used to rebuild plans come from results/final-1/run.json (the models and reasoning efforts final-1
ran with), in mock mode, never from .env: so the diff is the same on any machine, and no model is ever called.

Policies: "v1" (the rule-based planner, routing memory off, budget preset "normal") and, since Final Prompt 2,
"learned" (the learned router picks the answering tier; rules keep the guardrails). --expect-zero is meant for v1.
"""
from __future__ import annotations

import base64
import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from neuroroute.benchmark.dataset import IMAGES_DIR, Case, load_sources
from neuroroute.core.config import Settings, load_settings
from neuroroute.core.schemas import ExecutionPlan

ROOT = Path(__file__).resolve().parents[2]
FINAL1_DIR = ROOT / "results" / "final-1"
FINAL1_CASE_FILES = [ROOT / "data" / "eval" / "cases.jsonl", ROOT / "data" / "eval" / "heldout.jsonl"]
SNAPSHOT_PATH = ROOT / "data" / "matrix" / "final1_plans.jsonl"
POLICIES = ("v1", "learned")

_ROLE_PREFIX = {"small": "SMALL_LLM", "medium": "MEDIUM_LLM", "strong": "STRONG_LLM", "vision": "VISION_LLM",
                "verifier": "VERIFIER_LLM"}


def final1_settings(run_dir: Path = FINAL1_DIR) -> Settings:
    """Mock settings with final-1's models and reasoning efforts (from run.json). No .env, no key."""
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    env = {"NEUROROUTE_MOCK": "true", "NEUROROUTE_SKIP_DOTENV": "1", "NEUROROUTE_FALLBACK": "false"}
    for role, prefix in _ROLE_PREFIX.items():
        env[f"{prefix}_PROVIDER"] = "groq"
        env[f"{prefix}_MODEL"] = meta["models"][role]
        effort = meta.get("reasoning_effort", {}).get(role)
        if effort:
            env[f"{prefix}_REASONING_EFFORT"] = effort
    return load_settings(env)


def final1_cases() -> list[Case]:
    cases, _ = load_sources(FINAL1_CASE_FILES)
    return cases


def final1_adaptive_rows(run_dir: Path = FINAL1_DIR) -> dict[str, dict]:
    """case_id -> the adaptive row final-1 kept (the last 'ok' one; earlier rate-limited tries are ignored)."""
    out: dict[str, dict] = {}
    for line in (run_dir / "raw" / "results.jsonl").read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["mode"] != "adaptive":
            continue
        prev = out.get(r["case_id"])
        if prev is None or (r["status"] == "ok") >= (prev["status"] == "ok"):
            out[r["case_id"]] = r
    return out


def plan_shape(plan: ExecutionPlan | dict) -> dict:
    """What routing_diff compares: node ids, types (= tiers), dependencies and conditions, plus the answer node."""
    p = plan.model_dump(mode="json") if isinstance(plan, ExecutionPlan) else plan
    return {"nodes": [{"id": n["id"], "type": n["type"], "depends_on": sorted(n.get("depends_on") or []),
                       "condition": n.get("condition", "always")} for n in p["nodes"]],
            "answer_node": p["answer_node"]}


def planned_string(shape: dict) -> str:
    return ",".join(n["type"] for n in shape["nodes"])


# ---------------------------------------------------------------- snapshot (one time, from local traces)

def snapshot_from_traces(trace_files: Iterable[Path], run_dir: Path = FINAL1_DIR) -> list[dict]:
    """Copy the full initial plan of every final-1 adaptive row out of the local trace files."""
    rows = final1_adaptive_rows(run_dir)
    wanted = {r["request_id"]: cid for cid, r in rows.items()}
    found: dict[str, dict] = {}
    for f in trace_files:
        for line in Path(f).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            t = json.loads(line)
            cid = wanted.get(t.get("request_id"))
            if cid is not None and t.get("initial_plan"):
                found[cid] = t
    missing = sorted(set(rows) - set(found))
    if missing:
        raise FileNotFoundError(f"no trace found for final-1 adaptive rows: {missing}")
    out = []
    for cid in sorted(rows):
        shape = plan_shape(found[cid]["initial_plan"])
        if planned_string(shape) != rows[cid]["planned"]:
            raise ValueError(f"{cid}: trace plan {planned_string(shape)!r} != raw planned {rows[cid]['planned']!r}")
        out.append({"case_id": cid, "request_id": rows[cid]["request_id"], "planned": rows[cid]["planned"],
                    "first_tier": rows[cid]["first_tier"], **shape})
    return out


def load_snapshot(path: Path = SNAPSHOT_PATH) -> dict[str, dict]:
    if not path.is_file():
        return {}
    return {r["case_id"]: r for r in (json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x)}


# ---------------------------------------------------------------- the diff

def build_plan(case: Case, settings: Settings, probe, policy: str = "v1") -> ExecutionPlan:
    if policy not in POLICIES:
        raise ValueError(f"unknown policy {policy!r}; choose one of {', '.join(POLICIES)}")
    from neuroroute.planning.planner import dry_run      # local import: keeps this module light for tests
    if settings.policy != policy:
        settings = settings.model_copy(update={"policy": policy})
    img = base64.b64encode((IMAGES_DIR / case.image).read_bytes()).decode() if case.image else None
    return dry_run(case.input, img, settings=settings, probe=probe, request_id=f"diff_{case.id}").plan


@dataclass
class DiffRow:
    case_id: str
    old: str
    new: str
    changes: list[str] = field(default_factory=list)

    @property
    def changed(self) -> bool:
        return bool(self.changes)


def compare(case_id: str, raw_row: dict, snap: dict | None, new: dict) -> DiffRow:
    old_planned = raw_row["planned"]
    row = DiffRow(case_id, old_planned, planned_string(new))
    if row.new != old_planned:
        row.changes.append("node types / tiers")
    if snap is not None:
        if [n["condition"] for n in snap["nodes"]] != [n["condition"] for n in new["nodes"]]:
            row.changes.append("conditions")
        if [n["depends_on"] for n in snap["nodes"]] != [n["depends_on"] for n in new["nodes"]]:
            row.changes.append("dependencies")
        if snap["answer_node"] != new["answer_node"]:
            row.changes.append("answer node")
    return row


def routing_diff(policy: str = "v1", *, run_dir: Path = FINAL1_DIR, snapshot_path: Path = SNAPSHOT_PATH,
                 cases: list[Case] | None = None) -> tuple[list[DiffRow], bool]:
    """Returns (one DiffRow per case, whether the full-plan snapshot was available)."""
    from neuroroute.components.retrieval import Retriever
    settings = final1_settings(run_dir)
    probe = Retriever.from_dir(settings.app.retrieval)
    raw = final1_adaptive_rows(run_dir)
    snap = load_snapshot(snapshot_path)
    out = []
    for case in cases or final1_cases():
        if case.id not in raw:
            raise KeyError(f"{case.id}: no adaptive row in {run_dir}")
        new = plan_shape(build_plan(case, settings, probe, policy))
        out.append(compare(case.id, raw[case.id], snap.get(case.id), new))
    return out, bool(snap)


def format_diff(rows: list[DiffRow], had_snapshot: bool) -> str:
    n = sum(r.changed for r in rows)
    lines = [f"{n} of {len(rows)} plans changed"
             + ("" if had_snapshot else "  (types/tiers only: data/matrix/final1_plans.jsonl not found)")]
    w = max([len(r.old) for r in rows] + [12])
    lines.append(f"{'case':<6} {'final-1 plan':<{w}} {'now':<{w}} changed")
    for r in rows:
        lines.append(f"{r.case_id:<6} {r.old:<{w}} {r.new:<{w}} {', '.join(r.changes) if r.changes else '-'}")
    return "\n".join(lines)
