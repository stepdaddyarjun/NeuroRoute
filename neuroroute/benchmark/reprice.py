"""Reprice a recorded benchmark run with the current config/pricing.yaml. No model call.

The token counts are measured (from the API's `usage`), only the price per token changes, so a run can be
re-costed after the prices are corrected. The source run is never modified: the repriced copy goes to a new
directory with the same rows, every cost recomputed, and the old cost kept next to it.

How each row's cost is recomputed:
1. From the row's saved trace (data/traces/*.jsonl, matched by request_id): every node's own model and tokens.
   This is the only exact way when a row used several models (e.g. small -> medium after an escalation).
2. If the trace is missing and the row used ONE model: row tokens x that model's price.
3. Otherwise the row cannot be repriced: it is listed in the report and keeps NO cost (None), never a guess.
"""
from __future__ import annotations

import json
import shutil
from collections.abc import Iterable
from datetime import datetime, timezone
from pathlib import Path

from neuroroute.benchmark.runner import RUN_FILE, raw_path, read_rows
from neuroroute.core.pricing import PriceTable
from neuroroute.observability.tracing import DEFAULT_TRACE_DIR


def load_traces(request_ids: Iterable[str], trace_dir: Path = DEFAULT_TRACE_DIR) -> dict[str, dict]:
    wanted = set(request_ids)
    found: dict[str, dict] = {}
    for f in sorted(Path(trace_dir).glob("*.jsonl")):
        for line in f.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            try:
                t = json.loads(line)
            except json.JSONDecodeError:
                continue
            if t.get("request_id") in wanted:
                found[t["request_id"]] = t
    return found


def row_cost(row: dict, trace: dict | None, prices: PriceTable) -> tuple[float | None, str]:
    """(new cost, method). None when it can't be computed exactly."""
    if trace is not None:
        calls = [r for r in trace.get("node_results") or [] if r.get("model")]
        tin = sum(r.get("input_tokens") or 0 for r in calls)
        tout = sum(r.get("output_tokens") or 0 for r in calls)
        if (tin, tout) == (row.get("input_tokens"), row.get("output_tokens")):
            return sum(prices.reference_cost(r["model"], r.get("input_tokens") or 0, r.get("output_tokens") or 0)[0]
                       for r in calls), "trace node tokens"
        trace_problem = f"trace tokens {tin}/{tout} != row tokens {row.get('input_tokens')}/{row.get('output_tokens')}"
    else:
        trace_problem = "no trace"
    models = set(row.get("models") or [])
    if len(models) == 1:
        return prices.reference_cost(models.pop(), row.get("input_tokens") or 0, row.get("output_tokens") or 0)[0], \
            f"row tokens, single model ({trace_problem})"
    return None, f"NOT REPRICED: {trace_problem} and {len(models)} models in the row"


def reprice_run(src: Path, dst: Path, prices: PriceTable, *, trace_dir: Path = DEFAULT_TRACE_DIR,
                pricing_path: Path | None = None, prices_note: str = "") -> dict:
    src, dst = Path(src), Path(dst)
    if src.resolve() == dst.resolve():
        raise ValueError("the repriced copy must go to a NEW directory (the source run is never modified)")
    rows = read_rows(src)
    if not rows:
        raise FileNotFoundError(f"no raw rows in {raw_path(src)}: nothing to reprice (the tokens per row are needed)")
    traces = load_traces((r.get("request_id") for r in rows if r.get("request_id")), trace_dir)

    out_rows, methods, missing = [], {}, []
    for r in rows:
        r = dict(r)
        if r.get("status") == "ok" and r.get("estimated_cost_usd") is not None:
            cost, method = row_cost(r, traces.get(r.get("request_id")), prices)
            r["estimated_cost_usd_before_reprice"] = r["estimated_cost_usd"]
            r["estimated_cost_usd"] = round(cost, 10) if cost is not None else None
            r["reprice_method"] = method
            methods[method.split(" (")[0]] = methods.get(method.split(" (")[0], 0) + 1
            if cost is None:
                missing.append(f"{r['case_id']}:{r['mode']}")
                r["status"] = "not_repriced"      # left out of the metrics, never priced by a guess
        out_rows.append(r)

    raw = raw_path(dst)
    raw.parent.mkdir(parents=True, exist_ok=True)
    raw.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out_rows), encoding="utf-8")

    meta = json.loads((src / RUN_FILE).read_text(encoding="utf-8")) if (src / RUN_FILE).is_file() else {}
    used = sorted({c["model"] for t in traces.values() for c in t.get("node_results") or [] if c.get("model")}
                  | {m for r in rows for m in r.get("models") or []})
    meta.update({
        "run_id": dst.name, "repriced_from": src.name,
        "repriced": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prices": prices.snapshot(used, pricing_path) if pricing_path else prices.snapshot(used),
        "prices_source": prices_note or "config/pricing.yaml (repriced; no new model calls)",
        "reprice_methods": methods, "not_repriced": missing,
    })
    (dst / RUN_FILE).write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if (src / "AUDIT.md").is_file():          # same answers, same grades: the hand audit still applies
        shutil.copyfile(src / "AUDIT.md", dst / "AUDIT.md")
    return {"rows": len(rows), "traces_found": len(traces), "methods": methods, "not_repriced": missing}
