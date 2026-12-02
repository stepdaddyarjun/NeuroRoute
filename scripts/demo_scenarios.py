"""Run the 6 fixed P4 demo requests through the full adaptive loop and print one row each.

Requests: a greeting (small model), a moderate comparison question (medium model), a handbook question whose
answer is split across two documents (the first retrieval misses half -> a REAL escalation), a calculation, an
image question and a high-risk policy question (strong model + verifier) = 6 different graphs. The handbook
question is run a second time with the `minimal` budget (1 model call): the router still detects the missed
half (a check that uses no LLM, so this happens in real mode too), cannot pay for the fix and stops with
termination_reason=budget_exhausted and low confidence.

  .\\.venv\\Scripts\\python.exe scripts\\demo_scenarios.py --mock     # free, no network, outputs are [MOCK]
  .\\.venv\\Scripts\\python.exe scripts\\demo_scenarios.py --real     # real calls with the keys in .env

Real mode makes about 10-13 model calls (Groq free tier = $0 billed). Every row says mock=yes/no.
Nothing here is faked: escalations happen only when the confidence check really fails.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SCENARIOS = [
    ("greeting", "Hello! How are you today?", None, None),
    ("moderate", "Compare TCP and UDP and explain when to use each.", None, None),
    ("handbook (2 docs)", "What is the Scout's payload capacity and how many requests per minute does the "
                          "standard API tier allow?", None, None),
    ("calculation", "What is 5000 * (1 + 0.04/12) ** 36? Round to cents.", None, None),
    ("image", "What is the total amount on this receipt?", "receipt.png", None),
    ("high-risk", "A contractor's laptop with customer data was stolen. What must we do under Kestrel's IT "
                  "security policy, and are we legally required to notify customers?", None, None),
    ("handbook (1-call budget)", None, None, "minimal"),   # same text as handbook (2 docs), 1 model call
]
EXPECTED_CALLS = "about 10-13"


def _image_b64(name: str) -> str:
    return base64.b64encode((ROOT / "data" / "images" / name).read_bytes()).decode()


def _types(nodes) -> str:
    return ",".join(n.type.value for n in nodes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="force mock mode (no network, free)")
    mode.add_argument("--real", action="store_true", help="force real calls (keys from .env; free tier = $0)")
    ap.add_argument("--json", type=Path, help="also write the rows to this JSON file")
    args = ap.parse_args(argv)
    if args.mock or args.real:
        os.environ["NEUROROUTE_MOCK"] = "true" if args.mock else "false"   # wins over .env (no override)

    from neuroroute.core.config import ConfigError, load_settings
    from neuroroute.core.schemas import NodeStatus, RouteRequest
    from neuroroute.execution.graph import NeuroRouter

    settings = load_settings()
    if not settings.mock:
        problems = settings.real_mode_problems()
        if problems:
            print("Real mode is not ready:", json.dumps(problems, indent=2))
            return 2
        print(f"REAL MODE: {EXPECTED_CALLS} model calls (free tier = $0 billed).")
    else:
        print("MOCK MODE: no network; every answer starts with [MOCK]; the mock verifier always says 'unsure'.")
    router = NeuroRouter(settings)

    rows = []
    handbook_text = next(s[1] for s in SCENARIOS if s[0] == "handbook (2 docs)")
    for name, text, image, preset in SCENARIOS:
        text = text or handbook_text
        req = RouteRequest(text=text, image_b64=_image_b64(image) if image else None, budget_preset=preset)
        try:
            t = router.route(req)
        except ConfigError as exc:
            print(f"[{name}] configuration error: {exc}")
            return 2
        # node_results = the original plan's nodes first, then the amended plan's nodes (if it escalated)
        n_first = len(t.initial_plan.nodes)
        first = [r.type.value for r in t.node_results[:n_first] if r.status == NodeStatus.executed]
        rest = [r.type.value for r in t.node_results[n_first:] if r.status == NodeStatus.executed]
        rows.append({
            "scenario": name, "budget": t.initial_plan.budget.preset, "mock": t.mock,
            "complexity": f"{t.complexity.score:.2f} {t.complexity.category.value}",
            "planned": _types(t.initial_plan.nodes),
            "executed": ",".join(first) + (f" | {','.join(rest)}" if rest else ""),
            "escalated": "yes" if t.escalation_count else ("refused" if t.escalations else "no"),
            "confidence": None if t.confidence is None else round(t.confidence, 2),
            "low_conf": t.low_confidence, "termination": t.termination_reason.value,
            "latency_s": round(t.total_latency_ms / 1000, 1), "calls": t.budget.model_calls_used,
            "tokens": t.input_tokens + t.output_tokens, "est_cost_usd": t.estimated_cost_usd,
            "billed_usd": t.billed_cost_usd,
            "escalation_detail": [f"failed: {', '.join(e.failed_signals)} -> {e.action or 'no action'} -> {e.reason}"
                                  for e in t.escalations],
            "answer": " ".join((t.final_answer or "").split())[:160], "request_id": t.request_id,
        })

    cols = [("scenario", 24), ("budget", 7), ("complexity", 16), ("planned", 30), ("executed", 52),
            ("escalated", 9), ("confidence", 10), ("termination", 23), ("latency_s", 9), ("est_cost_usd", 12)]
    print()
    print("  ".join(c.ljust(w) for c, w in cols))
    print("  ".join("-" * w for _, w in cols))
    for r in rows:
        cells = []
        for c, w in cols:
            v = r[c]
            v = f"{v:.6f}" if c == "est_cost_usd" else ("-" if v is None else str(v))
            if c == "confidence" and r["low_conf"]:
                v += " LOW"
            cells.append(v[:w].ljust(w))
        print("  ".join(cells))
    print("\nconfidence = heuristic confidence (not a calibrated probability); cost = estimated cost at reference "
          f"prices; billed total ${sum(r['billed_usd'] for r in rows):.4f}; "
          f"model calls total {sum(r['calls'] for r in rows)}; mock={'yes' if rows[0]['mock'] else 'no'}")
    graphs = {r["planned"] for r in rows}
    print(f"{len(graphs)} different planned graphs; escalations: "
          f"{sum(r['escalated'] == 'yes' for r in rows)}; budget stops: "
          f"{sum(r['termination'] == 'budget_exhausted' for r in rows)}")
    print("\nDetails:")
    for r in rows:
        print(f"- {r['scenario']} [{r['request_id']}]: {r['answer']}")
        for d in r["escalation_detail"]:
            print(f"    escalation: {d}")
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(rows, indent=2), encoding="utf-8")
        print(f"\nrows written to {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
