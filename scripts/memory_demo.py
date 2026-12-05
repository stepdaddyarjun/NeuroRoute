"""P10 routing-memory demo: send similar requests one after another and show what memory learned.

Each group of requests runs IN ORDER through the full adaptive loop with routing memory ON, using a FRESH
memory file (so older records cannot influence the demo). For every request it prints the first tier, the
memory decision, model calls, latency and estimated cost. Nothing is faked: memory only acts on what the
earlier requests of the same group really did.

  .\\.venv\\Scripts\\python.exe scripts\\memory_demo.py --check                 # 0 calls: texts, categories, similarity
  .\\.venv\\Scripts\\python.exe scripts\\memory_demo.py --mock                  # free, no network ([MOCK] answers)
  .\\.venv\\Scripts\\python.exe scripts\\memory_demo.py --real --out results\\memory-demo-1

Groups (edit GROUPS to try others):
  skip-ahead  3 two-part handbook questions (the first retrieval misses one part -> a real escalation)
  step-down   2 simple TCP/UDP questions (small model) then a moderate one (medium model by the rules)
To save calls: a group stops early when memory can no longer fire (e.g. the first request did not escalate),
and the LAST request of a group is first planned as a dry run (0 calls, memory read only); if memory would not
change its plan, it is not sent and the dry-run decision is printed instead.
Real mode: about 6-9 model calls (Groq free tier = $0 billed); the exact number is printed at the end.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

GROUPS = {
    "skip-ahead": [
        "What is the Scout's payload capacity and how many requests per minute does the standard API tier allow?",
        "What payload capacity does the Scout have, and how many requests per minute does the standard API "
        "tier allow?",
        "How many requests per minute does the standard API tier allow, and what is the Scout's payload capacity?",
    ],
    "step-down": [
        "What is the difference between TCP and UDP?",
        "What is the difference between the TCP and UDP protocols?",
        "What is the difference between TCP and UDP, and how do they compare?",
    ],
}


def plan_types(plan) -> str:
    return ",".join(n.type.value for n in plan.nodes)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--mock", action="store_true", help="force mock mode (no network, free)")
    mode.add_argument("--real", action="store_true", help="force real calls (keys from .env; free tier = $0)")
    mode.add_argument("--check", action="store_true", help="no model call: categories, plans, similarity")
    ap.add_argument("--groups", nargs="+", default=list(GROUPS), choices=list(GROUPS))
    ap.add_argument("--out", type=Path, help="folder for the memory files and demo.json")
    args = ap.parse_args(argv)
    if args.mock or args.real:
        os.environ["NEUROROUTE_MOCK"] = "true" if args.mock else "false"
    if args.check:
        os.environ["NEUROROUTE_MOCK"] = "true"

    from neuroroute.core.config import load_settings
    from neuroroute.core.schemas import RouteRequest
    from neuroroute.execution.graph import NeuroRouter
    from neuroroute.learning.memory import RoutingMemory, plan_tier, similarity
    from neuroroute.planning.planner import dry_run

    settings = load_settings()
    if not settings.mock and (problems := settings.real_mode_problems()):
        print("Real mode is not ready:", problems)
        return 2
    cfg = settings.app.memory
    print(f"{'MOCK' if settings.mock else 'REAL'} memory demo | min_similarity {cfg.min_similarity}, "
          f"min_support {cfg.min_support}, step-down confidence >= {cfg.step_down_min_confidence}")

    if args.check:
        probe = NeuroRouter(settings).probe            # the real BM25 probe, as in /route (no model call)
        for g in args.groups:
            texts = GROUPS[g]
            print(f"\n[{g}]")
            for i, t in enumerate(texts):
                r = dry_run(t, settings=settings, probe=probe)
                sims = " ".join(f"{similarity(t, o):.2f}" for o in texts[:i])
                print(f"  {i + 1}. {r.estimate.category.value:9s} {r.estimate.task_type.value:20s} "
                      f"{plan_types(r.plan):38s} sim to earlier: {sims or '-'}")
        return 0

    out = args.out or ROOT / "results" / f"memory-demo-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True, exist_ok=True)
    router = NeuroRouter(settings)
    rows, total_calls = [], 0
    for g in args.groups:
        mem = RoutingMemory(out / f"memory-{g}.jsonl", mock=settings.mock, cfg=cfg, label=f"demo {g}")
        mem.reset()                                       # every group starts with an EMPTY memory
        print(f"\n[{g}] memory file {mem.path.name} (empty)")
        for i, text in enumerate(GROUPS[g], 1):
            if i == len(GROUPS[g]):
                pre = dry_run(text, settings=settings, prices=router.prices, probe=router.probe, memory=mem).plan
                if not pre.memory.changed_plan:
                    print(f"  {i}. NOT SENT (0 calls): dry run with memory -> first tier {plan_tier(pre)}, "
                          f"memory {pre.memory.action}")
                    print(f"     memory: {pre.memory.reason[:600]}")
                    rows.append({"group": g, "n": i, "text": text, "sent": False, "first_tier": plan_tier(pre),
                                 "memory_action": pre.memory.action, "memory_reason": pre.memory.reason})
                    break
            t = router.route(RouteRequest(text=text, use_memory=True), memory=mem)
            m = t.initial_plan.memory
            calls = t.budget.model_calls_used if t.budget else 0
            total_calls += calls
            row = {"group": g, "n": i, "sent": True, "request_id": t.request_id, "mock": t.mock, "text": text,
                   "category": t.complexity.category.value, "first_tier": plan_tier(t.initial_plan),
                   "planned": plan_types(t.initial_plan), "memory_action": m.action, "memory_reason": m.reason,
                   "first_confidence": t.attempts[0].confidence if t.attempts else None,
                   "first_accepted": t.attempts[0].accepted if t.attempts else None,
                   "escalated": t.escalation_count > 0, "escalation": t.escalations[0].action if t.escalations else None,
                   "termination": t.termination_reason.value, "model_calls": calls,
                   "latency_ms": t.total_latency_ms, "estimated_cost_usd": t.estimated_cost_usd,
                   "answer": (t.final_answer or "")[:160]}
            rows.append(row)
            print(f"  {i}. first tier {row['first_tier']:10s} calls {calls}  {t.total_latency_ms / 1000:5.2f}s  "
                  f"${t.estimated_cost_usd:.6f}  first conf {row['first_confidence']}  "
                  f"accepted {row['first_accepted']}  escalated {row['escalated']}  -> {row['termination']}")
            print(f"     memory: {m.action} | {m.reason[:400]}")
            if row["escalation"]:
                print(f"     escalation: {row['escalation'][:200]}")
            if i == 1 and g == "skip-ahead" and not row["escalated"]:
                print("     STOP: the first request did not escalate, so this group cannot show a skip-ahead.")
                break
            if i == 1 and g == "step-down" and not (row["first_accepted"] and row["first_tier"] == "llm_small"):
                print("     STOP: the first request was not accepted at llm_small, so no step-down evidence.")
                break
    (out / "demo.json").write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal model calls: {total_calls}. Wrote {out / 'demo.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
