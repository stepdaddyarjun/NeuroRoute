"""Print the dry-run execution plan for 8 varied requests, to show that the graphs differ.

No model is called (dry run), so this is free and works without any API key.

  .\\.venv\\Scripts\\python.exe scripts\\plan_demo.py            # readable summary
  .\\.venv\\Scripts\\python.exe scripts\\plan_demo.py --json     # full plan JSON for each request
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from neuroroute.core.config import load_settings  # noqa: E402
from neuroroute.core.pricing import PriceTable  # noqa: E402
from neuroroute.core.schemas import ExecutionPlan  # noqa: E402
from neuroroute.planning.demo_samples import samples  # noqa: E402
from neuroroute.planning.planner import dry_run  # noqa: E402
from neuroroute.planning.registry import cost_table  # noqa: E402
from neuroroute.components.retrieval import Retriever  # noqa: E402


def graph_signature(plan: ExecutionPlan) -> tuple:
    """Shape of the graph: node types, their dependencies (by type) and conditions."""
    by_id = {n.id: n for n in plan.nodes}
    return tuple((n.type.value, tuple(sorted(by_id[d].type.value for d in n.depends_on)), n.condition.value)
                 for n in plan.nodes)


def render(plan: ExecutionPlan) -> list[str]:
    lines = []
    for n in plan.nodes:
        deps = f"after {', '.join(n.depends_on)}" if n.depends_on else "start"
        cond = "" if n.condition.value == "always" else f"  [{n.condition.value}]"
        star = "  <- answer" if n.id == plan.answer_node else ""
        params = ", ".join(f"{k}={v}" for k, v in n.params.items())
        lines.append(f"    {n.id:<3} {n.type.value:<11} ({deps}){cond}  {{{params}}}{star}")
    return lines


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print the full plan JSON for each request")
    args = ap.parse_args(argv)

    settings = load_settings()
    prices = PriceTable.load(settings.pricing_path)
    retriever = Retriever.from_dir(settings.app.retrieval)
    print(f"DRY RUN - no model is called. Retrieval probe: BM25 over {retriever.doc_count} documents "
          f"({len(retriever.chunks)} chunks).\n")
    print("Component registry (estimated cost per call at reference prices):")
    for c in cost_table(settings, prices):
        model = c.model or "-"
        print(f"  {c.node_type.value:<11} {model:<22} ~{c.input_tokens:>4} in / {c.output_tokens:>3} out tokens"
              f"  ~${c.cost_usd:.6f}{'' if c.price_known else '  (price unknown)'}")

    signatures = set()
    for i, s in enumerate(samples(), 1):
        r = dry_run(s.text, s.image_b64, settings=settings, prices=prices, probe=retriever)
        p, e = r.plan, r.estimate
        signatures.add(graph_signature(p))
        print(f"\n[{i}] {s.name}: {s.text[:90]}{'...' if len(s.text) > 90 else ''}"
              f"{'  (+ image)' if s.image_b64 else ''}")
        print(f"    complexity {e.score:.2f} -> {e.category.value} | task {e.task_type.value}"
              f" | plan ~{p.estimate.model_calls} model calls, ~${p.estimate.cost_usd:.6f}")
        print("    graph:")
        print("\n".join(render(p)))
        print("    why:")
        for d in p.routing_decisions:
            print(f"      - {d.decision}: {d.choice} - {d.reason}")
        if args.json:
            print(p.model_dump_json(indent=2))

    print(f"\n{len(signatures)} different graphs for {len(samples())} requests.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
