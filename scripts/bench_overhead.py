"""Router overhead: how long NeuroRoute's own decision takes, WITHOUT any model call (P11 scalability evidence).

  .\\.venv\\Scripts\\python.exe scripts\\bench_overhead.py                 # 200 repeats (~30 min on the dev laptop)
  .\\.venv\\Scripts\\python.exe scripts\\bench_overhead.py --repeats 20    # quicker

Mock mode, network blocked (any socket connect raises). For every eval input (data/eval/cases.jsonl +
heldout.jsonl, images included) it times, `--repeats` times each:
  analyzer        analyze(): text features, sub-questions, image decode
  estimator       estimate(): rule-based complexity score incl. the BM25 retrieval probe over data/docs
  planner         Planner.plan() without memory
  memory lookup   RoutingMemory.lookup() with 0, 1,000 and 5,000 SYNTHETIC records (temp store)
  full decision   analyze + estimate + plan WITH memory (the planner does its own lookup) per store size
  plan_live       Final Prompt 3: the $0 /plan/live preview (live_plan(): analyzer + estimator + planner +
                  learned-router panel + spans + latency priors) on 2000-character inputs (each eval input repeated
                  to 2000 characters), with 0 and 5,000 synthetic memory records. Target: p95 < 30 ms. The API's
                  preview runs WITHOUT memory (the 0-records row); the 5,000 row shows why (memory lookup is slow).
  .\\.venv\\Scripts\\python.exe scripts\\bench_overhead.py --only-live  # just plan_live -> results/overhead_live.json
It prints p50 / p95 ms per stage and decisions per second on one core (one Python process, one thread:
1000 / mean full-decision ms), and writes results/overhead.json.
The synthetic memory records are generated text (a fixed random seed), not real requests: they measure lookup
speed, never routing quality.
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import platform
import random
import socket
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
STORE_SIZES = (0, 1000, 5000)


def _block_network() -> None:
    def refuse(*_a, **_k):
        raise RuntimeError("bench_overhead.py: network is blocked (no model call may happen here)")
    socket.socket.connect = refuse          # type: ignore[method-assign]
    socket.create_connection = refuse       # type: ignore[assignment]


def percentile(values: list[float], q: float) -> float:
    v = sorted(values)
    pos = (len(v) - 1) * q / 100
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def stats(ms: list[float]) -> dict:
    return {"n": len(ms), "p50_ms": percentile(ms, 50), "p95_ms": percentile(ms, 95), "mean_ms": sum(ms) / len(ms),
            "max_ms": max(ms)}


def synthetic_records(n: int, inputs: list[str], seed: int = 0) -> list:
    """n made-up memory records whose queries mix words from the eval inputs with filler words."""
    from neuroroute.core.schemas import ComplexityCategory, TaskType, TerminationReason
    from neuroroute.learning.memory import MemoryRecord, normalise_query
    rng = random.Random(seed)
    words = sorted({w.strip("?.,!'\"():").lower() for t in inputs for w in t.split() if len(w) > 2})
    filler = [f"topic{i}" for i in range(400)]
    tiers = ["llm_small", "llm_medium", "llm_strong"]
    out = []
    for i in range(n):
        q = " ".join(rng.choice(words) if rng.random() < 0.6 else rng.choice(filler) for _ in range(rng.randint(5, 14)))
        tier = rng.choice(tiers)
        out.append(MemoryRecord(
            memory_id=f"syn_{i}", created_at=f"2026-01-01T00:00:{i % 60:02d}+00:00", mock=True,
            query=normalise_query(q), category=rng.choice(list(ComplexityCategory)),
            task_type=rng.choice([t for t in TaskType if t != TaskType.image_understanding]), has_image=False,
            first_tier=tier, first_confidence=round(rng.random(), 3), first_accepted=rng.random() < 0.8,
            escalated=False, final_tier=tier, final_accepted=True, termination_reason=TerminationReason.confidence_met,
            cost_usd=0.0001, latency_ms=1000.0))
    return out


def bench_plan_live(settings, planner, probe, texts: list[str], tmp: str, repeats: int, make_records) -> dict:
    """Final Prompt 3: time the $0 preview on 2000-character inputs (target p95 < 30 ms)."""
    from neuroroute.api.live_plan import PlanLiveRequest, live_plan, load_latency_priors, try_router_model
    from neuroroute.learning.memory import RoutingMemory
    priors, model = load_latency_priors(), try_router_model(planner)
    reqs = [PlanLiveRequest(text=((t + " ") * (2000 // max(1, len(t) + 1) + 1))[:2000]) for t in texts if t.strip()]
    out = {"chars": 2000, "inputs": len(reqs), "target_p95_ms": 30, "learned_panel": model is not None}
    for n in (0, 5000):
        mem = None
        if n:
            mem = RoutingMemory(Path(tmp) / f"live_{n}.jsonl", mock=True, cfg=settings.app.memory, label=f"syn {n}")
            mem.path.write_text("".join(r.model_dump_json() + "\n" for r in make_records(n, texts)),
                                encoding="utf-8")
            mem.records()
        for r in reqs[:3]:                                          # warm-up
            live_plan(r, settings=settings, prices=planner.prices, probe=probe, planner=planner, memory=mem,
                      priors=priors, router_model=model)
        ms = []
        for _ in range(max(1, repeats // 10)):
            for r in reqs:
                t = time.perf_counter()
                live_plan(r, settings=settings, prices=planner.prices, probe=probe, planner=planner, memory=mem,
                          priors=priors, router_model=model)
                ms.append((time.perf_counter() - t) * 1000)
        s = stats(ms)
        out[f"memory_{n}"] = s
        print(f"plan_live 2000 chars, {n:>5} memory records: p50 {s['p50_ms']:.2f} ms  p95 {s['p95_ms']:.2f} ms  "
              f"({'OK' if s['p95_ms'] < 30 else 'OVER'} the 30 ms target)")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repeats", type=int, default=200)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--only-live", action="store_true", help="only the /plan/live preview stage")
    args = ap.parse_args(argv)
    if args.out is None:
        args.out = ROOT / "results" / ("overhead_live.json" if args.only_live else "overhead.json")

    tmp = tempfile.TemporaryDirectory(prefix="nr_overhead_")
    os.environ["NEUROROUTE_MOCK"] = "true"
    os.environ["NEUROROUTE_MEMORY_DIR"] = tmp.name          # never touches data/memory
    _block_network()

    from neuroroute.analysis.analyzer import analyze
    from neuroroute.analysis.estimator import estimate
    from neuroroute.benchmark.dataset import IMAGES_DIR, load_sources
    from neuroroute.components.retrieval import Retriever
    from neuroroute.core.config import load_settings
    from neuroroute.core.pricing import PriceTable
    from neuroroute.learning.memory import RoutingMemory
    from neuroroute.planning.planner import Planner

    settings = load_settings()
    assert settings.mock, "bench_overhead.py runs in mock mode only"
    cases, _ = load_sources([ROOT / "data" / "eval" / "cases.jsonl", ROOT / "data" / "eval" / "heldout.jsonl"])
    inputs = [(c.input, base64.b64encode((IMAGES_DIR / c.image).read_bytes()).decode() if c.image else None)
              for c in cases]
    t0 = time.perf_counter()
    probe = Retriever.from_dir(settings.app.retrieval)          # built once at startup, as in the API
    startup_ms = (time.perf_counter() - t0) * 1000
    planner = Planner(settings, PriceTable.load(settings.pricing_path))
    a_cfg, e_cfg = settings.app.analyzer, settings.app.estimator
    pc = time.perf_counter

    # warm-up (imports, regex caches, first BM25 call)
    for text, img in inputs:
        a = analyze(text, img, settings=a_cfg)
        planner.plan(a, estimate(a, e_cfg, probe))

    live = bench_plan_live(settings, planner, probe, [t for t, _ in inputs], tmp.name, args.repeats,
                           synthetic_records)
    if args.only_live:
        result = {"created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mock": True,
                  "network": "blocked", "repeats": args.repeats, "plan_live": live,
                  "machine": {"python": platform.python_version(), "machine": platform.machine(),
                              "processor": platform.processor(), "system": platform.system()}}
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
        print(f"wrote {args.out}")
        tmp.cleanup()
        return 0

    print(f"router overhead: {len(inputs)} eval inputs x {args.repeats} repeats, mock mode, network blocked, "
          f"one core ({platform.python_implementation()} {platform.python_version()}, {platform.machine()})")
    times: dict[str, list[float]] = {"analyzer": [], "estimator": [], "planner (no memory)": []}
    for _ in range(args.repeats):
        for text, img in inputs:
            t = pc()
            a = analyze(text, img, settings=a_cfg)
            t1 = pc()
            est = estimate(a, e_cfg, probe)
            t2 = pc()
            planner.plan(a, est)
            t3 = pc()
            times["analyzer"].append((t1 - t) * 1000)
            times["estimator"].append((t2 - t1) * 1000)
            times["planner (no memory)"].append((t3 - t2) * 1000)
    pre = [(text, img, analyze(text, img, settings=a_cfg)) for text, img in inputs]
    pre = [(text, img, a, estimate(a, e_cfg, probe)) for text, img, a in pre]

    by_size = {}
    for n in STORE_SIZES:
        mem = RoutingMemory(Path(tmp.name) / f"syn_{n}.jsonl", mock=True, cfg=settings.app.memory, label=f"syn {n}")
        recs = synthetic_records(n, [t for t, _ in inputs])
        if recs:
            mem.path.write_text("".join(r.model_dump_json() + "\n" for r in recs), encoding="utf-8")
        t = pc()
        mem.records()                                             # first load builds the BM25 index
        build_ms = (pc() - t) * 1000
        assert len(mem.records()) == n
        look, full = [], []
        for _ in range(args.repeats):
            for text, img, a, est in pre:
                t = pc()
                mem.lookup(text, est.task_type, img is not None)
                look.append((pc() - t) * 1000)
            for text, img in inputs:
                t = pc()
                a = analyze(text, img, settings=a_cfg)
                planner.plan(a, estimate(a, e_cfg, probe), memory=mem)
                full.append((pc() - t) * 1000)
        fs = stats(full)
        by_size[n] = {"records": n, "index_build_ms": build_ms, "memory_lookup": stats(look),
                      "full_decision": fs, "decisions_per_second_one_core": 1000 / fs["mean_ms"]}
        print(f"  memory store {n:>5} records built in {build_ms:7.1f} ms")

    stages = {k: stats(v) for k, v in times.items()}
    rows = [(k, s) for k, s in stages.items()]
    for n in STORE_SIZES:
        rows.append((f"memory lookup ({n} records)", by_size[n]["memory_lookup"]))
    for n in STORE_SIZES:
        rows.append((f"full decision ({n} records)", by_size[n]["full_decision"]))
    print(f"\n{'stage':32s} {'p50 ms':>8s} {'p95 ms':>8s} {'mean ms':>8s}   calls")
    for name, s in rows:
        print(f"{name:32s} {s['p50_ms']:8.3f} {s['p95_ms']:8.3f} {s['mean_ms']:8.3f}   {s['n']}")
    print("\ndecisions per second, one core (1000 / mean full decision ms):")
    for n in STORE_SIZES:
        print(f"  {n:>5} memory records: {by_size[n]['decisions_per_second_one_core']:8.0f} /s")
    print(f"(startup, once: BM25 document index built in {startup_ms:.0f} ms)")

    result = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mock": True, "network": "blocked",
        "inputs": len(inputs), "repeats": args.repeats,
        "machine": {"python": platform.python_version(), "implementation": platform.python_implementation(),
                    "machine": platform.machine(), "processor": platform.processor(), "system": platform.system()},
        "label": "router decision time only (no model call); one Python process, one thread; synthetic memory "
                 "records measure lookup speed, not routing quality",
        "startup_doc_index_ms": startup_ms, "stages": stages,
        "memory": {str(n): v for n, v in by_size.items()},
        "plan_live": live,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nwrote {args.out}")
    tmp.cleanup()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
