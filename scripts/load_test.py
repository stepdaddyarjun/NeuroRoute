"""Load test (Final Prompt 7): how much does NeuroRoute itself add when many clients ask at once? MOCK ONLY, $0.

  .\\.venv\\Scripts\\python.exe scripts\\load_test.py                      # 1, 10, 50 clients x 60 s -> results/load-1/
  .\\.venv\\Scripts\\python.exe scripts\\load_test.py --smoke              # ~5 s, in-process, nothing written

What it does:
- starts a LOCAL uvicorn server (127.0.0.1, one process, the default 'uvicorn neuroroute.api.main:app') in MOCK mode
  with NEUROROUTE_MOCK_LATENCY_MS=300,100: every mock model call sleeps 300 +/- 100 ms, like a provider. Routing
  memory and traces go to a temporary folder (deleted afterwards), never to data/. The real .env is not loaded and
  the mock can't call the network (provider keys are removed from the child's environment).
- for each concurrency level, N asyncio clients (httpx) send POST /route back to back for --duration seconds. Each
  question gets a unique suffix and no_cache=true, so the answer cache never short-cuts a request.
- per request: end-to-end time (client clock), time in providers (sum of latency_ms of the model calls in the
  response's node_results: the mock's sleep), ROUTER OVERHEAD = end to end - time in providers (analysis, planning,
  executor, confidence, escalation decision, traces, memory, HTTP + JSON), and errors.
- then times kNN lookups at 10,000 and 100,000 SYNTHETIC records (generated text, fixed seed: speed only, never
  routing quality): routing memory (RoutingMemory.lookup) and the learned router's BM25 kNN.
Writes results/load-1/summary.json and REPORT.md.
"""
from __future__ import annotations

import argparse
import asyncio
import importlib.util
import json
import os
import platform
import random
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import httpx  # noqa: E402

QUESTIONS = [
    "Hi there! How are you?",
    "What is 18% of 2,450?",
    "Explain who is eligible for parental leave and how long it lasts.",
    "Compare TCP and UDP for a multiplayer game and recommend one.",
    "An employee on medical leave was fired. Does the policy and the law allow this, and what should HR do?",
    "Write a Python function that removes duplicates from a list while keeping the order.",
    "Summarise the travel expense policy in three bullet points.",
    "What is the capital of Australia?",
]
DEFAULT_LEVELS = (1, 10, 50)
DEFAULT_DURATION_S = 60.0
DEFAULT_MOCK_LATENCY = "300,100"
KNN_SIZES = (10_000, 100_000)
GROQ_DEFAULT_RPM = 25          # neuroroute/core/config.py: the per-provider throttle NeuroRoute applies to Groq
KEY_VARS = ("GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_COMPATIBLE_API_KEY", "OPENAI_COMPATIBLE_BASE_URL")


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    v = sorted(values)
    pos = (len(v) - 1) * q / 100
    lo, hi = int(pos), min(int(pos) + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (pos - lo)


def dist(values: list[float]) -> dict:
    r = lambda x: None if x is None else round(x, 1)  # noqa: E731
    return {"n": len(values), "p50_ms": r(percentile(values, 50)), "p95_ms": r(percentile(values, 95)),
            "p99_ms": r(percentile(values, 99)), "mean_ms": r(sum(values) / len(values)) if values else None,
            "max_ms": r(max(values)) if values else None}


def provider_ms(body: dict) -> tuple[float, int]:
    """Time spent inside model calls (the mock's sleep) and the number of calls, from the /route response."""
    calls = [n for n in body.get("node_results") or [] if n.get("model") and n.get("status") == "executed"]
    return sum(float(n.get("latency_ms") or 0.0) for n in calls), len(calls)


# ---------------------------------------------------------------- clients

async def client_loop(http: httpx.AsyncClient, cid: int, deadline: float, out: list[dict], counter: list[int]) -> None:
    rng = random.Random(cid)
    while time.perf_counter() < deadline:
        counter[0] += 1
        q = f"{rng.choice(QUESTIONS)} (load test request {cid}-{counter[0]})"
        t0 = time.perf_counter()
        rec: dict = {"client": cid}
        try:
            r = await http.post("/route", json={"text": q, "no_cache": True})
            rec["e2e_ms"] = (time.perf_counter() - t0) * 1000
            rec["status"] = r.status_code
            if r.status_code == 200:
                body = r.json()
                prov, calls = provider_ms(body)
                rec.update(provider_ms=prov, calls=calls, mock=bool(body.get("mock")),
                           server_ms=float((body.get("metrics") or {}).get("total_latency_ms") or 0.0),
                           error=body.get("error"))
            else:
                rec["error"] = f"HTTP {r.status_code}"
        except Exception as exc:  # noqa: BLE001 - a failed request is a result, not a crash
            rec.update(e2e_ms=(time.perf_counter() - t0) * 1000, status=None, error=type(exc).__name__)
        rec["finished"] = time.perf_counter()
        out.append(rec)


async def run_level(make_client, clients: int, duration_s: float) -> dict:
    out: list[dict] = []
    counter = [0]
    async with make_client(clients) as http:
        start = time.perf_counter()
        deadline = start + duration_s
        await asyncio.gather(*(client_loop(http, i, deadline, out, counter) for i in range(clients)))
        wall = time.perf_counter() - start
    ok = [r for r in out if r.get("status") == 200 and not r.get("error")]
    # throughput counts requests that FINISHED inside the window (the last ones may run a little past it)
    in_window = [r for r in ok if r["finished"] <= start + duration_s]
    errors: dict[str, int] = {}
    for r in out:
        if r not in ok:
            errors[str(r.get("error"))] = errors.get(str(r.get("error")), 0) + 1
    return {
        "clients": clients, "duration_s": duration_s, "wall_s": round(wall, 2), "requests": len(out),
        "ok": len(ok), "errors": len(out) - len(ok), "error_kinds": errors,
        "error_rate": round((len(out) - len(ok)) / len(out), 4) if out else None,
        "throughput_rps": round(len(in_window) / duration_s, 3),
        "all_mock": all(r.get("mock") for r in ok) if ok else None,
        "model_calls_per_request": round(sum(r["calls"] for r in ok) / len(ok), 3) if ok else None,
        "end_to_end": dist([r["e2e_ms"] for r in ok]),
        "in_providers": dist([r["provider_ms"] for r in ok]),
        "router_overhead": dist([r["e2e_ms"] - r["provider_ms"] for r in ok]),
        "router_overhead_server_side": dist([r["server_ms"] - r["provider_ms"] for r in ok]),
    }


# ---------------------------------------------------------------- server

def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start_server(port: int, tmp: Path, mock_latency: str) -> subprocess.Popen:
    env = {k: v for k, v in os.environ.items() if k not in KEY_VARS}
    env.update(NEUROROUTE_MOCK="true", NEUROROUTE_SKIP_DOTENV="1", NEUROROUTE_MOCK_LATENCY_MS=mock_latency,
               NEUROROUTE_MEMORY_DIR=str(tmp / "memory"), NEUROROUTE_TRACE_DIR=str(tmp / "traces"),
               NEUROROUTE_PUBLIC_API="false", NEUROROUTE_PUBLIC_DEMO="false", NEUROROUTE_POLICY="v1")
    log = open(tmp / "server.log", "wb")
    return subprocess.Popen([sys.executable, "-m", "uvicorn", "neuroroute.api.main:app", "--host", "127.0.0.1",
                             "--port", str(port), "--log-level", "warning"], cwd=ROOT, env=env, stdout=log,
                            stderr=subprocess.STDOUT)


def wait_healthy(base: str, proc: subprocess.Popen, timeout_s: float = 90.0) -> dict:
    t = time.time()
    while time.time() - t < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError("the local server stopped while starting (see its log)")
        try:
            r = httpx.get(base + "/health", timeout=2.0)
            if r.status_code == 200:
                return r.json()
        except httpx.HTTPError:
            pass
        time.sleep(0.5)
    raise RuntimeError("the local server did not become healthy in time")


# ---------------------------------------------------------------- kNN lookups at 10K / 100K records

def _bench_overhead_module():
    spec = importlib.util.spec_from_file_location("bench_overhead", ROOT / "scripts" / "bench_overhead.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def knn_bench(sizes: tuple[int, ...], queries: int = 200) -> dict:
    os.environ.setdefault("NEUROROUTE_MOCK", "true")
    os.environ.setdefault("NEUROROUTE_SKIP_DOTENV", "1")
    from neuroroute.core.config import load_settings
    from neuroroute.core.schemas import TaskType
    from neuroroute.learning.memory import RoutingMemory
    from neuroroute.learning.router_model import BM25Index
    import numpy as np
    synthetic_records = _bench_overhead_module().synthetic_records
    settings = load_settings()
    rng = random.Random(7)
    out = {}
    with tempfile.TemporaryDirectory(prefix="nr-knn-") as tmp:
        for n in sizes:
            recs = synthetic_records(n, QUESTIONS, seed=n)
            texts = [r.query for r in recs]
            qs = [rng.choice(QUESTIONS) for _ in range(queries)]
            # routing memory (the planner's lookup when memory is on)
            # the live store keeps at most memory.max_records (5,000): raise the cap HERE ONLY, so n records are real
            cfg = settings.app.memory.model_copy(update={"max_records": n})
            mem = RoutingMemory(Path(tmp) / f"syn_{n}.jsonl", mock=True, cfg=cfg, label=f"syn {n}")
            mem.path.write_text("".join(r.model_dump_json() + "\n" for r in recs), encoding="utf-8")
            t = time.perf_counter()
            assert len(mem.records()) == n
            build_mem = (time.perf_counter() - t) * 1000
            look = []
            for q in qs:
                t = time.perf_counter()
                mem.lookup(q, TaskType.factual_query, False)
                look.append((time.perf_counter() - t) * 1000)
            # learned router kNN (BM25 similarity + top-k), as RouterModel.neighbours does
            t = time.perf_counter()
            index = BM25Index(texts)
            build_knn = (time.perf_counter() - t) * 1000
            knn = []
            for q in qs:
                t = time.perf_counter()
                sims = index.similarities(q)
                k = min(10, len(sims))
                np.argpartition(-sims, k - 1)[:k]
                knn.append((time.perf_counter() - t) * 1000)
            out[str(n)] = {"records": n, "queries": len(qs),
                           "routing_memory": {"index_build_ms": round(build_mem, 1), **dist(look)},
                           "learned_router_knn": {"index_build_ms": round(build_knn, 1), **dist(knn)}}
            print(f"  kNN {n:>7,} records: memory lookup p50 {out[str(n)]['routing_memory']['p50_ms']} ms, "
                  f"router kNN p50 {out[str(n)]['learned_router_knn']['p50_ms']} ms", flush=True)
    return out


# ---------------------------------------------------------------- report

def conclusion(levels: list[dict], knn: dict | None, mock_latency: str = DEFAULT_MOCK_LATENCY) -> list[str]:
    lines = []
    best = max(levels, key=lambda lv: lv["throughput_rps"])
    calls = best["model_calls_per_request"] or 1.0
    quota_rps = GROQ_DEFAULT_RPM / 60.0          # best case for the provider: ONE model call per request
    mean, _, jitter = mock_latency.partition(",")
    lines.append(f"With mock providers ({mean} +/- {jitter or 0} ms per call) one local process served up to "
                 f"{best['throughput_rps']:.1f} requests/s ({best['clients']} clients, "
                 f"{calls:.2f} model calls per request on average; the mock's canned answers are often not "
                 "accepted, so it escalates and verifies more than real answers do).")
    for lv in levels:
        o = lv["router_overhead"]
        lines.append(f"{lv['clients']} client(s): router overhead p50 {o['p50_ms']} ms / p95 {o['p95_ms']} ms; "
                     f"time in providers p50 {lv['in_providers']['p50_ms']} ms; errors {lv['errors']} of "
                     f"{lv['requests']}.")
    lines.append(f"The Groq free tier is throttled by NeuroRoute at {GROQ_DEFAULT_RPM} requests per minute per "
                 f"provider (GROQ_RPM): even at ONE model call per request that is {quota_rps:.2f} requests/s, "
                 f"{best['throughput_rps'] / quota_rps:,.0f}x less than the router handled here while making "
                 f"{calls:.2f} calls per request. Provider quotas are the bottleneck, not the router.")
    if len(levels) > 1:
        first, top = levels[0], levels[-1]
        lo, hi = first["router_overhead"]["p50_ms"], top["router_overhead"]["p50_ms"]
        prov = top["in_providers"]["p50_ms"]
        if lo is not None and hi is not None and prov is not None and hi > prov:
            prev = levels[-2]
            lines.append(f"Honest caveat: at {top['clients']} clients this ONE process is saturated. Throughput rose "
                         f"only from {prev['throughput_rps']} ({prev['clients']} clients) to {top['throughput_rps']} "
                         f"req/s, requests waited in a queue, and the overhead p50 ({hi} ms) was LONGER than the "
                         f"time in providers ({prov} ms). That is queueing (one Python process: shared CPU and a "
                         f"40-thread pool for the blocking router), not per-request work: at {first['clients']} "
                         f"client the overhead p50 is {lo} ms. More worker processes would spread it (not measured "
                         "here).")
        elif lo is not None and hi is not None and hi > 1.5 * lo:
            lines.append(f"Overhead is not flat: it grows from {lo} ms (p50, {first['clients']} client) to {hi} ms "
                         f"({top['clients']} clients) as one Python process shares its CPU between requests.")
    if knn:
        big = knn.get(str(max(int(k) for k in knn)))
        if big:
            lines.append(f"kNN at {big['records']:,} synthetic records: routing-memory lookup p50 "
                         f"{big['routing_memory']['p50_ms']} ms (p95 {big['routing_memory']['p95_ms']}), learned "
                         f"router kNN p50 {big['learned_router_knn']['p50_ms']} ms (p95 "
                         f"{big['learned_router_knn']['p95_ms']}). The routing-memory lookup is plain Python "
                         "and grows with the store; the router's kNN uses a numpy inverted index. (The live "
                         "routing memory keeps at most 5,000 records: memory.max_records.)")
    return lines


def write_report(out_dir: Path, result: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(result, indent=1) + "\n", encoding="utf-8", newline="\n")
    rows = ["| clients | requests | errors | throughput (req/s) | end-to-end p50 / p95 / p99 ms | in providers p50 ms "
            "| router overhead p50 / p95 / p99 ms |", "|---|---|---|---|---|---|---|"]
    for lv in result["levels"]:
        e, o = lv["end_to_end"], lv["router_overhead"]
        rows.append(f"| {lv['clients']} | {lv['requests']} | {lv['errors']} | {lv['throughput_rps']} | "
                    f"{e['p50_ms']} / {e['p95_ms']} / {e['p99_ms']} | {lv['in_providers']['p50_ms']} | "
                    f"{o['p50_ms']} / {o['p95_ms']} / {o['p99_ms']} |")
    knn_rows = []
    if result.get("knn"):
        knn_rows = ["| records (synthetic) | routing memory: build / p50 / p95 ms | learned router kNN: build / p50 / "
                    "p95 ms |", "|---|---|---|"]
        for k, v in result["knn"].items():
            m, r = v["routing_memory"], v["learned_router_knn"]
            knn_rows.append(f"| {int(k):,} | {m['index_build_ms']} / {m['p50_ms']} / {m['p95_ms']} | "
                            f"{r['index_build_ms']} / {r['p50_ms']} / {r['p95_ms']} |")
    text = "\n".join([
        "# Load test (results/load-1) - MOCK providers, $0", "",
        f"Created {result['created']} on {result['machine']}. Every number below is MEASURED on this laptop, with "
        f"MOCK model calls that sleep {result['mock_latency_ms']} ms (mean, jitter): no real provider was called, "
        "so these are NOT real answer latencies. Router overhead = end-to-end time minus time inside model calls.",
        "", f"Server: {result['server']}. Each level ran {result['duration_s']:g} s; every request had a unique "
        "question and no_cache=true.", "", *rows, "", "## kNN lookups", "", *knn_rows, "",
        "## Conclusion", "", *[f"- {x}" for x in result["conclusion"]], "",
        "Raw numbers: `summary.json`. Re-run: `.\\.venv\\Scripts\\python.exe scripts\\load_test.py`.", ""])
    (out_dir / "REPORT.md").write_text(text, encoding="utf-8", newline="\n")


# ---------------------------------------------------------------- main

async def run_all(make_client, levels: tuple[int, ...], duration_s: float) -> list[dict]:
    results = []
    for n in levels:
        print(f"  {n} client(s) for {duration_s:g} s ...", flush=True)
        lv = await run_level(make_client, n, duration_s)
        print(f"    {lv['requests']} requests, {lv['errors']} errors, {lv['throughput_rps']} req/s, overhead p50 "
              f"{lv['router_overhead']['p50_ms']} ms", flush=True)
        results.append(lv)
    return results


def smoke(duration_s: float = 2.0, levels: tuple[int, ...] = (1, 4), mock_latency: str = "30,10") -> dict:
    """In-process (httpx.ASGITransport), mock, ~5 s, nothing written: the test suite's version."""
    saved = {k: os.environ.get(k) for k in ("NEUROROUTE_MOCK", "NEUROROUTE_MOCK_LATENCY_MS")}
    os.environ["NEUROROUTE_MOCK"] = "true"
    os.environ["NEUROROUTE_MOCK_LATENCY_MS"] = mock_latency
    try:
        return _smoke(duration_s, levels, mock_latency)
    finally:
        for k, v in saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def _smoke(duration_s: float, levels: tuple[int, ...], mock_latency: str) -> dict:
    from neuroroute.api.main import create_app
    from neuroroute.observability.tracing import TraceLogger
    with tempfile.TemporaryDirectory(prefix="nr-load-smoke-") as tmp:
        app = create_app(trace_logger=TraceLogger(Path(tmp) / "traces"), use_cache=False)

        def make_client(n):
            return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://loadtest",
                                     timeout=60.0)
        levels_out = asyncio.run(run_all(make_client, levels, duration_s))
    return {"levels": levels_out, "mock_latency_ms": mock_latency,
            "conclusion": conclusion(levels_out, None, mock_latency)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--clients", default=",".join(map(str, DEFAULT_LEVELS)))
    ap.add_argument("--duration", type=float, default=DEFAULT_DURATION_S)
    ap.add_argument("--mock-latency", default=DEFAULT_MOCK_LATENCY, help='"mean,jitter" in ms (default 300,100)')
    ap.add_argument("--out", default=str(ROOT / "results" / "load-1"))
    ap.add_argument("--knn-sizes", default=",".join(map(str, KNN_SIZES)), help="'' to skip the kNN timing")
    ap.add_argument("--smoke", action="store_true", help="~5 s in-process check; writes nothing")
    args = ap.parse_args()
    if args.smoke:
        r = smoke()
        print(json.dumps(r, indent=1))
        return 0
    levels = tuple(int(x) for x in args.clients.split(",") if x.strip())
    tmp = Path(tempfile.mkdtemp(prefix="nr-load-"))
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    proc = start_server(port, tmp, args.mock_latency)
    try:
        health = wait_healthy(base, proc)
        if not health.get("mock", health.get("mode") == "mock"):
            mode = json.dumps({k: health.get(k) for k in ("mock", "mode")})
            raise RuntimeError(f"the server is not in mock mode ({mode}); refusing to load-test real providers")
        print(f"local mock server on {base}", flush=True)

        def make_client(n):
            return httpx.AsyncClient(base_url=base, timeout=120.0,
                                     limits=httpx.Limits(max_connections=n, max_keepalive_connections=n))
        level_results = asyncio.run(run_all(make_client, levels, args.duration))
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            proc.kill()
        shutil.rmtree(tmp, ignore_errors=True)
    sizes = tuple(int(x) for x in args.knn_sizes.split(",") if x.strip())
    knn = knn_bench(sizes) if sizes else None
    result = {
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds"), "mock": True,
        "machine": f"{platform.system()} {platform.release()}, {platform.processor() or platform.machine()}, "
                   f"Python {platform.python_version()}, {os.cpu_count()} logical CPUs",
        "server": "uvicorn neuroroute.api.main:app, 1 process, 127.0.0.1, mock mode, policy v1, memory on (temp "
                  "folder), traces to a temp folder",
        "mock_latency_ms": args.mock_latency, "duration_s": args.duration, "levels": level_results,
        "knn": knn, "knn_note": "synthetic records (generated text, fixed seed): lookup speed only, never quality",
        "definitions": {"router_overhead": "client end-to-end ms minus the sum of latency_ms of the executed model "
                                           "calls in the response (time in providers)",
                        "router_overhead_server_side": "the trace's total_latency_ms minus time in providers "
                                                       "(excludes HTTP/JSON and waiting for a worker thread)",
                        "throughput_rps": "successful requests finished inside the window / window seconds"},
    }
    result["conclusion"] = conclusion(level_results, knn, args.mock_latency)
    write_report(Path(args.out), result)
    print("\n".join(result["conclusion"]))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
