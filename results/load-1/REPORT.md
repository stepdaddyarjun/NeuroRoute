# Load test (results/load-1) - MOCK providers, $0

Created 2026-12-08T01:30:57+00:00 on Windows 11, Intel64 Family 6 Model 186 Stepping 2, GenuineIntel, Python 3.12.6, 16 logical CPUs. Every number below is MEASURED on this laptop, with MOCK model calls that sleep 300,100 ms (mean, jitter): no real provider was called, so these are NOT real answer latencies. Router overhead = end-to-end time minus time inside model calls.

Server: uvicorn neuroroute.api.main:app, 1 process, 127.0.0.1, mock mode, policy v1, memory on (temp folder), traces to a temp folder. Each level ran 60 s; every request had a unique question and no_cache=true.

| clients | requests | errors | throughput (req/s) | end-to-end p50 / p95 / p99 ms | in providers p50 ms | router overhead p50 / p95 / p99 ms |
|---|---|---|---|---|---|---|
| 1 | 44 | 0 | 0.717 | 1310.8 / 1859.6 / 1962.5 | 1237.7 | 77.9 / 99.0 / 246.5 |
| 10 | 404 | 0 | 6.567 | 1403.1 / 2114.2 / 2234.4 | 1273.1 | 127.5 / 227.6 / 290.8 |
| 50 | 684 | 0 | 10.567 | 4598.2 / 5550.8 / 5964.5 | 1304.2 | 3132.2 / 4017.9 / 4204.0 |

## kNN lookups

| records (synthetic) | routing memory: build / p50 / p95 ms | learned router kNN: build / p50 / p95 ms |
|---|---|---|
| 10,000 | 396.9 / 111.0 / 168.1 | 238.9 / 0.2 / 0.3 |
| 100,000 | 4303.7 / 1279.8 / 1645.5 | 3033.7 / 1.6 / 2.6 |

## Conclusion

- With mock providers (300 +/- 100 ms per call) one local process served up to 10.6 requests/s (50 clients, 4.51 model calls per request on average; the mock's canned answers are often not accepted, so it escalates and verifies more than real answers do).
- 1 client(s): router overhead p50 77.9 ms / p95 99.0 ms; time in providers p50 1237.7 ms; errors 0 of 44.
- 10 client(s): router overhead p50 127.5 ms / p95 227.6 ms; time in providers p50 1273.1 ms; errors 0 of 404.
- 50 client(s): router overhead p50 3132.2 ms / p95 4017.9 ms; time in providers p50 1304.2 ms; errors 0 of 684.
- The Groq free tier is throttled by NeuroRoute at 25 requests per minute per provider (GROQ_RPM): even at ONE model call per request that is 0.42 requests/s, 25x less than the router handled here while making 4.51 calls per request. Provider quotas are the bottleneck, not the router.
- Honest caveat: at 50 clients this ONE process is saturated. Throughput rose only from 6.567 (10 clients) to 10.567 req/s, requests waited in a queue, and the overhead p50 (3132.2 ms) was LONGER than the time in providers (1304.2 ms). That is queueing (one Python process: shared CPU and a 40-thread pool for the blocking router), not per-request work: at 1 client the overhead p50 is 77.9 ms. More worker processes would spread it (not measured here).
- kNN at 100,000 synthetic records: routing-memory lookup p50 1279.8 ms (p95 1645.5), learned router kNN p50 1.6 ms (p95 2.6). The routing-memory lookup is plain Python and grows with the store; the router's kNN uses a numpy inverted index. (The live routing memory keeps at most 5,000 records: memory.max_records.)

Raw numbers: `summary.json`. Re-run: `.\.venv\Scripts\python.exe scripts\load_test.py`.
