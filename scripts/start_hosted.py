"""Session 4: start BOTH processes of the hosted demo in one service (Render free tier, or locally to test it).

  python scripts/start_hosted.py                       # on the host (Render runs this)
  .\\.venv\\Scripts\\python.exe scripts\\start_hosted.py   # on Windows, to try it ($env:PORT = "8601" first if you like)

What it does, in order:
1. creates data/traces and data/memory if missing (the host's disk starts empty after every restart);
2. starts the API (uvicorn neuroroute.api.main:app) on 127.0.0.1:8000: only this machine can reach it;
3. waits for http://127.0.0.1:8000/health (up to 90 s, a progress line every 10 s);
4. starts the dashboard (Streamlit) on 0.0.0.0:$PORT (8501 if PORT is not set), the only public part, with
   NEUROROUTE_API_URL=http://127.0.0.1:8000;
5. if either process stops, stops the other and exits with a non-zero code, so the host restarts the service.
   Ctrl+C / SIGTERM (the host stopping the service) stops both cleanly.

It never prints environment values (keys live there); it prints only names, ports and exit codes.

Final Prompt 4: NEUROROUTE_UI=console (the second Render service, neuroroute-final) starts ONE process instead:
uvicorn on 0.0.0.0:$PORT serving the API and the web console together (no Streamlit). Not set (or empty) = exactly
the behaviour above, so the first service can never be affected. Any other value stops with a clear message.
"""
from __future__ import annotations

import os
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API_HOST, API_PORT = "127.0.0.1", 8000
API_URL = f"http://{API_HOST}:{API_PORT}"
DEFAULT_PORT = 8501
HEALTH_WAIT_S = 90
STOP_GRACE_S = 10


def log(msg: str) -> None:
    print(f"[start_hosted] {msg}", flush=True)


def public_port(env: dict[str, str] | os._Environ = os.environ) -> int:
    raw = (env.get("PORT") or "").strip()
    if not raw:
        return DEFAULT_PORT
    try:
        port = int(raw)
    except ValueError:
        raise SystemExit("[start_hosted] PORT must be a whole number") from None
    if not 0 < port < 65536:
        raise SystemExit("[start_hosted] PORT must be between 1 and 65535")
    return port


def api_command() -> list[str]:
    # No --reload (that is for development). One worker: the demo limits are counted in this one process.
    return [sys.executable, "-m", "uvicorn", "neuroroute.api.main:app",
            "--host", API_HOST, "--port", str(API_PORT), "--workers", "1"]


def dashboard_command(port: int) -> list[str]:
    return [sys.executable, "-m", "streamlit", "run", str(Path("dashboard") / "app.py"),
            "--server.address", "0.0.0.0", "--server.port", str(port),
            "--server.headless", "true", "--browser.gatherUsageStats", "false",
            # the hosted code never changes while running: don't watch files (saves CPU and memory)
            "--server.fileWatcherType", "none"]


def ui_mode(env: dict[str, str] | os._Environ = os.environ) -> str:
    """'console' (one process: API + web console) or 'streamlit' (today's two processes, the default)."""
    raw = (env.get("NEUROROUTE_UI") or "").strip().lower()
    if raw in ("", "streamlit"):
        return "streamlit"
    if raw == "console":
        return "console"
    raise SystemExit("[start_hosted] NEUROROUTE_UI must be 'console' or left unset")


def console_command(port: int) -> list[str]:
    # One worker: the demo limits, stream slots and ops totals are counted in this one process.
    return [sys.executable, "-m", "uvicorn", "neuroroute.api.main:app",
            "--host", "0.0.0.0", "--port", str(port), "--workers", "1"]


def run_console(port: int, signals: list[int]) -> int:
    log(f"starting the API + web console on 0.0.0.0:{port} (public; NEUROROUTE_UI=console, no Streamlit)")
    proc = subprocess.Popen(console_command(port), cwd=ROOT)
    name, code = watch({"API + web console": proc}, stopping=lambda: bool(signals))
    if name:
        log(f"the {name} stopped (exit code {code})")
    else:
        log("stop signal received; stopping the server")
    stop([proc])
    if not name:
        return 0
    return code if 0 < code < 256 else 1


def dashboard_env(base: dict[str, str] | os._Environ = os.environ) -> dict[str, str]:
    env = dict(base)
    env["NEUROROUTE_API_URL"] = API_URL
    env.setdefault("PYTHONUNBUFFERED", "1")
    return env


def make_dirs(root: Path = ROOT) -> None:
    for d in ("data/traces", "data/memory"):
        (root / d).mkdir(parents=True, exist_ok=True)


def api_ready(url: str = API_URL, timeout: float = 2.0) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=timeout) as r:   # noqa: S310 (fixed loopback URL)
            return r.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def wait_for_api(proc: subprocess.Popen, *, url: str = API_URL, wait_s: float = HEALTH_WAIT_S,
                 poll_s: float = 1.0, ready=api_ready, clock=time.monotonic, sleep=time.sleep) -> bool:
    """True when /health answers 200. False when the API process exits first or wait_s runs out."""
    start = clock()
    next_note = 10.0
    while True:
        if proc.poll() is not None:
            log(f"the API stopped while starting (exit code {proc.returncode})")
            return False
        if ready(url):
            log(f"API ready after {clock() - start:.1f} s")
            return True
        waited = clock() - start
        if waited >= wait_s:
            log(f"the API did not answer {url}/health within {wait_s:.0f} s")
            return False
        if waited >= next_note:
            log(f"still waiting for the API ({waited:.0f} s of {wait_s:.0f} s)")
            next_note += 10
        sleep(poll_s)


def stop(procs: list[subprocess.Popen], grace_s: float = STOP_GRACE_S) -> None:
    """Ask every running process to stop, then kill any that is still running after grace_s."""
    for p in procs:
        if p.poll() is None:
            p.terminate()
    deadline = time.monotonic() + grace_s
    for p in procs:
        try:
            p.wait(timeout=max(0.1, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            p.kill()
            p.wait()


def watch(procs: dict[str, subprocess.Popen], stopping, poll_s: float = 1.0, sleep=time.sleep) -> tuple[str, int]:
    """Block until one process exits or stopping() is true. Returns (name, exit code); name "" = asked to stop."""
    while not stopping():
        for name, p in procs.items():
            if p.poll() is not None:
                return name, p.returncode
        sleep(poll_s)
    return "", 0


def main() -> int:
    os.chdir(ROOT)              # Streamlit reads .streamlit/config.toml from the working directory
    port = public_port()
    mode = ui_mode()
    make_dirs()
    signals: list[int] = []

    def _on_signal(signum, _frame) -> None:
        signals.append(signum)

    signal.signal(signal.SIGINT, _on_signal)
    signal.signal(signal.SIGTERM, _on_signal)
    if mode == "console":
        return run_console(port, signals)

    log(f"starting the API on {API_URL} (not public)")
    api = subprocess.Popen(api_command(), cwd=ROOT)
    procs = {"API": api}
    if not wait_for_api(api, ready=lambda url: bool(signals) or api_ready(url)) or signals:
        stop([api])
        return 0 if signals else 1

    log(f"starting the dashboard on 0.0.0.0:{port} (public)")
    procs["dashboard"] = subprocess.Popen(dashboard_command(port), cwd=ROOT, env=dashboard_env())

    name, code = watch(procs, stopping=lambda: bool(signals))
    if name:
        log(f"the {name} stopped (exit code {code}); stopping the other process")
    else:
        log("stop signal received; stopping both processes")
    stop(list(procs.values()))
    if not name:
        return 0
    # A process that stops on its own is always a failure for the host. Keep its code when it is a normal one (1-255);
    # a killed process reports -9 (Linux) or 4294967295 (Windows): then 1.
    return code if 0 < code < 256 else 1


if __name__ == "__main__":
    sys.exit(main())
