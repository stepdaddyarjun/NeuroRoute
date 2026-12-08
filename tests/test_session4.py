"""Session 4: deploy-ready for Render's free tier (one service, both processes), env checks, cold-start UX.

Offline: no process is started and no network is used (scripts/start_hosted.py is tested with fake processes)."""
from __future__ import annotations

import re
import subprocess
import sys
import time
from html import unescape
from pathlib import Path

import pytest
import yaml
from fastapi.testclient import TestClient
from streamlit.testing.v1 import AppTest

import dashboard.api_client as api_client
import neuroroute.core.config as config
from dashboard import viewmodel as vm
from neuroroute.api.main import create_app
from neuroroute.core.config import PROVIDER_SPECS, ROLE_ENV_PREFIX, ConfigError, load_settings
from neuroroute.core.schemas import ModelRole
from neuroroute.execution.graph import NeuroRouter
from scripts import start_hosted as sh
from tests.conftest import env
from tests.test_dashboard_app import APP, OfflineClient

ROOT = Path(__file__).resolve().parents[1]
SECRETS = {"GROQ_API_KEY", "GEMINI_API_KEY", "OPENAI_COMPATIBLE_API_KEY", "DEMO_ACCESS_CODE"}
# render.yaml may differ from .env.example only here (your Session 4 decision: the benchmark's effort)
RENDER_OVERRIDES = {"STRONG_LLM_REASONING_EFFORT": "high", "NEUROROUTE_MOCK": "false", "NEUROROUTE_PUBLIC_DEMO": "true"}
# ... and the Gemini backups (your decision after Session 5: backups on for the public demo)
# ... and Final Prompt 4: render.yaml on branch final describes the SECOND service (one process, public API)
RENDER_OVERRIDES |= {"NEUROROUTE_UI": "console", "NEUROROUTE_PUBLIC_API": "true", "NEUROROUTE_TRUST_PROXY": "true",
                     "DEMO_REQUIRE_ACCESS": "false"}
RENDER_OVERRIDES |= {f"{r}_LLM_FALLBACK_{k}": v for r in ("SMALL", "MEDIUM", "STRONG", "VISION", "VERIFIER")
                     for k, v in (("PROVIDER", "gemini"), ("MODEL", "gemini-3-flash-preview"))}


def _html(at: AppTest) -> str:
    return unescape("\n".join(str(h.proto.body) for h in at.get("html")))


# ---------------------------------------------------------------- .env.example / render.yaml

def _example_names() -> dict[str, str | None]:
    """Every NAME=value in .env.example: active lines with their value, commented '#   NAME=...' lines with None."""
    out: dict[str, str | None] = {}
    for line in (ROOT / ".env.example").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"^([A-Z][A-Z0-9_]+)=(.*)$", line):
            out[m.group(1)] = m.group(2).strip()
        elif m := re.match(r"^#\s+([A-Z][A-Z0-9_]+)=", line):
            out.setdefault(m.group(1), None)
    return out


def _code_env_names() -> set[str]:
    """Env vars the code reads: literal names in environ/get calls, plus the names built from the provider and role
    tables in core/config.py (f-strings a regex can't see)."""
    pattern = re.compile(r'(?:environ\.get\(|environ\[|getenv\(|\bget\(|_int_env\(get, |dashboard_env\()\s*"'
                         r'([A-Z][A-Z0-9_]{2,})"')
    names: set[str] = set()
    for folder in ("neuroroute", "dashboard", "scripts"):
        for path in (ROOT / folder).rglob("*.py"):
            names |= set(pattern.findall(path.read_text(encoding="utf-8")))
    for spec in PROVIDER_SPECS.values():
        names |= {spec.key_env, spec.rpm_env} | ({spec.base_url_env} if spec.base_url_env else set())
    for role, prefix in ROLE_ENV_PREFIX.items():
        suffixes = ("PROVIDER", "MODEL") if role == ModelRole.audio else (
            "PROVIDER", "MODEL", "REASONING_EFFORT", "FALLBACK_PROVIDER", "FALLBACK_MODEL")
        names |= {f"{prefix}_{s}" for s in suffixes}
    return names


def _render() -> dict:
    return yaml.safe_load((ROOT / "render.yaml").read_text(encoding="utf-8"))


def _render_vars() -> list[dict]:
    return _render()["services"][0]["envVars"]


def test_every_env_var_the_code_reads_is_in_env_example():
    names = _code_env_names()
    assert {"NEUROROUTE_MOCK", "GROQ_API_KEY", "STRONG_LLM_MODEL", "AUDIO_MODEL", "PORT",
            "NEUROROUTE_PUBLIC_DEMO", "DEMO_SESSION_LIMIT"} <= names        # the scan itself works
    missing = sorted(names - set(_example_names()))
    assert not missing, f"read by the code but not in .env.example: {missing}"


def test_render_yaml_is_one_free_python_web_service():
    svcs = _render()["services"]
    assert len(svcs) == 1
    s = svcs[0]
    assert (s["type"], s["runtime"], s["plan"]) == ("web", "python", "free")
    assert s["buildCommand"] == "pip install -r requirements.txt"
    assert s["startCommand"] == "python scripts/start_hosted.py"
    # Final Prompt 4: this file (branch final) is the second service: API + web console in one process
    assert (s["name"], s["branch"], s["healthCheckPath"]) == ("neuroroute-final", "final", "/health")


def test_render_python_version_is_fully_qualified_and_ours():
    version = next(v["value"] for v in _render_vars() if v["key"] == "PYTHON_VERSION")
    assert re.fullmatch(r"3\.12\.\d+", version), version   # Render's default would be 3.14.x
    if sys.version_info[:2] == (3, 12):
        assert version == ".".join(map(str, sys.version_info[:3]))


def test_render_vars_exist_in_env_example_with_the_same_values():
    example = _example_names()
    for v in _render_vars():
        key = v["key"]
        assert key in example, f"{key} is in render.yaml but not in .env.example"
        if "value" in v and key != "PYTHON_VERSION":
            assert v["value"] == RENDER_OVERRIDES.get(key, example[key]), key


def test_render_has_no_secret_values():
    by_key = {v["key"]: v for v in _render_vars()}
    for key in ("GROQ_API_KEY", "GEMINI_API_KEY"):
        assert by_key[key] == {"key": key, "sync": False}
    # neuroroute-final is an open demo (2026-12-08): no access code entry; if one is ever added, it has no value
    assert by_key.get("DEMO_ACCESS_CODE", {"key": "DEMO_ACCESS_CODE", "sync": False}) == {"key": "DEMO_ACCESS_CODE",
                                                                                        "sync": False}
    for v in _render_vars():
        if v["key"] in SECRETS or re.search(r"KEY|SECRET|TOKEN|PASSWORD|CODE", v["key"]):
            assert "value" not in v, f"{v['key']} must not have a value in render.yaml"


def test_render_sets_every_non_secret_role_var():
    keys = {v["key"] for v in _render_vars()}
    for role, prefix in ROLE_ENV_PREFIX.items():
        assert {f"{prefix}_PROVIDER", f"{prefix}_MODEL"} <= keys
        if role != ModelRole.audio:
            assert f"{prefix}_REASONING_EFFORT" in keys
    assert {"NEUROROUTE_MOCK", "NEUROROUTE_PUBLIC_DEMO", "GROQ_RPM", "GEMINI_RPM", "NEUROROUTE_BUDGET_PRESET",
            "NEUROROUTE_FALLBACK", "DEMO_MAX_REQUESTS_PER_MINUTE", "DEMO_MAX_REQUESTS_PER_DAY",
            "DEMO_SESSION_LIMIT"} <= keys


def test_render_values_load_as_valid_settings():
    values = {v["key"]: v["value"] for v in _render_vars() if "value" in v}
    s = load_settings(values)
    assert not s.mock and s.public_demo.enabled
    assert s.roles[ModelRole.strong].reasoning_effort == "high"
    assert all(s.roles[r].effort_problem() is None for r in s.roles)
    # no key on the host yet -> the existing hard error, naming the variable
    assert "Missing GROQ_API_KEY" in "; ".join(s.real_mode_problems()["small"])


def test_streamlit_config_upload_limit_and_headless():
    import tomllib
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text(encoding="utf-8"))
    assert cfg["server"]["maxUploadSize"] == 10 and cfg["server"]["headless"] is True
    assert cfg["theme"]["primaryColor"] == "#2D5BFF"                 # theme kept
    assert "enableXsrfProtection" not in cfg["server"]                # default kept (README troubleshooting only)


# ---------------------------------------------------------------- no .env on the host

@pytest.fixture
def no_dotenv(monkeypatch, tmp_path):
    """The host: no .env file anywhere, .env reading switched ON (as in production)."""
    monkeypatch.setattr(config, "ROOT", tmp_path)          # load_settings looks for ROOT/.env
    monkeypatch.delenv("NEUROROUTE_SKIP_DOTENV", raising=False)
    assert not (tmp_path / ".env").exists()
    for k, v in env(NEUROROUTE_MOCK="false").items():
        monkeypatch.setenv(k, v)


def test_config_loads_from_env_vars_only_without_a_dotenv_file(no_dotenv, monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test_not_a_real_key_000000000000")
    s = load_settings()                                     # must not fail because .env is missing
    assert not s.mock and s.roles[ModelRole.strong].model == "openai/gpt-oss-120b"
    rc, pc = s.require_role(ModelRole.small)
    assert pc.api_key is not None and rc.model == "openai/gpt-oss-20b"


def test_missing_key_without_dotenv_is_the_hard_error_naming_the_var(no_dotenv):
    s = load_settings()
    assert not s.mock                                       # never falls back to mock
    with pytest.raises(ConfigError, match="Missing GROQ_API_KEY"):
        s.require_role(ModelRole.small)


def test_dashboard_env_works_without_a_dotenv_file(monkeypatch, tmp_path):
    from dashboard.views import route
    monkeypatch.setattr(route, "ROOT", tmp_path)
    monkeypatch.delenv("NEUROROUTE_SKIP_DOTENV", raising=False)
    monkeypatch.delenv("DEMO_SESSION_LIMIT", raising=False)
    monkeypatch.setenv("NEUROROUTE_PUBLIC_DEMO", "true")
    assert route.dashboard_env("DEMO_SESSION_LIMIT") is None and route.session_limit() == vm.DEFAULT_SESSION_LIMIT
    assert route.public_host()
    monkeypatch.setenv("NEUROROUTE_PUBLIC_DEMO", "false")
    assert not route.public_host()


def test_real_mode_missing_key_is_shown_as_not_set_up_in_the_dashboard(monkeypatch, tracer):
    """The whole chain, real API + real ApiClient: NEUROROUTE_MOCK=false and no key -> 503 -> the plain card."""
    s = load_settings(env(NEUROROUTE_MOCK="false"))
    tc = TestClient(create_app(s, trace_logger=tracer, router=NeuroRouter(s, trace_logger=tracer)),
                    raise_server_exceptions=False)
    base = api_client.ApiClient().base_url
    monkeypatch.setattr(api_client.httpx, "request",
                        lambda method, url, timeout=None, **kw: tc.request(method, url[len(base):], **kw))
    monkeypatch.setattr(api_client, "get_client", lambda: api_client.ApiClient())
    at = AppTest.from_file(APP, default_timeout=90).run()
    assert not at.exception
    at.text_area(key="prompt").input("What is the capital of France?")
    at.button(key="go_route").click().run()
    assert not at.exception
    page = _html(at)
    assert "This model isn't set up correctly." in page and "GROQ_API_KEY" in page
    assert "[MOCK]" not in page


# ---------------------------------------------------------------- cold start UX

def test_offline_screen_rules():
    assert vm.offline_screen(False, 0) == "local" and vm.offline_screen(False, 999) == "local"
    assert vm.offline_screen(True, 0) == "waking" and vm.offline_screen(True, vm.WAKE_MAX_S - 1) == "waking"
    assert vm.offline_screen(True, vm.WAKE_MAX_S) == "asleep"
    assert (vm.WAKE_RETRY_S, vm.WAKE_MAX_S) == (3, 120)
    assert vm.wake_progress(12.7) == "WAITED 12 S OF UP TO 120 S"


def _offline_app(monkeypatch, *, public: bool) -> AppTest:
    monkeypatch.setattr(api_client, "get_client", lambda: OfflineClient())
    monkeypatch.setenv("NEUROROUTE_PUBLIC_DEMO", "true" if public else "false")
    return AppTest.from_file(APP, default_timeout=60)


def test_public_link_while_api_starts_shows_waking_up_not_a_command(monkeypatch):
    at = _offline_app(monkeypatch, public=True).run()
    assert not at.exception
    page = _html(at)
    assert "Waking up the demo server (free hosting sleeps when idle), about a minute…" in page
    assert "checks again every 3 seconds" in page and "WAITED 0 S OF UP TO 120 S" in page and "WAKING UP" in page
    assert "uvicorn" not in page and "API OFFLINE" not in page
    assert not [b for b in at.button if b.key == "go_route"]
    assert at.session_state["api_down_since"] <= time.time()


def test_public_link_after_120_s_says_it_did_not_wake_and_offers_try_again(monkeypatch):
    at = _offline_app(monkeypatch, public=True)
    at.session_state["api_down_since"] = time.time() - 125
    at.run()
    page = _html(at)
    assert "The demo server didn't wake up this time." in page and "uvicorn" not in page
    at.button(key="wake_again").click().run()                       # starts a new wait
    assert "Waking up the demo server" in _html(at)


def test_public_link_benchmark_view_stays_open_while_waking(monkeypatch):
    assert vm.shows_wake_screen("waking", "route") and vm.shows_wake_screen("asleep", "traces")
    assert not vm.shows_wake_screen("waking", "benchmark") and not vm.shows_wake_screen("asleep", "benchmark")
    assert not vm.shows_wake_screen("local", "route") and not vm.shows_wake_screen(None, "route")
    # the url_path app.py compares with is really "benchmark"
    assert 'url_path="benchmark"' in (ROOT / "dashboard" / "app.py").read_text(encoding="utf-8")
    # and that view renders with no API at all
    from tests.test_dashboard_app import _view_script
    monkeypatch.setattr(api_client, "get_client", lambda: OfflineClient())
    bt = AppTest.from_function(_view_script, args=("benchmark",), default_timeout=60).run()
    assert not bt.exception and "Waking up" not in _html(bt)


def test_waking_screen_goes_away_when_the_api_answers(monkeypatch):
    from tests.dashboard_fixtures import mock_responses
    from tests.test_dashboard_app import FakeClient
    at = _offline_app(monkeypatch, public=True).run()
    assert "Waking up" in _html(at)
    monkeypatch.setattr(api_client, "get_client", lambda: FakeClient(mock_responses()))
    at.run()
    assert "Waking up" not in _html(at) and "API ONLINE" in _html(at)
    assert "api_down_since" not in at.session_state
    assert [b for b in at.button if b.key == "go_route"]


def test_local_offline_still_shows_the_command(monkeypatch):
    at = _offline_app(monkeypatch, public=False).run()
    page = _html(at)
    assert "API OFFLINE" in page and "uvicorn neuroroute.api.main:app" in page and "Waking up" not in page


# ---------------------------------------------------------------- scripts/start_hosted.py (fake processes)

class FakeProc:
    def __init__(self, cmd, exit_after: int | None = None, code: int = 0, **kw):
        self.cmd, self.kw, self.code, self.polls, self.exit_after = cmd, kw, code, 0, exit_after
        self.returncode, self.terminated, self.killed = None, False, False

    def poll(self):
        self.polls += 1
        if self.returncode is None and self.exit_after is not None and self.polls > self.exit_after:
            self.returncode = self.code
        return self.returncode

    def terminate(self):
        self.terminated, self.returncode = True, -15

    def kill(self):
        self.killed, self.returncode = True, -9

    def wait(self, timeout=None):
        return self.returncode


def test_api_is_private_and_has_no_reload():
    cmd = sh.api_command()
    assert cmd[:4] == [sys.executable, "-m", "uvicorn", "neuroroute.api.main:app"]
    assert cmd[cmd.index("--host") + 1] == "127.0.0.1" and cmd[cmd.index("--port") + 1] == "8000"
    assert "--reload" not in cmd and "0.0.0.0" not in cmd


def test_dashboard_is_public_on_port_headless_without_stats():
    cmd = sh.dashboard_command(8601)
    assert cmd[1:4] == ["-m", "streamlit", "run"] and cmd[4].replace("\\", "/") == "dashboard/app.py"
    flags = dict(zip(cmd[5::2], cmd[6::2]))
    assert flags["--server.address"] == "0.0.0.0" and flags["--server.port"] == "8601"
    assert flags["--server.headless"] == "true" and flags["--browser.gatherUsageStats"] == "false"
    assert sh.dashboard_env({"X": "1"})["NEUROROUTE_API_URL"] == "http://127.0.0.1:8000"


def test_port_from_env_and_default():
    assert sh.public_port({}) == 8501 and sh.public_port({"PORT": "10000"}) == 10000
    with pytest.raises(SystemExit):
        sh.public_port({"PORT": "abc"})


def test_make_dirs_creates_traces_and_memory(tmp_path):
    sh.make_dirs(tmp_path)
    assert (tmp_path / "data" / "traces").is_dir() and (tmp_path / "data" / "memory").is_dir()
    sh.make_dirs(tmp_path)                                  # twice is fine


def test_wait_for_api_ready_timeout_and_crash(capsys):
    t = [0.0]
    clock, sleep = (lambda: t[0]), (lambda s: t.__setitem__(0, t[0] + s))
    assert sh.wait_for_api(FakeProc([]), ready=lambda u: t[0] >= 5, clock=clock, sleep=sleep)
    t[0] = 0.0
    assert not sh.wait_for_api(FakeProc([]), wait_s=30, ready=lambda u: False, clock=clock, sleep=sleep)
    out = capsys.readouterr().out
    assert "still waiting for the API (10 s of 30 s)" in out and "did not answer" in out
    assert not sh.wait_for_api(FakeProc([], exit_after=0, code=1), ready=lambda u: False, clock=clock, sleep=sleep)
    assert "stopped while starting (exit code 1)" in capsys.readouterr().out


def test_api_ready_true_only_on_http_200(monkeypatch):
    class Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    def refused(url, timeout=None):
        raise sh.urllib.error.URLError("refused")

    monkeypatch.setattr(sh.urllib.request, "urlopen", refused)
    assert sh.api_ready() is False
    seen = []
    monkeypatch.setattr(sh.urllib.request, "urlopen", lambda url, timeout=None: seen.append(url) or Resp())
    assert sh.api_ready() is True and seen == ["http://127.0.0.1:8000/health"]


def _run_main(monkeypatch, procs_spec):
    """Run main() with fake processes; procs_spec = (api kwargs, dashboard kwargs)."""
    made: list[FakeProc] = []

    def popen(cmd, **kw):
        p = FakeProc(cmd, **procs_spec[len(made)], **kw)
        made.append(p)
        return p

    monkeypatch.setattr(sh.subprocess, "Popen", popen)
    monkeypatch.setattr(sh.signal, "signal", lambda *a: None)
    monkeypatch.setattr(sh, "api_ready", lambda url: True)
    monkeypatch.setattr(sh.time, "sleep", lambda s: None)
    monkeypatch.setattr(sh, "make_dirs", lambda root=sh.ROOT: None)
    monkeypatch.chdir(ROOT)
    return sh.main(), made


def test_dashboard_exit_stops_the_api_and_exits_non_zero(monkeypatch, capsys):
    monkeypatch.setenv("GROQ_API_KEY", "gsk_secret_value_never_printed_123456")
    monkeypatch.setenv("PORT", "8601")
    code, (api, dash) = _run_main(monkeypatch, ({}, {"exit_after": 2, "code": 0}))
    assert code == 1 and api.terminated                   # a clean exit of one process is still a failure
    assert dash.kw["env"]["NEUROROUTE_API_URL"] == "http://127.0.0.1:8000"
    out = capsys.readouterr().out
    assert "the dashboard stopped (exit code 0)" in out and "0.0.0.0:8601" in out
    assert "gsk_secret_value_never_printed" not in out


def test_api_crash_stops_the_dashboard_and_keeps_its_exit_code(monkeypatch):
    code, (api, dash) = _run_main(monkeypatch, ({"exit_after": 3, "code": 3}, {}))
    assert code == 3 and dash.terminated


def test_sigterm_stops_both_and_exits_zero(monkeypatch, capsys):
    handlers: dict = {}
    made: list[FakeProc] = []

    class Dash(FakeProc):
        def poll(self):
            if self.polls == 1:                                # the host sends SIGTERM while both run
                handlers[sh.signal.SIGTERM](sh.signal.SIGTERM, None)
            return super().poll()

    def popen(cmd, **kw):
        p = (FakeProc if not made else Dash)(cmd, **kw)
        made.append(p)
        return p

    monkeypatch.setattr(sh.subprocess, "Popen", popen)
    monkeypatch.setattr(sh.signal, "signal", lambda sig, h: handlers.__setitem__(sig, h))
    monkeypatch.setattr(sh, "api_ready", lambda url: True)
    monkeypatch.setattr(sh.time, "sleep", lambda s: None)
    monkeypatch.setattr(sh, "make_dirs", lambda root=sh.ROOT: None)
    monkeypatch.chdir(ROOT)
    assert sh.main() == 0
    assert set(handlers) == {sh.signal.SIGINT, sh.signal.SIGTERM}
    assert all(p.terminated for p in made) and len(made) == 2
    assert "stop signal received" in capsys.readouterr().out


@pytest.mark.parametrize("killed_code", [-9, 4294967295])
def test_a_killed_process_gives_exit_code_1(monkeypatch, killed_code):
    code, _ = _run_main(monkeypatch, ({"exit_after": 2, "code": killed_code}, {}))
    assert code == 1


def test_stop_kills_a_process_that_ignores_terminate():
    class Stubborn(FakeProc):
        def terminate(self):
            self.terminated = True

        def wait(self, timeout=None):
            if not self.killed:
                raise subprocess.TimeoutExpired("x", timeout)
            return self.returncode

    p = Stubborn([])
    sh.stop([p], grace_s=0)
    assert p.terminated and p.killed


def test_start_hosted_never_reads_dotenv_or_prints_env_values():
    src = (ROOT / "scripts" / "start_hosted.py").read_text(encoding="utf-8")
    assert "load_dotenv" not in src and "import dotenv" not in src and '"--reload"' not in src
    assert not re.search(r"print\(.*environ|log\(.*environ", src)
