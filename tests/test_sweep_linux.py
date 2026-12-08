"""Session 1 bug sweep, Linux compatibility (the demo is deployed on Linux; development is on Windows).

Bugs fixed here:
- benchmark/dataset.source_name: the committed results/*/run.json files store Windows paths
  ("data\\eval\\cases.jsonl"). On Linux a backslash is not a folder separator, so the dev / held-out split got the
  label "data\\eval\\cases" instead of "dev".
- The dashboard showed Windows-only commands (".\\.venv\\Scripts\\python.exe ...") on the API-offline and
  no-benchmark screens, also on the Linux deployment.
Plus guards: every text file access names encoding="utf-8"; no Windows-only calls in the app code.
"""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pytest

from dashboard import api_client
from neuroroute.benchmark.dataset import source_name

ROOT = Path(__file__).resolve().parents[1]
CODE_DIRS = ("neuroroute", "dashboard", "scripts")


@pytest.mark.parametrize("path,expected", [
    ("data\\eval\\cases.jsonl", "dev"),
    ("data\\eval\\heldout.jsonl", "heldout"),
    ("C:\\Users\\someone\\NeuroRoute\\data\\eval\\cases.jsonl", "dev"),
    ("data/eval/heldout.jsonl", "heldout"),
    ("/srv/app/data/eval/cases.jsonl", "dev"),
    ("data\\eval\\extra_cases.jsonl", "extra_cases"),
    (Path("data") / "eval" / "heldout.jsonl", "heldout"),
])
def test_source_name_accepts_both_separators(path, expected):
    assert source_name(path) == expected


def test_every_committed_run_names_its_split_on_any_os():
    runs = sorted((ROOT / "results").glob("*/run.json"))
    assert runs
    for run in runs:
        meta = json.loads(run.read_text(encoding="utf-8"))
        for f in [meta.get("cases_file"), *meta.get("cases_files", [])]:
            if f:
                assert source_name(f) in ("dev", "heldout"), (run.parent.name, f)


def test_shown_commands_match_the_os():
    assert api_client.venv_python("linux") == ".venv/bin/python"
    assert api_client.venv_python("darwin") == ".venv/bin/python"
    assert api_client.venv_python("win32") == ".\\.venv\\Scripts\\python.exe"
    assert api_client.START_COMMAND.startswith(api_client.venv_python())
    assert "\\" not in api_client.venv_python("linux")


def _calls(tree: ast.AST):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            yield node


def _py_files():
    for d in CODE_DIRS:
        yield from sorted((ROOT / d).rglob("*.py"))


def test_text_files_are_always_opened_as_utf8():
    """Windows defaults to cp1252, Linux to UTF-8: a missing encoding= reads the same file differently."""
    bad = []
    for f in _py_files():
        for call in _calls(ast.parse(f.read_text(encoding="utf-8"))):
            fn = call.func
            name = fn.id if isinstance(fn, ast.Name) else fn.attr if isinstance(fn, ast.Attribute) else ""
            if name not in ("open", "read_text", "write_text"):
                continue
            if any(k.arg == "encoding" for k in call.keywords):
                continue
            mode = next((a.value for a in call.args[1:2] if isinstance(a, ast.Constant)), None) or next(
                (k.value.value for k in call.keywords if k.arg == "mode" and isinstance(k.value, ast.Constant)), "")
            if name == "open" and isinstance(mode, str) and "b" in mode:
                continue                                   # binary: no encoding
            bad.append(f"{f.relative_to(ROOT)}:{call.lineno} {name}(...)")
    assert not bad, bad


# Session 4: the hosted launcher's whole job is starting the API and the dashboard as two processes. It may import
# subprocess (sys.executable + argument lists, never a shell: checked below). Everything else keeps the ban.
# Final Prompt 7: the load test starts a LOCAL mock uvicorn server the same way (argument list, no shell).
# Prompt 4b: the STORY facts builder counts the tests with `python -m pytest --collect-only` (argument list, no shell).
SUBPROCESS_ALLOWED = {Path("scripts") / "start_hosted.py", Path("scripts") / "load_test.py",
                      Path("scripts") / "build_story_facts.py"}


def test_no_windows_only_calls_in_the_app():
    banned = {("os", "startfile"), ("os", "system"), ("ctypes", "windll")}   # platform.system() is fine
    bad = []
    for f in _py_files():
        if f.relative_to(ROOT) in SUBPROCESS_ALLOWED:
            tree = ast.parse(f.read_text(encoding="utf-8"))
            bad += [f"{f.relative_to(ROOT)}:{k.lineno} shell=" for k in ast.walk(tree)
                    if isinstance(k, ast.keyword) and k.arg == "shell"]
            continue
        tree = ast.parse(f.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) \
                    and (node.value.id, node.attr) in banned:
                bad.append(f"{f.relative_to(ROOT)}:{node.lineno} .{node.attr}")
            if isinstance(node, (ast.Import, ast.ImportFrom)):
                mods = [a.name for a in node.names] + ([node.module] if isinstance(node, ast.ImportFrom) else [])
                if any(m and m.split(".")[0] in ("subprocess", "winreg", "msvcrt") for m in mods):
                    bad.append(f"{f.relative_to(ROOT)}:{node.lineno} import {mods}")
    assert not bad, bad
