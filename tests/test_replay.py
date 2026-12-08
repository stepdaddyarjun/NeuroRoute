"""Final Prompt 7, part A: POST /replay/estimate. Mock mode, no network, no model call, nothing written."""
from __future__ import annotations

import json
import logging
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from tests.conftest import env
from neuroroute.api import replay as rp
from neuroroute.api.demo_limits import DemoLimiter
from neuroroute.api.main import create_app
from neuroroute.api.public import ClientLimiter
from neuroroute.core.config import load_settings

ROOT = Path(__file__).resolve().parents[1]
SAMPLES = ROOT / "neuroroute" / "web" / "samples"
SECRET_PROMPT = "zebracorn-7731 my private question about refunds"


def csv_body(prompts: list[str]) -> str:
    lines = ["prompt,id"] + [f'"{p}",{i}' for i, p in enumerate(prompts)]
    return "\n".join(lines) + "\n"


@pytest.fixture
def client(tracer):
    return TestClient(create_app(load_settings(env()), trace_logger=tracer))


class NoModel:
    """An adapter factory that fails the test if anything tries to build or call a model."""

    def __getattr__(self, name):
        raise AssertionError("the replay must never touch a model adapter")


def test_csv_report_has_every_part(client):
    r = client.post("/replay/estimate?monthly_volume=50000", content=csv_body([
        "hi there", "What is 2+2?", "Explain who is eligible for parental leave and how long it lasts.",
        "An employee on medical leave was fired. Does the law allow this and what should HR do?"]))
    assert r.status_code == 200, r.text
    b = r.json()
    assert b["model_calls_made"] == 0 and "never written" in b["privacy"]
    assert b["counts"]["planned"] == 4 and sum(b["tier_mix"].values()) == 4
    assert b["high_risk"]["count"] == 1
    assert {"fired", "law"} <= {w["word"] for w in b["high_risk"]["trigger_words"]}
    assert set(b["tools_used"]) == {"retrieve", "calculator", "verify"} and b["tools_used"]["verify"] == 1
    names = [s["name"] for s in b["strategies"]]
    assert names == ["neuroroute", "always_small", "always_medium", "always_strong"]
    for s in b["strategies"]:
        assert s["cost_per_1000_p10_usd"] <= s["cost_per_1000_usd"] <= s["cost_per_1000_p90_usd"]
        assert s["monthly_usd"] == pytest.approx(s["cost_per_1000_usd"] * 50, abs=0.01)
        acc = s["predicted_accuracy"]
        assert acc["ci95_low"] <= acc["mean"] <= acc["ci95_high"]
    assert "estimated" in b["labels"]["cost"] and "predicted" in b["labels"]["accuracy"]
    assert all("saving_sentence" in s for s in b["strategies"][1:])
    assert len(b["rows"]) == 4 and b["rows"][0]["status"] == "planned"


def test_jsonl_and_plain_strings_are_accepted(client):
    body = "\n".join([json.dumps({"prompt": "hello"}), json.dumps("What is 3*4?"), "", json.dumps({"prompt": " "})])
    r = client.post("/replay/estimate", content=body)
    assert r.status_code == 200
    assert r.json()["counts"] == {"uploaded": 3, "planned": 2, "blank_skipped": 1, "too_long_skipped": 0,
                                  "failed": 0, "max_chars": 8000}


def test_both_sample_files_are_labelled_synthetic_and_replay(client):
    for name, fmt in (("support_desk_synthetic.csv", "csv"), ("tutoring_app_synthetic.jsonl", "jsonl")):
        text = (SAMPLES / name).read_text(encoding="utf-8")
        assert text.count("synthetic example") == 40
        r = client.post(f"/replay/estimate?format={fmt}", content=text.encode("utf-8"))
        assert r.status_code == 200 and r.json()["counts"]["planned"] == 40
        assert r.json()["high_risk"]["count"] >= 1     # support desk 4, tutoring 1 (see PROGRESS: misses)


def test_size_limits(client):
    big = "prompt\n" + ("a" * 100 + "\n") * 10_000            # > 1 MB
    r = client.post("/replay/estimate", content=big)
    assert r.status_code == 413 and "1 MB" in r.json()["detail"]
    many = "prompt\n" + "".join(f"q{i}\n" for i in range(rp.MAX_REPLAY_PROMPTS + 1))
    r = client.post("/replay/estimate", content=many)
    assert r.status_code == 413 and "2,000" in r.json()["detail"]
    ok = "prompt\n" + "".join(f"q{i}\n" for i in range(rp.MAX_REPLAY_PROMPTS))
    assert client.post("/replay/estimate", content=ok).status_code == 200


def test_bad_files_get_clear_errors_without_echoing_prompt_text(client):
    cases = {"": "empty", "question\nhello\n": '"prompt"', '{"prompt": 1}\n': "line 1",
             f'{{"prompt": "{SECRET_PROMPT}"}}\n{{bad json {SECRET_PROMPT}\n': "line 2", "prompt\n\n \n": "no non-empty"}
    for body, expect in cases.items():
        r = client.post("/replay/estimate", content=body.encode("utf-8"))
        assert r.status_code == 400, body
        assert expect in r.json()["detail"] and SECRET_PROMPT not in r.text
    r = client.post("/replay/estimate", content=b"prompt\n\xff\xfe bad")
    assert r.status_code == 400 and "UTF-8" in r.json()["detail"]


def test_too_long_prompts_are_skipped_and_counted(client):
    r = client.post("/replay/estimate", content=csv_body(["hi", "x" * 9000]))
    assert r.json()["counts"]["too_long_skipped"] == 1 and r.json()["counts"]["planned"] == 1


def test_replay_never_calls_a_model_and_never_writes_prompts(tracer, tmp_path, caplog, monkeypatch):
    import neuroroute.adapters.factory as factory
    import neuroroute.adapters.mock as mock

    def boom(*a, **k):
        raise AssertionError("the replay must never call a model")
    monkeypatch.setattr(mock.MockAdapter, "complete", boom)
    monkeypatch.setattr(factory, "make_adapter", boom, raising=False)
    app = create_app(load_settings(env()), trace_logger=tracer)
    c = TestClient(app)
    watched = [tmp_path, ROOT / "data", ROOT / "results"]

    def snapshot():
        out = {}
        for d in watched:
            for p in d.rglob("*"):
                if p.is_file():
                    out[p] = p.stat().st_mtime_ns
        return out
    before = snapshot()
    caplog.set_level(logging.DEBUG)
    r = c.post("/replay/estimate", content=csv_body([SECRET_PROMPT, "Is it legal to fire someone on sick leave?"]))
    assert r.status_code == 200 and r.json()["model_calls_made"] == 0
    after = snapshot()
    assert after == before, "the replay wrote or changed a file"
    assert SECRET_PROMPT not in caplog.text
    assert app.state.ops.snapshot({}).get("requests", 0) == 0       # not counted as a routed request
    assert app.state.cache is None or len(getattr(app.state.cache, "_items", {}) or {}) == 0
    # and a failing prompt is counted, never logged
    monkeypatch.setattr(rp, "_plan_one", lambda *a, **k: (_ for _ in ()).throw(RuntimeError(SECRET_PROMPT)))
    r = c.post("/replay/estimate", content=csv_body([SECRET_PROMPT]))
    assert r.json()["counts"]["failed"] == 1 and SECRET_PROMPT not in caplog.text


def test_public_mode_allows_three_uploads_per_hour_per_client(tracer):
    s = load_settings(env(NEUROROUTE_PUBLIC_API="true", DEMO_ACCESS_CODE="c0de-123"))
    c = TestClient(create_app(s, trace_logger=tracer, limiter=DemoLimiter(100, 1000),
                              client_limiter=ClientLimiter(10, 100)))
    body = csv_body(["hi"])
    assert c.post("/replay/estimate", content="nope").status_code == 400      # a bad file does not count
    codes = [c.post("/replay/estimate", content=body).status_code for _ in range(4)]
    assert codes == [200, 200, 200, 429]
    r = c.post("/replay/estimate", content=body)
    assert r.json()["type"] == "client_busy" and "3 uploads per hour" in r.json()["detail"]
    assert r.json()["retry_after_s"] > 3000


def test_replay_limiter_window():
    t = [0.0]
    lim = rp.ReplayLimiter(3, 3600, clock=lambda: t[0])
    assert [lim.try_acquire("a") for _ in range(3)] == [None, None, None]
    assert lim.try_acquire("a") == pytest.approx(3600)
    assert lim.try_acquire("b") is None
    t[0] = 3600.0
    assert lim.try_acquire("a") is None


def test_unknown_preset_and_bad_params_are_refused(client):
    assert client.post("/replay/estimate?budget_preset=nope", content=csv_body(["hi"])).status_code == 400
    assert client.post("/replay/estimate?monthly_volume=0", content=csv_body(["hi"])).status_code == 422
    assert client.post("/replay/estimate?format=xml", content=csv_body(["hi"])).status_code == 422


def test_replay_uses_the_same_plan_as_the_live_preview(client):
    texts = ["hi there", "What is 18% of 2,450?", "Explain who is eligible for parental leave and how long it lasts.",
             "Compare TCP and UDP for a multiplayer game and recommend one."]
    rows = client.post("/replay/estimate", content=csv_body(texts)).json()["rows"]
    for text, row in zip(texts, rows):
        live = client.post("/plan/live", json={"text": text}).json()
        tiers = [n["type"] for n in live["plan"]["nodes"] if n["type"].startswith("llm_")
                 and n["condition"] not in ("if_retrieval_not_relevant", "if_tool_failed")]
        expect = max((t.removeprefix("llm_") for t in tiers), key=("small", "medium", "strong").index) if tiers \
            else "tool_only"
        assert row["tier"] == expect, text


# ---------------------------------------------------------------- the built-in example (GET /replay/example)

def test_example_is_twelve_synthetic_questions_planned_for_free(tracer, monkeypatch):
    import neuroroute.adapters.mock as mock

    def boom(*a, **k):
        raise AssertionError("the example must never call a model")
    monkeypatch.setattr(mock.MockAdapter, "complete", boom)
    c = TestClient(create_app(load_settings(env()), trace_logger=tracer))
    b = c.get("/replay/example").json()
    assert b["example"] is True and b["model_calls_made"] == 0
    assert "synthetic" in b["example_label"] and "at scale" in b["example_label"]
    assert "high-risk" in b["example_note"] and "MORE than always-strong" in b["example_note"]
    assert b["counts"]["planned"] == len(rp.EXAMPLE_PROMPTS) == 12
    assert [r["prompt"] for r in b["rows"]] == list(rp.EXAMPLE_PROMPTS)
    assert b["high_risk"]["count"] == 1                      # the stated mix: 1 of 12
    assert sum(1 for r in b["rows"] if r["tools"]) >= 6       # it shows retrieval, calculator and verifier
    assert {"retrieve", "calculator", "verify"} <= {t for r in b["rows"] for t in r["tools"]}


def test_example_is_planned_once_and_never_uses_upload_slots(tracer, monkeypatch):
    s = load_settings(env(NEUROROUTE_PUBLIC_API="true", DEMO_ACCESS_CODE="c0de-123"))
    c = TestClient(create_app(s, trace_logger=tracer, limiter=DemoLimiter(100, 1000),
                              client_limiter=ClientLimiter(10, 100)))
    calls = []
    real = rp.replay
    import neuroroute.api.main as main_mod
    monkeypatch.setattr(main_mod, "replay", lambda *a, **k: calls.append(1) or real(*a, **k))
    first = c.get("/replay/example").json()
    for _ in range(5):
        assert c.get("/replay/example").json() == first     # served from memory
    assert calls == [1]
    body = csv_body(["hi"])
    assert [c.post("/replay/estimate", content=body).status_code for _ in range(3)] == [200, 200, 200]


def test_example_matches_the_upload_path(client):
    ex = client.get("/replay/example").json()
    up = client.post("/replay/estimate", content="\n".join(json.dumps(p) for p in rp.EXAMPLE_PROMPTS)).json()
    assert [r["tier"] for r in ex["rows"]] == [r["tier"] for r in up["rows"]]
    assert ex["strategies"] == up["strategies"]
