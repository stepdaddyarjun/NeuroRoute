"""scripts/demo_scenarios.py in mock mode: 7 rows, 6 different graphs, a real escalation, a clean budget stop."""
import importlib.util
import json
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "demo_scenarios.py"


def load():
    spec = importlib.util.spec_from_file_location("demo_scenarios", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_demo_scenarios_mock(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("NEUROROUTE_TRACE_DIR", str(tmp_path / "traces"))
    out = tmp_path / "rows.json"
    assert load().main(["--mock", "--json", str(out)]) == 0
    rows = {r["scenario"]: r for r in json.loads(out.read_text(encoding="utf-8"))}
    assert len(rows) == 7 and all(r["mock"] for r in rows.values())
    assert rows["greeting"]["escalated"] == "no" and rows["greeting"]["termination"] == "confidence_met"
    assert rows["handbook (2 docs)"]["escalated"] == "yes"                     # sub-question missed -> widened
    assert "retrieval_parts" in rows["handbook (2 docs)"]["escalation_detail"][0]
    assert rows["calculation"]["planned"].startswith("llm_small,calculator")
    assert rows["image"]["planned"] == "vision"
    assert rows["moderate"]["planned"] == "llm_medium"
    assert rows["high-risk"]["planned"] == "retrieve,llm_strong,verify"
    assert len({r["planned"] for r in rows.values()}) == 6                        # 6 different graphs
    stop = rows["handbook (1-call budget)"]
    assert stop["budget"] == "minimal" and stop["calls"] == 1
    assert stop["termination"] == "budget_exhausted" and stop["low_conf"] and stop["escalated"] == "refused"
    assert "retrieval_parts" in stop["escalation_detail"][0]                    # same no-LLM signal as above
    out = capsys.readouterr().out
    assert "heuristic confidence (not a calibrated probability)" in out
    assert "6 different planned graphs" in out
    assert list((tmp_path / "traces").glob("*.jsonl"))                         # traces went to the temp dir
