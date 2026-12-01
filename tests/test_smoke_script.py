"""The smoke-test script runs end to end in mock mode (no network)."""
import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_test_models.py"


def load_script():
    spec = importlib.util.spec_from_file_location("smoke_test_models", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_smoke_script_mock_mode(capsys):
    mod = load_script()
    code = mod.main(["--try", "vision=gemini:gemini-2.5-flash"])
    out = capsys.readouterr().out
    assert code == 0 and "MOCK" in out and "5/5 roles OK" in out
    assert "skipped in MOCK mode" in out   # step 1 (model listing) needs the network


def test_model_family():
    mod = load_script()
    assert mod.model_family("llama-3.3-70b-versatile") == "llama"
    assert mod.model_family("openai/gpt-oss-120b") == "gpt-oss"
    assert mod.model_family("qwen/qwen3-32b") == "qwen"
