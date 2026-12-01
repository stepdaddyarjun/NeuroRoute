import logging

import pytest

from neuroroute.adapters.factory import create_adapter
from neuroroute.adapters.mock import MockAdapter
from neuroroute.core.config import UNSET_MODEL, ConfigError, load_settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.redact import REDACTED, RedactingFilter, redact, redact_obj, register_secret
from neuroroute.core.schemas import ModelRole
from tests.conftest import env

FAKE_GROQ = "gsk_" + "A1b2C3d4E5f6G7h8J9k0LmNoPqRsTu"


def test_mock_mode_needs_no_keys():
    s = load_settings(env())
    assert s.mock is True
    assert isinstance(create_adapter(ModelRole.small, s), MockAdapter)


def test_mock_is_never_default():
    s = load_settings({k: v for k, v in env().items() if k != "NEUROROUTE_MOCK"})
    assert s.mock is False


def test_real_mode_missing_key_names_env_var():
    s = load_settings(env(NEUROROUTE_MOCK="false"))
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        create_adapter(ModelRole.small, s)


def test_real_mode_unset_model_names_env_var():
    s = load_settings(env(NEUROROUTE_MOCK="false", GROQ_API_KEY=FAKE_GROQ, VISION_LLM_MODEL=UNSET_MODEL))
    with pytest.raises(ConfigError, match="VISION_LLM_MODEL"):
        create_adapter(ModelRole.vision, s)
    assert create_adapter(ModelRole.small, s).mock is False  # other roles still fine


def test_switch_role_to_gemini_needs_gemini_key():
    s = load_settings(env(NEUROROUTE_MOCK="false", GROQ_API_KEY=FAKE_GROQ,
                          VISION_LLM_PROVIDER="gemini", VISION_LLM_MODEL="gemini-2.5-flash"))
    with pytest.raises(ConfigError, match="GEMINI_API_KEY"):
        create_adapter(ModelRole.vision, s)


def test_openai_compatible_needs_base_url():
    s = load_settings(env(NEUROROUTE_MOCK="false", SMALL_LLM_PROVIDER="openai_compatible",
                          OPENAI_COMPATIBLE_API_KEY="sk-" + "x" * 30))
    with pytest.raises(ConfigError, match="OPENAI_COMPATIBLE_BASE_URL"):
        create_adapter(ModelRole.small, s)


def test_unknown_provider_and_bad_preset():
    s = load_settings(env(NEUROROUTE_MOCK="false", SMALL_LLM_PROVIDER="nope"))
    assert "not a known provider" in s.role_problems(ModelRole.small)[0]
    with pytest.raises(ConfigError, match="NEUROROUTE_BUDGET_PRESET"):
        load_settings(env(NEUROROUTE_BUDGET_PRESET="huge"))


def test_key_never_in_settings_repr_or_dump():
    s = load_settings(env(GROQ_API_KEY=FAKE_GROQ))
    assert FAKE_GROQ not in repr(s)
    assert FAKE_GROQ not in s.model_dump_json()


def test_redact_patterns_and_known_values():
    register_secret("custom-secret-value-123")
    text = f"key={FAKE_GROQ} and Bearer abcdefghijklmnopqrstuvwxyz and custom-secret-value-123 AIza{'x' * 30}"
    out = redact(text)
    assert FAKE_GROQ not in out and "abcdefghijklmnopqrstuvwxyz" not in out
    assert "custom-secret-value-123" not in out and "AIza" not in out
    assert out.count(REDACTED) >= 4
    nested = redact_obj({"a": [f"x {FAKE_GROQ}"], "b": {"api_key": "plainsecretvalue99"}})
    assert FAKE_GROQ not in str(nested) and "plainsecretvalue99" not in str(nested)


def test_token_counts_are_not_redacted():
    data = {"input_tokens": 12, "output_tokens": 3, "max_total_tokens": 1000, "remaining_tokens": 5,
            "access_token": "abcdefgh12345678", "token": "zzzzzzzz9999", "client_secret": "s3cr3tvalue"}
    out = redact_obj(data)
    assert out["input_tokens"] == 12 and out["output_tokens"] == 3
    assert out["max_total_tokens"] == 1000 and out["remaining_tokens"] == 5
    assert out["access_token"] == REDACTED and out["token"] == REDACTED and out["client_secret"] == REDACTED


def test_log_filter_redacts(caplog):
    logger = logging.getLogger("neuroroute.test")
    caplog.handler.addFilter(RedactingFilter())
    with caplog.at_level(logging.INFO, logger="neuroroute.test"):
        logger.info("calling with %s", FAKE_GROQ)
    assert FAKE_GROQ not in caplog.text
    assert REDACTED in caplog.text


def test_pricing_reference_vs_billed(prices: PriceTable):
    cost, known = prices.reference_cost("openai/gpt-oss-120b", 1_000_000, 0)
    assert known and cost == pytest.approx(prices.models["openai/gpt-oss-120b"].input_per_1m)
    assert prices.billed_cost("groq", "openai/gpt-oss-120b", 1000, 1000) == 0.0   # free tier
    assert prices.billed_cost("mock", "mock:openai/gpt-oss-120b", 1000, 1000) == 0.0
    assert prices.billed_cost("openai_compatible", "openai/gpt-oss-120b", 1000, 1000) > 0
    _, known = prices.reference_cost("some-unknown-model", 10, 10)
    assert known is False
