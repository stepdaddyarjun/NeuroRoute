"""Reference prices (config/pricing.yaml) -> estimated cost and billed cost.

- reference cost = "estimated cost at reference prices" (what a paid plan would charge)
- billed cost    = 0 for providers marked free_tier: true (what you actually pay)
- Session 2: speech-to-text models are priced per hour of audio (audio_models), with a minimum billed length:
  cost = billed_s / 3600 * per_hour, billed_s = max(audio length, min_billed_s).
"""
from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field

from neuroroute.core.config import DEFAULT_PRICING_PATH


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelPrice(_Strict):
    input_per_1m: float = Field(ge=0)
    output_per_1m: float = Field(ge=0)


class AudioPrice(_Strict):
    per_hour: float = Field(ge=0)
    min_billed_s: float = Field(default=0, ge=0)


DEFAULT_AUDIO_PRICE = AudioPrice(per_hour=0.04, min_billed_s=10)   # unknown audio model: reported as not known


class ProviderBilling(_Strict):
    free_tier: bool = True


def unverified_models(path: Path = DEFAULT_PRICING_PATH) -> list[str]:
    """Model ids whose price line in pricing.yaml is marked TODO-VERIFY (never checked on a pricing page)."""
    text = Path(path).read_text(encoding="utf-8")
    data = yaml.safe_load(text) or {}
    models = {**(data.get("models") or {}), **(data.get("audio_models") or {})}
    lines = [ln for ln in text.splitlines() if "TODO-VERIFY" in ln and not ln.lstrip().startswith("#")]
    return sorted(m for m in models if any(ln.lstrip().startswith(f"{m}:") for ln in lines))


class PriceTable(_Strict):
    providers: dict[str, ProviderBilling]
    models: dict[str, ModelPrice]
    default: ModelPrice
    audio_models: dict[str, AudioPrice] = Field(default_factory=dict)

    @classmethod
    def load(cls, path: Path = DEFAULT_PRICING_PATH) -> "PriceTable":
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))

    def snapshot(self, models: list[str], path: Path = DEFAULT_PRICING_PATH) -> dict:
        """The prices a run used, written into run.json, so its costs can be read (and re-checked) later."""
        todo = set(unverified_models(path))
        out = {}
        for m in sorted(set(models)):
            if self.is_audio(m):
                ap, known = self.audio_lookup(m)
                out[m] = {"per_hour": ap.per_hour, "min_billed_s": ap.min_billed_s, "listed": known,
                          "verified": known and m not in todo}
                continue
            price, known = self.lookup(m)
            out[m] = {"input_per_1m": price.input_per_1m, "output_per_1m": price.output_per_1m,
                      "listed": known, "verified": known and m not in todo}
        return out

    def lookup(self, model: str) -> tuple[ModelPrice, bool]:
        name = model.removeprefix("mock:")
        if name in self.models:
            return self.models[name], True
        return self.default, False

    def reference_cost(self, model: str, input_tokens: int, output_tokens: int) -> tuple[float, bool]:
        price, known = self.lookup(model)
        cost = (input_tokens * price.input_per_1m + output_tokens * price.output_per_1m) / 1_000_000
        return cost, known

    def billed_cost(self, provider: str, model: str, input_tokens: int, output_tokens: int) -> float:
        if provider == "mock":
            return 0.0
        billing = self.providers.get(provider, ProviderBilling(free_tier=False))
        if billing.free_tier:
            return 0.0
        return self.reference_cost(model, input_tokens, output_tokens)[0]

    # ------------------------------------------------------------ audio (Session 2)
    def is_audio(self, model: str) -> bool:
        return model.removeprefix("mock:") in self.audio_models

    def audio_lookup(self, model: str) -> tuple[AudioPrice, bool]:
        name = model.removeprefix("mock:")
        if name in self.audio_models:
            return self.audio_models[name], True
        return DEFAULT_AUDIO_PRICE, False

    def billed_seconds(self, model: str, duration_s: float) -> float:
        """What the provider charges for: at least min_billed_s per request."""
        return max(float(duration_s), self.audio_lookup(model)[0].min_billed_s)

    def audio_reference_cost(self, model: str, billed_s: float) -> tuple[float, bool]:
        price, known = self.audio_lookup(model)
        return billed_s / 3600 * price.per_hour, known

    def audio_billed_cost(self, provider: str, model: str, billed_s: float) -> float:
        if provider == "mock":
            return 0.0
        billing = self.providers.get(provider, ProviderBilling(free_tier=False))
        return 0.0 if billing.free_tier else self.audio_reference_cost(model, billed_s)[0]
