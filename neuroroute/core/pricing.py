"""Reference prices (config/pricing.yaml) -> estimated cost and billed cost.

- reference cost = "estimated cost at reference prices" (what a paid plan would charge)
- billed cost    = 0 for providers marked free_tier: true (what you actually pay)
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


class ProviderBilling(_Strict):
    free_tier: bool = True


class PriceTable(_Strict):
    providers: dict[str, ProviderBilling]
    models: dict[str, ModelPrice]
    default: ModelPrice

    @classmethod
    def load(cls, path: Path = DEFAULT_PRICING_PATH) -> "PriceTable":
        with open(path, encoding="utf-8") as fh:
            return cls.model_validate(yaml.safe_load(fh))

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
