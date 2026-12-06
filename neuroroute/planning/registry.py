"""Component registry: the ONLY things a plan may run.

For each node type: what it is, which model role it uses (if any), and its estimated cost per call
(token estimates from settings.yaml x reference prices from pricing.yaml).
Runner functions are attached in later phases (P2 executor, P3 retrieval/calculator/vision,
P4 verifier); nothing outside this table can execute.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from neuroroute.core.config import Settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import LLMTask, ModelRole, NodeType


class ComponentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    node_type: NodeType
    description: str
    role: ModelRole | None          # which model role it calls (None = no model call, $0)
    accepts_image: bool = False


class CallEstimate(BaseModel):
    model_config = ConfigDict(extra="forbid")
    node_type: NodeType
    model: str | None
    input_tokens: int
    output_tokens: int
    cost_usd: float                 # at reference prices
    price_known: bool


REGISTRY: dict[NodeType, ComponentSpec] = {
    NodeType.retrieve: ComponentSpec(node_type=NodeType.retrieve, role=None,
                                     description="BM25 search over local documents + relevance gate"),
    NodeType.calculator: ComponentSpec(node_type=NodeType.calculator, role=None,
                                       description="safe arithmetic evaluator (ast whitelist)"),
    NodeType.vision: ComponentSpec(node_type=NodeType.vision, role=ModelRole.vision, accepts_image=True,
                                   description="vision-language model (the only node that sees images)"),
    NodeType.llm_small: ComponentSpec(node_type=NodeType.llm_small, role=ModelRole.small,
                                      description="small, fast text model"),
    NodeType.llm_medium: ComponentSpec(node_type=NodeType.llm_medium, role=ModelRole.medium,
                                       description="medium text model (moderate requests, RAG)"),
    NodeType.llm_strong: ComponentSpec(node_type=NodeType.llm_strong, role=ModelRole.strong,
                                       description="strong general text model"),
    NodeType.verify: ComponentSpec(node_type=NodeType.verify, role=ModelRole.verifier,
                                   description="independent verifier from a different model family"),
    NodeType.transcribe: ComponentSpec(node_type=NodeType.transcribe, role=ModelRole.audio,
                                       description="speech-to-text (the only node that hears audio); runs first"),
}

TEXT_TIERS: list[NodeType] = [NodeType.llm_small, NodeType.llm_medium, NodeType.llm_strong]


def spec(node_type: NodeType) -> ComponentSpec:
    return REGISTRY[node_type]  # KeyError is impossible for a validated NodeType


def estimate_call(node_type: NodeType, settings: Settings, prices: PriceTable, *,
                  task: LLMTask | str | None = None, context_tokens: int = 0,
                  billed_s: float | None = None) -> CallEstimate:
    """Estimated tokens and reference cost of ONE call of this component."""
    role = spec(node_type).role
    if role is None:
        return CallEstimate(node_type=node_type, model=None, input_tokens=0, output_tokens=0,
                            cost_usd=0.0, price_known=True)
    if node_type == NodeType.transcribe:      # priced per second of audio, not per token
        model = settings.model_for(role)
        cost, known = prices.audio_reference_cost(model, billed_s or settings.app.audio.max_seconds)
        return CallEstimate(node_type=node_type, model=model, input_tokens=0, output_tokens=0,
                            cost_usd=round(cost, 8), price_known=known)
    key = "extract_expression" if task == LLMTask.extract_expression else node_type.value
    est = settings.app.planner.token_estimates[key]
    model = settings.model_for(role)
    tin = est.input + context_tokens
    cost, known = prices.reference_cost(model, tin, est.output)
    return CallEstimate(node_type=node_type, model=model, input_tokens=tin, output_tokens=est.output,
                        cost_usd=round(cost, 8), price_known=known)


def cost_table(settings: Settings, prices: PriceTable) -> list[CallEstimate]:
    return [estimate_call(nt, settings, prices) for nt in REGISTRY if nt != NodeType.transcribe]


def tier_up(node_type: NodeType) -> NodeType:
    """small -> medium -> strong (strong stays strong)."""
    i = TEXT_TIERS.index(node_type)
    return TEXT_TIERS[min(i + 1, len(TEXT_TIERS) - 1)]


def tier_down(node_type: NodeType) -> NodeType:
    i = TEXT_TIERS.index(node_type)
    return TEXT_TIERS[max(i - 1, 0)]


def max_tier(a: NodeType, b: NodeType) -> NodeType:
    return a if TEXT_TIERS.index(a) >= TEXT_TIERS.index(b) else b
