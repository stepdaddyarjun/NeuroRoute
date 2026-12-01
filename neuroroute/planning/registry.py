"""Component registry: the ONLY things a plan may run.

Each node type maps to a fixed component. Runner functions are attached in later phases
(P2 executor, P3 retrieval/calculator/vision, P4 verifier); nothing outside this table can execute.
"""
from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from neuroroute.core.schemas import ModelRole, NodeType


class ComponentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    node_type: NodeType
    description: str
    role: ModelRole | None          # which model role it calls (None = no model call)
    accepts_image: bool = False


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
}

TEXT_TIERS: list[NodeType] = [NodeType.llm_small, NodeType.llm_medium, NodeType.llm_strong]


def spec(node_type: NodeType) -> ComponentSpec:
    return REGISTRY[node_type]  # KeyError is impossible for a validated NodeType


def tier_up(node_type: NodeType) -> NodeType:
    """small -> medium -> strong (strong stays strong)."""
    i = TEXT_TIERS.index(node_type)
    return TEXT_TIERS[min(i + 1, len(TEXT_TIERS) - 1)]


def tier_down(node_type: NodeType) -> NodeType:
    i = TEXT_TIERS.index(node_type)
    return TEXT_TIERS[max(i - 1, 0)]


def max_tier(a: NodeType, b: NodeType) -> NodeType:
    return a if TEXT_TIERS.index(a) >= TEXT_TIERS.index(b) else b
