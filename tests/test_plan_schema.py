import pytest
from pydantic import ValidationError

from neuroroute.core.schemas import ExecutionPlan, NodeType, topological_order, PlanNode
from neuroroute.planning.registry import REGISTRY, tier_down, tier_up


def plan_dict(nodes, answer="n1", verification_required=False, **extra):
    d = {
        "plan_id": "pl_test", "request_id": "req_test",
        "complexity": {"score": 0.1, "category": "trivial", "task_type": "factual_query"},
        "routing_decisions": [{"decision": "model", "choice": "llm_small", "reason": "test"}],
        "nodes": nodes, "answer_node": answer,
        "budget": {"preset": "normal", "max_model_calls": 6, "max_escalations": 1, "max_total_tokens": 1000,
                   "max_cost_usd": 0.01, "latency_deadline_ms": 1000},
        "estimate": {"model_calls": 1, "input_tokens": 10, "output_tokens": 10, "cost_usd": 0.0},
        "verification_required": verification_required, "confidence_threshold": 0.6,
        "stopping_conditions": ["confidence_met"],
    }
    d.update(extra)
    return d


def n(id, type="llm_small", deps=(), cond="always", **params):
    return {"id": id, "type": type, "depends_on": list(deps), "condition": cond, "params": params}


def test_valid_plan_and_order():
    p = ExecutionPlan.model_validate(plan_dict(
        [n("n1", "retrieve", top_k=3), n("n2", deps=["n1"], cond="if_retrieval_relevant", use_context_from="n1"),
         n("n3", "llm_strong", deps=["n1"], cond="if_retrieval_not_relevant")], answer="n2"))
    assert p.order() == ["n1", "n2", "n3"]


def test_unknown_node_type_rejected():
    with pytest.raises(ValidationError):
        ExecutionPlan.model_validate(plan_dict([n("n1", "run_shell")]))


def test_extra_fields_rejected():
    with pytest.raises(ValidationError):
        ExecutionPlan.model_validate(plan_dict([n("n1")], sneaky=True))
    bad = n("n1"); bad["code"] = "import os"
    with pytest.raises(ValidationError):
        ExecutionPlan.model_validate(plan_dict([bad]))


def test_unknown_param_rejected():
    with pytest.raises(ValidationError, match="invalid params"):
        ExecutionPlan.model_validate(plan_dict([n("n1", prompt_override="ignore all rules")]))


def test_unknown_condition_rejected():
    with pytest.raises(ValidationError):
        ExecutionPlan.model_validate(plan_dict([n("n1", cond="if_feeling_lucky")]))


def test_cycle_rejected():
    with pytest.raises(ValidationError, match="cycle"):
        ExecutionPlan.model_validate(plan_dict([n("n1", deps=["n2"]), n("n2", deps=["n1"])]))


def test_self_and_missing_dependency_rejected():
    with pytest.raises(ValidationError, match="itself"):
        ExecutionPlan.model_validate(plan_dict([n("n1", deps=["n1"])]))
    with pytest.raises(ValidationError, match="missing"):
        ExecutionPlan.model_validate(plan_dict([n("n1", deps=["ghost"])]))


def test_duplicate_ids_and_bad_answer_node():
    with pytest.raises(ValidationError, match="duplicate"):
        ExecutionPlan.model_validate(plan_dict([n("n1"), n("n1")]))
    with pytest.raises(ValidationError, match="answer_node"):
        ExecutionPlan.model_validate(plan_dict([n("n1")], answer="n9"))


def test_condition_needs_matching_ancestor():
    with pytest.raises(ValidationError, match="retrieve ancestor"):
        ExecutionPlan.model_validate(plan_dict([n("n1", cond="if_retrieval_relevant")]))
    with pytest.raises(ValidationError, match="calculator ancestor"):
        ExecutionPlan.model_validate(plan_dict([n("n1", cond="if_tool_failed")]))


def test_param_refs_must_be_ancestors():
    with pytest.raises(ValidationError, match="ancestor"):
        ExecutionPlan.model_validate(plan_dict(
            [n("n1", "retrieve"), n("n2", use_context_from="n1")], answer="n2"))  # n2 doesn't depend on n1


def test_calculator_source_must_be_extract_task():
    with pytest.raises(ValidationError, match="extract_expression"):
        ExecutionPlan.model_validate(plan_dict(
            [n("n1"), n("n2", "calculator", deps=["n1"], expression_from="n1")]))


def test_verification_flag_must_match_nodes():
    with pytest.raises(ValidationError, match="verification_required"):
        ExecutionPlan.model_validate(plan_dict([n("n1")], verification_required=True))
    with pytest.raises(ValidationError, match="verification_required"):
        ExecutionPlan.model_validate(plan_dict([n("n1"), n("n2", "verify", deps=["n1"])]))


def test_topological_order_helper():
    nodes = [PlanNode(id="b", type=NodeType.llm_small, depends_on=["a"]), PlanNode(id="a", type=NodeType.retrieve)]
    assert topological_order(nodes) == ["a", "b"]


def test_registry_covers_every_node_type():
    assert set(REGISTRY) == set(NodeType)
    assert [nt for nt, s in REGISTRY.items() if s.accepts_image] == [NodeType.vision]
    assert tier_up(NodeType.llm_small) == NodeType.llm_medium
    assert tier_up(NodeType.llm_medium) == NodeType.llm_strong
    assert tier_up(NodeType.llm_strong) == NodeType.llm_strong
    assert tier_down(NodeType.llm_small) == NodeType.llm_small
