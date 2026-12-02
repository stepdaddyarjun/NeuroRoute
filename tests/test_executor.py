import pytest

from neuroroute.adapters.mock import MockAdapter
from neuroroute.analysis.analyzer import analyze
from neuroroute.core.schemas import (BudgetAllocation, ExecutionPlan, ModelRole, NodeStatus as S, NodeType as T)
from neuroroute.execution.executor import Executor, NodeOutput
from neuroroute.planning.budget import BudgetManager
from neuroroute.planning.planner import dry_run
from tests.conftest import FakeProbe

GREETING = "Hi there! How are you?"
HANDBOOK = "Explain who is eligible for Acme's parental leave and how long it lasts."
HIGH_RISK = "An employee on medical leave was fired. Does Acme's policy and the law allow this, and what should HR do?"
MATH = "If I buy 3 notebooks at 4.50 each and pay with 20, how much change do I get?"


class Recorder:
    """Adapter factory that records which roles were called, and can make them fail or raise."""

    def __init__(self, fail=(), raise_on=(), capture=False):
        self.roles, self.messages = [], []
        self.fail, self.raise_on, self.capture = set(fail), set(raise_on), capture

    def __call__(self, role, settings):
        self.roles.append(role)
        if role in self.raise_on:
            raise RuntimeError("boom while creating adapter")
        adapter = MockAdapter(role, settings.model_for(role), fail_with="upstream HTTP 500" if role in self.fail else None)
        if self.capture:
            original = adapter.complete

            def complete(messages, **kw):
                self.messages.append(messages)
                return original(messages, **kw)
            adapter.complete = complete
        return adapter


@pytest.fixture
def run(settings, prices):
    def _run(text, *, recorder=None, components=None, budget: BudgetAllocation | None = None, plan=None, image=None):
        recorder = recorder or Recorder()
        r = dry_run(text, image, settings=settings, prices=prices, probe=FakeProbe())
        plan = plan or r.plan
        bm = BudgetManager(budget or plan.budget, prices)
        res = Executor(settings, prices, recorder, components).run(plan, r.analysis, bm)
        return res, recorder, plan
    return _run


def status(res):
    return {r.node_id: r.status for r in res.node_results}


def test_greeting_runs_one_small_call(run):
    res, rec, _ = run(GREETING)
    assert status(res) == {"n1": S.executed}
    assert rec.roles == [ModelRole.small]
    assert res.answer.startswith("[MOCK]") and res.answer_node == "n1"
    r = res.node_results[0]
    assert r.input_tokens > 0 and r.output_tokens > 0 and r.model == "mock:openai/gpt-oss-20b"


def test_every_node_gets_a_result_in_topological_order(run):
    res, _, plan = run(MATH)
    assert [r.node_id for r in res.node_results] == plan.order()


def test_dependencies_and_conditions_math_plan(run):
    """calculator is a stub (P3) -> 'tool succeeded' branch skipped, 'tool failed' fallback runs."""
    res, rec, _ = run(MATH)
    assert status(res) == {"n1": S.executed, "n2": S.not_implemented, "n3": S.skipped, "n4": S.executed}
    assert "if_tool_succeeded is false" in res.node_results[2].reason
    assert rec.roles == [ModelRole.small, ModelRole.medium]      # n3 (small) never called
    assert res.answer_node == "n4"


def test_unselected_branch_is_skipped_when_retrieval_missing(run):
    res, rec, _ = run(HANDBOOK)
    assert status(res) == {"n1": S.not_implemented, "n2": S.skipped, "n3": S.executed}
    assert rec.roles == [ModelRole.strong]                       # medium branch never called


def test_relevant_retrieval_runs_main_branch_with_context(run):
    def fake_retrieve(node, analysis, outputs):
        return NodeOutput(status=S.executed, text="2 chunks",
                          data={"relevant": True, "context": "Parental leave: 16 weeks for all staff."})
    rec = Recorder(capture=True)
    res, _, _ = run(HANDBOOK, recorder=rec, components={T.retrieve: fake_retrieve})
    assert status(res) == {"n1": S.executed, "n2": S.executed, "n3": S.skipped}
    assert rec.roles == [ModelRole.medium]
    assert "16 weeks" in rec.messages[0][0]["content"]           # context reached the model


def test_failed_call_is_recorded_and_never_replaced(run):
    res, _, _ = run(GREETING, recorder=Recorder(fail={ModelRole.small}))
    r = res.node_results[0]
    assert r.status == S.failed and "upstream HTTP 500" in r.error
    assert res.answer is None and res.answer_node is None        # no invented text


def test_exception_in_node_is_caught(run):
    res, _, _ = run(GREETING, recorder=Recorder(raise_on={ModelRole.small}))
    assert res.node_results[0].status == S.failed and "RuntimeError" in res.node_results[0].error
    assert res.answer is None


def test_component_exception_is_caught(run):
    def broken(node, analysis, outputs):
        raise ValueError("index missing")
    res, rec, _ = run(HANDBOOK, components={T.retrieve: broken})
    assert status(res)["n1"] == S.failed and "index missing" in res.node_results[0].error
    assert status(res)["n3"] == S.executed                       # falls back to no-context branch


def test_verifier_skipped_when_answer_failed(run):
    res, _, _ = run(HIGH_RISK, recorder=Recorder(fail={ModelRole.strong}))
    assert status(res) == {"n1": S.not_implemented, "n2": S.failed, "n3": S.skipped}
    assert "no answer to verify" in res.node_results[2].reason


def test_verify_runs_verifier_model(run):
    """P4: verify is a real VERIFIER_LLM node. The mock verifier honestly says 'unsure' (it can't check facts)."""
    rec = Recorder(capture=True)
    res, _, _ = run(HIGH_RISK, recorder=rec)
    assert status(res) == {"n1": S.not_implemented, "n2": S.executed, "n3": S.executed}
    assert rec.roles == [ModelRole.strong, ModelRole.verifier]
    assert res.node_data["n3"]["verdict"] == "unsure" and res.node_data["n3"]["verified_node"] == "n2"
    verifier_prompt = rec.messages[1][-1]["content"]
    assert "QUESTION:" in verifier_prompt and "ANSWER:" in verifier_prompt and "EVIDENCE:" in verifier_prompt
    assert res.answer_node == "n2"                               # the verdict is never the answer


def chain_plan(n: int) -> ExecutionPlan:
    nodes = [{"id": f"n{i}", "type": "llm_small", "depends_on": [f"n{i-1}"] if i > 1 else [], "params": {}}
             for i in range(1, n + 1)]
    return ExecutionPlan.model_validate({
        "plan_id": "pl_chain", "request_id": "req_chain",
        "complexity": {"score": 0.1, "category": "trivial", "task_type": "factual_query"},
        "routing_decisions": [{"decision": "test", "choice": "chain", "reason": "test"}],
        "nodes": nodes, "answer_node": f"n{n}",
        "budget": {"preset": "test", "max_model_calls": 1, "max_escalations": 1, "max_total_tokens": 10000,
                   "max_cost_usd": 1.0, "latency_deadline_ms": 60000},
        "estimate": {"model_calls": n, "input_tokens": 1, "output_tokens": 1, "cost_usd": 0},
        "verification_required": False, "confidence_threshold": 0.6, "stopping_conditions": ["budget_exhausted"],
    })


def test_stops_when_budget_exhausted(run):
    plan = chain_plan(3)
    res, rec, _ = run(GREETING, plan=plan)
    assert status(res) == {"n1": S.executed, "n2": S.skipped, "n3": S.skipped}
    assert rec.roles == [ModelRole.small]                        # only ONE model call was made
    assert res.stopped_reason and "budget exhausted" in res.stopped_reason
    assert "needs 1 more calls, only 0 left" in res.node_results[1].reason
    assert res.node_results[2].reason.startswith("execution stopped")
    assert res.answer_node == "n1"                               # best answer so far, clearly from n1


def test_cost_budget_checked_before_call(run, settings):
    tiny = BudgetAllocation(preset="tiny", max_model_calls=5, max_escalations=1, max_total_tokens=10000,
                            max_cost_usd=0.00000001, latency_deadline_ms=60000)
    res, rec, _ = run(GREETING, budget=tiny)
    assert rec.roles == [] and res.node_results[0].status == S.skipped
    assert "budget exhausted" in res.node_results[0].reason


def test_image_never_reaches_a_text_model(run, settings):
    import base64, io
    from PIL import Image
    buf = io.BytesIO(); Image.new("RGB", (8, 8), "red").save(buf, "PNG")
    rec = Recorder(capture=True)
    res, _, plan = run("What colour is this?", image=base64.b64encode(buf.getvalue()).decode(), recorder=rec)
    assert [n.type for n in plan.nodes] == [T.vision]
    assert status(res) == {"n1": S.executed} and rec.roles == [ModelRole.vision]   # real vision node (P3)
    part = rec.messages[0][-1]["content"][1]
    assert part["type"] == "image_url" and part["image_url"]["url"].startswith("data:image/png;base64,")


def test_truncated_answer_is_flagged(run):
    from neuroroute.core.schemas import CallStatus, LLMCallResult

    class Truncating:
        mock, provider = True, "mock"

        def __init__(self, role, settings):
            self.role, self.model = role, "mock:truncating"

        def complete(self, messages, **kw):
            return LLMCallResult(role=self.role, provider="mock", model=self.model, status=CallStatus.ok,
                                 text="[MOCK] the answer stops mid", input_tokens=5, output_tokens=1024,
                                 finish_reason="length", truncated=True, mock=True)

    res, _, _ = run(GREETING, recorder=Truncating)
    r = res.node_results[0]
    assert r.status == S.executed and r.truncated is True and "TRUNCATED" in r.reason
    assert res.answer == "[MOCK] the answer stops mid"     # kept (it is real model output), but flagged
