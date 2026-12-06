"""Bug fix after P12: a reasoning model (STRONG_LLM = gpt-oss-120b at effort high) can spend its whole max_tokens on
hidden reasoning and return an EMPTY answer (finish_reason "length"). Real case: trace 61c50be267.

1. The adapter retries ONCE at the next lower effort (high -> medium -> low) and records both requests.
2. Every failure is shown in plain English (dashboard/viewmodel.py ERROR_TEXT), with the raw error underneath.

All offline: fake OpenAI clients, mock settings, no network.
"""
from __future__ import annotations

import copy
from types import SimpleNamespace

import pytest

from neuroroute.adapters.base import build_messages
from neuroroute.adapters.openai_compat import OpenAICompatAdapter
from neuroroute.adapters.throttle import Throttle
from neuroroute.core.config import AdapterSettings, load_settings
from neuroroute.core.schemas import (EMPTY_ANSWER_ERROR, RETRIED_EMPTY_AFTER_REASONING, CallStatus, Mode, ModelRole,
                                     NodeStatus, RouteRequest)
from tests.conftest import env

FAKE_KEY = "gsk_" + "Q" * 32


# ---------------------------------------------------------------- fakes

def resp(text: str, finish: str, pout: int, reasoning: int | None = None, pin: int = 50):
    details = SimpleNamespace(reasoning_tokens=reasoning) if reasoning is not None else None
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=pin, completion_tokens=pout, completion_tokens_details=details))


def empty_after_reasoning(max_tokens: int = 4096):
    """What gpt-oss returns when every output token went to hidden reasoning."""
    return resp("", "length", max_tokens, reasoning=max_tokens)


class HTTPError(Exception):
    def __init__(self, status: int, msg: str = "error"):
        super().__init__(msg)
        self.status_code = status
        self.response = SimpleNamespace(headers={})


class ScriptedClient:
    """outcome(kwargs) -> response, or an exception to raise."""

    def __init__(self, outcome):
        self.outcome, self.calls = outcome, []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcome(kwargs) if callable(self.outcome) else self.outcome.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def adapter(outcomes, effort: str | None = "high", role=ModelRole.strong):
    client = ScriptedClient(list(outcomes))
    a = OpenAICompatAdapter(role=role, provider="groq", model="openai/gpt-oss-120b", base_url="http://unused",
                            api_key=FAKE_KEY, settings=AdapterSettings(), throttle=Throttle(6000, sleep=lambda s: None),
                            client=client, reasoning_effort=effort, sleep=lambda s: None)
    return a, client


# ---------------------------------------------------------------- 1. the adapter retry

def test_empty_then_retry_at_lower_effort_succeeds():
    a, client = adapter([empty_after_reasoning(), resp("Paris.", "stop", 120, reasoning=100)])
    r = a.complete(build_messages("capital?"))
    assert [c.get("reasoning_effort") for c in client.calls] == ["high", "medium"]
    assert r.status == CallStatus.ok and r.text == "Paris." and r.reasoning_effort == "medium"
    assert r.retried_reason == RETRIED_EMPTY_AFTER_REASONING == "empty_after_reasoning"
    first, second = r.effort_attempts
    assert (first.reasoning_effort, first.empty, first.finish_reason, first.output_tokens) == ("high", True, "length", 4096)
    assert (second.reasoning_effort, second.empty, second.output_tokens) == ("medium", False, 120)
    # both requests used tokens and both are counted (nothing hidden)
    assert r.input_tokens == 100 and r.output_tokens == 4096 + 120 and r.reasoning_tokens == 4096 + 100
    assert r.truncated is False and r.finish_reason == "stop"


def test_empty_then_retry_also_empty_fails_clearly():
    a, client = adapter([empty_after_reasoning(), empty_after_reasoning()])
    r = a.complete(build_messages("hmm?"))
    assert len(client.calls) == 2                              # ONE retry only, never a loop
    assert r.text == "" and r.retried_reason == "empty_after_reasoning"   # no invented answer
    assert [x.empty for x in r.effort_attempts] == [True, True]
    assert r.output_tokens == 2 * 4096


@pytest.mark.parametrize("effort,expected", [("high", "medium"), ("medium", "low")])
def test_retry_goes_exactly_one_step_lower(effort, expected):
    a, client = adapter([empty_after_reasoning(), resp("ok", "stop", 5)], effort=effort)
    a.complete(build_messages("x"))
    assert client.calls[1]["reasoning_effort"] == expected


@pytest.mark.parametrize("effort", ["low", None, "none"])
def test_no_retry_when_there_is_no_lower_effort(effort):
    a, client = adapter([empty_after_reasoning()], effort=effort)
    r = a.complete(build_messages("x"))
    assert len(client.calls) == 1 and r.retried_reason is None and r.effort_attempts == []


def test_no_retry_for_a_real_answer_cut_off_or_an_empty_stop():
    a, client = adapter([resp("a long answer that stops mid", "length", 4096)])
    assert a.complete(build_messages("x")).retried_reason is None and len(client.calls) == 1
    a, client = adapter([resp("", "stop", 3)])                 # empty but NOT out of tokens: no retry
    assert a.complete(build_messages("x")).retried_reason is None and len(client.calls) == 1


def test_retry_that_hits_a_rate_limit_keeps_the_first_requests_tokens():
    a, client = adapter([empty_after_reasoning(), HTTPError(429, "rate limit reached"), HTTPError(429),
                         HTTPError(429)])
    r = a.complete(build_messages("x"))
    assert r.status == CallStatus.error and r.text is None and "HTTP 429" in r.error
    assert r.output_tokens == 4096 and r.effort_attempts[1].status == CallStatus.error


# ---------------------------------------------------------------- 1b. through the router: trace, cost, budget

def scripted_factory(outcome_for_role):
    """Adapter factory: a REAL OpenAICompatAdapter per role, on a scripted fake client (the configured ladder:
    small/medium at effort low, strong at high)."""
    def factory(role, settings):
        rc = settings.roles[role]
        return OpenAICompatAdapter(role=role, provider="groq", model=rc.model, base_url="http://unused",
                                   api_key=FAKE_KEY, settings=settings.app.adapter,
                                   throttle=Throttle(6000, sleep=lambda s: None),
                                   client=ScriptedClient(lambda kw: outcome_for_role(role, kw)),
                                   reasoning_effort=rc.reasoning_effort, sleep=lambda s: None)
    return factory


def strong_empty_at_high(role, kw):
    """Strong: empty at high, answers at medium. Others answer. The verifier answers in JSON."""
    if role == ModelRole.verifier:
        return resp('{"verdict": "supported", "issues": []}', "stop", 20)
    if role == ModelRole.strong and kw.get("reasoning_effort") == "high":
        return empty_after_reasoning()
    return resp("Paris is the capital of France.", "stop", 60, reasoning=40)


def always_empty(role, kw):
    return empty_after_reasoning(kw["max_tokens"])


def _router(tmp_path, factory):
    from neuroroute.execution.graph import NeuroRouter
    from neuroroute.observability.tracing import TraceLogger
    return NeuroRouter(load_settings(env()), trace_logger=TraceLogger(tmp_path / "t"), adapter_factory=factory)


def test_baseline_trace_records_both_attempts_with_tokens_effort_and_cost(tmp_path):
    router = _router(tmp_path, scripted_factory(strong_empty_at_high))
    t = router.baseline(RouteRequest(text="What is the capital of France?"), Mode.baseline_strong)
    (node,) = [r for r in t.node_results if r.type.value == "llm_strong"]
    assert node.status == NodeStatus.executed and t.final_answer == "Paris is the capital of France."
    assert node.retried_reason == "empty_after_reasoning" and node.reasoning_effort == "medium"
    a, b = node.effort_attempts
    assert (a.reasoning_effort, a.empty, b.reasoning_effort, b.empty) == ("high", True, "medium", False)
    assert a.cost_usd > 0 and b.cost_usd > 0 and node.cost_usd == pytest.approx(a.cost_usd + b.cost_usd, abs=1e-8)
    assert "retried at lower reasoning effort" in node.reason and "retry at medium answered" in node.reason
    assert t.budget.model_calls_used == 2                       # two real requests
    assert t.output_tokens == 4096 + 60


def test_adaptive_route_uses_the_same_retry(tmp_path):
    router = _router(tmp_path, scripted_factory(strong_empty_at_high))
    # a high-risk request starts on the strong tier
    t = router.route(RouteRequest(text="I have chest pain and my left arm is numb. What dose of aspirin should "
                                       "I take and should I go to hospital?"))
    strong = [r for r in t.node_results if r.type.value == "llm_strong" and r.status == NodeStatus.executed]
    assert strong and strong[0].retried_reason == "empty_after_reasoning" and len(strong[0].effort_attempts) == 2


def test_both_attempts_empty_is_a_clear_failure_never_an_invented_answer(tmp_path):
    router = _router(tmp_path, scripted_factory(always_empty))
    t = router.baseline(RouteRequest(text="hmm?"), Mode.baseline_strong)
    (node,) = [r for r in t.node_results if r.type.value == "llm_strong"]
    assert node.status == NodeStatus.failed and node.error == EMPTY_ANSWER_ERROR
    assert "retry at medium was empty too" in node.reason
    assert t.final_answer is None and t.termination_reason.value == "unrecoverable_error"


# ---------------------------------------------------------------- 2. plain-English messages

from dashboard import viewmodel as vm   # noqa: E402
from dashboard.components.ui import failure_html  # noqa: E402
from html import unescape  # noqa: E402

RAW = {
    "empty_after_reasoning": "model returned an empty answer",
    "rate_limited": "HTTP 429: Rate limit reached for model openai/gpt-oss-120b",
    "timeout": "APITimeoutError: Request timed out.",
    "budget_exhausted": "no answer produced - a0 llm_strong: skipped: budget exhausted",
    "missing_key": "Missing GROQ_API_KEY (needed because STRONG_LLM_PROVIDER=groq)",
    "provider_down": "APIConnectionError: Connection error.",
    "api_unreachable": "No API is answering at http://127.0.0.1:8000.",
    "unknown": "ValueError: something odd",
}


@pytest.mark.parametrize("kind", list(RAW))
def test_each_error_kind_has_a_plain_message(kind):
    assert vm.classify_error(RAW[kind]) == kind
    fv = vm.error_view(kind, RAW[kind])
    assert fv["title"] and fv["explain"] and fv["try"] and fv["raw"] == RAW[kind]
    page = unescape(failure_html(fv))
    assert fv["title"] in page and fv["explain"] in page and "Technical details" in page
    assert "None" not in page and "nan" not in page.replace("explanation", "")


def test_rate_limit_message_says_wait_about_30_seconds():
    fv = vm.error_view("rate_limited")
    assert fv["title"] == "The free AI service is busy right now." and fv["try"] == "Try again in about 30 seconds."
    assert vm.error_view("rate_limited", retry_after=12)["try"] == "Try again in about 12 seconds."


def test_dashboard_to_api_errors_are_mapped():
    assert vm.api_error_view({"kind": "offline", "message": "No API is answering at x"})["kind"] == "api_unreachable"
    assert vm.api_error_view({"kind": "timeout", "message": "The API did not answer within 150 s"})["kind"] == "timeout"
    assert vm.api_error_view({"kind": "http", "message": "HTTP 503: Missing GROQ_API_KEY (...)"})["kind"] == "missing_key"
    assert vm.api_error_view(None) is None


def test_empty_message_only_claims_a_retry_when_there_was_one():
    retried = {"status": "failed", "error": EMPTY_ANSWER_ERROR, "retried_reason": "empty_after_reasoning"}
    plain = {"status": "failed", "error": EMPTY_ANSWER_ERROR}
    assert "We retried with less thinking" in vm.node_failure(retried)["explain"]
    assert "retried" not in vm.node_failure(plain)["explain"]


def test_budget_termination_without_a_failed_call():
    r = {"abstained": True, "final_answer": "NeuroRoute could not...", "termination_reason": "budget_exhausted",
         "node_results": [], "error": "no answer produced"}
    assert vm.failure_view(r)["kind"] == "budget_exhausted"


# ---------------------------------------------------------------- 3. every view, from real (offline) responses

@pytest.fixture(scope="module")
def failed_responses(tmp_path_factory):
    """/route and /baseline responses built by the real router + API shape: the strong model is empty twice
    (adaptive answers fail everywhere; the baseline fails); plus one route that SUCCEEDED after the retry."""
    from neuroroute.api.main import route_response
    tmp = tmp_path_factory.mktemp("fail")
    empty = _router(tmp, scripted_factory(always_empty))
    ok_after_retry = _router(tmp, scripted_factory(strong_empty_at_high))
    q = "I have chest pain and my left arm is numb. What dose of aspirin should I take?"
    return {"route_failed": route_response(empty.route(RouteRequest(text=q))) | {"input_text": q},
            "baseline_failed": route_response(empty.baseline(RouteRequest(text=q), Mode.baseline_strong)),
            "route_retried": route_response(ok_after_retry.route(RouteRequest(text=q))) | {"input_text": q},
            "baseline_429": _rate_limited_baseline(tmp, q)}


def _rate_limited_baseline(tmp, q):
    from neuroroute.api.main import route_response

    def limited(role, kw):
        return HTTPError(429, "Rate limit reached for model openai/gpt-oss-120b")
    return route_response(_router(tmp, scripted_factory(limited)).baseline(RouteRequest(text=q), Mode.baseline_strong))


BANNED = ("No answer.", "Answered by -", "Answered by –", ">None<", " None ", "nan")


def test_failed_route_in_every_viewmodel_place(failed_responses):
    res = vm.normalize(copy.deepcopy(failed_responses["route_failed"]))
    fv = vm.failure_view(res)
    assert fv["kind"] == "empty_after_reasoning"
    assert vm.answer_headline(res) == {"lead": "Not answered: ", "emph": fv["title"], "tail": ""}
    av = vm.answer_view(res)
    assert av["failure"] == fv and av["warning"] is None
    layout = vm.layout_graph(res)
    failed_nodes = [n for n in layout["nodes"] if n["status"] == "failed"]
    assert failed_nodes and all(n["sub"].startswith("✗ ") for n in failed_nodes)
    assert next(n for n in layout["nodes"] if n["key"] == "s:output")["sub"].startswith("not answered · ")
    lines = [s["line"]["text"] for s in vm.build_replay(res, layout)["steps"]]
    assert any(fv["title"] in ln for ln in lines if ln.startswith("not answered"))
    assert any("failed · The AI model ran out of space while thinking." in ln for ln in lines)
    texts = [m.get("text") for m in vm.metric_strip(res) if m["value"] is None]
    assert "none" in texts
    for text in lines + [str(vm.metric_strip(res)), str(vm.node_rows(res))]:
        for bad in BANNED:
            assert bad not in text, (bad, text)


def test_failed_baseline_and_compare_headline(failed_responses):
    a = vm.normalize(copy.deepcopy(failed_responses["route_retried"]))
    b = vm.normalize(copy.deepcopy(failed_responses["baseline_failed"]))
    assert vm.failure_view(a) is None and vm.failure_view(b)["kind"] == "empty_after_reasoning"
    h = vm.compare_headline(a, b)
    assert h["emph"] == "the fixed pipeline did not" and "ran out of space while thinking" in h["tail"]
    r429 = vm.normalize(copy.deepcopy(failed_responses["baseline_429"]))
    assert vm.failure_view(r429)["title"] == "The free AI service is busy right now."


def test_retried_answer_gets_the_tag(failed_responses):
    res = vm.normalize(copy.deepcopy(failed_responses["route_retried"]))
    av = vm.answer_view(res)
    assert av["failure"] is None and av["retried"] is True
    assert any("Retried with less thinking" in r["note"] for r in vm.node_rows(res))
    assert "Retried with less thinking" in [t["text"] for t in av["tags"]]
    lines = [s["line"]["text"] for s in vm.build_replay(res, vm.layout_graph(res))["steps"]]
    assert any("ran out of space while thinking → retried at medium → answered" in ln for ln in lines)


def test_trace_rows_mark_failures(failed_responses, tmp_path):
    res = failed_responses["route_failed"]
    trace_like = {"request_id": res["request_id"], "initial_plan": res["plan"], "mode": "adaptive",
                  "node_results": res["node_results"], "abstained": True, "final_answer": res["final_answer"],
                  "termination_reason": res["termination_reason"], "error": res["error"], "input_text": "q"}
    (row,) = vm.trace_rows([trace_like])
    assert row["failure"] == "The AI model ran out of space while thinking."


def test_benchmark_rows_in_plain_words():
    assert vm.row_failure({"status": "rate_limited", "status_detail": "a0 llm_strong: HTTP 429"})["short"] == "service busy"
    assert vm.row_failure({"status": "ok", "answer": "", "termination": "budget_exhausted"})["kind"] == "budget_exhausted"
    assert vm.row_failure({"status": "ok", "answer": "42"}) is None
    assert vm.fmt_ms(None) == vm.fmt_usd(None) == vm.fmt_int(None) == vm.pct(None) == "not recorded"


# ---------------------------------------------------------------- 4. the dashboard itself (AppTest)

def test_dashboard_shows_plain_failures_and_try_again(monkeypatch, failed_responses):
    from tests.dashboard_fixtures import mock_responses
    from tests.test_dashboard_app import FakeClient, _app, _html
    data = copy.deepcopy(mock_responses())
    for k in data["routes"]:
        data["routes"][k] = copy.deepcopy(failed_responses["route_failed"]) | {"input_text":
                                                                                 data["routes"][k]["input_text"]}
    data["baseline"] = copy.deepcopy(failed_responses["baseline_429"])
    fake = FakeClient(data)
    at = _app(monkeypatch, fake).run()
    at.button(key="chip_2").click().run()
    at.button(key="go_compare").click().run()
    assert not at.exception
    page = _html(at)
    assert "Not answered: <em>The AI model ran out of space while thinking.</em>" in page
    assert "The free AI service is busy right now." in page and "Try again in about 30 seconds." in page
    assert "Technical details" in page and "HTTP 429" in page
    keys = {b.key for b in at.button}
    assert {"retry_answer", "retry_cmp_us", "retry_cmp_them"} <= keys
    assert "No answer." not in page and "Answered by <em>-</em>" not in page
    at.button(key="retry_answer").click().run()                 # Try again re-sends the same request
    assert len(fake.route_calls) == 2 and fake.route_calls[0] == fake.route_calls[1]


def test_dashboard_shows_the_retried_tag(monkeypatch, failed_responses):
    from tests.dashboard_fixtures import mock_responses
    from tests.test_dashboard_app import FakeClient, _app, _html
    data = copy.deepcopy(mock_responses())
    for k in data["routes"]:
        data["routes"][k] = copy.deepcopy(failed_responses["route_retried"]) | {"input_text":
                                                                                  data["routes"][k]["input_text"]}
    at = _app(monkeypatch, FakeClient(data)).run()
    at.button(key="chip_2").click().run()
    at.button(key="go_route").click().run()
    assert not at.exception
    assert "Retried with less thinking" in _html(at)


def test_dashboard_api_offline_during_route_is_plain(monkeypatch):
    from tests.dashboard_fixtures import mock_responses
    from tests.test_dashboard_app import FakeClient, _app, _html
    import dashboard.api_client as api_client
    fake = FakeClient(mock_responses(), fail_route=api_client.ApiError("offline", "No API is answering at x."))
    at = _app(monkeypatch, fake).run()
    at.button(key="chip_2").click().run()
    at.button(key="go_route").click().run()
    page = _html(at)
    assert "NeuroRoute&#x27;s server isn&#x27;t running or can&#x27;t be reached." in page
    assert "No API is answering" in page
    assert "retry" in {b.key for b in at.button}
