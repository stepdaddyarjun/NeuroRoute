from types import SimpleNamespace

import pytest

from neuroroute.adapters.base import ImageNotAllowedError, build_messages
from neuroroute.adapters.mock import MOCK_PREFIX, MockAdapter
from neuroroute.adapters.openai_compat import OpenAICompatAdapter
from neuroroute.adapters.throttle import Throttle
from neuroroute.core.config import AdapterSettings
from neuroroute.core.schemas import CallStatus, ModelRole

FAKE_KEY = "gsk_" + "Z" * 32
IMG = "data:image/png;base64,iVBORw0KGgo="


# ------------------------------------------------------------------ helpers

class FakeAPIError(Exception):
    def __init__(self, status: int, retry_after: str | None = None, msg: str = "error"):
        super().__init__(msg)
        self.status_code = status
        self.response = SimpleNamespace(headers={"retry-after": retry_after} if retry_after else {})


def ok_response(text: str = "hello", pin: int = 12, pout: int = 3):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text))],
        usage=SimpleNamespace(prompt_tokens=pin, completion_tokens=pout),
    )


class FakeClient:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.calls.append(kwargs)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


def make_adapter(outcomes, role=ModelRole.small, **cfg):
    sleeps: list[float] = []
    client = FakeClient(outcomes)
    adapter = OpenAICompatAdapter(
        role=role, provider="groq", model="m", base_url="http://unused", api_key=FAKE_KEY,
        settings=AdapterSettings(**cfg), throttle=Throttle(6000, sleep=lambda s: None),
        client=client, sleep=sleeps.append)
    return adapter, client, sleeps


# ------------------------------------------------------------------ mock adapter

def test_mock_is_deterministic_and_marked():
    a = MockAdapter(ModelRole.small, "openai/gpt-oss-20b")
    r1 = a.complete(build_messages("What is 2+2?"))
    r2 = a.complete(build_messages("What is 2+2?"))
    assert r1.text == r2.text and r1.text.startswith(MOCK_PREFIX)
    assert r1.mock is True and r1.model == "mock:openai/gpt-oss-20b" and r1.status == CallStatus.ok
    assert r1.input_tokens > 0 and r1.output_tokens > 0
    assert MockAdapter(ModelRole.strong, "x").complete(build_messages("What is 2+2?")).text != r1.text


def test_mock_failure_returns_error_not_answer():
    r = MockAdapter(ModelRole.small, "m", fail_with="boom").complete(build_messages("hi"))
    assert r.status == CallStatus.error and r.text is None and r.mock is True


@pytest.mark.parametrize("role", [ModelRole.small, ModelRole.medium, ModelRole.strong, ModelRole.verifier])
def test_images_only_go_to_vision(role):
    with pytest.raises(ImageNotAllowedError):
        MockAdapter(role, "m").complete(build_messages("look", image_data_url=IMG))
    adapter, client, _ = make_adapter([ok_response()], role=role)
    with pytest.raises(ImageNotAllowedError):
        adapter.complete(build_messages("look", image_data_url=IMG))
    assert client.calls == []  # nothing was sent


def test_vision_accepts_image():
    adapter, client, _ = make_adapter([ok_response("red")], role=ModelRole.vision)
    assert adapter.complete(build_messages("colour?", image_data_url=IMG)).text == "red"
    part = client.calls[0]["messages"][0]["content"][1]
    assert part["image_url"]["url"].startswith("data:image/png;base64,")


# ------------------------------------------------------------------ real adapter (fake client)

def test_success_records_usage_and_latency():
    adapter, client, _ = make_adapter([ok_response("<think>hmm</think> Paris", 20, 4)])
    r = adapter.complete(build_messages("capital of France?"), max_tokens=50)
    assert r.status == CallStatus.ok and r.text == "Paris"   # reasoning block stripped
    assert (r.input_tokens, r.output_tokens, r.usage_reported) == (20, 4, True)
    assert r.attempts == 1 and r.latency_ms >= 0 and r.mock is False
    assert client.calls[0]["max_tokens"] == 50 and client.calls[0]["model"] == "m"


def test_429_honours_retry_after_then_succeeds():
    adapter, _, sleeps = make_adapter([FakeAPIError(429, retry_after="3"), ok_response()])
    r = adapter.complete(build_messages("hi"))
    assert r.status == CallStatus.ok and r.attempts == 2 and sleeps == [3.0]


def test_5xx_exponential_backoff_max_two_retries():
    adapter, client, sleeps = make_adapter([FakeAPIError(503)] * 5, backoff_base_s=1.0)
    r = adapter.complete(build_messages("hi"))
    assert r.status == CallStatus.error and r.text is None
    assert r.attempts == 3 and len(client.calls) == 3 and sleeps == [1.0, 2.0]
    assert "HTTP 503" in r.error


def test_400_is_not_retried():
    adapter, client, sleeps = make_adapter([FakeAPIError(400)])
    r = adapter.complete(build_messages("hi"))
    assert r.status == CallStatus.error and len(client.calls) == 1 and sleeps == []


def test_long_retry_after_is_not_waited_for():
    adapter, client, sleeps = make_adapter([FakeAPIError(429, retry_after="3600")])
    r = adapter.complete(build_messages("hi"))
    assert r.status == CallStatus.error and sleeps == [] and len(client.calls) == 1
    assert "free-tier limit" in r.error


def test_timeout_is_error_without_fabrication():
    adapter, _, _ = make_adapter([TimeoutError("read timed out")])
    r = adapter.complete(build_messages("hi"))
    assert r.status == CallStatus.error and r.text is None and "TimeoutError" in r.error


def test_timeout_is_not_retried():
    """A timeout has no HTTP status: only 429/5xx are retried, so a 30 s timeout never becomes 90 s."""
    adapter, client, sleeps = make_adapter([TimeoutError("read timed out"), ok_response("late")])
    r = adapter.complete(build_messages("hi"))
    assert r.status == CallStatus.error and r.attempts == 1 and sleeps == []


def test_error_message_is_redacted():
    adapter, _, _ = make_adapter([FakeAPIError(401, msg=f"invalid api key {FAKE_KEY}")])
    r = adapter.complete(build_messages("hi"))
    assert FAKE_KEY not in r.error and "[REDACTED]" in r.error


def test_throttle_spaces_calls():
    t = [0.0]
    slept: list[float] = []

    def sleep(s):
        slept.append(s)
        t[0] += s

    th = Throttle(rpm=30, clock=lambda: t[0], sleep=sleep)   # one call every 2 s
    th.wait(); th.wait(); th.wait()
    assert slept == [2.0, 2.0]


# ------------------------------------------------------------------ truncation (P2 fix)

def response_with_finish(text: str, finish: str):
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=finish)],
        usage=SimpleNamespace(prompt_tokens=10, completion_tokens=1024),
    )


def test_finish_reason_length_marks_truncated():
    adapter, _, _ = make_adapter([response_with_finish("a long answer that stops mid", "length")])
    r = adapter.complete(build_messages("explain everything"))
    assert r.status == CallStatus.ok and r.finish_reason == "length" and r.truncated is True


def test_finish_reason_stop_is_not_truncated():
    adapter, _, _ = make_adapter([response_with_finish("done.", "stop")])
    r = adapter.complete(build_messages("hi"))
    assert r.finish_reason == "stop" and r.truncated is False


@pytest.mark.parametrize("role,expected", [(ModelRole.small, 512), (ModelRole.medium, 1024),
                                           (ModelRole.strong, 4096), (ModelRole.verifier, 512)])
def test_max_tokens_per_role(role, expected, settings):
    client = FakeClient([ok_response()])
    adapter = OpenAICompatAdapter(role=role, provider="groq", model="m", base_url="http://unused", api_key=FAKE_KEY,
                                  settings=settings.app.adapter, throttle=Throttle(6000, sleep=lambda s: None),
                                  client=client, sleep=lambda s: None)
    adapter.complete(build_messages("hi"))
    assert client.calls[0]["max_tokens"] == expected


def test_explicit_max_tokens_wins(settings):
    adapter, client, _ = make_adapter([ok_response()], role=ModelRole.strong)
    adapter.complete(build_messages("hi"), max_tokens=77)
    assert client.calls[0]["max_tokens"] == 77
