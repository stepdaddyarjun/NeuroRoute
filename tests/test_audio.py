"""Session 2: audio input (Groq Whisper via the AUDIO role, transcribe node n0). Mock mode, no network.

Covers: audio only / audio + text; bad format, too large, too long (WAV) BEFORE any call; non-WAV too long after the
call; empty transcript stops early; n0 in plan and trace; the budget counts the transcription (and can refuse it);
baseline transcribes; escalation never re-transcribes; audio bytes never in traces or memory; /plan with audio = 400;
text and image requests unchanged without AUDIO config; the adapter (verbose_json, retries, throttle, redaction);
pricing; and the dashboard (Heard line, node, terminal line, inspector, every audio error card).
"""
from __future__ import annotations

import json
from html import unescape
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dashboard import viewmodel as vm
from dashboard.components.flow import LEGEND, build_pathway
from dashboard.components.ui import failure_html
from neuroroute.adapters.base import AudioNotAllowedError
from neuroroute.adapters.factory import create_adapter, create_audio_adapter
from neuroroute.adapters.mock import MOCK_TRANSCRIPT, MockAdapter
from neuroroute.adapters.openai_compat import OpenAICompatAdapter
from neuroroute.adapters.throttle import Throttle
from neuroroute.analysis.audio import decode_audio, wav_duration
from neuroroute.api.main import create_app
from neuroroute.core.config import AdapterSettings, BudgetPresetSettings, ConfigError, load_settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import (CallStatus, Mode, ModelRole, NodeStatus, NodeType, RouteRequest,
                                     TerminationReason as TR, TranscriptionResult)
from neuroroute.execution import graph as graph_mod
from neuroroute.execution.graph import NeuroRouter
from neuroroute.learning.memory import RoutingMemory
from neuroroute.planning.planner import PlanValidationError, validate_plan
from tests.audio_fixtures import LONG_WAV_B64, SILENCE_B64, SILENCE_2S, TONE_2S, TONE_B64, audio_env, b64
from tests.conftest import FakeProbe, env
from tests.test_executor import Recorder

FAKE_KEY = "gsk_FAKEaudioKEY1234567890abcdefghij"
MOCK_WORDS = len(MOCK_TRANSCRIPT.split())


@pytest.fixture
def asettings():
    return load_settings(audio_env())


@pytest.fixture
def router(asettings, tracer):
    def make(settings=None, **kw):
        return NeuroRouter(settings or asettings, trace_logger=tracer, **kw)
    return make


@pytest.fixture
def client(asettings, tracer):
    return TestClient(create_app(asettings, trace_logger=tracer, use_cache=False), raise_server_exceptions=False)


@pytest.fixture
def count_transcriptions(monkeypatch):
    """Counts real transcription calls made by the router (wraps the factory the graph uses)."""
    calls = []
    real = graph_mod.create_audio_adapter

    def counting(settings):
        adapter = real(settings)
        original = adapter.transcribe

        def transcribe(*a, **kw):
            calls.append(a[2] if len(a) > 2 else kw.get("fmt"))
            return original(*a, **kw)
        adapter.transcribe = transcribe
        return adapter
    monkeypatch.setattr(graph_mod, "create_audio_adapter", counting)
    return calls


def audio_req(data_b64: str = TONE_B64, fmt: str | None = "wav", **kw) -> RouteRequest:
    return RouteRequest(audio_b64=data_b64, audio_format=fmt, use_memory=kw.pop("use_memory", False), **kw)


def transcribe_result(t):
    return next(r for r in t.node_results if r.type == NodeType.transcribe)


# ---------------------------------------------------------------- the main paths

def test_audio_only_is_transcribed_then_routed_as_text(router, count_transcriptions):
    t = router().route(audio_req())
    assert count_transcriptions == ["wav"]
    assert t.has_audio and t.input_text == MOCK_TRANSCRIPT
    assert t.initial_plan.nodes[0].id == "n0" and t.initial_plan.nodes[0].type == NodeType.transcribe
    assert t.initial_plan.nodes[0].depends_on == []
    assert all(n.depends_on for n in t.initial_plan.nodes[1:])        # everything starts from the transcript
    assert t.node_results[0].node_id == "n0" and t.node_results[0].status == NodeStatus.executed
    assert t.nodes_executed[0] == "n0" and "mock:whisper-large-v3-turbo" in t.models_invoked
    assert t.final_answer.startswith("[MOCK]") and t.termination_reason == TR.confidence_met
    decisions = {d.decision: d for d in t.initial_plan.routing_decisions}
    assert decisions["audio"].choice == "transcribe first"
    assert "then routed as text" in decisions["audio"].reason


def test_audio_plus_text_joins_typed_text_and_transcript(router):
    t = router().route(audio_req(text="Please keep it short."))
    assert t.input_text == "Please keep it short.\n\n" + MOCK_TRANSCRIPT


def test_routing_is_exactly_the_same_as_for_the_text(router, asettings, tracer):
    """The point of the feature: after n0 the plan equals the plan for the same text typed in."""
    probe = FakeProbe(score=0.0, words=())
    a = router(probe=probe).route(audio_req())
    t = NeuroRouter(asettings, trace_logger=tracer, probe=probe).route(
        RouteRequest(text=MOCK_TRANSCRIPT, use_memory=False))
    strip = lambda p: [(n.type, n.condition, {k: v for k, v in n.params.items()}) for n in p.nodes  # noqa: E731
                       if n.type != NodeType.transcribe]
    assert strip(a.initial_plan) == strip(t.initial_plan)
    assert a.complexity.category == t.complexity.category and a.complexity.score == t.complexity.score


def test_trace_records_the_transcribe_node(router, tracer):
    t = router().route(audio_req())
    rec = json.loads(tracer.path_for().read_text(encoding="utf-8").splitlines()[-1])
    n0 = rec["node_results"][0]
    assert n0["node_id"] == "n0" and n0["type"] == "transcribe" and n0["model"] == "mock:whisper-large-v3-turbo"
    assert n0["audio"]["duration_s"] == 4.0 and n0["audio"]["billed_s"] == 10.0
    assert n0["audio"]["word_count"] == MOCK_WORDS and n0["audio"]["no_speech"] is False
    assert n0["audio"]["transcript"] == MOCK_TRANSCRIPT and n0["audio"]["audio_format"] == "wav"
    assert n0["latency_ms"] >= 0 and n0["cost_usd"] == pytest.approx(10 / 3600 * 0.04, abs=1e-8)
    assert rec["has_audio"] is True and t.request_id == rec["request_id"]


def test_empty_transcript_stops_early_with_no_model_call(router, count_transcriptions):
    rec = Recorder()
    t = router(adapter_factory=rec).route(audio_req(SILENCE_B64))
    assert count_transcriptions == ["wav"] and rec.roles == []             # no model call after n0
    assert t.termination_reason == TR.empty_transcript and t.abstained
    assert [n.type for n in t.initial_plan.nodes] == [NodeType.transcribe] and t.amended_plan is None
    assert t.error_info.type == "empty_transcript" and t.error_info.title == "We couldn't hear any speech."
    assert t.escalation_count == 0 and t.budget.model_calls_used == 1
    assert transcribe_result(t).status == NodeStatus.failed and transcribe_result(t).audio.no_speech


def test_failed_transcription_is_a_clear_stop(router, monkeypatch):
    monkeypatch.setattr(graph_mod, "create_audio_adapter",
                        lambda s: MockAdapter(ModelRole.audio, "whisper-large-v3-turbo", fail_with="HTTP 503"))
    rec = Recorder()
    t = router(adapter_factory=rec).route(audio_req())
    assert rec.roles == [] and t.termination_reason == TR.unrecoverable_error
    assert t.error_info.type == "transcription_failed"
    assert t.error_info.title == "We couldn't turn the audio into text."


def test_non_wav_length_is_checked_after_transcription(router, monkeypatch):
    class Long:
        def transcribe(self, data, name, fmt, **kw):
            return TranscriptionResult(provider="mock", model="mock:whisper-large-v3-turbo", status=CallStatus.ok,
                                       text="a very long question", duration_s=75.0, billed_s=75.0, mock=True)
    monkeypatch.setattr(graph_mod, "create_audio_adapter", lambda s: Long())
    rec = Recorder()
    t = router(adapter_factory=rec).route(audio_req(TONE_B64, "mp3"))
    assert rec.roles == [] and t.termination_reason == TR.audio_too_long
    assert t.error_info.type == "audio_too_long" and t.budget.model_calls_used == 1   # the call it made is recorded


# ---------------------------------------------------------------- input checks: BEFORE any call

@pytest.mark.parametrize("payload, kind", [
    ({"audio_b64": TONE_B64, "audio_format": "aiff"}, "audio_invalid"),
    ({"audio_b64": TONE_B64}, "audio_invalid"),                                     # no format, not a data URL
    ({"audio_b64": "not base64!!", "audio_format": "mp3"}, "audio_invalid"),
    ({"audio_b64": b64(b"definitely not a wav file"), "audio_format": "wav"}, "audio_invalid"),
    ({"audio_b64": b64(b"\0" * 5_000_001), "audio_format": "mp3"}, "audio_too_large"),
    ({"audio_b64": LONG_WAV_B64, "audio_format": "wav"}, "audio_too_long"),
])
def test_bad_audio_is_a_400_before_any_call(client, count_transcriptions, payload, kind):
    r = client.post("/route", json=payload)
    body = r.json()
    assert r.status_code == 400 and body["type"] == kind, body
    assert body["title"] in ("This audio format isn't supported.", "This recording is too long.")
    assert count_transcriptions == []


def test_data_url_gives_the_format(client):
    r = client.post("/route", json={"audio_b64": "data:audio/wav;base64," + TONE_B64, "use_memory": False})
    assert r.status_code == 200 and r.json()["node_results"][0]["audio"]["audio_format"] == "wav"


def test_every_accepted_format_passes_the_check(asettings):
    for fmt in ("flac", "mp3", "mp4", "mpeg", "mpga", "m4a", "ogg", "webm"):
        a = decode_audio(TONE_B64, fmt, asettings.app.audio)
        assert a.fmt == fmt and a.duration_s is None          # non-WAV: length checked after transcription
    assert decode_audio(TONE_B64, ".WAV", asettings.app.audio).duration_s == pytest.approx(2.0)


def test_wav_duration_reads_float_wav_headers_too():
    import struct
    rate, secs = 8000, 3
    data = b"\0" * (rate * 4 * secs)                                  # 32-bit float mono = 4 bytes / frame
    fmt = struct.pack("<HHIIHH", 3, 1, rate, rate * 4, 4, 32)        # format 3 = IEEE float (wave refuses it)
    riff = b"WAVE" + b"fmt " + struct.pack("<I", len(fmt)) + fmt + b"data" + struct.pack("<I", len(data)) + data
    assert wav_duration(b"RIFF" + struct.pack("<I", len(riff)) + riff) == pytest.approx(3.0)


def test_text_too_long_is_refused_before_transcribing(client, count_transcriptions, asettings):
    r = client.post("/route", json={"text": "x" * (asettings.app.analyzer.max_text_chars + 1),
                                    "audio_b64": TONE_B64, "audio_format": "wav"})
    assert r.status_code == 400 and r.json()["type"] == "input_too_long" and count_transcriptions == []


# ---------------------------------------------------------------- budget

def test_the_budget_counts_the_transcription(router):
    t = router().route(audio_req(budget_preset="minimal"))       # 1 model call allowed: transcription uses it
    assert t.budget.model_calls_used == 1 and t.termination_reason == TR.budget_exhausted
    assert t.initial_plan.estimate.model_calls >= 2                # n0 + the answer, so the plan is over budget
    assert t.estimated_cost_usd == pytest.approx(transcribe_result(t).cost_usd)
    t2 = router().route(audio_req())
    assert t2.budget.model_calls_used == 1 + sum(1 for r in t2.node_results if r.model and r.type != NodeType.transcribe
                                                 and r.status != NodeStatus.skipped)
    assert t2.estimated_cost_usd == pytest.approx(sum(r.cost_usd for r in t2.node_results), abs=1e-8)


def test_a_budget_that_cannot_pay_refuses_the_transcription(asettings, tracer, count_transcriptions):
    tiny = BudgetPresetSettings(max_model_calls=1, max_escalations=1, max_total_tokens=4000, max_cost_usd=0.00001,
                                latency_deadline_ms=20000)
    s = asettings.model_copy(update={"app": asettings.app.model_copy(
        update={"budgets": {**asettings.app.budgets, "tiny": tiny}})})
    t = NeuroRouter(s, trace_logger=tracer).route(audio_req(TONE_B64, "mp3", budget_preset="tiny"))
    assert count_transcriptions == [] and t.budget.model_calls_used == 0
    assert t.termination_reason == TR.budget_exhausted and t.error_info.type == "budget_exhausted"
    assert transcribe_result(t).status == NodeStatus.skipped and "budget" in transcribe_result(t).reason


# ---------------------------------------------------------------- baseline and escalation

def test_baseline_transcribes_too(router, count_transcriptions):
    t = router().baseline(audio_req(), Mode.baseline_strong)
    assert count_transcriptions == ["wav"]
    assert [(n.id, n.type) for n in t.initial_plan.nodes] == [("n0", NodeType.transcribe), ("n1", NodeType.retrieve),
                                                              ("n2", NodeType.llm_strong)]
    assert t.node_results[0].type == NodeType.transcribe and t.input_text == MOCK_TRANSCRIPT
    assert t.termination_reason == TR.baseline_complete


def test_baseline_stops_on_silence(router):
    t = router().baseline(audio_req(SILENCE_B64), Mode.baseline_strong)
    assert t.termination_reason == TR.empty_transcript and len(t.node_results) == 1


def test_escalation_reuses_the_transcript(router, count_transcriptions):
    rec = Recorder(fail={ModelRole.small}, capture=True)
    t = router(adapter_factory=rec, probe=FakeProbe(score=0.0, words=())).route(audio_req())
    assert t.escalation_count == 1, t.escalations
    assert count_transcriptions == ["wav"]                                       # transcribed ONCE
    assert all(n.type != NodeType.transcribe for n in t.amended_plan.nodes)
    assert sum(1 for r in t.node_results if r.type == NodeType.transcribe) == 1
    assert ModelRole.audio not in rec.roles
    escalated_prompt = json.dumps(rec.messages[-1])
    assert "payload limit of the K2 robot arm" in escalated_prompt               # the same transcript


# ---------------------------------------------------------------- privacy: audio bytes are never stored

def test_audio_bytes_never_reach_traces_or_memory(asettings, tracer, tmp_path):
    mem = RoutingMemory(tmp_path / "mem.jsonl", mock=True, cfg=asettings.app.memory, label="test")
    router = NeuroRouter(asettings, trace_logger=tracer, memory=mem)
    t = router.route(audio_req(use_memory=True))
    assert t.final_answer
    stored = tracer.path_for().read_text(encoding="utf-8") + (tmp_path / "mem.jsonl").read_text(encoding="utf-8")
    for chunk in (TONE_B64[:60], TONE_B64[1000:1060], TONE_B64[-60:]):
        assert chunk not in stored
    assert "RIFF" not in stored and MOCK_TRANSCRIPT.split(": ", 1)[1] in stored   # the transcript is kept
    assert "audio_b64" not in stored
    assert "image_data_url" not in stored and repr(audio_req()).count(TONE_B64[:40]) == 0


def test_two_recordings_never_share_a_cache_entry(asettings, tracer):
    c = TestClient(create_app(asettings, trace_logger=tracer), raise_server_exceptions=False)
    first = c.post("/route", json={"audio_b64": TONE_B64, "audio_format": "wav", "use_memory": False}).json()
    second = c.post("/route", json={"audio_b64": SILENCE_B64, "audio_format": "wav", "use_memory": False}).json()
    assert first["final_answer"].startswith("[MOCK]") and not second["cached"]
    assert second["error_info"]["type"] == "empty_transcript"
    again = c.post("/route", json={"audio_b64": TONE_B64, "audio_format": "wav", "use_memory": False}).json()
    assert again["cached"] is True


# ---------------------------------------------------------------- API

def test_plan_dry_run_with_audio_is_a_clear_400(client):
    r = client.post("/plan", json={"text": "hi", "audio_b64": TONE_B64, "audio_format": "wav"})
    body = r.json()
    assert r.status_code == 400 and body["type"] == "plan_needs_text"
    assert body["detail"] == "The planning preview needs text. Audio is transcribed when you Route."
    assert body["title"] == "The planning preview needs text."


def test_baseline_endpoint_transcribes(client):
    r = client.post("/baseline", params={"mode": "baseline_strong"},
                    json={"audio_b64": TONE_B64, "audio_format": "wav"})
    body = r.json()
    assert r.status_code == 200 and body["node_results"][0]["type"] == "transcribe"


def test_missing_audio_config_is_a_clear_error_naming_the_env_vars(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer), raise_server_exceptions=False)
    r = c.post("/route", json={"audio_b64": TONE_B64, "audio_format": "wav"})
    body = r.json()
    assert r.status_code == 503 and body["type"] == "audio_not_configured"
    assert "AUDIO_PROVIDER" in body["detail"] and "AUDIO_MODEL" in body["detail"]
    assert body["title"] == "Voice input isn't set up on this server."


def test_real_mode_audio_without_key_names_the_key(tracer):
    s = load_settings(audio_env(NEUROROUTE_MOCK="false"))
    assert "GROQ_API_KEY" in "; ".join(s.audio_problems())
    with pytest.raises(ConfigError, match="GROQ_API_KEY"):
        create_audio_adapter(s)


def test_only_audio_provider_set_names_audio_model():
    s = load_settings(env(AUDIO_PROVIDER="groq"))
    problems = s.audio_problems()
    assert problems and "AUDIO_MODEL" in problems[0] and "AUDIO_PROVIDER" not in problems[0].split(" is not set")[0]


@pytest.mark.parametrize("payload", [
    {"text": "What is the capital of France?"},
    {"text": "What is the total amount on this receipt?",
     "image_b64": b64(open(__file__.replace("test_audio.py", "../data/images/receipt.png"), "rb").read())},
])
def test_text_and_image_requests_unchanged_without_audio_config(settings, tracer, payload):
    c = TestClient(create_app(settings, trace_logger=tracer, use_cache=False), raise_server_exceptions=False)
    r = c.post("/route", json={**payload, "use_memory": False})
    body = r.json()
    assert r.status_code == 200 and body["final_answer"].startswith("[MOCK]")
    assert all(n["type"] != "transcribe" for n in body["node_results"])
    assert all(d["decision"] != "audio" for d in body["plan"]["routing_decisions"])
    assert c.get("/health").json()["status"] == "ok"                 # voice input off is not "degraded"


def test_health_shows_audio_when_configured(client):
    h = client.get("/health").json()
    assert h["audio"]["enabled"] is True and h["audio"]["max_seconds"] == 60 and h["audio"]["max_mb"] == 5
    assert h["roles"]["audio"]["model"] == "whisper-large-v3-turbo" and h["roles"]["audio"]["optional"] is True


# ---------------------------------------------------------------- plan validation

def test_transcribe_only_as_the_first_node(router):
    plan = router().route(audio_req()).initial_plan
    data = plan.model_dump(mode="json")
    moved = {**data, "nodes": [*data["nodes"][1:], data["nodes"][0]]}
    with pytest.raises(PlanValidationError, match="transcribe is allowed only as the first node"):
        validate_plan(moved)
    with_dep = {**data, "nodes": [{**data["nodes"][0], "depends_on": ["n1"]}, *data["nodes"][1:]]}
    with pytest.raises(PlanValidationError):
        validate_plan(with_dep)


def test_transcribe_node_refused_without_audio(router, prices, asettings):
    from neuroroute.planning.budget import BudgetManager
    r = router()
    plan = r.route(audio_req()).initial_plan
    text_analysis = graph_mod.analyze("hello", settings=asettings.app.analyzer)
    with pytest.raises(ValueError, match="only when the request has audio"):
        r.executor.run(plan, text_analysis, BudgetManager(plan.budget, prices))


# ---------------------------------------------------------------- adapter

class _Client:
    """A fake OpenAI client: audio.transcriptions.create returns / raises the scripted outcomes."""

    def __init__(self, outcomes):
        self.outcomes, self.calls = list(outcomes), []
        self.audio = SimpleNamespace(transcriptions=SimpleNamespace(create=self._create))

    def _create(self, **kw):
        self.calls.append(kw)
        out = self.outcomes.pop(0)
        if isinstance(out, Exception):
            raise out
        return out


class _HTTPErr(Exception):
    def __init__(self, status, msg="error", retry_after=None):
        super().__init__(msg)
        self.status_code = status
        self.response = SimpleNamespace(headers={"retry-after": retry_after} if retry_after else {})


def _adapter(outcomes, throttle=None):
    client, sleeps = _Client(outcomes), []
    a = OpenAICompatAdapter(role=ModelRole.audio, provider="groq", model="whisper-large-v3-turbo",
                            base_url="https://unused.invalid", api_key=FAKE_KEY, settings=AdapterSettings(),
                            throttle=throttle or Throttle(6000), client=client, sleep=sleeps.append)
    return a, client, sleeps


def verbose(text, segments):
    return {"text": text, "segments": [{"start": 0, "end": e, "text": "x", "no_speech_prob": p} for e, p in segments]}


def test_adapter_reads_verbose_json():
    a, client, _ = _adapter([verbose(" What is the payload? ", [(2.5, 0.01), (4.2, 0.02)])])
    r = a.transcribe(TONE_2S, "audio.wav", "wav")
    assert r.status == CallStatus.ok and r.text == "What is the payload?" and r.duration_s == 4.2
    assert r.billed_s == 10 and r.no_speech is False and r.segments == 2
    kw = client.calls[0]
    assert kw["model"] == "whisper-large-v3-turbo" and kw["response_format"] == "verbose_json"
    assert kw["temperature"] == 0 and kw["file"] == ("audio.wav", TONE_2S) and "language" not in kw
    client.outcomes.append(verbose("hi", [(1, 0)]))
    a.transcribe(TONE_2S, "audio.wav", "wav", language="en")
    assert client.calls[-1]["language"] == "en"


def test_punctuation_only_transcript_is_no_speech():
    """Real check 2026-12-06: 3 s of silence came back as "." and was routed. Now it stops as empty_transcript."""
    a, _, _ = _adapter([verbose(".", [(3.7, 0.1)]), verbose(" ...?! ", [(2.0, 0.2)])])
    assert a.transcribe(TONE_2S, "a.wav", "wav").no_speech is True
    assert a.transcribe(TONE_2S, "a.wav", "wav").no_speech is True


def test_router_sends_the_language_hint(asettings):
    assert asettings.app.audio.language == "en"


def test_adapter_long_audio_is_billed_its_length_and_no_speech_is_detected():
    a, _, _ = _adapter([verbose("hello", [(12.0, 0.1)]), verbose("um", [(3.0, 0.9), (5.0, 0.7)]), verbose("", [])])
    assert a.transcribe(TONE_2S, "a.wav", "wav").billed_s == 12.0
    assert a.transcribe(TONE_2S, "a.wav", "wav").no_speech is True        # every segment > 0.6
    empty = a.transcribe(TONE_2S, "a.wav", "wav")
    assert empty.no_speech is True and empty.duration_s == 0.0 and empty.billed_s == 10


def test_adapter_retries_429_with_retry_after_and_shares_the_throttle():
    throttle = Throttle(6000)
    a, client, sleeps = _adapter([_HTTPErr(429, "rate limit (RPM)", "2"), verbose("ok", [(1.0, 0.0)])], throttle)
    r = a.transcribe(TONE_2S, "a.wav", "wav")
    assert r.status == CallStatus.ok and r.attempts == 2 and sleeps == [2.0]
    assert throttle.last_rate_limited is not None                       # other requests on Groq hold back too


def test_adapter_gives_up_after_two_retries_and_never_invents_text():
    a, client, _ = _adapter([_HTTPErr(503, "down")] * 3)
    r = a.transcribe(TONE_2S, "a.wav", "wav")
    assert r.status == CallStatus.error and r.text is None and r.attempts == 3 and r.error_type == "provider_down"


def test_adapter_redacts_keys_in_errors():
    load_settings(audio_env(GROQ_API_KEY=FAKE_KEY))       # registers the key for redaction
    a, _, _ = _adapter([_HTTPErr(401, f"Invalid API Key {FAKE_KEY}")])
    r = a.transcribe(TONE_2S, "a.wav", "wav")
    assert r.error_type == "invalid_key" and FAKE_KEY not in (r.error or "")


def test_real_audio_adapter_uses_the_groq_throttle_shared_with_chat():
    s = load_settings(audio_env(NEUROROUTE_MOCK="false", GROQ_API_KEY=FAKE_KEY))
    audio, chat = create_audio_adapter(s), create_adapter(ModelRole.small, s)
    assert isinstance(audio, OpenAICompatAdapter) and audio.throttle is chat.throttle
    assert audio.reasoning_effort is None


def test_audio_goes_only_to_the_audio_role():
    for role in (ModelRole.small, ModelRole.vision, ModelRole.verifier):
        with pytest.raises(AudioNotAllowedError):
            MockAdapter(role, "x").transcribe(TONE_2S, "a.wav", "wav")


def test_mock_is_deterministic_and_marked():
    m = MockAdapter(ModelRole.audio, "whisper-large-v3-turbo")
    a, b = m.transcribe(TONE_2S, "a.wav", "wav"), m.transcribe(TONE_2S, "a.wav", "wav")
    assert a.text == b.text == MOCK_TRANSCRIPT and a.text.startswith("[MOCK]") and a.mock
    assert a.duration_s == 4.0 and a.billed_s == 10.0
    silent = m.transcribe(SILENCE_2S, "a.wav", "wav")
    assert silent.text == "" and silent.no_speech


def test_audio_price_is_per_billed_second():
    p = PriceTable.load()
    assert p.audio_reference_cost("whisper-large-v3-turbo", 10)[0] == pytest.approx(0.04 / 360)
    assert p.billed_seconds("whisper-large-v3-turbo", 4.0) == 10 and p.billed_seconds("whisper-large-v3-turbo", 42) == 42
    assert p.audio_billed_cost("groq", "whisper-large-v3-turbo", 60) == 0.0       # free tier
    assert "whisper-large-v3-turbo" in __import__("neuroroute.core.pricing", fromlist=["x"]).unverified_models()


# ---------------------------------------------------------------- dashboard

@pytest.fixture
def audio_result(client):
    return vm.normalize(client.post("/route", json={"audio_b64": TONE_B64, "audio_format": "wav",
                                                    "use_memory": False}).json())


def test_dashboard_heard_line(audio_result):
    assert vm.heard_line(audio_result) == f"Heard: “{MOCK_TRANSCRIPT}” · 4.0 s audio"
    assert vm.heard_line({"node_results": [{"type": "llm_small"}]}) is None


def test_dashboard_node_terminal_and_inspector(audio_result):
    layout = vm.layout_graph(audio_result)
    n0 = next(n for n in layout["nodes"] if n.get("node_id") == "n0")
    assert n0["type"] == "transcribe" and n0["tier"] == "audio" and n0["sub"] == "whisper · 4.0 s"
    assert next(n for n in layout["nodes"] if n["key"] == "s:input")["sub"].endswith("+ audio")
    replay = vm.build_replay(audio_result, layout)
    line = next(s["line"] for s in replay["steps"] if s["line"]["name"] == "transcribe")
    assert line["text"] == f"whisper-large-v3-turbo · 4.0 s audio → {MOCK_WORDS} words"
    doc, _ = build_pathway(audio_result, {})
    assert "audio / transcribe" in doc and "sw-audio" in doc
    data = json.loads(unescape(doc.split('<script id="nr-data" type="application/json">')[1].split("</script>")[0]))
    rows = dict(data["inspect"]["a0:n0"]["rows"])
    assert rows["model"] == "whisper-large-v3-turbo" and rows["audio length"] == "4.0 s"
    assert rows["billed"] == "10.0 s" and rows["est. cost"].startswith("$") and "latency" in rows
    assert ("audio", "audio / transcribe") in LEGEND


def test_dashboard_table_row_totals_and_why_card(audio_result):
    rows = vm.node_rows(audio_result)
    assert rows[0]["type"] == "transcribe" and rows[0]["note"].startswith("4.0 s audio, billed 10.0 s")
    assert sum(r["est. cost $"] for r in rows) == pytest.approx(audio_result["metrics"]["estimated_cost_usd"], abs=1e-8)
    cards = vm.why_cards(audio_result)
    tools = next(c for c in cards if c["kicker"] == "CONTEXT & TOOLS")
    assert tools["items"][0]["text"] == "Audio detected → transcribed first, then routed as text."
    assert tools["headline"].startswith("Audio")


@pytest.mark.parametrize("kind, title", [
    ("audio_invalid", "This audio format isn't supported."),
    ("audio_too_long", "This recording is too long."),
    ("audio_too_large", "This recording is too long."),
    ("empty_transcript", "We couldn't hear any speech."),
    ("transcription_failed", "We couldn't turn the audio into text."),
    ("audio_not_configured", "Voice input isn't set up on this server."),
])
def test_dashboard_renders_each_audio_error(kind, title):
    page = unescape(failure_html(vm.error_view(kind, "raw")))
    v = vm.error_view(kind)
    assert v["title"] == title and title in page and v["explain"] in page and v["try"] in page


def test_dashboard_silence_shows_the_card_and_heard_nothing(client):
    res = vm.normalize(client.post("/route", json={"audio_b64": SILENCE_B64, "audio_format": "wav",
                                                   "use_memory": False}).json())
    assert vm.failure_view(res)["title"] == "We couldn't hear any speech."
    assert vm.heard_line(res) == "Heard: nothing usable · We couldn't hear any speech."
    replay = vm.build_replay(res, vm.layout_graph(res))
    assert any("We couldn't hear any speech" in s["line"]["text"] for s in replay["steps"])


# ---------------------------------------------------------------- the real Streamlit page (live in-process API)

@pytest.fixture
def live_audio(monkeypatch, asettings, tracer):
    import dashboard.api_client as api_client
    router = NeuroRouter(asettings, trace_logger=tracer)
    tc = TestClient(create_app(asettings, trace_logger=tracer, router=router), raise_server_exceptions=False)
    base = api_client.ApiClient().base_url
    monkeypatch.setattr(api_client.httpx, "request", lambda method, url, timeout=None, **kw:
                        tc.request(method, url[len(base):], **kw))
    return tc


@pytest.mark.parametrize("button", ["go_route", "go_compare"])
def test_route_page_with_a_recording(live_audio, button):
    from tests.test_sweep_dashboard import _route_app, _texts, audit
    at = _route_app().run()
    at.session_state["audio"] = {"name": "recording.wav", "bytes": TONE_2S, "format": "wav"}
    at.button(key=button).click().run()
    audit(at, f"audio {button}")
    page = unescape("\n".join(_texts(at)))
    assert f"Heard: “{MOCK_TRANSCRIPT}” · 4.0 s audio" in page
    assert "(voice question)" in page and "[MOCK]" in page
    assert "Audio detected → transcribed first, then routed as text." in page
    if button == "go_compare":       # both sides show their transcribe node
        assert page.count("whisper-large-v3-turbo") >= 2 and "transcribe" in page


def test_route_page_with_silence_shows_the_card(live_audio):
    from tests.test_sweep_dashboard import _route_app, _texts, audit
    at = _route_app().run()
    at.session_state["audio"] = {"name": "recording.wav", "bytes": SILENCE_2S, "format": "wav"}
    at.button(key="go_route").click().run()
    audit(at, "silence")
    page = unescape("\n".join(_texts(at)))
    assert "We couldn't hear any speech." in page and "Try again closer to the microphone." in page


def test_route_page_audio_not_configured_card(monkeypatch, settings, tracer):
    import dashboard.api_client as api_client
    from tests.test_sweep_dashboard import _route_app, _texts, audit
    tc = TestClient(create_app(settings, trace_logger=tracer), raise_server_exceptions=False)
    base = api_client.ApiClient().base_url
    monkeypatch.setattr(api_client.httpx, "request", lambda method, url, timeout=None, **kw:
                        tc.request(method, url[len(base):], **kw))
    at = _route_app().run()
    at.session_state["audio"] = {"name": "recording.wav", "bytes": TONE_2S, "format": "wav"}
    at.button(key="go_route").click().run()
    audit(at, "audio off")
    page = unescape("\n".join(_texts(at)))
    assert "Voice input isn't set up on this server." in page and "Type your question instead." in page


class _State(dict):
    """Stands in for st.session_state in the callback tests (attribute + .get access)."""
    __getattr__ = dict.get

    def __setattr__(self, k, v):
        self[k] = v


def test_audio_callback_too_large_shows_the_card_and_keeps_nothing(monkeypatch):
    from dashboard.views import route as route_view
    ss = _State(audio=None, audio_n=0, hint=None, error=None)
    ss["audio_upload_0"] = SimpleNamespace(name="long.mp3", type="audio/mpeg", getvalue=lambda: b"\0" * 5_000_001)
    monkeypatch.setattr(route_view, "_ss", lambda: ss)
    route_view._audio_added("audio_upload_0")
    assert ss.audio is None and ss.audio_n == 1                     # nothing kept, the widget is reset
    view = vm.api_error_view(ss.error)
    assert view["title"] == "This recording is too long." and "5 MB" in view["explain"]


def test_audio_callback_keeps_a_recording_with_its_format(monkeypatch):
    from dashboard.views import route as route_view
    ss = _State(audio=None, audio_n=0, hint="old hint", error=None)
    ss["recorder_0"] = SimpleNamespace(name="", type="audio/wav", getvalue=lambda: TONE_2S)   # st.audio_input
    ss["audio_upload_0"] = SimpleNamespace(name="Question.M4A", type="audio/mp4", getvalue=lambda: b"m4a")
    monkeypatch.setattr(route_view, "_ss", lambda: ss)
    route_view._audio_added("recorder_0")
    assert ss.audio["format"] == "wav" and ss.audio["bytes"] == TONE_2S and ss.hint is None
    route_view._audio_added("audio_upload_0")
    assert ss.audio["format"] == "m4a"
    route_view._remove_audio()
    assert ss.audio is None and ss.audio_n == 1


@pytest.mark.parametrize("typed,sent,cleared", [
    ("who is elon musk", "who is elon musk", True),           # the bug: last question left in the box -> cleared
    ("  who is elon musk ", "who is elon musk", True),
    ("only answer in French", "who is elon musk", False),     # typed since the last request -> kept as context
    ("some context", None, False),                            # nothing sent yet -> kept
    ("", "who is elon musk", False),
])
def test_adding_audio_clears_the_question_that_was_already_sent(monkeypatch, typed, sent, cleared):
    """Session 4 live-check bug: typed text + transcript are sent together, so the previous question was glued onto
    the new recording ("who is elon musk" + "what day is it today")."""
    from dashboard.views import route as route_view
    ss = _State(audio=None, audio_n=0, hint=None, error=None, prompt=typed,
                last_pending={"text": sent} if sent else None)
    ss["recorder_0"] = SimpleNamespace(name="", type="audio/wav", getvalue=lambda: TONE_2S)
    monkeypatch.setattr(route_view, "_ss", lambda: ss)
    route_view._audio_added("recorder_0")
    assert ss.audio["bytes"] == TONE_2S
    assert (ss.prompt == "") is (cleared or typed == "")
    assert (ss.hint == route_view.AUDIO_CLEARED_HINT) is cleared
