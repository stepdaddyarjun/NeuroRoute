"""Final Prompt 6: learned confidence + value-of-computation escalation. Mock mode, no network."""
from __future__ import annotations

import json
import random

import numpy as np
import pytest

from tests.conftest import env
from neuroroute.core.config import ROOT, ConfigError, load_settings
from neuroroute.core.schemas import RouteRequest
from neuroroute.learning import cascade
from neuroroute.learning import evidence as ev
from neuroroute.learning.confidence_data import EvidenceRow, QuestionEvidence, model_priors, oof_priors
from neuroroute.learning.confidence_model import (ConfidenceBundle, ConfidenceModel, auroc, reliability,
                                                  risk_coverage)
from neuroroute.learning.router_data import Question
from neuroroute.learning.router_model import FEATURE_COLUMNS, TIERS, Prediction, RouterModel, TrainItem
from neuroroute.learning.voc import VoCModel

HEDGES = ["i don't know", "does not contain"]
LETTER_Q = "Which is a gas?\n\nA. Iron\nB. Oxygen\nC. Wood\n\nChoose the single best option. End your reply with " \
           "a final line in the form \"Answer: X\", where X is the letter of that option."
NUMBER_Q = "Tom has 3 boxes of 4 apples. How many apples?\n\nEnd your reply with a final line in the form " \
           "\"Answer: <number>\"."
PRICES = {t: {"model": t, "input_per_1m": 0.1 * (i + 1), "output_per_1m": 0.5 * (i + 1), "price_known": True}
          for i, t in enumerate(TIERS)}


# ---------------------------------------------------------------- A: evidence on hand-made answers

def test_answer_kind_and_format_from_the_question_text_only():
    assert ev.answer_kind(LETTER_Q) == "letter" and ev.option_count(LETTER_Q) == 3
    assert ev.answer_kind(NUMBER_Q) == "number"
    assert ev.answer_kind("How long is the probation period?") == "free"
    assert ev.format_ok(LETTER_Q, "Oxygen is a gas.\nAnswer: B") == 1.0
    assert ev.format_ok(LETTER_Q, "Oxygen is a gas.") == 0.0
    assert ev.format_ok(LETTER_Q, "Answer: D") == 0.0                     # not one of the 3 options
    assert ev.format_ok(NUMBER_Q, "3 x 4 = 12\nAnswer: 12") == 1.0
    assert ev.format_ok(NUMBER_Q, "twelve apples") == 0.0
    assert ev.format_ok("How long is probation?", "90 days") is None     # no format asked: does not apply


def test_refusal_short_overlap_and_retrieval_support():
    assert ev.refusal("I'm sorry, but I can't help with that.", HEDGES)
    assert ev.refusal("The context does not contain this.", HEDGES)
    assert not ev.refusal("Oxygen. Answer: B", HEDGES)
    assert ev.empty_or_short("How long is probation?", "") and ev.empty_or_short("How long is probation?", "90")
    assert not ev.empty_or_short(LETTER_Q, "Answer: B")                   # a fixed answer line may be short
    assert ev.overlap("Hi", "Hello") is None                              # < 3 key words
    assert ev.overlap("parental leave eligibility duration", "parental leave lasts 16 weeks") == pytest.approx(1.0)
    assert ev.retrieval_support("anything", None) is None
    assert ev.retrieval_support("probation lasts ninety days", "The probation lasts ninety calendar days.") == 1.0
    assert ev.retrieval_support("probation lasts seven months", "The probation lasts ninety days.") == pytest.approx(0.5)


def test_calculator_agreement_rechecks_the_answers_own_arithmetic():
    assert ev.calc_agreement("8 x 5 = 40 and 8 * 3 = 24, so 40 + 24 = 64. Answer: 64") == 1.0
    assert ev.calc_agreement("2 + 2 = 5") == 0.0
    assert ev.calc_agreement("3 * 4 = 12 but 10 / 4 = 3") == 0.5
    assert ev.calc_agreement("$1,200 + $300 = $1,500") == 1.0
    assert ev.calc_agreement("x = 5") is None and ev.calc_agreement("no numbers") is None
    assert ev.calc_agreement("1/3 = 0.333") == 1.0                       # normal rounding passes


def test_two_answers_agree():
    assert ev.answers_agree(LETTER_Q, "It is oxygen.\nAnswer: B", "Gas: oxygen. Answer: B")
    assert not ev.answers_agree(LETTER_Q, "Answer: B", "Answer: C")
    assert not ev.answers_agree(LETTER_Q, "no letter", "no letter either")
    assert ev.answers_agree(NUMBER_Q, "Answer: 12", "3*4 = 12. Answer: 12.0")
    assert not ev.answers_agree(NUMBER_Q, "Answer: 12", "Answer: 7")
    q = "How long is the probation period for new employees?"
    assert ev.answers_agree(q, "The probation period lasts 90 days for new employees.",
                            "New employees have a probation period of 90 days.")
    assert not ev.answers_agree(q, "The probation period lasts 90 days.", "The probation period lasts 60 days.")
    assert not ev.answers_agree(q, "", "90 days")


def test_features_have_every_column_and_missing_indicators():
    f = ev.features(question=NUMBER_Q, answer="3 * 4 = 12\nAnswer: 12", tier="small", p_t=0.9, truncated=False,
                    effort_retry=None, context=None, verifier=None, consistent=None, hedge_phrases=HEDGES)
    assert tuple(f) == ev.FEATURES
    assert f["effort_retry_missing"] == f["verifier_missing"] == f["consistency_missing"] == f["retr_missing"] == 1
    assert f["format_ok"] == 1 and f["format_missing"] == 0 and f["calc_agree"] == 1 and f["calc_missing"] == 0
    assert f["logit_p"] == pytest.approx(np.log(0.9 / 0.1))
    g = ev.features(question=LETTER_Q, answer="Answer: B", tier="strong", p_t=1.0, truncated=True, effort_retry=True,
                    context="oxygen is a gas", verifier="unsupported", consistent=False, hedge_phrases=HEDGES)
    assert g["tier_strong"] == 1 and g["truncated"] == 1 and g["effort_retry"] == 1 and g["verifier_unsupported"] == 1
    assert g["consistent"] == 0 and g["consistency_missing"] == 0 and g["logit_p"] == pytest.approx(np.log(.98 / .02))
    assert "verifier_supported" not in ev.columns("live") and "consistent" not in ev.columns("live")
    assert "logit_p" not in ev.columns("no_prior") and ev.columns("full") == ev.FEATURES
    with pytest.raises(ValueError):
        ev.features(question="q", answer="a", tier="huge", p_t=.5, truncated=False, effort_retry=None, context=None,
                    verifier=None, consistent=None, hedge_phrases=[])


# ---------------------------------------------------------------- A: out-of-fold p_t, no leakage

def _questions(n: int = 30, seed: int = 1) -> list[Question]:
    rng = random.Random(seed)
    words = "policy leave vacation laptop expense robot arm safety budget travel invoice salary".split()
    out = []
    for i in range(n):
        x = [1.0] + [rng.random() for _ in FEATURE_COLUMNS[1:]]
        text = " ".join(rng.choice(words) for _ in range(6)) + f" q{i}"
        correct = {t: rng.random() < (0.6 + 0.15 * k) for k, t in enumerate(TIERS)}
        out.append(Question(id=f"q{i:02d}", source="s", stratum="s", split="train", text=text, category="simple",
                            x=x, v1_tier="small", has_image=False, bare=False, code_task=False,
                            outcomes={t: {"correct": correct[t], "tokens_in": 100, "tokens_out": 50 * (k + 1),
                                          "cost": 1e-5 * (k + 1)} for k, t in enumerate(TIERS)}))
    return out


def test_out_of_fold_priors_never_see_the_question_they_predict(monkeypatch):
    qs = _questions()
    full = RouterModel.fit([q.item() for q in qs], PRICES, similarity="bm25", k=5, m=2.0)
    seen: list[tuple[set[str], str]] = []
    original = RouterModel.predict

    def spy(self, text, x, category):
        seen.append(({it.id for it in self.items}, text))
        return original(self, text, x, category)
    monkeypatch.setattr(RouterModel, "predict", spy)
    oof = oof_priors(qs, full)
    by_text = {q.text: q.id for q in qs}
    assert set(oof) == {q.id for q in qs} and len(seen) == len(qs)
    for items, text in seen:
        assert by_text[text] not in items                 # the fold model never held the predicted question
    assert any(abs(oof[q.id]["small"] - original(full, q.text, q.x, q.category).p["small"]) > 1e-6 for q in qs)
    with pytest.raises(ValueError, match="training question"):
        model_priors(qs[:1], full)                        # a train question must go through oof_priors


# ---------------------------------------------------------------- B: calibration and metrics

def _zero_feats(**over) -> dict[str, float]:
    f = {c: 0.0 for c in ev.FEATURES}
    f["bias"] = 1.0
    f.update(over)
    return f


def test_platt_scaling_fixes_an_overconfident_model_on_a_synthetic_example():
    rng = np.random.default_rng(0)
    z = rng.normal(0, 3, 4000)
    y = (rng.random(4000) < 1 / (1 + np.exp(-z / 3))).astype(int)      # the truth is 3x less sure than z says
    feats = [_zero_feats(logit_p=float(v)) for v in z]
    cols = ev.columns("live")
    m = ConfidenceModel(variant="live", columns=cols, weights=[1.0 if c == "logit_p" else 0.0 for c in cols])
    before = reliability(m.predict(feats), y)["ece"]
    m.calibrate(feats, y.tolist())
    after = reliability(m.predict(feats), y)["ece"]
    assert m.platt[0] == pytest.approx(1 / 3, abs=0.05) and abs(m.platt[1]) < 0.1
    assert after < before / 3
    assert auroc(m.predict(feats), y) == pytest.approx(auroc(z, y))     # a monotone map keeps the ranking


def test_metrics_on_tiny_hand_examples():
    assert auroc([0.9, 0.8, 0.2], [1, 1, 0]) == 1.0 and auroc([0.1, 0.9], [1, 0]) == 0.0
    assert auroc([0.5, 0.5], [1, 0]) == 0.5 and auroc([0.5], [1]) is None
    rc = risk_coverage([0.9, 0.8, 0.1], [1, 1, 0])
    assert [p["risk"] for p in rc["points"]] == [0.0, 0.0, pytest.approx(1 / 3)] and rc["base_risk"] == pytest.approx(1 / 3)
    r = reliability([0.95, 0.95, 0.05], [1, 1, 0])
    assert r["ece"] == pytest.approx(0.05) and r["n"] == 3


def test_bundle_json_round_trip_and_explanation(tmp_path):
    feats = [_zero_feats(verifier_supported=float(i % 2), verifier_missing=float(1 - i % 2), logit_p=0.5)
             for i in range(60)]
    y = [i % 2 for i in range(60)]                          # verifier agreement predicts correctness
    models = {v: ConfidenceModel.fit(feats, y, v) for v in ev.VARIANT_DROP}
    b = ConfidenceBundle(models=models, data_hash="abc", meta={"lambda_presets": {"normal": 10.0}})
    p = b.save(tmp_path / "c.json")
    b2 = ConfidenceBundle.load(p)
    assert b2.models["full"].predict_one(feats[1]) == pytest.approx(models["full"].predict_one(feats[1]))
    top = b2.models["full"].explain(feats[1])
    assert top[0]["group"] == "verifier" and top[0]["delta"] > 0 and top[0]["label"] == "verifier agreed"
    assert len(top) == 3
    with pytest.raises(ValueError, match="JSON only"):
        ConfidenceBundle.load(tmp_path / "c.pkl")


# ---------------------------------------------------------------- C: value of computation

def _voc_router(rr_medium: bool = True) -> RouterModel:
    """Train items where small is wrong half the time and strong is right whenever small is wrong."""
    items = []
    for i in range(40):
        small = i % 2 == 0
        items.append(TrainItem(id=f"t{i}", text=f"topic{i % 4} words here {i}", category="simple",
                               x=[1.0] + [0.0] * (len(FEATURE_COLUMNS) - 1),
                               correct={"small": int(small), "medium": int(small or rr_medium and i % 4 == 1),
                                        "strong": 1},
                               tokens_in={t: 100 for t in TIERS}, tokens_out={t: 100 for t in TIERS}))
    return RouterModel.fit(items, PRICES, similarity="bm25", k=5, m=2.0)


def _pred(costs: dict[str, float]) -> Prediction:
    return Prediction(p={t: .5 for t in TIERS}, prior={t: .5 for t in TIERS}, knn=None, c=costs, tokens={},
                      neighbours=[], weight_sum=0.0, cost_source="global")


COSTS = {"small": 1e-4, "medium": 2e-4, "strong": 4e-4}


def test_voc_escalates_when_the_gain_is_large_and_may_skip_medium():
    voc = VoCModel(_voc_router(rr_medium=False))
    d = voc.decide(text="unrelated question", tier="small", q=0.1, lam=0.0, pred=_pred(COSTS), neighbours=[])
    assert d.choice == "strong"                           # skips medium: strong rescues what small gets wrong
    best = d.best
    assert best.p_u == pytest.approx(0.1 * best.p_right_if_right + 0.9 * best.p_right_if_wrong)
    assert "worth it" in d.sentence and "not worth it" not in d.sentence and "from 0.10 to" in d.sentence


def test_voc_never_escalates_when_cost_beats_gain():
    voc = VoCModel(_voc_router())
    for q in (0.05, 0.5, 0.95):
        d = voc.decide(text="x", tier="small", q=q, lam=1e6, pred=_pred(COSTS), neighbours=[])
        assert d.choice is None and all(c.net < 0 for c in d.candidates)
        assert "not worth it" in d.sentence
    d = voc.decide(text="x", tier="strong", q=0.2, lam=0.0, pred=_pred(COSTS), neighbours=[])
    assert d.choice is None and d.candidates == [] and "no higher tier" in d.sentence


def test_voc_lambda_monotonicity():
    voc = VoCModel(_voc_router())
    rng = random.Random(3)
    grid = [0.0] + [10 ** (k / 4) for k in range(0, 28)]
    for _ in range(50):
        q = rng.random()
        tier = rng.choice(["small", "medium"])
        costs = {"small": 1e-4, "medium": rng.uniform(1e-4, 5e-4), "strong": rng.uniform(2e-4, 9e-4)}
        prev_cost, prev_esc = float("inf"), True
        for lam in grid:
            d = voc.decide(text="x", tier=tier, q=q, lam=lam, pred=_pred(costs), neighbours=[])
            cost = costs[d.choice] if d.choice else 0.0
            assert cost <= prev_cost + 1e-15                     # a higher lambda never picks a pricier step
            assert not (d.choice and not prev_esc)               # once it stops, it stays stopped
            prev_cost, prev_esc = cost, d.choice is not None


def test_voc_rates_use_neighbours_and_fall_back_to_global():
    r = _voc_router()
    voc = VoCModel(r)
    g = voc.globals[("small", "strong")]
    assert voc.rates("small", "strong", []) == pytest.approx(g)
    nb = [(1, 1.0), (3, 1.0)]                                  # two neighbours where small was wrong, strong right
    rr, rw = voc.rates("small", "strong", nb)
    assert rr == pytest.approx(g[0]) and rw > g[1] - 1e-12


# ---------------------------------------------------------------- D: replay rules

def _row(qid, tier, correct, cost, *, accepted=True, score=0.9, feats=None):
    return EvidenceRow(question_id=qid, split="test", source="s", tier=tier, protocol="p", correct=correct, cost=cost,
                       p_t=0.5, features=feats or _zero_feats(), v1_score=score, v1_accepted=accepted,
                       v1_threshold=0.6, v1_failed=[])


def _qe(category="simple", small_ok=False, accepted=False):
    q = _questions(1)[0]
    q.category, q.v1_tier = category, "small"
    qe = QuestionEvidence(q=q)
    qe.rows = {"small": _row(q.id, "small", small_ok, 1e-4, accepted=accepted, score=0.4),
               "medium": _row(q.id, "medium", True, 2e-4, accepted=True, score=0.8),
               "strong": _row(q.id, "strong", True, 4e-4, accepted=True, score=0.9)}
    return qe


def test_replay_v1_fixed_escalation_and_costs():
    o = cascade.v1_fixed(_qe(), "small")
    assert (o.escalated_to, o.final, o.correct) == ("medium", "medium", True)
    assert o.cost == pytest.approx(3e-4)
    o = cascade.v1_fixed(_qe(small_ok=True, accepted=True), "small")
    assert o.escalated_to is None and o.cost == pytest.approx(1e-4)
    o = cascade.v1_fixed(_qe(category="high_risk"), "small")
    assert o.escalated_to == "strong"                                   # high_risk jumps to strong
    assert cascade.oracle(_qe()).final == "medium"
    assert cascade.always_escalate(_qe(small_ok=True, accepted=True), "small").final == "medium"


class _ConstConf:
    def __init__(self, by_tier):
        self.by_tier = by_tier

    def predict_one(self, f):
        return self.by_tier[TIERS[int(f["tier_medium"]) + 2 * int(f["tier_strong"])]]


def _replayer(by_tier, lam_ok=True):
    r = _voc_router(rr_medium=False)
    rp = cascade.Replayer(r, VoCModel(r), _ConstConf(by_tier))
    return rp


def test_replay_voc_keeps_the_more_confident_answer_and_high_risk_rules():
    qe = _qe()
    for t in TIERS:
        qe.rows[t].features = _zero_feats(tier_medium=float(t == "medium"), tier_strong=float(t == "strong"))
    rp = _replayer({"small": 0.05, "medium": 0.5, "strong": 0.9})
    o = rp.voc_outcome(qe, "small", 0.0)
    assert o.escalated_to == "strong" and o.final == "strong" and o.voc is not None
    rp = _replayer({"small": 0.05, "medium": 0.5, "strong": 0.01})       # the new answer looks worse: keep the first
    o = rp.voc_outcome(qe, "small", 0.0)
    assert o.escalated_to == "strong" and o.final == "small" and o.cost == pytest.approx(5e-4)
    hr = _qe(category="high_risk")
    o = rp.voc_outcome(hr, "small", 0.0)
    assert o.note == "high_risk: v1 rules" and o.escalated_to == "strong" and o.voc is None


# ---------------------------------------------------------------- live policy (graph)

def _bundle_file(tmp_path, bias: float, lam: float = 0.0):
    cols = ev.columns("live")
    w = [bias if c == "bias" else 0.0 for c in cols]
    models = {v: ConfidenceModel(variant=v, columns=ev.columns(v),
                                 weights=[bias if c == "bias" else 0.0 for c in ev.columns(v)],
                                 means={c: 0.0 for c in ev.columns(v)}) for v in ev.VARIANT_DROP}
    assert models["live"].weights == w
    b = ConfidenceBundle(models=models, data_hash="f" * 64,
                         meta={"lambda_presets": {"normal": lam, "tight": lam, "minimal": lam}, "voc_m": 4.0})
    return b.save(tmp_path / "conf.json")


def _router(policy: str, conf_path=None, tracer=None):
    from neuroroute.execution.graph import NeuroRouter
    s = load_settings(env(NEUROROUTE_POLICY=policy))
    if conf_path is not None:
        rc = s.app.router.model_copy(update={"confidence_model_file": str(conf_path)})
        s = s.model_copy(update={"app": s.app.model_copy(update={"router": rc})})
    return NeuroRouter(s, trace_logger=tracer)


@pytest.fixture
def tracer(tmp_path):
    from neuroroute.observability.tracing import TraceLogger
    return TraceLogger(tmp_path / "traces")


def test_learned_voc_escalates_at_most_once(tmp_path, tracer):
    nr = _router("learned+voc", _bundle_file(tmp_path, bias=-6.0, lam=0.0), tracer)   # q ~ 0.002: always escalate
    t = nr.route(RouteRequest(text="Why do veins appear blue?", use_memory=False))
    evs = t.confidence_signals["evaluations"]
    assert t.escalation_count == 1 and len(evs) == 2
    first = evs[0]
    assert first["voc"]["decides"] and first["voc"]["escalate"] and first["learned"]["decides"]
    assert evs[1]["voc"] is None                                   # the cap is used: no second VoC decision
    target = {"small": "llm_small", "medium": "llm_medium", "strong": "llm_strong"}[first["voc"]["choice"]]
    assert any(n.type.value == target for n in t.amended_plan.nodes)
    assert "value of computation" in t.escalations[0].action


def test_learned_voc_stops_when_not_worth_it(tmp_path, tracer):
    nr = _router("learned+voc", _bundle_file(tmp_path, bias=6.0, lam=1e5), tracer)
    t = nr.route(RouteRequest(text="Why do veins appear blue?", use_memory=False))
    assert t.escalation_count == 0 and t.termination_reason.value == "not_worth_escalating"
    assert t.stop_decision.rule.value == "not_worth_it" and "not worth it" in t.stop_decision.sentence


def test_high_risk_keeps_its_verifier_under_learned_voc(tmp_path, tracer):
    nr = _router("learned+voc", _bundle_file(tmp_path, bias=-6.0, lam=0.0), tracer)
    text = ("An employee on medical leave was fired. Does Acme's policy and the law allow this, and what should "
            "HR do?")                                          # the documented high-risk example (ARCHITECTURE 4.3)
    t = nr.route(RouteRequest(text=text, use_memory=False))
    assert t.initial_plan.complexity.category.value == "high_risk"
    assert any(n.type.value == "verify" for n in t.initial_plan.nodes)
    for e in t.confidence_signals["evaluations"]:
        assert e["voc"] is None and (e["learned"] is None or e["learned"]["decides"] is False)
    if t.amended_plan is not None:
        assert any(n.type.value == "verify" for n in t.amended_plan.nodes)


def test_v1_attaches_learned_confidence_as_information_only(tracer, settings):
    from neuroroute.execution.graph import NeuroRouter
    assert settings.policy == "v1" and settings.app.router.confidence_model_file
    t = NeuroRouter(settings, trace_logger=tracer).route(RouteRequest(text="Why do veins appear blue?",
                                                                      use_memory=False))
    e = t.confidence_signals["evaluations"][0]
    assert e["learned"]["decides"] is False and e["learned"]["label"] == "learned confidence, calibrated on dev"
    assert 0 <= e["learned"]["probability"] <= 1 and len(e["learned"]["reasons"]) == 3
    assert e["voc"]["decides"] is False
    assert t.termination_reason.value != "not_worth_escalating"


def test_v1_without_a_confidence_file_attaches_nothing(tmp_path, tracer):
    nr = _router("v1", tmp_path / "missing.json", tracer)
    t = nr.route(RouteRequest(text="Why do veins appear blue?", use_memory=False))
    assert t.confidence_signals["evaluations"][0].get("learned") is None


def test_learned_voc_without_confidence_file_is_a_hard_error(tmp_path):
    bad = tmp_path / "settings.yaml"
    text = (ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")
    bad.write_text(text.replace("confidence_model_file: models/confidence/", "confidence_model_file: nowhere/"),
                   encoding="utf-8")
    with pytest.raises(ConfigError, match="learned\\+voc"):
        load_settings(env(NEUROROUTE_POLICY="learned+voc"), settings_path=bad)


def test_learned_voc_first_plan_equals_learned_plan(tmp_path):
    """VoC acts after an answer: the first plan of learned+voc is the learned router's plan (same lambda)."""
    from neuroroute.analysis.analyzer import analyze
    from neuroroute.analysis.estimator import estimate
    from neuroroute.components.retrieval import Retriever
    from neuroroute.core.pricing import PriceTable
    from neuroroute.planning.planner import Planner
    sl, sv = load_settings(env(NEUROROUTE_POLICY="learned")), load_settings(env(NEUROROUTE_POLICY="learned+voc"))
    retr = Retriever.from_dir(sl.app.retrieval)
    pl, pv = Planner(sl, PriceTable.load(sl.pricing_path)), Planner(sv, PriceTable.load(sv.pricing_path))
    for text in ("Why do veins appear blue?", "What is the default force limit of the KR-7 arm?",
                 "Write a Python function that reverses a list."):
        a = analyze(text, None, settings=sl.app.analyzer)
        e = estimate(a, sl.app.estimator, retr)
        p1 = pl.plan(a, e, request_id="r", memory=None, cost_penalty=300)
        p2 = pv.plan(a, e, request_id="r", memory=None, cost_penalty=300)
        assert [(n.type, n.depends_on, n.condition) for n in p1.nodes] == \
               [(n.type, n.depends_on, n.condition) for n in p2.nodes]


# ---------------------------------------------------------------- self-consistency collector

def test_temperature_factory_forces_the_temperature(settings):
    from neuroroute.core.schemas import ModelRole
    from neuroroute.matrix.consistency import temperature_factory
    seen = {}

    class Fake:
        def complete(self, messages, **kw):
            seen.update(kw)
            return "ok"
    f = temperature_factory(0.7, base=lambda role, s: Fake())
    assert f(ModelRole.small, settings).complete([], max_tokens=5, temperature=0.2) == "ok"
    assert seen == {"max_tokens": 5, "temperature": 0.7}


def test_consistency_collector_mock_leaves_final1_rows_ungraded(tmp_path, settings):
    from neuroroute.matrix.consistency import FILE, ConsistencyCollector
    from neuroroute.matrix.quota import QuotaGuard
    from neuroroute.matrix.sources import load_questions
    q = next(x for x in load_questions() if x.source == "final1" and x.grader == "exact_number" and not x.image)
    c = ConsistencyCollector(settings, out_dir=tmp_path, quota=QuotaGuard(tmp_path), split_of={q.id: "test"},
                             log=lambda m: None)
    out = c.collect([q], {q.id: {"protocol": "final1_baseline", "timestamp": "t", "prompt_sha": None}}, set())
    assert out["questions_finished"] == 1
    row = json.loads((tmp_path / FILE).read_text(encoding="utf-8").splitlines()[0])
    assert row["mock"] is True and row["correct"] is None and row["grader"] == "exact_number"
    assert row["temperature"] == 0.7 and row["protocol"] == "final1_baseline" and row["answer"].startswith("[MOCK]")
    assert not (tmp_path / "raw.jsonl").exists()                       # never writes into the matrix itself


# ---------------------------------------------------------------- website + proof

def test_confidence_card_shows_learned_probability_and_voc_arithmetic(tracer, settings):
    from dashboard import web_render
    from neuroroute.execution.graph import NeuroRouter
    t = NeuroRouter(settings, trace_logger=tracer).route(RouteRequest(text="Why do veins appear blue?",
                                                                      use_memory=False))
    html = web_render.confidence_html({**t.model_dump(mode="json"),
                                       "evaluations": t.confidence_signals["evaluations"]})
    assert "LEARNED CONFIDENCE" in html and "INFORMATION ONLY" in html
    assert "VALUE OF COMPUTATION" in html and "q×P(right|right)" in html
    assert "Learned confidence, calibrated on dev" in html


def test_proof_includes_the_cascade_results_and_the_verdict():
    from neuroroute.api.proof import load_proof
    c = load_proof()["cascade"]
    assert c is not None and c["promotion"]["promote"] is False and c["test_look"] == 3
    m = json.loads((ROOT / "results" / "cascade-1" / "metrics.json").read_text(encoding="utf-8"))
    assert c["strategies"]["learned_voc"]["accuracy"] == m["strategies"]["learned_voc"]["accuracy"]
    assert c["confidence"]["variants"]["live"]["points"]
    assert "cases" not in json.dumps(c["differences"])                 # no per-question detail on the page


def test_cascade_selection_was_frozen_before_test_was_opened():
    sel = ROOT / "results" / "cascade-1" / "selection.json"
    opened = json.loads((ROOT / "results" / "cascade-1" / "test_opened.json").read_text(encoding="utf-8"))
    import hashlib
    assert opened["selection_sha256"] == hashlib.sha256(sel.read_bytes()).hexdigest()
    assert [e["run"] for e in opened["earlier_test_reads"]] == ["router-1", "router-2"] and opened["look"] == 3


WINS_SCRIPT = r"""
import { pathToFileURL } from "node:url";
import { readFileSync } from "node:fs";
const [base, dataPath] = process.argv.slice(2);
const proof = await import(pathToFileURL(base + "/proof.js").href);
const d = JSON.parse(readFileSync(dataPath, "utf8"));
console.log(JSON.stringify(proof.wins(d.final_1, d.cascade).map(proof.pointText)));
"""


@pytest.mark.skipif(__import__("shutil").which("node") is None, reason="Node.js is not installed")
def test_where_it_helped_uses_only_numbers_from_the_files(tmp_path):
    import shutil
    import subprocess
    from neuroroute.api.proof import load_proof
    d = load_proof()
    (tmp_path / "d.json").write_text(json.dumps(d), encoding="utf-8")
    (tmp_path / "w.mjs").write_text(WINS_SCRIPT, encoding="utf-8")
    proc = subprocess.run([shutil.which("node"), str(tmp_path / "w.mjs"), (ROOT / "neuroroute" / "web" / "js").as_posix(),
                           (tmp_path / "d.json").as_posix()], capture_output=True, text=True, encoding="utf-8", timeout=60)
    assert proc.returncode == 0, proc.stderr
    wins = json.loads(proc.stdout.strip().splitlines()[-1])
    m, c = d["final_1"]["metrics"], d["cascade"]
    a, s, sm = m["adaptive"], m["baseline_strong"], m["baseline_small"]
    assert wins[0].startswith(f"−{round((1 - a['avg_estimated_cost_usd'] / s['avg_estimated_cost_usd']) * 100)}% cheaper than always using the strong model")
    assert f"accuracy ({a['accuracy'] * 100:.1f}% vs {s['accuracy'] * 100:.1f}%" in wins[0]
    assert wins[2].startswith(f"+{(a['accuracy'] - sm['accuracy']) * 100:.1f} pts more accurate than always-small")
    gain = (c["strategies"]["v1_fixed"]["accuracy"] - c["strategies"]["no_escalation"]["accuracy"]) * 100
    assert wins[3].startswith(f"+{gain:.1f} pts gained by escalating only when unsure")
    live, heur = c["confidence"]["variants"]["live"]["ece"], c["confidence"]["v1_heuristic"]["ece"]
    assert wins[4].startswith(f"{heur / live:.1f}x more honest confidence scores") and f"{live:.3f} vs {heur:.3f}" in wins[4]
    assert len(wins) == 5
