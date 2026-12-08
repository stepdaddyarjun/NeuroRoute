"""Final Prompt 2: the learned router (model, selection, guardrails, policy wiring, test-split isolation). Mock mode,
no network, no model call."""
from __future__ import annotations

import json
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from neuroroute.analysis.analyzer import analyze
from neuroroute.analysis.estimator import estimate
from neuroroute.api.cache import cache_key
from neuroroute.api.main import create_app
from neuroroute.core.config import ConfigError, load_app_settings, load_settings
from neuroroute.core.pricing import PriceTable
from neuroroute.core.schemas import NodeType, RouteRequest
from neuroroute.learning import router_data as rd
from neuroroute.learning.router_eval import (apgr, bootstrap_paired, calibration, cost_to_reach, mcnemar_exact,
                                             pick_lambdas, promotion, regret)
from neuroroute.learning.router_model import (FEATURE_COLUMNS, TIERS, BM25Index, Char3Index, RouterModel, TrainItem,
                                              choose_tier, fit_logistic, guarded_tier, sigmoid, weighted_median)
from neuroroute.matrix import splits as splits_mod
from neuroroute.planning.planner import Planner, dry_run
from tests.conftest import env

ROOT = Path(__file__).resolve().parents[1]
HIGH_RISK = ("An employee on medical leave was fired. Does Kestrel's policy and the law allow this, "
             "and what should HR do?")
PRICES = {"small": {"model": "s", "input_per_1m": 0.1, "output_per_1m": 0.5},
          "medium": {"model": "m", "input_per_1m": 0.2, "output_per_1m": 1.0},
          "strong": {"model": "l", "input_per_1m": 0.2, "output_per_1m": 1.0}}


def committed_model() -> RouterModel:
    return RouterModel.load(ROOT / load_app_settings().router.model_file)


def item(i: int, text: str, correct=(1, 1, 1), tin=(100, 100, 100), tout=(50, 100, 400), cat="simple") -> TrainItem:
    x = [0.0] * len(FEATURE_COLUMNS)
    x[0] = 1.0
    x[1] = (i % 7) / 7
    return TrainItem(id=f"t{i}", text=text, category=cat, x=x, correct=dict(zip(TIERS, correct)),
                     tokens_in=dict(zip(TIERS, tin)), tokens_out=dict(zip(TIERS, tout)))


def small_model(**kw) -> RouterModel:
    items = [item(0, "capital of france paris", (1, 1, 1)), item(1, "capital of spain madrid", (1, 1, 1)),
             item(2, "integral of x squared calculus", (0, 1, 1)), item(3, "derivative of sine calculus", (0, 0, 1)),
             item(4, "translate hello into german", (1, 1, 1)), item(5, "prove the theorem rigorously", (0, 1, 1))]
    return RouterModel.fit(items, PRICES, **{"k": 3, "m": 1.0, **kw})


# ---------------------------------------------------------------- logistic regression vs hand-computed examples

def test_logistic_intercept_only_matches_hand_value():
    # y = 1,1,1,0, no penalty: the MLE sets sigmoid(w0) = 3/4, so w0 = log(3)
    X = np.ones((4, 1))
    w = fit_logistic(X, np.array([1, 1, 1, 0]), l2=0.0, l2_bias=0.0)
    assert w[0] == pytest.approx(math.log(3), abs=1e-9)


def test_logistic_binary_feature_matches_hand_values():
    # x=0: y = 1,0 -> p = 1/2 -> w0 = 0; x=1: y = 1,1,1,0 -> p = 3/4 -> w0 + w1 = log 3
    X = np.array([[1, 0], [1, 0], [1, 1], [1, 1], [1, 1], [1, 1]], dtype=float)
    w = fit_logistic(X, np.array([1, 0, 1, 1, 1, 0]), l2=0.0, l2_bias=0.0)
    assert w[0] == pytest.approx(0.0, abs=1e-9)
    assert w[1] == pytest.approx(math.log(3), abs=1e-9)


def test_logistic_with_l2_meets_the_hand_derived_optimum_condition():
    # minimum of logloss + l2/2 |w1|^2  <=>  X^T (y - p) = (0, l2 * w1): checked to 1e-9
    rng = np.random.default_rng(0)
    X = np.c_[np.ones(30), rng.normal(size=(30, 2))]
    y = (rng.random(30) < 0.6).astype(float)
    w = fit_logistic(X, y, l2=2.0, l2_bias=0.0)
    grad = X.T @ (y - sigmoid(X @ w))
    assert grad == pytest.approx([0.0, 2.0 * w[1], 2.0 * w[2]], abs=1e-9)


def test_logistic_separable_data_stays_finite():
    X = np.c_[np.ones(6), [0, 0, 0, 1, 1, 1]]
    w = fit_logistic(X, np.array([0, 0, 0, 1, 1, 1]), l2=1.0)
    assert np.all(np.isfinite(w)) and w[1] > 0


# ---------------------------------------------------------------- similarity and blend

def test_bm25_similarity_is_one_for_identical_text_and_zero_for_unrelated():
    idx = BM25Index(["capital of france paris", "integral calculus question"])
    s = idx.similarities("capital of france paris")
    assert s[0] == pytest.approx(1.0, abs=0.05) and s[1] == 0.0
    assert not idx.similarities("zebra xylophone").any()


def test_char3_similarity_prefers_the_close_text():
    idx = Char3Index(["what is the capital of france", "solve the integral of x"])
    s = idx.similarities("what's the capital of France?")
    assert s[0] > 0.5 > s[1]


def test_blend_falls_back_to_the_prior_with_no_neighbours():
    mdl = small_model()
    x = mdl.items[0].x
    pred = mdl.predict("zebra xylophone quokka", x, "simple")
    assert pred.neighbours == [] and pred.knn is None and pred.weight_sum == 0
    assert pred.p == mdl.prior(x)
    assert pred.cost_source == "category"


def test_blend_formula_matches_hand_computation():
    mdl = small_model(k=1, m=2.0)
    x = mdl.items[2].x
    pred = mdl.predict("integral of x squared calculus", x, "simple")
    (nid, s), = pred.neighbours
    assert nid == "t2"
    prior = mdl.prior(x)
    for t, y in zip(TIERS, (0, 1, 1)):
        assert pred.p[t] == pytest.approx((s * y + 2.0 * prior[t]) / (s + 2.0))


def test_prior_only_and_knn_only_modes():
    mdl = small_model()
    x = mdl.items[3].x
    assert mdl.with_params(mode="prior").predict("derivative of sine calculus", x, "simple").p == mdl.prior(x)
    knn = mdl.with_params(mode="knn").predict("derivative of sine calculus", x, "simple")
    assert knn.p == knn.knn
    none = mdl.with_params(mode="knn").predict("zebra", x, "simple")      # no neighbour: train success rate
    assert none.p["small"] == pytest.approx(3 / 6)


def test_cost_is_weighted_median_tokens_times_price():
    assert weighted_median([1, 2, 10], [1, 1, 5]) == 10
    assert weighted_median([1, 2, 10], [3, 1, 1]) == 1
    mdl = small_model(k=1)
    pred = mdl.predict("capital of france paris", mdl.items[0].x, "simple")
    assert pred.c["strong"] == pytest.approx((100 * 0.2 + 400 * 1.0) / 1e6)


# ---------------------------------------------------------------- decision and guardrails

def test_higher_lambda_never_picks_a_pricier_tier():
    rng = random.Random(2026)
    lams = [0.0] + [10 ** (i / 4) for i in range(25)]
    for _ in range(500):
        p = {t: rng.random() for t in TIERS}
        c = {t: rng.choice([1e-4, 2e-4, 3e-4, rng.random() * 1e-3]) for t in TIERS}
        costs = [c[choose_tier(p, c, lam)] for lam in lams]
        assert all(b <= a + 1e-18 for a, b in zip(costs, costs[1:]))


def test_lambda_zero_picks_the_most_likely_and_huge_lambda_the_cheapest():
    p, c = {"small": 0.5, "medium": 0.9, "strong": 0.8}, {"small": 1e-4, "medium": 2e-4, "strong": 3e-4}
    assert choose_tier(p, c, 0.0) == "medium"
    assert choose_tier(p, c, 1e9) == "small"
    with pytest.raises(ValueError):
        choose_tier(p, c, -1)


def test_guardrails_beat_the_learned_choice():
    assert guarded_tier("small", category="high_risk", has_image=False, bare=False, code_task=False)[0] == "strong"
    assert guarded_tier("small", category="simple", has_image=False, bare=False, code_task=True)[0] == "medium"
    assert guarded_tier("strong", category="simple", has_image=True, bare=False, code_task=False)[0] is None
    assert guarded_tier("strong", category="simple", has_image=False, bare=True, code_task=False)[0] is None
    assert guarded_tier("medium", category="simple", has_image=False, bare=False, code_task=False)[0] == "medium"


def learned_settings(**over):
    return load_settings(env(NEUROROUTE_POLICY="learned", **over))


def cheap_model() -> RouterModel:
    """A model that always prefers small (every tier always right, small cheapest)."""
    items = [item(i, f"question number {i}", (1, 1, 1)) for i in range(6)]
    mdl = RouterModel.fit(items, PRICES, k=3, m=1.0)
    mdl.lambda_presets = {"normal": 1000.0, "tight": 1000.0, "minimal": 1000.0}
    mdl.data_hash = "f" * 64
    return mdl


def test_high_risk_gets_strong_and_verify_even_when_the_model_wants_small():
    s = learned_settings()
    a = analyze(HIGH_RISK, None, settings=s.app.analyzer)
    est = estimate(a, s.app.estimator)
    assert est.category.value == "high_risk"
    plan = Planner(s, PriceTable.load(s.pricing_path), router=cheap_model()).plan(a, est)
    types = [n.type for n in plan.nodes]
    assert NodeType.llm_strong in types and NodeType.verify in types and NodeType.llm_small not in types
    assert plan.learned.learned_tier == "small" and plan.learned.guarded_tier == "strong"
    assert plan.policy == "learned"


def test_learned_policy_moves_a_simple_question_and_records_everything():
    s = learned_settings()
    a = analyze("Explain why the sky is blue in two sentences.", None, settings=s.app.analyzer)
    est = estimate(a, s.app.estimator)
    expensive = RouterModel.fit([item(i, f"Explain why the sky is blue in two sentences v{i}", (0, 0, 1))
                                 for i in range(6)], PRICES, k=3, m=1.0)
    expensive.lambda_presets = {"normal": 1000.0}
    plan = Planner(s, PriceTable.load(s.pricing_path), router=expensive).plan(a, est, cost_penalty=0.0)
    li = plan.learned
    assert li.applied and li.cost_penalty == 0.0 and li.lambda_source == "request"
    assert set(li.p) == set(li.c) == set(TIERS) and 1 <= len(li.neighbours) <= 5
    assert li.planned_tier == "strong" and any(n.type == NodeType.llm_strong for n in plan.nodes)
    d = next(d for d in plan.routing_decisions if d.decision == "learned_router")
    assert "not a calibrated probability" in d.reason
    assert any(d.decision == "memory" and d.choice == "not read" for d in plan.routing_decisions)
    assert plan.overrides["cost_penalty"] == 0.0


def test_learned_policy_never_touches_images():
    s = learned_settings()
    from tests.test_planner import png_b64
    res = dry_run("What is in this picture?", png_b64(), settings=s)
    assert [n.type for n in res.plan.nodes][-1] == NodeType.vision and res.plan.learned.applied is False


def test_v1_plans_carry_no_learned_record(settings):
    res = dry_run("Hi there", settings=settings)
    assert res.plan.policy == "v1" and res.plan.learned is None


def test_cost_penalty_out_of_range_is_refused():
    s = learned_settings()
    with pytest.raises(ValueError, match="cost_penalty"):
        dry_run("Hi there", settings=s, cost_penalty=s.app.router.cost_penalty_max + 1)


def test_policy_config_errors():
    with pytest.raises(ConfigError, match="NEUROROUTE_POLICY"):
        load_settings(env(NEUROROUTE_POLICY="magic"))
    assert load_settings(env()).policy == "v1"          # the default stays v1


def test_learned_policy_without_model_file_is_a_hard_error(tmp_path):
    text = (ROOT / "config" / "settings.yaml").read_text(encoding="utf-8")
    bad = tmp_path / "settings.yaml"
    bad.write_text(text.replace("model_file: models/router/", "model_file: models/missing/"), encoding="utf-8")
    import shutil
    shutil.copy(ROOT / "config" / "confidence.yaml", tmp_path / "confidence.yaml")
    from neuroroute.core import config as cfg
    orig = cfg.DEFAULT_CONFIDENCE_PATH
    try:
        cfg.DEFAULT_CONFIDENCE_PATH = tmp_path / "confidence.yaml"
        with pytest.raises(ConfigError, match="router model file"):
            load_settings(env(NEUROROUTE_POLICY="learned"), settings_path=bad)
    finally:
        cfg.DEFAULT_CONFIDENCE_PATH = orig


# ---------------------------------------------------------------- API and cache

def test_api_refuses_cost_penalty_out_of_range(settings, tracer):
    c = TestClient(create_app(settings, trace_logger=tracer))
    r = c.post("/plan", json={"text": "Hi there", "cost_penalty": settings.app.router.cost_penalty_max + 1})
    assert r.status_code == 400 and "cost_penalty" in r.text
    assert c.get("/health").json()["policy"] == "v1"


def test_public_demo_may_only_ask_for_cheaper_routing(tracer):
    s = learned_settings(NEUROROUTE_PUBLIC_DEMO="true")
    floor = committed_model().lambda_presets["normal"]
    c = TestClient(create_app(s, trace_logger=tracer))
    assert c.post("/plan", json={"text": "Hi there", "cost_penalty": floor / 2}).status_code == 400
    ok = c.post("/plan", json={"text": "Hi there", "cost_penalty": floor * 2})
    assert ok.status_code == 200 and ok.json()["plan"]["learned"]["cost_penalty"] == floor * 2


def test_cache_key_depends_on_policy_and_cost_penalty(settings):
    req = RouteRequest(text="Hi")
    k1 = cache_key(req, "adaptive", settings, use_memory=False)
    k2 = cache_key(req, "adaptive", settings.model_copy(update={"policy": "learned"}), use_memory=False)
    k3 = cache_key(RouteRequest(text="Hi", cost_penalty=5.0), "adaptive", settings, use_memory=False)
    assert len({k1, k2, k3}) == 3


# ---------------------------------------------------------------- JSON weights, speed

def test_json_round_trip_gives_identical_predictions(tmp_path):
    mdl = small_model()
    mdl.lambda_presets = {"normal": 123.0}
    path = mdl.save(tmp_path / "router-abc.json")
    back = RouterModel.load(path)
    for it in mdl.items:
        assert back.predict(it.text, it.x, it.category) == mdl.predict(it.text, it.x, it.category)
    assert back.lambda_presets == {"normal": 123.0} and back.weights == mdl.weights
    json.loads(path.read_text(encoding="utf-8"))                       # plain JSON
    with pytest.raises(ValueError, match="never loaded"):
        RouterModel.load(tmp_path / "router.pkl")


def test_committed_model_is_named_by_its_data_hash_and_loads():
    mdl = committed_model()
    from neuroroute.learning.router_model import data_hash
    assert data_hash(mdl.items) == mdl.data_hash
    assert load_app_settings().router.model_file.endswith(f"router-{mdl.data_hash[:12]}.json")


def test_inference_is_under_5_ms_p95():
    mdl = committed_model()
    qs = mdl.items[:40]
    for q in qs[:5]:
        mdl.predict(q.text, q.x, q.category)                           # warm-up (index build)
    times = []
    for _ in range(3):
        for q in qs:
            t0 = time.perf_counter()
            mdl.predict(q.text + " extra words", q.x, q.category)
            times.append((time.perf_counter() - t0) * 1000)
    assert float(np.percentile(times, 95)) < 5.0


def test_scale_check_with_10k_rows_uses_the_inverted_index():
    base = committed_model()
    rng = random.Random(1)
    words = [w for it in base.items for w in it.text.split()]
    items = [TrainItem(id=f"s{i}", text=" ".join(rng.choice(words) for _ in range(30)), category="simple",
                       x=base.items[0].x, correct=base.items[0].correct, tokens_in=base.items[0].tokens_in,
                       tokens_out=base.items[0].tokens_out) for i in range(10_000)]
    big = RouterModel(weights=base.weights, items=items, prices=base.prices, similarity="bm25", k=base.k, m=base.m)
    big.index
    times = []
    for it in base.items[:30]:
        t0 = time.perf_counter()
        big.predict(it.text, it.x, it.category)
        times.append((time.perf_counter() - t0) * 1000)
    assert float(np.percentile(times, 95)) < 5.0


# ---------------------------------------------------------------- test-split isolation

def test_training_data_has_no_test_question():
    test_ids = splits_mod.test_ids_for_guard()                         # ids only, via the guard itself
    assert not test_ids & {it.id for it in committed_model().items}
    sel = json.loads((current_router_dir() / "selection.json").read_text(encoding="utf-8"))
    assert sel["data_hash"] == committed_model().data_hash


def test_training_rows_raise_on_a_test_row():
    tid = sorted(splits_mod.test_ids_for_guard())[0]
    with pytest.raises(splits_mod.TestSplitAccessError):
        splits_mod.training_rows([{"question_id": tid, "split": "train"}])


def test_the_test_reader_can_be_used_only_once(monkeypatch):
    monkeypatch.setitem(rd._TEST_READS, "n", 0)
    monkeypatch.setattr(rd.splits_mod, "evaluate_on_test", lambda *a, **k: ["q1"])
    monkeypatch.setattr(rd, "load_outcome_rows", lambda runs, allowed: [])
    monkeypatch.setattr(rd, "run_roles", lambda runs: {})
    monkeypatch.setattr(rd, "build_questions", lambda rows, roles: ([], {}))
    assert rd.read_test_questions_once([]) == ([], {})
    with pytest.raises(rd.TestSplitAlreadyReadError):
        rd.read_test_questions_once([])


def test_load_outcome_rows_skips_other_splits(tmp_path):
    run = tmp_path / "matrix-x"
    run.mkdir()
    rows = [{"question_id": "a", "split": "train", "status": "ok", "mock": False},
            {"question_id": "b", "split": "test", "status": "ok", "mock": False},
            {"question_id": "c", "split": "dev", "status": "error", "mock": False},
            {"question_id": "d", "split": "dev", "status": "ok", "mock": True}]
    (run / "raw.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    assert [r["question_id"] for r in rd.load_outcome_rows([run], {"train", "dev"})] == ["a"]


def test_eval_script_refuses_a_second_test_read(tmp_path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_router_script", ROOT / "scripts" / "eval_router.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    out = tmp_path / "router"
    out.mkdir()
    (out / "selection.json").write_bytes((current_router_dir() / "selection.json").read_bytes())
    (out / "test_opened.json").write_text("{}", encoding="utf-8")
    before = rd.test_reads()
    import sys
    argv = sys.argv
    try:
        sys.argv = ["eval_router.py", "--out", str(out)]
        with pytest.raises(SystemExit, match="already read once"):
            mod.main()
    finally:
        sys.argv = argv
    assert rd.test_reads() == before


def current_router_dir() -> Path:
    """The results/router-N folder whose selection.json belongs to the model in config/settings.yaml."""
    h = committed_model().data_hash
    for d in sorted((ROOT / "results").glob("router-*"), reverse=True):
        s = d / "selection.json"
        if s.is_file() and json.loads(s.read_text(encoding="utf-8"))["data_hash"] == h:
            return d
    raise AssertionError("no results/router-* folder matches the configured model")


def _eval_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("eval_router_script_p5", ROOT / "scripts" / "eval_router.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_configured_model_is_router_2_and_router_1_files_are_kept():
    """Final Prompt 5: the learned policy uses the router-2 model; router-1's model and results stay on disk."""
    assert current_router_dir().name == "router-2"
    r1 = json.loads((ROOT / "results/router-1/selection.json").read_text(encoding="utf-8"))
    assert (ROOT / r1["model_file"]).is_file()
    for f in ("metrics.json", "frontier.json", "test_opened.json", "selection.json"):
        assert (ROOT / "results/router-1" / f).is_file()


def test_eval_lists_earlier_test_reads_with_their_question_ids():
    mod = _eval_module()
    found = mod.earlier_test_reads(ROOT / "results" / "router-2")
    assert [e["run"] for e in found] == ["router-1"]
    assert found[0]["n_questions"] == 45 == len(found[0]["question_ids"])
    assert all(e["run"] != "router-2" for e in found)           # its own folder is never "earlier"


def test_eval_refuses_a_new_folder_without_second_look(tmp_path, monkeypatch):
    mod = _eval_module()
    out = tmp_path / "router-x"
    out.mkdir()
    (out / "selection.json").write_bytes((current_router_dir() / "selection.json").read_bytes())
    before = rd.test_reads()
    monkeypatch.setattr(sys, "argv", ["eval_router.py", "--out", str(out)])
    with pytest.raises(SystemExit, match="second-look"):
        mod.main()
    assert rd.test_reads() == before and not (out / "test_opened.json").exists()


def test_router_2_records_the_second_look_and_keeps_the_rule():
    m = json.loads((ROOT / "results/router-2/metrics.json").read_text(encoding="utf-8"))
    marker = json.loads((ROOT / "results/router-2/test_opened.json").read_text(encoding="utf-8"))
    assert [e["run"] for e in marker["earlier_test_reads"]] == ["router-1"]
    assert [e["run"] for e in m["test_reads"]] == ["router-1"]
    assert m["test_reuse_note"].startswith("Second look at the test split")
    assert m["fresh_test"]["n_questions"] >= 0 and "promotion rule uses the whole test split" in m["fresh_test"]["note"]
    b = m["paired_bootstrap"]["learned vs v1 rules"]
    L, V = m["routers"]["kNN+prior (learned)"], m["routers"]["v1 rules"]
    assert m["promotion"] == promotion(b, L["accuracy"], V["accuracy"], L["cost"], V["cost"])  # same rule as router-1


def test_default_policy_follows_the_router_2_promotion_result():
    m = json.loads((ROOT / "results/router-2/metrics.json").read_text(encoding="utf-8"))
    assert load_app_settings().router.default_policy == ("learned" if m["promotion"]["promote"] else "v1")


# ---------------------------------------------------------------- selection and metrics

def test_pick_lambdas_takes_the_largest_lambda_within_one_point():
    sw = [{"lambda": 0.0, "accuracy": 0.90}, {"lambda": 10.0, "accuracy": 0.905},
          {"lambda": 100.0, "accuracy": 0.892}, {"lambda": 1000.0, "accuracy": 0.86}]
    got = pick_lambdas(sw)
    assert got["best_dev_accuracy"] == 0.905 and got["normal"] == 10.0 and got["tight"] == 100.0


def test_mcnemar_exact_hand_example():
    # A right/B wrong on 1 question, A wrong/B right on 5: p = 2 * (C(6,0)+C(6,1)) / 2^6 = 14/64
    a = [1, 0, 0, 0, 0, 0, 1]
    b = [0, 1, 1, 1, 1, 1, 1]
    r = mcnemar_exact(a, b)
    assert (r["a_only"], r["b_only"]) == (1, 5) and r["p_value"] == pytest.approx(14 / 64)
    assert mcnemar_exact([1, 1], [1, 1])["p_value"] == 1.0


def test_bootstrap_is_seeded_and_brackets_the_point_estimate():
    a, b = [1, 1, 0, 1, 1, 0, 1, 1], [1, 0, 0, 1, 0, 0, 1, 1]
    r1 = bootstrap_paired(a, b, [2.0] * 8, [1.0] * 8, n=2000)
    r2 = bootstrap_paired(a, b, [2.0] * 8, [1.0] * 8, n=2000)
    assert r1 == r2 and r1["acc_diff_points"] == 25.0
    assert r1["acc_ci95"][0] <= 25.0 <= r1["acc_ci95"][1] and r1["cost_ci95"] == [1.0, 1.0]


def test_apgr_and_cost_to_reach():
    cheap, best = {"accuracy": 0.8, "cost": 1.0}, {"accuracy": 0.9, "cost": 3.0}
    assert apgr([{"accuracy": 0.9, "cost": 1.0}], cheap, best) == pytest.approx(1.0)      # best accuracy, cheap cost
    assert apgr([cheap, best], cheap, best) == pytest.approx(1 / 101)                       # only at the end
    assert apgr([cheap], {"accuracy": 0.8, "cost": 3.0}, cheap) is None                     # no gap
    assert cost_to_reach([cheap, best], 0.9) == 3.0 and cost_to_reach([cheap], 0.95) is None


def test_calibration_ece_hand_example():
    class Q:
        def __init__(self, i, ys):
            self.text, self.x, self.category = f"q{i}", [0.0], "simple"
            self.outcomes = {t: {"correct": y} for t, y in zip(TIERS, ys)}

    class M:
        def predict(self, text, x, cat):
            class P:
                p = {"small": 0.25, "medium": 0.25, "strong": 0.95}
            return P()
    # bins: 0.25 holds 4 labels (1 right) -> |0.25-0.25| = 0; 0.95 holds 2 labels (1 right) -> |0.95-0.5| = 0.45
    cal = calibration(M(), [Q(0, (1, 0, 1)), Q(1, (0, 0, 0))])
    assert cal["ece"] == pytest.approx(2 / 6 * 0.45)


def test_regret_is_zero_for_the_oracle_choice():
    class Q:
        def __init__(self, ys, cs):
            self.outcomes = {t: {"correct": y, "cost": c} for t, y, c in zip(TIERS, ys, cs)}
    qs = [Q((1, 1, 1), (1, 2, 3)), Q((0, 1, 1), (1, 2, 3))]
    assert regret(qs, ["small", "medium"], 0.1) == 0.0
    assert regret(qs, ["strong", "medium"], 0.1) == pytest.approx(0.1)
