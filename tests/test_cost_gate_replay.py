import json

import pytest

from src.cost_gate.flops import analytical_flops
from src.cost_gate.gate import CostGate, CostGateConfig, prediction_error
from src.cost_gate.replay import ReplayConfig, ReplayEstimator, TraceLibrary, first_early_exit, replay_sample
from src.cost_gate.synthetic import make_synthetic_traces
from src.cost_gate.trace import SampleTrace
from src.discovery.engine import DiscoveryConfig, EvolutionaryDiscoveryEngine, seeds_from_policy
from src.discovery.search_space import SearchSpace, load_policy

CFG = ReplayConfig(early_exit_window=2, early_exit_min_tokens=2, early_exit_answer_overhead=1)


def trace(**overrides):
    values = dict(
        sample_id="s", split="search", profile="default", reasoning_mode="default", max_new_tokens=10,
        input_tokens=20, output_tokens=8, correct=True, finish_reason="eos", answer_token_index=6,
        step_confidences=[0.5, 0.5, 0.6, 0.6, 0.95, 0.95, 0.95, 0.95],
    )
    values.update(overrides)
    t = SampleTrace(**values)
    t.validate()
    return t


# ----------------------------- single-sample replay ----------------------------- #
def test_budget_larger_than_natural_length_changes_nothing():
    r = replay_sample(trace(), budget=10, threshold=None, config=CFG)
    assert (r.output_tokens_low, r.output_tokens_high, r.correct, r.truncated) == (8, 8, True, False)


def test_cut_after_the_answer_keeps_it():
    r = replay_sample(trace(), budget=7, threshold=None, config=CFG)
    assert (r.output_tokens_low, r.correct, r.truncated) == (7, True, True)


def test_cut_before_the_answer_loses_it():
    r = replay_sample(trace(), budget=6, threshold=None, config=CFG)
    assert (r.output_tokens_low, r.correct) == (6, False)


def test_wrong_answer_stays_wrong_when_kept():
    r = replay_sample(trace(correct=False), budget=7, threshold=None, config=CFG)
    assert r.correct is False


def test_exit_rule_uses_sliding_window_mean():
    confidences = [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.99]
    assert first_early_exit(confidences, 0.7, window=2, min_tokens=2) == 8
    assert first_early_exit(confidences, 0.8, window=2, min_tokens=2) is None
    assert first_early_exit([0.99] * 8, 0.9, window=2, min_tokens=5) == 5


def test_exit_at_natural_end_changes_nothing():
    t = trace(step_confidences=[0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.99, 0.99])
    r = replay_sample(t, budget=10, threshold=0.9, config=CFG)
    assert (r.output_tokens_low, r.correct, r.exited_early) == (8, True, False)


def test_early_exit_after_answer_keeps_correctness():
    t = trace(answer_token_index=2, step_confidences=[0.5, 0.5, 0.5, 0.95, 0.95, 0.95, 0.95, 0.95])
    r = replay_sample(t, budget=10, threshold=0.9, config=CFG)
    # window mean reaches 0.95 after 5 tokens; the answer (token 2) is already complete
    assert (r.exited_early, r.correct) == (True, True)
    assert r.output_tokens_low == 5 + CFG.early_exit_answer_overhead


def test_early_exit_before_answer_is_unknown_with_likely_guess():
    t = trace(answer_first_seen_index=3)
    r = replay_sample(t, budget=10, threshold=0.9, config=CFG)
    # window mean reaches 0.95 after 6 tokens (< answer at 6 -> answer not complete)
    assert r.exited_early and r.correct is None
    assert r.output_tokens_low == 6 + CFG.early_exit_answer_overhead
    assert r.likely_correct is True  # answer had already appeared at token 3

    late = trace(answer_first_seen_index=6)
    assert replay_sample(late, budget=10, threshold=0.9, config=CFG).likely_correct is False
    unknown = trace()
    assert replay_sample(unknown, budget=10, threshold=0.9, config=CFG).likely_correct is None


def test_budget_above_recorded_run_gives_interval():
    cut = trace(max_new_tokens=8, output_tokens=8, finish_reason="length", correct=False, answer_token_index=None)
    r = replay_sample(cut, budget=12, threshold=None, config=CFG)
    assert (r.output_tokens_low, r.output_tokens_high, r.correct) == (8, 12, None)
    answered = trace(max_new_tokens=8, output_tokens=8, finish_reason="length", answer_token_index=5)
    assert replay_sample(answered, budget=12, threshold=None, config=CFG).correct is True


# ----------------------------- library / estimator ----------------------------- #
def test_locked_holdout_is_refused():
    with pytest.raises(ValueError):
        TraceLibrary([trace(split="locked_holdout")])
    with pytest.raises(ValueError):
        TraceLibrary([trace()], allowed_splits=["search", "locked_holdout"])


def test_other_splits_are_filtered_out():
    library = TraceLibrary([trace(), trace(sample_id="p", split="promotion")])
    assert len(library.traces) == 1 and library.excluded == 1


def test_estimate_of_recorded_profile_reproduces_it():
    traces = make_synthetic_traces(40, seed=2)
    library = TraceLibrary(traces)
    estimator = ReplayEstimator(library)
    policy = load_policy()
    for name, profile in policy["profiles"].items():
        est = estimator.estimate(profile)
        stats = library.baseline_stats(name)
        assert est.quality == "replayed"
        assert est.accuracy == pytest.approx(stats["accuracy"])
        assert est.mean_flops == pytest.approx(stats["mean_flops"])


def test_smaller_budget_costs_less():
    estimator = ReplayEstimator(TraceLibrary(make_synthetic_traces(40, seed=2)))
    profile = dict(load_policy()["profiles"]["default"])
    full = estimator.estimate(profile)
    profile["max_new_tokens"] = 256
    cut = estimator.estimate(profile)
    assert cut.mean_flops < full.mean_flops
    assert cut.accuracy <= full.accuracy
    assert cut.truncated_fraction > 0


def test_missing_reasoning_mode_gives_worst_case_bound():
    library = TraceLibrary([trace()])
    est = ReplayEstimator(library).estimate({"reasoning_mode": "long_cot", "max_new_tokens": 64, "early_exit_threshold": None})
    assert est.quality == "bound" and est.accuracy is None
    assert est.mean_flops_high == pytest.approx(analytical_flops(20, 64))


def test_verification_steps_add_cost_and_are_flagged():
    estimator = ReplayEstimator(TraceLibrary(make_synthetic_traces(20, seed=1)))
    profile = dict(load_policy()["profiles"]["default"])
    base = estimator.estimate(profile)
    profile["verification_steps"] = 2
    checked = estimator.estimate(profile)
    assert checked.mean_flops > base.mean_flops
    assert "verification_effect_on_accuracy_unmodelled" in checked.flags


# ----------------------------- gate decisions ----------------------------- #
@pytest.fixture(scope="module")
def gate():
    return CostGate.from_traces(make_synthetic_traces(150, seed=42))


def test_baseline_itself_is_rejected_for_no_savings(gate):
    report = gate.evaluate(load_policy()["profiles"]["default"], "baseline")
    assert report.decision == "reject"
    assert any("saving" in r for r in report.reasons)


def test_cheap_but_inaccurate_candidate_is_rejected(gate):
    profile = dict(load_policy()["profiles"]["default"])
    profile["max_new_tokens"] = 64
    report = gate.evaluate(profile, "tiny")
    assert report.decision == "reject"
    assert any("accuracy upper bound" in r for r in report.reasons)


def test_promising_candidate_passes(gate):
    profile = dict(load_policy()["profiles"]["default"])
    profile["early_exit_threshold"] = 0.85
    report = gate.evaluate(profile, "early-exit")
    assert report.decision == "pass", report.reasons
    assert report.projected["relative_savings"] > 0.05
    assert report.projected["break_even_executions_marginal"] > 0


def test_short_horizon_rejects_on_break_even():
    config = CostGateConfig(horizon_executions=1)
    gate = CostGate.from_traces(make_synthetic_traces(150, seed=42), config)
    profile = dict(load_policy()["profiles"]["default"])
    profile["early_exit_threshold"] = 0.85
    report = gate.evaluate(profile)
    assert report.decision == "reject"
    assert any("repay" in r for r in report.reasons)


def test_unavailable_policy_is_configurable():
    library_traces = [t for t in make_synthetic_traces(30, seed=1) if t.reasoning_mode != "long_cot"]
    profile = load_policy()["profiles"]["high_budget"]
    assert CostGate.from_traces(library_traces).evaluate(profile).decision == "pass"
    strict = CostGate.from_traces(library_traces, CostGateConfig(on_unavailable="reject"))
    assert strict.evaluate(profile).decision == "reject"


def test_report_is_strict_json(gate):
    report = gate.evaluate(load_policy()["profiles"]["high_budget"], "expensive")
    text = json.dumps(report.to_dict(), allow_nan=False)
    data = json.loads(text)
    assert data["schema_version"] == "cost-gate-1.0"
    assert data["projected"]["break_even_executions_marginal"] == "inf"


def test_gate_config_from_yaml_and_validation():
    config = CostGateConfig.from_yaml()
    assert config.model.n_params == 440_467_456
    with pytest.raises(ValueError):
        CostGateConfig.from_dict({"allowed_splits": ["locked_holdout"]})
    with pytest.raises(ValueError):
        CostGateConfig.from_dict({"horizon": 5})


def test_prediction_error_against_measurement(gate):
    report = gate.evaluate(load_policy()["profiles"]["low_budget"], "lb")
    est = report.estimate
    error = prediction_error(report, {"accuracy": est["accuracy"], "flops_per_sample": est["mean_flops"]})
    assert error["accuracy_error"] == pytest.approx(0.0)
    assert error["flops_relative_error"] == pytest.approx(0.0)
    assert error["accuracy_within_bounds"] and error["flops_within_bounds"]


# ----------------------------- engine + gate together ----------------------------- #
def test_engine_with_cost_gate_end_to_end():
    policy = load_policy()
    gate = CostGate.from_traces(make_synthetic_traces(120, seed=7))
    space = SearchSpace.from_yaml()
    engine = EvolutionaryDiscoveryEngine(
        space, DiscoveryConfig(population_size=10, offspring_per_generation=5, max_evaluations=30), cost_gate=gate, seed=7
    )
    seeds = seeds_from_policy(policy, {n: gate.estimator.estimate(p).as_metrics() for n, p in policy["profiles"].items()})
    engine.initialize(seeds=seeds)
    engine.run(lambda batch: [gate.estimator.estimate(c.genome).as_metrics() for c in batch])

    for cand in engine.archive.values():
        if cand.origin == "seed":
            assert cand.gate_report is None
        elif cand.status == "gated_out":
            assert cand.gate_report["decision"] == "reject" and cand.gate_report["reasons"]
        elif cand.status == "evaluated":
            assert cand.gate_report["decision"] == "pass"
    best = engine.recommend()
    assert best is not None
    assert best.metrics["flops"] <= next(c for c in engine.archive.values() if c.label == "default").metrics["flops"]
