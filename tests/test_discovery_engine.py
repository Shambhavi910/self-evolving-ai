import json
from types import SimpleNamespace

import pytest

from src.discovery.engine import DiscoveryConfig, EvolutionaryDiscoveryEngine, seeds_from_policy
from src.discovery.proposers import LLMProposer
from src.discovery.search_space import SearchSpace, genome_hash, load_policy
from src.discovery.selection import dominates

MODE_ACCURACY = {"no_think": 0.45, "default": 0.62, "long_cot": 0.66}
MODE_COST = {"no_think": 0.4, "default": 1.0, "long_cot": 1.6}


def fake_metrics(genome):
    """Deterministic stand-in for a real evaluation."""
    mode, budget, threshold = genome["reasoning_mode"], genome["max_new_tokens"], genome["early_exit_threshold"]
    accuracy = MODE_ACCURACY[mode] * min(1.0, (budget / 512) ** 0.3)
    tokens = budget * MODE_COST[mode]
    if threshold is not None:
        tokens *= 0.7
        accuracy -= (1 - threshold) * 0.1
    accuracy = round(max(0.0, min(1.0, accuracy)), 4)
    return {"accuracy": accuracy, "flops": tokens * 1e11, "generated_tokens": int(tokens * 100)}


def evaluate(batch):
    return [fake_metrics(c.genome) for c in batch]


def as_results(batch):
    return [{"candidate_id": c.candidate_id, "metrics": fake_metrics(c.genome)} for c in batch]


@pytest.fixture(scope="module")
def space():
    return SearchSpace.from_yaml()


@pytest.fixture(scope="module")
def policy():
    return load_policy()


def seeds_with_metrics(policy):
    return seeds_from_policy(policy, {name: fake_metrics(p) for name, p in policy["profiles"].items()})


def make_engine(space, seed=3, **overrides):
    values = dict(population_size=8, offspring_per_generation=4, max_generations=6, max_evaluations=40)
    values.update(overrides)
    return EvolutionaryDiscoveryEngine(space, DiscoveryConfig(**values), seed=seed, run_id="test-run")


def test_seed_metrics_skip_evaluation_and_set_floor(space, policy):
    engine = make_engine(space)
    batch = engine.initialize(seeds=seeds_with_metrics(policy))
    assert all(c.origin == "random" for c in batch)
    assert len(batch) == 8 - 3
    assert {c.label for c in engine.population} == {"default", "low_budget", "high_budget"}
    expected_floor = fake_metrics(policy["profiles"]["default"])["accuracy"] - 0.02
    assert engine.accuracy_floor == pytest.approx(expected_floor)


def test_run_respects_budget_and_never_repeats_a_genome(space, policy):
    engine = make_engine(space, max_evaluations=20, max_generations=50)
    engine.initialize(seeds=seeds_with_metrics(policy))
    result = engine.run(evaluate)
    assert engine.evaluations_used <= 20
    assert result["stop_reason"] == "evaluation_budget_exhausted"
    evaluated = [c for c in engine.archive.values() if c.status in ("evaluated", "failed")]
    hashes = [genome_hash(c.genome) for c in evaluated]
    assert len(hashes) == len(set(hashes))


def test_same_seed_gives_identical_search(space, policy):
    runs = []
    for _ in range(2):
        engine = make_engine(space, seed=11)
        engine.initialize(seeds=seeds_with_metrics(policy))
        engine.run(evaluate)
        runs.append(([c.candidate_id for c in engine.archive.values()], [c.candidate_id for c in engine.population]))
    assert runs[0] == runs[1]


def test_different_seeds_explore_differently(space, policy):
    archives = []
    for seed in (1, 2):
        engine = make_engine(space, seed=seed)
        engine.initialize(seeds=seeds_with_metrics(policy))
        engine.run(evaluate)
        archives.append({c.genome_hash for c in engine.archive.values() if c.origin != "seed"})
    assert archives[0] != archives[1]


def test_recommendation_is_cheapest_feasible_candidate(space, policy):
    engine = make_engine(space)
    engine.initialize(seeds=seeds_with_metrics(policy))
    engine.run(evaluate)
    best = engine.recommend()
    assert best is not None
    assert best.metrics["accuracy"] >= engine.accuracy_floor
    feasible = [c for c in engine.population if c.is_feasible]
    assert all(best.metrics["flops"] <= c.metrics["flops"] for c in feasible)


def test_pareto_front_is_non_dominated(space, policy):
    engine = make_engine(space)
    engine.initialize(seeds=seeds_with_metrics(policy))
    engine.run(evaluate)
    vectors = {c.candidate_id: [-c.metrics["accuracy"], c.metrics["flops"]] for c in engine.population if c.is_feasible}
    for cand in engine.pareto_front():
        assert not any(dominates(v, vectors[cand.candidate_id]) for v in vectors.values())


def test_gate_rejections_do_not_use_evaluation_budget(space, policy):
    class RejectLongCot:
        def evaluate(self, genome, candidate_id=None, search_cost_so_far=0.0):
            decision = "reject" if genome["reasoning_mode"] == "long_cot" else "pass"
            return SimpleNamespace(decision=decision, to_dict=lambda: {"decision": decision, "reasons": ["test"]})

    engine = EvolutionaryDiscoveryEngine(
        space, DiscoveryConfig(population_size=8, offspring_per_generation=4, max_evaluations=30), cost_gate=RejectLongCot(), seed=5
    )
    engine.initialize(seeds=seeds_with_metrics(policy))
    engine.run(evaluate)
    gated = [c for c in engine.archive.values() if c.status == "gated_out"]
    evaluated = [c for c in engine.archive.values() if c.status == "evaluated" and c.origin != "seed"]
    assert gated and all(c.genome["reasoning_mode"] == "long_cot" for c in gated)
    assert all(c.genome["reasoning_mode"] != "long_cot" for c in evaluated)
    assert engine.evaluations_used == len(evaluated)


def test_failed_and_invalid_evaluations_are_recorded(space, policy):
    engine = make_engine(space)
    batch = engine.initialize(seeds=seeds_with_metrics(policy))
    results = [{"candidate_id": batch[0].candidate_id, "error": "CUDA out of memory"},
               {"candidate_id": batch[1].candidate_id, "metrics": {"accuracy": 0.5}}]
    results += as_results(batch[2:])
    engine.tell(results)
    assert batch[0].status == "failed" and "memory" in batch[0].error
    assert batch[1].status == "failed" and "flops" in batch[1].error
    assert batch[0] not in engine.population and batch[1] not in engine.population
    assert engine.evaluations_used == len(batch)


def test_tell_rejects_unknown_candidates(space, policy):
    engine = make_engine(space)
    engine.initialize(seeds=seeds_with_metrics(policy))
    with pytest.raises(ValueError):
        engine.tell([{"candidate_id": "nope", "metrics": {"accuracy": 0.5, "flops": 1.0}}])


def test_ask_requires_initial_results_first(space, policy):
    engine = make_engine(space)
    batch = engine.initialize(seeds=seeds_from_policy(policy))  # no metrics -> seeds must be evaluated
    assert {c.label for c in batch if c.origin == "seed"} == {"default", "low_budget", "high_budget"}
    with pytest.raises(RuntimeError):
        engine.ask()
    engine.tell(as_results(batch))
    assert engine.baseline_metrics == fake_metrics(policy["profiles"]["default"])
    assert engine.ask()


def test_invalid_seed_is_rejected(space, policy):
    engine = make_engine(space)
    bad = dict(policy["profiles"]["default"])
    bad.pop("top_k")
    with pytest.raises(ValueError):
        engine.initialize(seeds=[{"name": "bad", "genome": bad}])


def test_checkpoint_resume_matches_uninterrupted_run(space, policy, tmp_path):
    def started():
        engine = make_engine(space, seed=9, max_generations=10, max_evaluations=100)
        engine.tell(as_results(engine.initialize(seeds=seeds_with_metrics(policy))))
        return engine

    full = started()
    for _ in range(4):
        full.tell(as_results(full.ask()))

    part = started()
    for _ in range(2):
        part.tell(as_results(part.ask()))
    part.save_checkpoint(tmp_path / "checkpoint.json")
    resumed = EvolutionaryDiscoveryEngine.load_checkpoint(tmp_path / "checkpoint.json", space)
    for _ in range(2):
        resumed.tell(as_results(resumed.ask()))

    assert [c.candidate_id for c in resumed.population] == [c.candidate_id for c in full.population]
    assert resumed.evaluations_used == full.evaluations_used
    assert resumed.search_cost == pytest.approx(full.search_cost)
    assert resumed.operator_probs == pytest.approx(full.operator_probs)


def test_logs_are_versioned_strict_json(space, policy, tmp_path):
    engine = make_engine(space, max_generations=2, output_dir=str(tmp_path))
    engine.initialize(seeds=seeds_with_metrics(policy))
    engine.run(evaluate)
    run_dir = tmp_path / "test-run"
    for name in ("step_001.json", "final.json", "checkpoint.json"):
        text = (run_dir / name).read_text(encoding="utf-8")
        data = json.loads(text, parse_constant=lambda c: pytest.fail(f"non-strict JSON constant {c}"))
        assert data["schema_version"] == "discovery-1.0"
        assert data["run_id"] == "test-run"
    final = json.loads((run_dir / "final.json").read_text(encoding="utf-8"))
    assert final["seed"] == 3 and final["archive"] and final["search_space"]["genes"]


def test_search_cost_adds_up_evaluated_flops(space, policy):
    engine = make_engine(space)
    engine.initialize(seeds=seeds_with_metrics(policy))
    engine.run(evaluate)
    told = [c for c in engine.archive.values() if c.status in ("evaluated", "failed") and c.origin != "seed"]
    assert engine.search_cost == pytest.approx(sum(c.metrics["flops"] for c in told if c.metrics))


def test_hints_become_first_candidates(space, policy):
    engine = make_engine(space)
    batch = engine.initialize(seeds=seeds_with_metrics(policy), hints=[{"field": "max_new_tokens", "value": 256}])
    hinted = [c for c in batch if c.origin == "hint"]
    assert len(hinted) == 1 and hinted[0].genome["max_new_tokens"] == 256
    baseline = next(c for c in engine.population if c.label == "default")
    assert hinted[0].parent_ids == [baseline.candidate_id]


def test_llm_proposals_enter_the_search(space, policy):
    proposer = LLMProposer(lambda prompt: '[{"max_new_tokens": 128}]', space)
    engine = EvolutionaryDiscoveryEngine(
        space, DiscoveryConfig(population_size=6, llm_every_n_generations=1), llm_proposer=proposer, seed=4
    )
    engine.tell(as_results(engine.initialize(seeds=seeds_with_metrics(policy))))
    batch = engine.ask()
    llm = [c for c in batch if c.origin == "llm"]
    assert llm and llm[0].genome["max_new_tokens"] == 128


def test_broken_llm_does_not_stop_the_search(space, policy):
    def broken(prompt):
        raise RuntimeError("API down")

    engine = EvolutionaryDiscoveryEngine(
        space, DiscoveryConfig(population_size=6, llm_every_n_generations=1), llm_proposer=LLMProposer(broken, space), seed=4
    )
    engine.tell(as_results(engine.initialize(seeds=seeds_with_metrics(policy))))
    assert engine.ask()
    assert any("API down" in r["reason"] for r in engine.rejected_proposals)


def test_operator_probabilities_stay_a_valid_distribution(space, policy):
    engine = make_engine(space)
    engine.initialize(seeds=seeds_with_metrics(policy))
    engine.run(evaluate)
    probs = engine.operator_probs
    assert sum(probs.values()) == pytest.approx(1.0)
    assert all(p >= engine.config.operator_probability_floor - 1e-12 for p in probs.values())
    assert 0.0 <= engine.population_diversity() <= 1.0


def test_config_validation_and_yaml_loading():
    with pytest.raises(ValueError):
        DiscoveryConfig(objectives=[{"metric": "accuracy", "goal": "biggest"}])
    with pytest.raises(ValueError):
        DiscoveryConfig.from_dict({"population_sizee": 10})
    with pytest.raises(ValueError):
        DiscoveryConfig(operator_probabilities={"teleport": 1.0})
    config = DiscoveryConfig.from_yaml()
    assert config.objectives[0]["metric"] == "accuracy"
