import random

import pytest

from src.discovery.search_space import (
    GeneSpec,
    SearchSpace,
    genome_hash,
    get_path,
    load_policy,
)


@pytest.fixture(scope="module")
def policy():
    return load_policy()


@pytest.fixture(scope="module")
def space():
    return SearchSpace.from_yaml()


def test_all_baseline_profiles_are_valid_genomes(space, policy):
    for name, profile in policy["profiles"].items():
        assert space.validate(profile) == [], name


def test_random_samples_are_valid_and_follow_policy_schema(space, policy):
    rng = random.Random(0)
    template_keys = set(policy["profiles"]["default"])
    for _ in range(300):
        genome = space.sample(rng)
        assert space.validate(genome) == []
        assert set(genome) == template_keys
        assert set(genome["prompt_scaffold"]) == set(policy["profiles"]["default"]["prompt_scaffold"])


def test_fixed_fields_are_copied_from_template(space, policy):
    genome = space.sample(random.Random(1))
    template = policy["profiles"]["default"]
    assert genome["prompt_scaffold"]["system_template"] == template["prompt_scaffold"]["system_template"]
    assert genome["verification_steps"] == template["verification_steps"]


def test_reasoning_hook_is_derived_from_reasoning_mode(space, policy):
    genome = dict(policy["profiles"]["default"])
    genome["prompt_scaffold"] = dict(genome["prompt_scaffold"])
    genome["reasoning_mode"] = "no_think"
    assert space.validate(genome)  # hook is now inconsistent
    repaired = space.repair(genome)
    assert repaired["prompt_scaffold"]["reasoning_hook"] == "no_think"
    assert space.validate(repaired) == []


def test_repair_clips_and_snaps_values(space, policy):
    genome = dict(policy["profiles"]["default"])
    genome["max_new_tokens"] = 5000
    genome["temperature"] = 0.612
    genome["top_k"] = -3
    repaired = space.repair(genome)
    assert repaired["max_new_tokens"] == 1024
    assert repaired["temperature"] == 0.6
    assert repaired["top_k"] == 5


def test_validate_reports_schema_problems(space, policy):
    genome = dict(policy["profiles"]["default"])
    genome["unexpected"] = 1
    del genome["top_p"]
    errors = space.validate(genome)
    assert any("unexpected" in e for e in errors)
    assert any("top_p" in e for e in errors)


def test_validate_reports_out_of_range_values(space, policy):
    genome = dict(policy["profiles"]["default"])
    genome["max_new_tokens"] = 4096
    assert space.validate(genome)
    assert space.validate(genome, check_bounds=False) == []


def test_genome_hash_ignores_key_order():
    a = {"x": 1, "y": {"b": 2, "a": 3}}
    b = {"y": {"a": 3, "b": 2}, "x": 1}
    assert genome_hash(a) == genome_hash(b)
    assert genome_hash(a) != genome_hash({"x": 2, "y": {"a": 3, "b": 2}})


def test_distance_properties(space):
    rng = random.Random(3)
    a, b = space.sample(rng), space.sample(rng)
    assert space.distance(a, a) == 0.0
    assert space.distance(a, b) == pytest.approx(space.distance(b, a))
    assert 0.0 <= space.distance(a, b) <= 1.0


def test_diff_lists_changed_genes(space, policy):
    before = policy["profiles"]["default"]
    after = space.repair({**before, "max_new_tokens": 256})
    assert space.diff(before, after) == {"max_new_tokens": [512, 256]}


def test_log_scale_gene_round_trip():
    gene = GeneSpec(name="max_new_tokens", type="int", low=64, high=1024, step=32, log_scale=True)
    for value in (64, 256, 512, 1024):
        assert gene.from_unit(gene.to_unit(value)) == value


def test_gene_spec_rejects_bad_definitions():
    with pytest.raises(ValueError):
        GeneSpec(name="g", type="categorical", choices=("only",))
    with pytest.raises(ValueError):
        GeneSpec(name="g", type="float", low=1.0, high=0.5)
    with pytest.raises(ValueError):
        GeneSpec(name="g", type="int", low=0, high=10, log_scale=True)
    with pytest.raises(ValueError):
        GeneSpec(name="g", type="banana")


def test_gene_must_exist_in_template(policy):
    with pytest.raises(ValueError):
        SearchSpace([GeneSpec(name="not_a_field", type="int", low=0, high=3)], policy["profiles"]["default"])


def test_nested_gene_paths_work(policy):
    gene = GeneSpec(name="prompt_scaffold.verification_hook", type="categorical", choices=("disabled", "enabled"))
    space = SearchSpace([gene], policy["profiles"]["default"])
    genome = space.sample(random.Random(0))
    assert get_path(genome, "prompt_scaffold.verification_hook") in ("disabled", "enabled")
