import math
import random

import pytest

from src.discovery.operators import crossover, mutate
from src.discovery.proposers import LLMProposer, ProposalContext, apply_hint, normalize_hints
from src.discovery.search_space import SearchSpace, canonical_json, load_policy
from src.discovery.selection import (
    constrained_dominates,
    crowding_distance,
    dominates,
    environmental_selection,
    non_dominated_sort,
    rank_and_crowding,
    split_duplicates,
    tournament_select,
)


@pytest.fixture(scope="module")
def space():
    return SearchSpace.from_yaml()


@pytest.fixture(scope="module")
def base():
    return load_policy()["profiles"]["default"]


# ----------------------------- mutation / crossover ----------------------------- #
def test_mutation_always_changes_and_stays_valid(space, base):
    rng = random.Random(0)
    for _ in range(200):
        child, changes = mutate(base, space, rng)
        assert changes
        assert canonical_json(child) != canonical_json(base)
        assert space.validate(child) == []


def test_mutation_is_reproducible(space, base):
    assert mutate(base, space, random.Random(7)) == mutate(base, space, random.Random(7))


def test_crossover_takes_each_gene_from_a_parent(space):
    rng = random.Random(1)
    a, b = space.sample(rng), space.sample(rng)
    for _ in range(50):
        child, _ = crossover(a, b, space, rng)
        assert space.validate(child) == []
        for name in space.gene_names:
            assert child[name] in (a[name], b[name])


# ----------------------------- hints / LLM proposer ----------------------------- #
def test_hint_set_value(space, base):
    child, changes = apply_hint(base, {"field": "max_new_tokens", "value": 256}, space)
    assert child["max_new_tokens"] == 256 and changes == {"max_new_tokens": [512, 256]}


def test_hint_direction_uses_factor_and_snaps(space, base):
    child, _ = apply_hint(base, {"field": "max_new_tokens", "direction": "decrease"}, space)
    assert child["max_new_tokens"] == 384  # 512 * 0.75


def test_hint_combined_changes(space, base):
    child, changes = apply_hint(base, {"changes": {"reasoning_mode": "no_think", "max_new_tokens": 256}}, space)
    assert child["prompt_scaffold"]["reasoning_hook"] == "no_think"
    assert set(changes) == {"reasoning_mode", "max_new_tokens"}


def test_bad_hints_raise(space, base):
    with pytest.raises(ValueError):
        apply_hint(base, {"field": "not_a_gene", "value": 1}, space)
    with pytest.raises(ValueError):
        apply_hint(base, {"field": "reasoning_mode", "direction": "increase"}, space)
    with pytest.raises(ValueError):
        apply_hint(base, {"field": "reasoning_mode", "value": "turbo"}, space)


def test_normalize_hints_accepts_simple_mapping():
    assert normalize_hints({"max_new_tokens": 256}) == [{"field": "max_new_tokens", "value": 256}]


def test_llm_proposer_parses_valid_and_rejects_invalid(space, base):
    reply = """Here you go:
```json
[{"max_new_tokens": 256},
 {"reasoning_mode": "turbo"},
 {"not_a_gene": 3},
 {"early_exit_threshold": 0.9, "max_new_tokens": 384}]
```"""
    proposer = LLMProposer(lambda prompt: reply, space)
    proposals, rejected = proposer.propose(ProposalContext(base_genome=base, max_candidates=4))
    assert [p[0]["max_new_tokens"] for p in proposals] == [256, 384]
    assert proposals[1][0]["early_exit_threshold"] == 0.9
    assert len(rejected) == 2


def test_llm_prompt_contains_required_context(space, base):
    proposer = LLMProposer(lambda prompt: "[]", space)
    context = ProposalContext(
        base_genome=base,
        metrics={"accuracy": 0.5},
        task_description="GSM8K",
        inefficiencies=["long reasoning after the answer"],
        history=[{"changes": {"max_new_tokens": [512, 256]}, "outcome": "accuracy dropped"}],
    )
    prompt = proposer.build_prompt(context)
    for text in ("GSM8K", "long reasoning after the answer", "accuracy dropped", "max_new_tokens", "reasoning_mode"):
        assert text in prompt


def test_llm_unparseable_reply_is_rejected(space, base):
    proposer = LLMProposer(lambda prompt: "I think you should lower the budget.", space)
    proposals, rejected = proposer.propose(ProposalContext(base_genome=base))
    assert proposals == [] and rejected


# ----------------------------- selection ----------------------------- #
def test_dominates():
    assert dominates([1, 1], [2, 2])
    assert dominates([1, 2], [1, 3])
    assert not dominates([1, 3], [2, 2])
    assert not dominates([1, 1], [1, 1])


def test_constrained_domination_prefers_feasible():
    assert constrained_dominates([9, 9], [0, 0], cv_a=0.0, cv_b=0.1)
    assert constrained_dominates([9, 9], [0, 0], cv_a=0.05, cv_b=0.1)
    assert not constrained_dominates([0, 0], [9, 9], cv_a=0.1, cv_b=0.0)


def test_non_dominated_sort_known_fronts():
    objectives = [[1, 5], [2, 3], [4, 1], [3, 4], [5, 5]]
    assert non_dominated_sort(objectives) == [[0, 1, 2], [3], [4]]


def test_crowding_distance_boundaries_are_infinite():
    objectives = [[1, 5], [2, 3], [4, 1]]
    cd = crowding_distance(objectives, [0, 1, 2])
    assert math.isinf(cd[0]) and math.isinf(cd[2]) and cd[1] > 0


def test_environmental_selection_keeps_first_front():
    objectives = [[1, 5], [2, 3], [4, 1], [3, 4], [5, 5]]
    assert environmental_selection(objectives, None, 3) == [0, 1, 2]
    assert environmental_selection(objectives, None, 4) == [0, 1, 2, 3]


def test_metric_copies_rank_after_unique_solutions():
    objectives = [[1, 5], [1, 5], [4, 1]]
    unique, duplicates = split_duplicates(objectives)
    assert unique == [0, 2] and duplicates == [1]
    ranks, crowd = rank_and_crowding(objectives)
    assert ranks == [0, 1, 0] and crowd[1] == 0.0
    assert environmental_selection(objectives, None, 2) == [0, 2]


def test_tournament_prefers_lower_rank():
    rng = random.Random(0)
    wins = [tournament_select([0, 1], [0, 1], [1.0, 1.0], rng, size=2) for _ in range(100)]
    assert wins.count(0) > wins.count(1)
