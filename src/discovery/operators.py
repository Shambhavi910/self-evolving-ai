"""Variation operators: mutation and crossover (Section 6.2, steps 4-5)."""

from __future__ import annotations

import copy
import random
from typing import Any

from .search_space import GeneSpec, SearchSpace, canonical_json, get_path, set_path


def mutate_value(
    gene: GeneSpec,
    value: Any,
    rng: random.Random,
    sigma: float = 0.15,
    null_toggle_prob: float = 0.2,
) -> Any:
    """Return a new value for one gene.

    * categorical: switch to a different choice;
    * nullable numeric (e.g. ``early_exit_threshold``): sometimes switch on/off;
    * numeric: Gaussian step of ``sigma`` in normalised [0, 1] space
      (log space for ``log_scale`` genes such as token budgets), snapped to the grid.
    """
    if gene.type == "categorical":
        options = [choice for choice in gene.choices if choice != value]
        return rng.choice(options) if options else value
    if value is None:
        return gene.sample(rng, allow_null=False)
    if gene.nullable and rng.random() < null_toggle_prob:
        return None
    unit = gene.to_unit(value) + rng.gauss(0.0, sigma)
    new = gene.from_unit(unit)
    if new == value and gene.step:
        direction = 1 if rng.random() < 0.5 else -1
        new = gene.clip(value + direction * gene.step)
        if new == value:
            new = gene.clip(value - direction * gene.step)
    return new


def mutate(
    genome: dict,
    space: SearchSpace,
    rng: random.Random,
    rate: float | None = None,
    sigma: float = 0.15,
    null_toggle_prob: float = 0.2,
) -> tuple[dict, dict]:
    """Mutate each gene with probability ``rate`` (default 1 / number of genes).

    At least one gene always changes, so the child differs from its parent.
    Returns ``(child, changes)``.
    """
    names = space.gene_names
    rate = (1.0 / len(names)) if rate is None else rate
    chosen = [name for name in names if rng.random() < rate]
    if not chosen:
        chosen = [rng.choice(names)]

    child = copy.deepcopy(genome)
    for name in chosen:
        gene = space.gene(name)
        set_path(child, name, mutate_value(gene, get_path(child, name), rng, sigma, null_toggle_prob))
    child = space.repair(child)

    attempts = 0
    while canonical_json(child) == canonical_json(genome) and attempts < 10:
        attempts += 1
        name = rng.choice(names)
        gene = space.gene(name)
        set_path(child, name, mutate_value(gene, get_path(child, name), rng, max(sigma, 0.3), null_toggle_prob))
        child = space.repair(child)
    return child, space.diff(genome, child)


def crossover(parent_a: dict, parent_b: dict, space: SearchSpace, rng: random.Random) -> tuple[dict, dict]:
    """Uniform crossover: each gene is taken from either parent with probability 0.5.

    Works for mixed categorical/numeric genes. Derived fields are recomputed by
    ``repair`` so the child stays consistent. Returns ``(child, changes vs parent_a)``.
    """
    child = copy.deepcopy(parent_a)
    for name in space.gene_names:
        source = parent_a if rng.random() < 0.5 else parent_b
        set_path(child, name, copy.deepcopy(get_path(source, name)))
    child = space.repair(child)
    return child, space.diff(parent_a, child)
