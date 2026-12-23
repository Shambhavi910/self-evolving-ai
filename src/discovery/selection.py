"""Multi-objective selection (NSGA-II style) with constraint handling.

Objective vectors are always *minimised* here; the engine negates objectives
that should be maximised (e.g. accuracy) before calling these functions.

Constraint handling follows Deb's rules (constrained domination):
* a feasible solution (violation == 0) beats an infeasible one;
* between two infeasible solutions the smaller violation wins;
* between two feasible solutions ordinary Pareto dominance decides.
"""

from __future__ import annotations

import math
import random
from typing import Sequence

Vector = Sequence[float]


def dominates(a: Vector, b: Vector) -> bool:
    """True if ``a`` is no worse than ``b`` in every objective and better in at least one."""
    if len(a) != len(b):
        raise ValueError("Objective vectors must have the same length.")
    better = False
    for x, y in zip(a, b):
        if x > y:
            return False
        if x < y:
            better = True
    return better


def constrained_dominates(a: Vector, b: Vector, cv_a: float = 0.0, cv_b: float = 0.0) -> bool:
    if cv_a <= 0.0 and cv_b > 0.0:
        return True
    if cv_a > 0.0 and cv_b <= 0.0:
        return False
    if cv_a > 0.0 and cv_b > 0.0:
        return cv_a < cv_b
    return dominates(a, b)


def non_dominated_sort(objectives: Sequence[Vector], violations: Sequence[float] | None = None) -> list[list[int]]:
    """Split indices into Pareto fronts (front 0 = best). Fast non-dominated sort."""
    n = len(objectives)
    cvs = list(violations) if violations is not None else [0.0] * n
    if len(cvs) != n:
        raise ValueError("violations must match objectives in length.")
    dominated_by: list[list[int]] = [[] for _ in range(n)]
    domination_count = [0] * n
    fronts: list[list[int]] = [[]]
    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if constrained_dominates(objectives[p], objectives[q], cvs[p], cvs[q]):
                dominated_by[p].append(q)
            elif constrained_dominates(objectives[q], objectives[p], cvs[q], cvs[p]):
                domination_count[p] += 1
        if domination_count[p] == 0:
            fronts[0].append(p)
    i = 0
    while fronts[i]:
        nxt: list[int] = []
        for p in fronts[i]:
            for q in dominated_by[p]:
                domination_count[q] -= 1
                if domination_count[q] == 0:
                    nxt.append(q)
        i += 1
        fronts.append(sorted(nxt))
    fronts.pop()
    return fronts


def crowding_distance(objectives: Sequence[Vector], front: Sequence[int]) -> dict[int, float]:
    """Crowding distance of each index in ``front``. Boundary points get ``inf``.

    Larger distance = more isolated = more valuable for diversity.
    """
    distance = {i: 0.0 for i in front}
    if len(front) <= 2:
        return {i: math.inf for i in front}
    n_obj = len(objectives[front[0]])
    for m in range(n_obj):
        ordered = sorted(front, key=lambda i: (objectives[i][m], i))
        low, high = objectives[ordered[0]][m], objectives[ordered[-1]][m]
        distance[ordered[0]] = math.inf
        distance[ordered[-1]] = math.inf
        if high == low:
            continue
        for k in range(1, len(ordered) - 1):
            if math.isinf(distance[ordered[k]]):
                continue
            gap = objectives[ordered[k + 1]][m] - objectives[ordered[k - 1]][m]
            distance[ordered[k]] += gap / (high - low)
    return distance


def split_duplicates(
    objectives: Sequence[Vector], violations: Sequence[float] | None = None
) -> tuple[list[int], list[int]]:
    """Separate the first occurrence of each (objective vector, violation) from exact copies.

    Different configurations can produce identical metrics (e.g. when a gene has no
    measurable effect). Copies add no information to the front, so they are ranked
    after all unique solutions to keep the population diverse.
    """
    cvs = list(violations) if violations is not None else [0.0] * len(objectives)
    seen: set[tuple] = set()
    unique, duplicates = [], []
    for i, (obj, cv) in enumerate(zip(objectives, cvs)):
        key = (tuple(obj), cv)
        if key in seen:
            duplicates.append(i)
        else:
            seen.add(key)
            unique.append(i)
    return unique, duplicates


def _fronts_of(objectives: Sequence[Vector], violations: Sequence[float] | None, indices: list[int]) -> list[list[int]]:
    """Non-dominated fronts of a subset, expressed in the original indices."""
    cvs = list(violations) if violations is not None else [0.0] * len(objectives)
    sub_obj = [objectives[i] for i in indices]
    sub_cv = [cvs[i] for i in indices]
    return [[indices[j] for j in front] for front in non_dominated_sort(sub_obj, sub_cv)]


def rank_and_crowding(
    objectives: Sequence[Vector], violations: Sequence[float] | None = None
) -> tuple[list[int], list[float]]:
    """Per-index Pareto rank and crowding distance. Exact metric copies get the rank
    after the last unique front and zero crowding distance."""
    n = len(objectives)
    ranks = [0] * n
    crowd = [0.0] * n
    unique, duplicates = split_duplicates(objectives, violations)
    fronts = _fronts_of(objectives, violations, unique)
    for r, front in enumerate(fronts):
        cd = crowding_distance(objectives, front)
        for i in front:
            ranks[i] = r
            crowd[i] = cd[i]
    for i in duplicates:
        ranks[i] = len(fronts)
        crowd[i] = 0.0
    return ranks, crowd


def environmental_selection(
    objectives: Sequence[Vector], violations: Sequence[float] | None, mu: int
) -> list[int]:
    """Choose ``mu`` survivors: fill by front, break the last front by crowding distance.
    Exact metric copies are only used if unique solutions run out."""
    if mu <= 0:
        return []
    unique, duplicates = split_duplicates(objectives, violations)
    selected: list[int] = []
    for front in _fronts_of(objectives, violations, unique):
        if len(selected) + len(front) <= mu:
            selected.extend(front)
            if len(selected) == mu:
                break
            continue
        cd = crowding_distance(objectives, front)
        remaining = mu - len(selected)
        selected.extend(sorted(front, key=lambda i: (-cd[i], i))[:remaining])
        break
    if len(selected) < mu:
        selected.extend(duplicates[: mu - len(selected)])
    return sorted(selected)


def tournament_select(
    pool: Sequence[int], ranks: Sequence[int], crowd: Sequence[float], rng: random.Random, size: int = 2
) -> int:
    """Crowded-comparison tournament: lower rank wins, then larger crowding distance."""
    if not pool:
        raise ValueError("Cannot select from an empty pool.")
    contestants = [pool[rng.randrange(len(pool))] for _ in range(max(1, size))]
    return min(contestants, key=lambda i: (ranks[i], -crowd[i], i))
