"""Candidate record used by the Evolutionary Discovery Engine."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from typing import Any

# Where a candidate came from.
ORIGINS = ("seed", "random", "immigrant", "mutation", "crossover", "hint", "llm")

# Life cycle: proposed -> (gated_out | pending) -> (evaluated | failed)
STATUSES = ("proposed", "gated_out", "pending", "evaluated", "failed")


@dataclass
class Candidate:
    """One proposed configuration and everything we learned about it."""

    candidate_id: str
    genome: dict
    genome_hash: str
    generation: int
    origin: str
    parent_ids: list[str] = field(default_factory=list)
    changes: dict = field(default_factory=dict)
    label: str | None = None
    status: str = "proposed"
    metrics: dict | None = None
    gate_report: dict | None = None
    error: str | None = None
    search_cost: float = 0.0
    constraint_violation: float = 0.0
    rank: int | None = None
    crowding: float | None = None
    in_population: bool = False

    def __post_init__(self) -> None:
        if self.origin not in ORIGINS:
            raise ValueError(f"Unknown origin '{self.origin}'. Expected one of {ORIGINS}.")
        if self.status not in STATUSES:
            raise ValueError(f"Unknown status '{self.status}'. Expected one of {STATUSES}.")

    @property
    def is_feasible(self) -> bool:
        return self.constraint_violation <= 0.0

    def to_dict(self) -> dict[str, Any]:
        crowding = self.crowding
        if crowding is not None and math.isinf(crowding):
            crowding = "inf"
        return {
            "candidate_id": self.candidate_id,
            "label": self.label,
            "generation": self.generation,
            "origin": self.origin,
            "parent_ids": list(self.parent_ids),
            "changes": copy.deepcopy(self.changes),
            "status": self.status,
            "genome": copy.deepcopy(self.genome),
            "genome_hash": self.genome_hash,
            "metrics": copy.deepcopy(self.metrics),
            "gate_report": copy.deepcopy(self.gate_report),
            "error": self.error,
            "search_cost": self.search_cost,
            "constraint_violation": self.constraint_violation,
            "rank": self.rank,
            "crowding": crowding,
            "in_population": self.in_population,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "Candidate":
        values = dict(data)
        if values.get("crowding") == "inf":
            values["crowding"] = math.inf
        return cls(**values)
