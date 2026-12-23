"""Evolutionary Discovery Engine (Section 8.3).

Generates and evolves alternative inference configurations:

* generate candidate configurations (random, hints, LLM proposals);
* mutation and crossover;
* maintain a candidate population (NSGA-II, multi-objective: Section 7.2);
* select promising candidates (constrained Pareto ranking, accuracy floor: Section 7.1);
* preserve diversity (crowding distance, duplicate filtering, random immigrants);
* guide future generations with evaluation feedback (adaptive operator probabilities).

The engine uses an *ask/tell* interface so it does not depend on how candidates
are evaluated::

    engine = EvolutionaryDiscoveryEngine(space, config, cost_gate=gate, seed=42)
    batch = engine.initialize(seeds=seeds_from_policy(policy, phase2_metrics))
    if batch:
        engine.tell(evaluate(batch))          # Verification Engine / integration harness
    while not engine.is_done():
        batch = engine.ask()                  # already pre-screened by the Q3 Cost Gate
        if not batch:
            break
        engine.tell(evaluate(batch))
    engine.finalize()
    best = engine.recommend()

``evaluate`` must return, for each candidate, ``{"candidate_id": ..., "metrics": {...}}``
or ``{"candidate_id": ..., "error": "..."}``. Metrics use the same names as the
Verification Engine (``accuracy``, ``flops``, ``generated_tokens``, ...).
``flops`` should be the *total* FLOPs spent evaluating that candidate, so the
engine can add it to the cumulative search cost (C_evolution, FR-15).
"""

from __future__ import annotations

import copy
import json
import math
import random
from dataclasses import asdict, dataclass, field, fields
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Protocol

import yaml

from .candidate import ORIGINS, Candidate
from .operators import crossover, mutate
from .proposers import LLMProposer, ProposalContext, apply_hint, normalize_hints
from .search_space import PROJECT_ROOT, SearchSpace, genome_hash
from .selection import environmental_selection, rank_and_crowding, tournament_select

SCHEMA_VERSION = "discovery-1.0"
OPERATORS = ("mutation", "crossover", "immigrant")
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "discovery.yaml"


class CostGateLike(Protocol):
    """Anything with this method can be used as the pre-evaluation gate."""

    def evaluate(self, genome: dict, candidate_id: str | None = None, search_cost_so_far: float = 0.0) -> Any: ...


def json_safe(obj: Any) -> Any:
    """Make an object strict-JSON serialisable (inf/nan become strings)."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {str(key): json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(value) for value in obj]
    return obj


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as handle:
        json.dump(json_safe(data), handle, indent=2, allow_nan=False)
    tmp.replace(path)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def seeds_from_policy(policy: dict, metrics_by_profile: dict | None = None) -> list[dict]:
    """Turn every profile in ``baseline_policy.yaml`` into a seed.

    ``metrics_by_profile`` lets you attach the Phase 2 baseline metrics, so those
    profiles are not evaluated again (and do not count as search cost).
    """
    metrics_by_profile = metrics_by_profile or {}
    return [
        {"name": name, "genome": copy.deepcopy(profile), "metrics": metrics_by_profile.get(name)}
        for name, profile in policy["profiles"].items()
    ]


# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #
@dataclass
class DiscoveryConfig:
    population_size: int = 12
    offspring_per_generation: int = 6
    max_generations: int = 10
    max_evaluations: int = 60
    operator_probabilities: dict = field(
        default_factory=lambda: {"mutation": 0.6, "crossover": 0.3, "immigrant": 0.1}
    )
    adaptive_operators: bool = True
    operator_probability_floor: float = 0.1
    mutation_rate: float | None = None
    mutation_sigma: float = 0.15
    null_toggle_prob: float = 0.2
    tournament_size: int = 2
    max_proposal_attempts: int = 60
    objectives: list = field(
        default_factory=lambda: [{"metric": "accuracy", "goal": "max"}, {"metric": "flops", "goal": "min"}]
    )
    accuracy_metric: str = "accuracy"
    accuracy_margin: float = 0.02
    search_cost_metric: str = "flops"
    llm_every_n_generations: int = 0
    llm_max_proposals: int = 3
    seed: int | None = None
    output_dir: str | None = None

    def __post_init__(self) -> None:
        if self.population_size < 2:
            raise ValueError("population_size must be at least 2.")
        if self.offspring_per_generation < 1:
            raise ValueError("offspring_per_generation must be at least 1.")
        if self.max_generations < 0 or self.max_evaluations < 0:
            raise ValueError("max_generations and max_evaluations cannot be negative.")
        unknown = set(self.operator_probabilities) - set(OPERATORS)
        if unknown:
            raise ValueError(f"Unknown operators {sorted(unknown)}; expected {OPERATORS}.")
        probs = [self.operator_probabilities.get(op, 0.0) for op in OPERATORS]
        if any(p < 0 for p in probs) or sum(probs) <= 0:
            raise ValueError("Operator probabilities must be non-negative and not all zero.")
        active = sum(1 for p in probs if p > 0)
        if not 0.0 <= self.operator_probability_floor * active <= 1.0:
            raise ValueError("operator_probability_floor is too large for the number of operators.")
        if self.mutation_rate is not None and not 0.0 < self.mutation_rate <= 1.0:
            raise ValueError("mutation_rate must be in (0, 1] or null.")
        if self.mutation_sigma <= 0:
            raise ValueError("mutation_sigma must be positive.")
        if self.tournament_size < 1:
            raise ValueError("tournament_size must be at least 1.")
        if not self.objectives:
            raise ValueError("At least one objective is required.")
        for objective in self.objectives:
            if not isinstance(objective, dict) or objective.get("goal") not in ("min", "max") or not objective.get("metric"):
                raise ValueError(f"Invalid objective {objective!r}; use {{metric: name, goal: min|max}}.")
        if self.accuracy_margin < 0:
            raise ValueError("accuracy_margin cannot be negative.")

    @classmethod
    def from_dict(cls, data: dict) -> "DiscoveryConfig":
        allowed = {f.name for f in fields(cls)}
        values = {k: v for k, v in data.items() if k != "discovery_version"}
        unknown = set(values) - allowed
        if unknown:
            raise ValueError(f"Unknown discovery config keys: {sorted(unknown)}")
        return cls(**values)

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> "DiscoveryConfig":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})

    def to_dict(self) -> dict:
        return asdict(self)


# --------------------------------------------------------------------------- #
# Engine
# --------------------------------------------------------------------------- #
class EvolutionaryDiscoveryEngine:
    """Population-based search over inference configurations."""

    def __init__(
        self,
        space: SearchSpace,
        config: DiscoveryConfig | None = None,
        cost_gate: CostGateLike | None = None,
        llm_proposer: LLMProposer | None = None,
        seed: int | None = None,
        run_id: str | None = None,
    ) -> None:
        self.space = space
        self.config = config or DiscoveryConfig()
        self.cost_gate = cost_gate
        self.llm_proposer = llm_proposer
        if seed is None:
            seed = self.config.seed if self.config.seed is not None else 42
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.run_id = run_id or f"disc-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-s{self.seed}"

        self.generation = 0
        self.tell_count = 0
        self.archive: dict[str, Candidate] = {}
        self.population: list[Candidate] = []
        self.pending: dict[str, Candidate] = {}
        self.queue: list[dict] = []
        total = sum(self.config.operator_probabilities.get(op, 0.0) for op in OPERATORS)
        self.operator_probs = {op: self.config.operator_probabilities.get(op, 0.0) / total for op in OPERATORS}
        self.operator_stats = {
            origin: {"proposed": 0, "gated_out": 0, "evaluated": 0, "failed": 0, "survived": 0} for origin in ORIGINS
        }
        self.evaluations_used = 0
        self.search_cost = 0.0
        self.duplicates_skipped = 0
        self.baseline_metrics: dict | None = None
        self.baseline_candidate_id: str | None = None
        self.accuracy_floor: float | None = None
        self.task_description = ""
        self.inefficiencies: list[str] = []
        self.history: list[dict] = []
        self.rejected_proposals: list[dict] = []
        self.stop_reason: str | None = None
        self._initialized = False
        self._llm_generation = -1
        self._gated_since_log: list[str] = []

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def initialize(
        self,
        seeds: Any = None,
        baseline_metrics: dict | None = None,
        baseline_seed: str | None = "default",
        hints: Any = None,
        n_random: int | None = None,
        task_description: str = "",
        inefficiencies: list[str] | None = None,
    ) -> list[Candidate]:
        """Create the initial population and return the candidates that still need evaluation.

        * ``seeds``: baseline profiles and/or configurations retrieved from
          Evolutionary Memory (cross-task transfer). Seeds that already carry
          metrics go straight into the population and are not re-evaluated.
          Seeds bypass the Cost Gate because they are reference points.
        * ``baseline_metrics``: metrics of the stable baseline (sets the accuracy
          floor = baseline accuracy - ``accuracy_margin``). If omitted, the metrics
          of the seed called ``baseline_seed`` are used once known.
        * ``hints``: suggested changes from the Self-Analysis Engine.
        """
        if self._initialized:
            raise RuntimeError("initialize() can only be called once per engine.")
        self._initialized = True
        self.task_description = task_description
        self.inefficiencies = list(inefficiencies or [])

        seed_items = self._normalize_seeds(seeds)
        budget = self._remaining_budget()
        batch: list[Candidate] = []
        baseline_genome, baseline_id = None, None
        for item in seed_items:
            errors = self.space.validate(item["genome"], check_bounds=False)
            if errors:
                raise ValueError(f"Seed '{item['name']}' does not follow the policy schema: {errors}")
            cand = self._register(item["genome"], "seed", [], {}, generation=0, label=item["name"])
            if cand is None:
                self.duplicates_skipped += 1
                continue
            if item["name"] == baseline_seed:
                baseline_genome, baseline_id = cand.genome, cand.candidate_id
            if item.get("metrics") is not None:
                problems = self._metric_problems(item["metrics"])
                if problems:
                    raise ValueError(f"Seed '{item['name']}' has invalid metrics: {problems}")
                cand.metrics = dict(item["metrics"])
                cand.status = "evaluated"
                self.operator_stats["seed"]["evaluated"] += 1
                self.population.append(cand)
            elif budget > 0:
                cand.status = "pending"
                self.pending[cand.candidate_id] = cand
                batch.append(cand)
                budget -= 1
        self.baseline_candidate_id = baseline_id

        if baseline_metrics is not None:
            self._set_baseline(baseline_metrics)
        elif baseline_id is not None:
            baseline = self._candidate_by_id(baseline_id)
            if baseline is not None and baseline.metrics is not None:
                self._set_baseline(baseline.metrics)
        if self.population:
            self._merge([])

        if hints:
            base = baseline_genome or (seed_items[0]["genome"] if seed_items else self.space.template)
            self.add_hints(hints, base_genome=base, parent_id=baseline_id)

        if n_random is None:
            n_random = max(0, self.config.population_size - len(seed_items) - len(self.queue))
        batch.extend(self._propose_batch(len(self.queue) + n_random, generation=0, initial=True))
        return batch

    def ask(self, n: int | None = None) -> list[Candidate]:
        """Propose the next generation of candidates (already screened by the Cost Gate)."""
        if not self._initialized:
            raise RuntimeError("Call initialize() before ask().")
        if not self.population and self.pending:
            raise RuntimeError("Report the initial batch with tell() before asking for offspring.")
        if self.is_done():
            return []
        n = self.config.offspring_per_generation if n is None else n
        next_generation = self.generation + 1
        self._maybe_request_llm(next_generation)
        batch = self._propose_batch(n, generation=next_generation, initial=False)
        if batch:
            self.generation = next_generation
        elif not self.pending:
            self.stop_reason = self.stop_reason or "no_new_candidates"
        return batch

    def tell(self, results: Any) -> list[Candidate]:
        """Report evaluation results and update the population. Returns the told candidates."""
        entries = self._normalize_results(results)
        told: list[Candidate] = []
        for cid, metrics, error in entries:
            cand = self.pending.pop(cid, None)
            if cand is None:
                raise ValueError(f"'{cid}' is not a pending candidate (unknown or already reported).")
            self.evaluations_used += 1
            cost = self._extract_cost(metrics)
            cand.search_cost = cost
            self.search_cost += cost
            if error is None:
                problems = self._metric_problems(metrics)
                if problems:
                    error = "invalid metrics: " + "; ".join(problems)
            if error is not None:
                cand.status = "failed"
                cand.error = str(error)
                self.operator_stats[cand.origin]["failed"] += 1
            else:
                cand.metrics = dict(metrics)
                cand.status = "evaluated"
                self.operator_stats[cand.origin]["evaluated"] += 1
                if cand.candidate_id == self.baseline_candidate_id and self.baseline_metrics is None:
                    self._set_baseline(cand.metrics)
            told.append(cand)

        new = [c for c in told if c.status == "evaluated"]
        self._merge(new)
        for cand in new:
            if cand.in_population:
                self.operator_stats[cand.origin]["survived"] += 1
        self._update_operator_probs()
        self.tell_count += 1
        summary = self._summary_row(told)
        self.history.append(summary)
        self._write_step(summary, told)
        self.is_done()
        return told

    def run(self, evaluate_fn: Callable[[list[Candidate]], list[Any]]) -> dict:
        """Convenience loop. ``evaluate_fn(batch)`` returns one item per candidate, in order:
        a metrics dict, ``{"metrics": {...}}`` or ``{"error": "..."}``."""
        if not self._initialized:
            raise RuntimeError("Call initialize() before run().")
        if self.pending:
            self.tell(self._evaluate(evaluate_fn, list(self.pending.values())))
        while not self.is_done():
            batch = self.ask()
            if not batch:
                break
            self.tell(self._evaluate(evaluate_fn, batch))
        self.finalize()
        return self.result()

    def is_done(self) -> bool:
        if self.evaluations_used + len(self.pending) >= self.config.max_evaluations:
            self.stop_reason = self.stop_reason or "evaluation_budget_exhausted"
            return True
        if self.generation >= self.config.max_generations:
            self.stop_reason = self.stop_reason or "max_generations_reached"
            return True
        return False

    def add_hints(self, hints: Any, base_genome: dict | None = None, parent_id: str | None = None) -> int:
        """Queue candidates built from Self-Analysis suggestions. Returns how many were queued."""
        if base_genome is None:
            best = self.recommend()
            if best is not None:
                base_genome, parent_id = best.genome, best.candidate_id
            else:
                baseline = self._candidate_by_id(self.baseline_candidate_id) if self.baseline_candidate_id else None
                base_genome = baseline.genome if baseline else self.space.template
                parent_id = baseline.candidate_id if baseline else None
        queued = 0
        for hint in normalize_hints(hints):
            try:
                child, changes = apply_hint(base_genome, hint, self.space)
            except ValueError as exc:
                self.rejected_proposals.append({"origin": "hint", "hint": hint, "reason": str(exc)})
                continue
            if not changes:
                self.rejected_proposals.append({"origin": "hint", "hint": hint, "reason": "no effective change"})
                continue
            self.queue.append(
                {"genome": child, "origin": "hint", "parents": [parent_id] if parent_id else [], "changes": changes}
            )
            queued += 1
        return queued

    def pareto_front(self) -> list[Candidate]:
        """Non-dominated candidates of the current population (feasible ones if any exist)."""
        front = [c for c in self.population if c.rank == 0]
        feasible = [c for c in front if c.is_feasible]
        return sorted(feasible or front, key=self._cost_key)

    def recommend(self) -> Candidate | None:
        """Cheapest feasible candidate (accuracy within the margin of the baseline)."""
        feasible = [c for c in self.population if c.is_feasible]
        if not feasible:
            return None
        return min(feasible, key=self._cost_key)

    def population_diversity(self) -> float:
        pop = self.population
        if len(pop) < 2:
            return 0.0
        total, pairs = 0.0, 0
        for i in range(len(pop)):
            for j in range(i + 1, len(pop)):
                total += self.space.distance(pop[i].genome, pop[j].genome)
                pairs += 1
        return total / pairs

    def result(self) -> dict:
        best = self.recommend()
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "seed": self.seed,
            "stop_reason": self.stop_reason,
            "generation": self.generation,
            "evaluations_used": self.evaluations_used,
            "search_cost": self.search_cost,
            "search_cost_metric": self.config.search_cost_metric,
            "duplicates_skipped": self.duplicates_skipped,
            "gated_out_total": sum(1 for c in self.archive.values() if c.status == "gated_out"),
            "baseline_metrics": copy.deepcopy(self.baseline_metrics),
            "accuracy_floor": self.accuracy_floor,
            "recommended": best.to_dict() if best else None,
            "pareto_front": [c.to_dict() for c in self.pareto_front()],
            "population": [c.to_dict() for c in self.population],
            "operator_probabilities": dict(self.operator_probs),
            "operator_stats": copy.deepcopy(self.operator_stats),
            "rejected_proposals": copy.deepcopy(self.rejected_proposals),
            "history": copy.deepcopy(self.history),
        }

    def finalize(self) -> dict:
        """Write ``final.json`` (and the checkpoint) if an output directory is configured."""
        result = self.result()
        out_dir = self._run_dir()
        if out_dir is not None:
            result["config"] = self.config.to_dict()
            result["search_space"] = self.space.describe()
            result["archive"] = [c.to_dict() for c in self.archive.values()]
            _write_json(out_dir / "final.json", result)
            self.save_checkpoint(out_dir / "checkpoint.json")
        return result

    # ------------------------------------------------------------------ #
    # Checkpointing (Colab sessions disconnect)
    # ------------------------------------------------------------------ #
    def state_dict(self) -> dict:
        version, internal, gauss_next = self.rng.getstate()
        return {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "seed": self.seed,
            "config": self.config.to_dict(),
            "search_space": self.space.describe(),
            "rng_state": [version, list(internal), gauss_next],
            "generation": self.generation,
            "tell_count": self.tell_count,
            "evaluations_used": self.evaluations_used,
            "search_cost": self.search_cost,
            "duplicates_skipped": self.duplicates_skipped,
            "archive": [c.to_dict() for c in self.archive.values()],
            "population_ids": [c.candidate_id for c in self.population],
            "pending_ids": list(self.pending),
            "queue": copy.deepcopy(self.queue),
            "operator_probs": dict(self.operator_probs),
            "operator_stats": copy.deepcopy(self.operator_stats),
            "baseline_metrics": copy.deepcopy(self.baseline_metrics),
            "baseline_candidate_id": self.baseline_candidate_id,
            "accuracy_floor": self.accuracy_floor,
            "task_description": self.task_description,
            "inefficiencies": list(self.inefficiencies),
            "history": copy.deepcopy(self.history),
            "rejected_proposals": copy.deepcopy(self.rejected_proposals),
            "stop_reason": self.stop_reason,
            "initialized": self._initialized,
            "llm_generation": self._llm_generation,
            "gated_since_log": list(self._gated_since_log),
        }

    def save_checkpoint(self, path: str | Path) -> None:
        _write_json(Path(path), self.state_dict())

    @classmethod
    def load_checkpoint(
        cls,
        path: str | Path,
        space: SearchSpace,
        cost_gate: CostGateLike | None = None,
        llm_proposer: LLMProposer | None = None,
        config: DiscoveryConfig | None = None,
    ) -> "EvolutionaryDiscoveryEngine":
        with open(path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
        if state.get("schema_version") != SCHEMA_VERSION:
            raise ValueError(f"Unsupported checkpoint version {state.get('schema_version')!r}.")
        engine = cls(
            space,
            config or DiscoveryConfig.from_dict(state["config"]),
            cost_gate=cost_gate,
            llm_proposer=llm_proposer,
            seed=state["seed"],
            run_id=state["run_id"],
        )
        version, internal, gauss_next = state["rng_state"]
        engine.rng.setstate((version, tuple(internal), gauss_next))
        engine.generation = state["generation"]
        engine.tell_count = state["tell_count"]
        engine.evaluations_used = state["evaluations_used"]
        engine.search_cost = state["search_cost"]
        engine.duplicates_skipped = state["duplicates_skipped"]
        engine.archive = {}
        by_id: dict[str, Candidate] = {}
        for data in state["archive"]:
            cand = Candidate.from_dict(data)
            engine.archive[cand.genome_hash] = cand
            by_id[cand.candidate_id] = cand
        engine.population = [by_id[cid] for cid in state["population_ids"]]
        engine.pending = {cid: by_id[cid] for cid in state["pending_ids"]}
        engine.queue = state["queue"]
        engine.operator_probs = state["operator_probs"]
        engine.operator_stats = state["operator_stats"]
        engine.baseline_metrics = state["baseline_metrics"]
        engine.baseline_candidate_id = state["baseline_candidate_id"]
        engine.accuracy_floor = state["accuracy_floor"]
        engine.task_description = state["task_description"]
        engine.inefficiencies = state["inefficiencies"]
        engine.history = state["history"]
        engine.rejected_proposals = state["rejected_proposals"]
        engine.stop_reason = state["stop_reason"]
        engine._initialized = state["initialized"]
        engine._llm_generation = state["llm_generation"]
        engine._gated_since_log = state["gated_since_log"]
        if engine.population:
            engine._assign_ranks()
        return engine

    # ------------------------------------------------------------------ #
    # Internals: proposal
    # ------------------------------------------------------------------ #
    def _remaining_budget(self) -> int:
        return max(0, self.config.max_evaluations - self.evaluations_used - len(self.pending))

    def _register(
        self, genome: dict, origin: str, parents: list[str], changes: dict, generation: int, label: str | None = None
    ) -> Candidate | None:
        digest = genome_hash(genome)
        if digest in self.archive:
            return None
        cand = Candidate(
            candidate_id=f"g{generation:03d}-{digest[:10]}",
            genome=copy.deepcopy(genome),
            genome_hash=digest,
            generation=generation,
            origin=origin,
            parent_ids=list(parents),
            changes=copy.deepcopy(changes),
            label=label,
        )
        self.archive[digest] = cand
        self.operator_stats[origin]["proposed"] += 1
        return cand

    def _passes_gate(self, cand: Candidate) -> bool:
        if self.cost_gate is None or cand.origin == "seed":
            return True
        report = self.cost_gate.evaluate(cand.genome, candidate_id=cand.candidate_id, search_cost_so_far=self.search_cost)
        cand.gate_report = report.to_dict() if hasattr(report, "to_dict") else dict(report)
        decision = getattr(report, "decision", None) or cand.gate_report.get("decision")
        if decision == "reject":
            cand.status = "gated_out"
            self.operator_stats[cand.origin]["gated_out"] += 1
            self._gated_since_log.append(cand.candidate_id)
            return False
        return True

    def _propose_batch(self, n: int, generation: int, initial: bool) -> list[Candidate]:
        n = min(n, self._remaining_budget())
        batch: list[Candidate] = []
        attempts = 0
        limit = max(self.config.max_proposal_attempts, n)
        while len(batch) < n and attempts < limit:
            attempts += 1
            genome, origin, parents, changes = self._next_proposal(initial)
            cand = self._register(genome, origin, parents, changes, generation=generation)
            if cand is None:
                self.duplicates_skipped += 1
                continue
            if not self._passes_gate(cand):
                continue
            cand.status = "pending"
            self.pending[cand.candidate_id] = cand
            batch.append(cand)
        return batch

    def _next_proposal(self, initial: bool) -> tuple[dict, str, list[str], dict]:
        if self.queue:
            item = self.queue.pop(0)
            return item["genome"], item["origin"], list(item["parents"]), item["changes"]
        if initial or not self.population:
            genome = self.space.sample(self.rng)
            return genome, ("random" if initial else "immigrant"), [], self.space.diff(self.space.template, genome)

        operator = self._choose_operator()
        if operator == "immigrant":
            genome = self.space.sample(self.rng)
            return genome, "immigrant", [], self.space.diff(self.space.template, genome)

        pool = list(range(len(self.population)))
        ranks = [c.rank if c.rank is not None else 0 for c in self.population]
        crowd = [c.crowding if c.crowding is not None else 0.0 for c in self.population]
        size = self.config.tournament_size
        cfg = self.config

        if operator == "crossover" and len(self.population) >= 2:
            first = self.population[tournament_select(pool, ranks, crowd, self.rng, size)]
            second = first
            for _ in range(3):
                second = self.population[tournament_select(pool, ranks, crowd, self.rng, size)]
                if second is not first:
                    break
            if second is not first:
                child, _ = crossover(first.genome, second.genome, self.space, self.rng)
                if genome_hash(child) in (first.genome_hash, second.genome_hash):
                    child, _ = mutate(child, self.space, self.rng, cfg.mutation_rate, cfg.mutation_sigma, cfg.null_toggle_prob)
                changes = self.space.diff(first.genome, child)
                return child, "crossover", [first.candidate_id, second.candidate_id], changes

        parent = self.population[tournament_select(pool, ranks, crowd, self.rng, size)]
        child, changes = mutate(parent.genome, self.space, self.rng, cfg.mutation_rate, cfg.mutation_sigma, cfg.null_toggle_prob)
        return child, "mutation", [parent.candidate_id], changes

    def _choose_operator(self) -> str:
        r = self.rng.random()
        cumulative = 0.0
        for op in OPERATORS:
            cumulative += self.operator_probs.get(op, 0.0)
            if r < cumulative:
                return op
        return next(op for op in reversed(OPERATORS) if self.operator_probs.get(op, 0.0) > 0)

    def _update_operator_probs(self) -> None:
        """Probability matching: operators whose children survive are used more often."""
        if not self.config.adaptive_operators:
            return
        active = [op for op in OPERATORS if self.config.operator_probabilities.get(op, 0.0) > 0]
        floor = self.config.operator_probability_floor
        quality = {
            op: (self.operator_stats[op]["survived"] + 1) / (self.operator_stats[op]["proposed"] + 2) for op in active
        }
        total = sum(quality.values())
        for op in OPERATORS:
            self.operator_probs[op] = floor + (1 - floor * len(active)) * quality[op] / total if op in active else 0.0

    def _maybe_request_llm(self, next_generation: int) -> None:
        every = self.config.llm_every_n_generations
        if self.llm_proposer is None or every <= 0 or next_generation % every != 0:
            return
        if self._llm_generation == next_generation:
            return
        self._llm_generation = next_generation
        base = self.recommend() or (min(self.population, key=self._cost_key) if self.population else None)
        if base is None:
            return
        context = ProposalContext(
            base_genome=base.genome,
            metrics=base.metrics,
            task_description=self.task_description,
            inefficiencies=self.inefficiencies,
            history=self._recent_attempts(8),
            max_candidates=self.config.llm_max_proposals,
        )
        try:
            proposals, rejected = self.llm_proposer.propose(context)
        except Exception as exc:  # a broken generator must not stop the search
            self.rejected_proposals.append({"origin": "llm", "reason": f"generator error: {exc!r}"})
            return
        self.rejected_proposals.extend(rejected)
        for genome, changes in proposals:
            self.queue.append({"genome": genome, "origin": "llm", "parents": [base.candidate_id], "changes": changes})

    def _recent_attempts(self, k: int) -> list[dict]:
        attempts = []
        for cand in reversed(list(self.archive.values())):
            if cand.origin == "seed" or cand.status not in ("evaluated", "failed", "gated_out"):
                continue
            if cand.status == "gated_out":
                reasons = (cand.gate_report or {}).get("reasons", [])
                outcome = "rejected by cost gate: " + ("; ".join(reasons) or "no reason given")
            elif cand.status == "failed":
                outcome = f"evaluation failed: {cand.error}"
            else:
                shown = {o["metric"]: cand.metrics.get(o["metric"]) for o in self.config.objectives}
                outcome = f"{shown}, {'kept' if cand.in_population else 'discarded'}"
            attempts.append({"changes": cand.changes, "outcome": outcome})
            if len(attempts) >= k:
                break
        return list(reversed(attempts))

    # ------------------------------------------------------------------ #
    # Internals: evaluation results and selection
    # ------------------------------------------------------------------ #
    @staticmethod
    def _normalize_seeds(seeds: Any) -> list[dict]:
        if seeds is None:
            return []
        items: list[dict] = []
        if isinstance(seeds, dict):
            for name, value in seeds.items():
                if isinstance(value, dict) and "genome" in value:
                    items.append({"name": name, "genome": value["genome"], "metrics": value.get("metrics")})
                else:
                    items.append({"name": name, "genome": value, "metrics": None})
            return items
        for i, item in enumerate(seeds):
            if not isinstance(item, dict) or "genome" not in item:
                raise ValueError("Each seed must be a dict with a 'genome' key.")
            items.append({"name": item.get("name", f"seed{i}"), "genome": item["genome"], "metrics": item.get("metrics")})
        return items

    @staticmethod
    def _normalize_results(results: Any) -> list[tuple[str, Any, Any]]:
        if isinstance(results, dict):
            return [(cid, metrics, None) for cid, metrics in results.items()]
        entries = []
        for item in results:
            if not isinstance(item, dict) or "candidate_id" not in item:
                raise ValueError("Each result must be a dict with a 'candidate_id' key.")
            entries.append((item["candidate_id"], item.get("metrics"), item.get("error")))
        return entries

    @staticmethod
    def _evaluate(evaluate_fn: Callable, batch: list[Candidate]) -> list[dict]:
        outputs = evaluate_fn(batch)
        if len(outputs) != len(batch):
            raise ValueError("evaluate_fn must return exactly one result per candidate.")
        results = []
        for cand, item in zip(batch, outputs):
            if isinstance(item, dict) and ("metrics" in item or "error" in item):
                results.append({"candidate_id": cand.candidate_id, "metrics": item.get("metrics"), "error": item.get("error")})
            else:
                results.append({"candidate_id": cand.candidate_id, "metrics": item})
        return results

    def _metric_problems(self, metrics: Any) -> list[str]:
        if not isinstance(metrics, dict):
            return ["metrics must be a dict"]
        problems = []
        for objective in self.config.objectives:
            name = objective["metric"]
            value = metrics.get(name)
            if not _is_number(value) or not math.isfinite(value):
                problems.append(f"objective metric '{name}' is missing or not a finite number")
        accuracy = metrics.get(self.config.accuracy_metric)
        if accuracy is not None and (not _is_number(accuracy) or not 0.0 <= accuracy <= 1.0):
            problems.append(f"'{self.config.accuracy_metric}' must be between 0 and 1")
        return problems

    def _extract_cost(self, metrics: Any) -> float:
        if not isinstance(metrics, dict):
            return 0.0
        value = metrics.get(self.config.search_cost_metric)
        if _is_number(value) and math.isfinite(value) and value >= 0:
            return float(value)
        return 0.0

    def _objective_vector(self, metrics: dict) -> list[float]:
        vector = []
        for objective in self.config.objectives:
            value = float(metrics[objective["metric"]])
            vector.append(-value if objective["goal"] == "max" else value)
        return vector

    def _violation(self, metrics: dict) -> float:
        if self.accuracy_floor is None:
            return 0.0
        accuracy = metrics.get(self.config.accuracy_metric)
        if not _is_number(accuracy):
            return 0.0
        return max(0.0, self.accuracy_floor - float(accuracy))

    def _set_baseline(self, metrics: dict) -> None:
        self.baseline_metrics = dict(metrics)
        accuracy = metrics.get(self.config.accuracy_metric)
        self.accuracy_floor = float(accuracy) - self.config.accuracy_margin if _is_number(accuracy) else None
        for cand in self.population:
            cand.constraint_violation = self._violation(cand.metrics)
        if self.population:
            self._assign_ranks()

    def _merge(self, new: list[Candidate]) -> None:
        combined = self.population + new
        if not combined:
            return
        objectives = [self._objective_vector(c.metrics) for c in combined]
        violations = [self._violation(c.metrics) for c in combined]
        keep = set(environmental_selection(objectives, violations, self.config.population_size))
        for i, cand in enumerate(combined):
            cand.constraint_violation = violations[i]
            cand.in_population = i in keep
        self.population = [c for i, c in enumerate(combined) if i in keep]
        self._assign_ranks()

    def _assign_ranks(self) -> None:
        objectives = [self._objective_vector(c.metrics) for c in self.population]
        violations = [c.constraint_violation for c in self.population]
        ranks, crowd = rank_and_crowding(objectives, violations)
        for cand, rank, distance in zip(self.population, ranks, crowd):
            cand.rank, cand.crowding = rank, distance

    def _primary_cost_metric(self) -> str | None:
        for objective in self.config.objectives:
            if objective["goal"] == "min":
                return objective["metric"]
        return None

    def _cost_key(self, cand: Candidate) -> tuple:
        cost_metric = self._primary_cost_metric()
        metrics = cand.metrics or {}
        cost = float(metrics.get(cost_metric, math.inf)) if cost_metric else 0.0
        accuracy = metrics.get(self.config.accuracy_metric)
        return (cost, -(accuracy if _is_number(accuracy) else 0.0), cand.candidate_id)

    def _candidate_by_id(self, candidate_id: str | None) -> Candidate | None:
        for cand in self.archive.values():
            if cand.candidate_id == candidate_id:
                return cand
        return None

    # ------------------------------------------------------------------ #
    # Internals: logging (FR-16, FR-17, FR-18)
    # ------------------------------------------------------------------ #
    def _summary_row(self, told: list[Candidate]) -> dict:
        accuracy_metric = self.config.accuracy_metric
        cost_metric = self._primary_cost_metric()
        accuracies = [c.metrics[accuracy_metric] for c in self.population if accuracy_metric in (c.metrics or {})]
        feasible_costs = [c.metrics[cost_metric] for c in self.population if c.is_feasible and cost_metric in (c.metrics or {})]
        best = self.recommend()
        return {
            "step": self.tell_count,
            "generation": self.generation,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "told": len(told),
            "evaluated": sum(1 for c in told if c.status == "evaluated"),
            "failed": sum(1 for c in told if c.status == "failed"),
            "gated_out_since_last_step": len(self._gated_since_log),
            "duplicates_skipped_total": self.duplicates_skipped,
            "evaluations_used": self.evaluations_used,
            "search_cost": self.search_cost,
            "population_size": len(self.population),
            "front_size": sum(1 for c in self.population if c.rank == 0),
            "feasible_count": sum(1 for c in self.population if c.is_feasible),
            "best_accuracy": max(accuracies) if accuracies else None,
            "min_feasible_cost": min(feasible_costs) if feasible_costs else None,
            "recommended_id": best.candidate_id if best else None,
            "diversity": self.population_diversity(),
            "operator_probabilities": dict(self.operator_probs),
        }

    def _run_dir(self) -> Path | None:
        if not self.config.output_dir:
            return None
        return Path(self.config.output_dir) / self.run_id

    def _write_step(self, summary: dict, told: list[Candidate]) -> None:
        out_dir = self._run_dir()
        gated_ids = set(self._gated_since_log)
        gated = [c.to_dict() for c in self.archive.values() if c.candidate_id in gated_ids]
        self._gated_since_log = []
        if out_dir is None:
            return
        record = {
            "schema_version": SCHEMA_VERSION,
            "run_id": self.run_id,
            "seed": self.seed,
            "summary": summary,
            "told": [c.to_dict() for c in told],
            "gated_out": gated,
            "population": [c.to_dict() for c in self.population],
            "operator_stats": self.operator_stats,
        }
        _write_json(out_dir / f"step_{self.tell_count:03d}.json", record)
        self.save_checkpoint(out_dir / "checkpoint.json")
