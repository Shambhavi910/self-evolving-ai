"""Search space for the Evolutionary Discovery Engine (Section 8.3).

A candidate ("genome") is a complete inference profile with exactly the same
fields as a profile in ``configs/baseline_policy.yaml``. The search space says:

* which of those fields evolution may change (the *genes*) and their allowed values;
* which fields are *derived* from a gene, so every profile stays internally
  consistent (e.g. ``prompt_scaffold.reasoning_hook`` follows ``reasoning_mode``);
* everything else is copied unchanged from a template profile.

This keeps the team rule "all configurations must follow baseline_policy.yaml".
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_POLICY_PATH = PROJECT_ROOT / "configs" / "baseline_policy.yaml"
DEFAULT_SEARCH_SPACE_PATH = PROJECT_ROOT / "configs" / "search_space.yaml"

GENE_TYPES = ("categorical", "int", "float")
FLOAT_DECIMALS = 6
_EPS = 1e-9


# --------------------------------------------------------------------------- #
# Small helpers
# --------------------------------------------------------------------------- #
def get_path(data: dict, dotted: str) -> Any:
    """Read a nested value with a dotted path such as ``prompt_scaffold.reasoning_hook``."""
    node: Any = data
    for part in dotted.split("."):
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    return node


def set_path(data: dict, dotted: str, value: Any) -> None:
    """Write a nested value with a dotted path. The parent keys must already exist."""
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        if not isinstance(node, dict) or part not in node:
            raise KeyError(dotted)
        node = node[part]
    if not isinstance(node, dict) or parts[-1] not in node:
        raise KeyError(dotted)
    node[parts[-1]] = value


def canonical_json(obj: Any) -> str:
    """Deterministic JSON text (sorted keys, no spaces) used for hashing."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def genome_hash(genome: dict) -> str:
    """Content hash of a genome: equal profiles always get the same hash."""
    return hashlib.sha256(canonical_json(genome).encode("utf-8")).hexdigest()


def load_policy(path: str | Path = DEFAULT_POLICY_PATH) -> dict:
    """Load ``baseline_policy.yaml``."""
    with open(path, "r", encoding="utf-8") as handle:
        policy = yaml.safe_load(handle)
    if not isinstance(policy, dict) or "profiles" not in policy:
        raise ValueError(f"{path} is not a valid baseline policy (missing 'profiles').")
    return policy


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _key_structure_errors(reference: dict, candidate: Any, prefix: str = "") -> list[str]:
    """Report keys that are missing or unexpected compared with the template profile."""
    if not isinstance(candidate, dict):
        return [f"'{prefix or '<root>'}' must be a mapping"]
    errors: list[str] = []
    for key in reference:
        path = f"{prefix}{key}"
        if key not in candidate:
            errors.append(f"missing field '{path}'")
        elif isinstance(reference[key], dict):
            errors.extend(_key_structure_errors(reference[key], candidate[key], path + "."))
    for key in candidate:
        if key not in reference:
            errors.append(f"unexpected field '{prefix}{key}'")
    return errors


# --------------------------------------------------------------------------- #
# Gene and derived-field specifications
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class GeneSpec:
    """One evolvable field of a profile."""

    name: str
    type: str
    choices: tuple = ()
    low: float | None = None
    high: float | None = None
    step: float | None = None
    log_scale: bool = False
    nullable: bool = False
    null_prob: float = 0.5

    def __post_init__(self) -> None:
        if self.type not in GENE_TYPES:
            raise ValueError(f"Gene '{self.name}': type must be one of {GENE_TYPES}.")
        if self.type == "categorical":
            if len(self.choices) < 2:
                raise ValueError(f"Gene '{self.name}': categorical genes need at least 2 choices.")
            return
        if not (_is_number(self.low) and _is_number(self.high)) or self.low >= self.high:
            raise ValueError(f"Gene '{self.name}': numeric genes need low < high.")
        if self.step is not None and (not _is_number(self.step) or self.step <= 0):
            raise ValueError(f"Gene '{self.name}': step must be a positive number.")
        if self.log_scale and self.low <= 0:
            raise ValueError(f"Gene '{self.name}': log_scale requires low > 0.")
        if not 0.0 <= self.null_prob <= 1.0:
            raise ValueError(f"Gene '{self.name}': null_prob must be in [0, 1].")

    @classmethod
    def from_dict(cls, data: dict) -> "GeneSpec":
        allowed = {"name", "type", "choices", "low", "high", "step", "log_scale", "nullable", "null_prob"}
        unknown = set(data) - allowed
        if unknown:
            raise ValueError(f"Gene spec has unknown keys: {sorted(unknown)}")
        values = dict(data)
        values["choices"] = tuple(values.get("choices", ()) or ())
        return cls(**values)

    def to_dict(self) -> dict:
        data = {"name": self.name, "type": self.type}
        if self.type == "categorical":
            data["choices"] = list(self.choices)
        else:
            data.update({"low": self.low, "high": self.high, "step": self.step, "log_scale": self.log_scale})
        if self.nullable:
            data.update({"nullable": True, "null_prob": self.null_prob})
        return data

    # -- value checks -------------------------------------------------------- #
    def has_valid_type(self, value: Any) -> bool:
        if value is None:
            return self.nullable
        if self.type == "categorical":
            return value in self.choices
        if self.type == "int":
            return isinstance(value, int) and not isinstance(value, bool)
        return _is_number(value) and math.isfinite(value)

    def is_valid(self, value: Any) -> bool:
        """Type check plus bounds check (grid alignment is not required)."""
        if not self.has_valid_type(value):
            return False
        if value is None or self.type == "categorical":
            return True
        return self.low - _EPS <= value <= self.high + _EPS

    # -- numeric transforms -------------------------------------------------- #
    def clip(self, value: Any) -> Any:
        """Clamp a numeric value into bounds and snap it to the step grid."""
        if value is None or self.type == "categorical":
            return value
        v = min(max(float(value), float(self.low)), float(self.high))
        if self.step:
            v = self.low + round((v - self.low) / self.step) * self.step
            if v > self.high + _EPS:
                v -= self.step
            v = min(max(v, float(self.low)), float(self.high))
        if self.type == "int":
            return int(round(v))
        return round(v, FLOAT_DECIMALS)

    def to_unit(self, value: float) -> float:
        """Map a numeric value to [0, 1] (in log space when ``log_scale``)."""
        v = min(max(float(value), float(self.low)), float(self.high))
        if self.log_scale:
            return (math.log(v) - math.log(self.low)) / (math.log(self.high) - math.log(self.low))
        return (v - self.low) / (self.high - self.low)

    def from_unit(self, unit: float) -> Any:
        """Inverse of :meth:`to_unit`, followed by :meth:`clip`."""
        u = min(max(float(unit), 0.0), 1.0)
        if self.log_scale:
            raw = math.exp(math.log(self.low) + u * (math.log(self.high) - math.log(self.low)))
        else:
            raw = self.low + u * (self.high - self.low)
        return self.clip(raw)

    def sample(self, rng: random.Random, allow_null: bool = True) -> Any:
        if allow_null and self.nullable and rng.random() < self.null_prob:
            return None
        if self.type == "categorical":
            return rng.choice(self.choices)
        return self.from_unit(rng.random())


@dataclass(frozen=True)
class DerivedField:
    """A profile field whose value is looked up from a gene's value."""

    target: str
    source: str
    mapping: dict
    default: Any = None

    @classmethod
    def from_dict(cls, data: dict) -> "DerivedField":
        unknown = set(data) - {"target", "source", "mapping", "default"}
        if unknown:
            raise ValueError(f"Derived field has unknown keys: {sorted(unknown)}")
        return cls(target=data["target"], source=data["source"], mapping=dict(data["mapping"]), default=data.get("default"))

    def value_for(self, source_value: Any, current: Any) -> Any:
        if source_value in self.mapping:
            return self.mapping[source_value]
        return self.default if self.default is not None else current


# --------------------------------------------------------------------------- #
# Search space
# --------------------------------------------------------------------------- #
class SearchSpace:
    """The set of profiles the Evolutionary Discovery Engine is allowed to explore."""

    def __init__(
        self,
        genes: list[GeneSpec],
        template: dict,
        derived: list[DerivedField] | None = None,
        name: str = "default",
    ) -> None:
        if not genes:
            raise ValueError("A search space needs at least one gene.")
        names = [gene.name for gene in genes]
        if len(set(names)) != len(names):
            raise ValueError("Gene names must be unique.")
        self.genes = list(genes)
        self.derived = list(derived or [])
        self.name = name
        self._by_name = {gene.name: gene for gene in self.genes}
        self.template = copy.deepcopy(template)

        for gene in self.genes:
            try:
                get_path(self.template, gene.name)
            except KeyError:
                raise ValueError(f"Gene '{gene.name}' is not a field of the template profile.") from None
        for rule in self.derived:
            if rule.source not in self._by_name:
                raise ValueError(f"Derived field '{rule.target}' must come from a gene, not '{rule.source}'.")
            if rule.target in self._by_name:
                raise ValueError(f"'{rule.target}' cannot be both a gene and a derived field.")
            try:
                get_path(self.template, rule.target)
            except KeyError:
                raise ValueError(f"Derived field '{rule.target}' is not a field of the template profile.") from None
            source = self._by_name[rule.source]
            if source.type == "categorical" and rule.default is None:
                missing = [c for c in source.choices if c not in rule.mapping]
                if missing:
                    raise ValueError(f"Derived field '{rule.target}' has no mapping for {missing}.")
        self.template = self._apply_derived(self.template)

    # -- construction -------------------------------------------------------- #
    @classmethod
    def from_dict(cls, spec: dict, policy: dict) -> "SearchSpace":
        profiles = policy["profiles"]
        template_name = spec.get("template_profile") or policy.get("active_profile", "default")
        if template_name not in profiles:
            raise ValueError(f"Template profile '{template_name}' not found in baseline policy.")
        genes = [GeneSpec.from_dict(g) for g in spec.get("genes", [])]
        derived = [DerivedField.from_dict(d) for d in spec.get("derived", []) or []]
        return cls(genes, profiles[template_name], derived, name=str(spec.get("name", "default")))

    @classmethod
    def from_yaml(
        cls,
        path: str | Path = DEFAULT_SEARCH_SPACE_PATH,
        policy_path: str | Path = DEFAULT_POLICY_PATH,
    ) -> "SearchSpace":
        with open(path, "r", encoding="utf-8") as handle:
            spec = yaml.safe_load(handle)
        return cls.from_dict(spec, load_policy(policy_path))

    # -- accessors ----------------------------------------------------------- #
    @property
    def gene_names(self) -> list[str]:
        return [gene.name for gene in self.genes]

    def gene(self, name: str) -> GeneSpec:
        if name not in self._by_name:
            raise KeyError(f"Unknown gene '{name}'. Known genes: {self.gene_names}")
        return self._by_name[name]

    def describe(self) -> dict:
        return {
            "name": self.name,
            "genes": [gene.to_dict() for gene in self.genes],
            "derived": [
                {"target": d.target, "source": d.source, "mapping": dict(d.mapping), "default": d.default}
                for d in self.derived
            ],
        }

    # -- core operations ----------------------------------------------------- #
    def sample(self, rng: random.Random) -> dict:
        """Draw a random valid profile."""
        genome = copy.deepcopy(self.template)
        for gene in self.genes:
            set_path(genome, gene.name, gene.sample(rng))
        return self.repair(genome)

    def repair(self, genome: dict) -> dict:
        """Return a copy that is inside the bounds, on the grid and consistent."""
        fixed = copy.deepcopy(genome)
        for gene in self.genes:
            value = get_path(fixed, gene.name)
            fallback = get_path(self.template, gene.name)
            if value is None:
                if not gene.nullable:
                    value = fallback if gene.has_valid_type(fallback) and fallback is not None else gene.from_unit(0.5)
            elif gene.type == "categorical":
                if value not in gene.choices:
                    value = fallback if fallback in gene.choices else gene.choices[0]
            elif _is_number(value) and math.isfinite(value):
                value = gene.clip(value)
            else:
                value = gene.clip(fallback) if _is_number(fallback) else gene.from_unit(0.5)
            set_path(fixed, gene.name, value)
        return self._apply_derived(fixed)

    def validate(self, genome: dict, check_bounds: bool = True) -> list[str]:
        """Return a list of problems (empty list means the genome is valid)."""
        errors = _key_structure_errors(self.template, genome)
        if errors:
            return errors
        for gene in self.genes:
            value = get_path(genome, gene.name)
            ok = gene.is_valid(value) if check_bounds else gene.has_valid_type(value)
            if not ok:
                errors.append(f"invalid value {value!r} for gene '{gene.name}'")
        for rule in self.derived:
            source_value = get_path(genome, rule.source)
            current = get_path(genome, rule.target)
            expected = rule.value_for(source_value, current)
            if current != expected:
                errors.append(f"'{rule.target}' should be {expected!r} when '{rule.source}' is {source_value!r}")
        return errors

    def is_valid(self, genome: dict, check_bounds: bool = True) -> bool:
        return not self.validate(genome, check_bounds=check_bounds)

    def distance(self, a: dict, b: dict) -> float:
        """Normalised (Gower) distance in [0, 1] between two genomes."""
        total = 0.0
        for gene in self.genes:
            va, vb = get_path(a, gene.name), get_path(b, gene.name)
            if va is None or vb is None:
                total += 0.0 if va is vb else 1.0
            elif gene.type == "categorical":
                total += 0.0 if va == vb else 1.0
            else:
                total += abs(gene.to_unit(va) - gene.to_unit(vb))
        return total / len(self.genes)

    def diff(self, before: dict, after: dict) -> dict:
        """Genes whose value changed: ``{gene: [old, new]}``."""
        changes = {}
        for gene in self.genes:
            old, new = get_path(before, gene.name), get_path(after, gene.name)
            if old != new:
                changes[gene.name] = [old, new]
        return changes

    def _apply_derived(self, genome: dict) -> dict:
        for rule in self.derived:
            source_value = get_path(genome, rule.source)
            current = get_path(genome, rule.target)
            set_path(genome, rule.target, rule.value_for(source_value, current))
        return genome
