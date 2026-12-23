"""Directed candidate generation.

* ``apply_hint`` turns a "suggested configuration change" from the Self-Analysis
  Engine (Section 8.2) into a concrete candidate.
* ``LLMProposer`` implements the AlphaEvolve-inspired generator of Section 6.3:
  it shows an LLM the current configuration, metrics, inefficiencies and
  previous attempts, and parses its JSON reply into candidates. Every proposal
  is validated against the search space; invalid ones are rejected, never used.
"""

from __future__ import annotations

import copy
import json
import re
from dataclasses import dataclass, field
from typing import Any, Callable

from .search_space import SearchSpace, get_path, set_path


# --------------------------------------------------------------------------- #
# Hints from the Self-Analysis Engine
# --------------------------------------------------------------------------- #
def normalize_hints(hints: Any) -> list[dict]:
    """Accept ``{field: value}`` or a list of hint dicts; return a list of hint dicts."""
    if hints is None:
        return []
    if isinstance(hints, dict):
        if "field" in hints or "changes" in hints:
            return [dict(hints)]
        return [{"field": key, "value": value} for key, value in hints.items()]
    if isinstance(hints, list):
        out = []
        for hint in hints:
            if not isinstance(hint, dict) or ("field" not in hint and "changes" not in hint):
                raise ValueError(f"Each hint must be a dict with a 'field' or 'changes' key, got {hint!r}.")
            out.append(dict(hint))
        return out
    raise ValueError("Hints must be a dict or a list of dicts.")


def apply_hint(genome: dict, hint: dict, space: SearchSpace) -> tuple[dict, dict]:
    """Apply one hint to ``genome``.

    Supported forms::

        {"field": "max_new_tokens", "value": 384}
        {"field": "max_new_tokens", "direction": "decrease"}            # x0.75
        {"field": "max_new_tokens", "direction": "decrease", "factor": 0.5}
        {"field": "temperature",    "direction": "increase", "amount": 0.1}
        {"changes": {"reasoning_mode": "no_think", "max_new_tokens": 256}}  # several fields at once

    Returns ``(child, changes)``. Raises ``ValueError`` for unusable hints.
    """
    if "changes" in hint:
        combined = hint["changes"]
        if not isinstance(combined, dict) or not combined:
            raise ValueError("'changes' must be a non-empty mapping of field -> value.")
        child = copy.deepcopy(genome)
        for name, value in combined.items():
            if name not in space.gene_names:
                raise ValueError(f"Hint refers to '{name}', which is not an evolvable gene.")
            if not space.gene(name).has_valid_type(value):
                raise ValueError(f"Hint value {value!r} is not valid for gene '{name}'.")
            set_path(child, name, value)
        child = space.repair(child)
        return child, space.diff(genome, child)

    name = hint.get("field")
    if name not in space.gene_names:
        raise ValueError(f"Hint refers to '{name}', which is not an evolvable gene.")
    gene = space.gene(name)
    child = copy.deepcopy(genome)
    current = get_path(child, name)

    if "value" in hint:
        value = hint["value"]
        if not gene.has_valid_type(value):
            raise ValueError(f"Hint value {value!r} is not valid for gene '{name}'.")
        new = gene.clip(value)
    elif "direction" in hint:
        direction = hint["direction"]
        if direction not in ("increase", "decrease"):
            raise ValueError("Hint direction must be 'increase' or 'decrease'.")
        if gene.type == "categorical" or current is None:
            raise ValueError(f"Cannot apply a direction to gene '{name}' with value {current!r}.")
        if "amount" in hint:
            delta = abs(float(hint["amount"]))
            new = gene.clip(current + delta if direction == "increase" else current - delta)
        else:
            factor = float(hint.get("factor", 1.25 if direction == "increase" else 0.75))
            if factor <= 0:
                raise ValueError("Hint factor must be positive.")
            new = gene.clip(current * factor)
    else:
        raise ValueError("Hint needs either 'value' or 'direction'.")

    set_path(child, name, new)
    child = space.repair(child)
    return child, space.diff(genome, child)


# --------------------------------------------------------------------------- #
# LLM-guided proposals (Section 6.3)
# --------------------------------------------------------------------------- #
PROMPT_TEMPLATE = """You are the candidate generator of a self-evolving inference system.
Goal: reduce computational cost (FLOPs and generated tokens) while keeping accuracy
within the allowed margin of the baseline.

Task: {task}

Current configuration (JSON):
{config}

Measured performance of the current configuration:
{metrics}

Identified inefficiencies:
{inefficiencies}

Previous attempts (changes -> outcome):
{history}

You may change ONLY these fields:
{genes}

Reply with a JSON list of at most {k} objects. Each object maps field names to new values.
Example: [{{"max_new_tokens": 384}}, {{"reasoning_mode": "no_think", "max_new_tokens": 256}}]
Reply with the JSON list only."""


@dataclass
class ProposalContext:
    """What the generator sees (the inputs listed in Section 6.3)."""

    base_genome: dict
    metrics: dict | None = None
    task_description: str = ""
    inefficiencies: list[str] = field(default_factory=list)
    history: list[dict] = field(default_factory=list)
    max_candidates: int = 3


class LLMProposer:
    """Generate candidates with any text generator ``generate_fn(prompt) -> str``.

    ``generate_fn`` can wrap Qwen3-0.6B itself, another local model, or an API.
    """

    def __init__(self, generate_fn: Callable[[str], str], space: SearchSpace) -> None:
        self.generate_fn = generate_fn
        self.space = space

    def _describe_genes(self) -> str:
        lines = []
        for gene in self.space.genes:
            if gene.type == "categorical":
                allowed = ", ".join(json.dumps(c) for c in gene.choices)
                lines.append(f"- {gene.name}: one of [{allowed}]")
            else:
                null = " or null" if gene.nullable else ""
                lines.append(f"- {gene.name}: {gene.type} in [{gene.low}, {gene.high}]{null}")
        return "\n".join(lines)

    def build_prompt(self, context: ProposalContext) -> str:
        history = "\n".join(
            f"- {json.dumps(item.get('changes', {}))} -> {item.get('outcome', '?')}" for item in context.history
        ) or "- none yet"
        inefficiencies = "\n".join(f"- {text}" for text in context.inefficiencies) or "- none reported"
        return PROMPT_TEMPLATE.format(
            task=context.task_description or "benchmark evaluation",
            config=json.dumps(context.base_genome, indent=2),
            metrics=json.dumps(context.metrics or {}, indent=2),
            inefficiencies=inefficiencies,
            history=history,
            genes=self._describe_genes(),
            k=context.max_candidates,
        )

    @staticmethod
    def extract_json_list(text: str) -> list:
        """Find and parse the first JSON list in a model reply (handles code fences)."""
        cleaned = re.sub(r"```(?:json)?", "", text)
        start, end = cleaned.find("["), cleaned.rfind("]")
        if start == -1 or end <= start:
            raise ValueError("No JSON list found in the reply.")
        data = json.loads(cleaned[start : end + 1])
        if not isinstance(data, list):
            raise ValueError("Reply is not a JSON list.")
        return data

    def parse(self, text: str, base_genome: dict, max_candidates: int) -> tuple[list[tuple[dict, dict]], list[dict]]:
        """Turn a reply into ``(proposals, rejected)``; proposals are ``(genome, changes)``."""
        try:
            items = self.extract_json_list(text)
        except (ValueError, json.JSONDecodeError) as exc:
            return [], [{"origin": "llm", "reason": f"unparseable reply: {exc}"}]

        proposals: list[tuple[dict, dict]] = []
        rejected: list[dict] = []
        for item in items[: max(0, max_candidates)]:
            if not isinstance(item, dict) or not item:
                rejected.append({"origin": "llm", "proposal": item, "reason": "not a non-empty object"})
                continue
            unknown = [key for key in item if key not in self.space.gene_names]
            if unknown:
                rejected.append({"origin": "llm", "proposal": item, "reason": f"unknown fields {unknown}"})
                continue
            bad = [key for key, value in item.items() if not self.space.gene(key).has_valid_type(value)]
            if bad:
                rejected.append({"origin": "llm", "proposal": item, "reason": f"invalid values for {bad}"})
                continue
            child = copy.deepcopy(base_genome)
            for key, value in item.items():
                set_path(child, key, value)
            child = self.space.repair(child)
            changes = self.space.diff(base_genome, child)
            if not changes:
                rejected.append({"origin": "llm", "proposal": item, "reason": "no effective change"})
                continue
            proposals.append((child, changes))
        return proposals, rejected

    def propose(self, context: ProposalContext) -> tuple[list[tuple[dict, dict]], list[dict]]:
        reply = self.generate_fn(self.build_prompt(context))
        return self.parse(reply, context.base_genome, context.max_candidates)
