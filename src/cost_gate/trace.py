"""Per-sample generation traces used for Q3 log replay.

The Phase 2 metrics logger writes one ``SampleTrace`` per (problem, run) as one
JSON line. The Cost Gate replays these traces to estimate what a *new*
configuration would cost (and roughly how accurate it would be) without running
the model. See ``docs/discovery_and_cost_gate.md`` for the full contract.

Required per sample:
    sample_id, split, profile, reasoning_mode, max_new_tokens,
    input_tokens, output_tokens, correct, finish_reason,
    answer_token_index, step_confidences
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any, Iterable, Sequence

TRACE_SCHEMA_VERSION = "trace-1.0"
FINISH_REASONS = ("eos", "length")
# Splits that must never be used for search, gating or replay.
FORBIDDEN_SPLITS = frozenset({"locked_holdout", "holdout"})


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


@dataclass
class SampleTrace:
    """One generation run on one problem.

    ``answer_token_index`` is the 0-based index of the generated token at which the
    final answer becomes complete (e.g. the last token of "#### 42" or of the final
    code block). Use ``None`` when no answer was produced.

    ``step_confidences[i]`` is the probability the model gave to the token it
    generated at step i (softmax of the raw logits), one value per output token.

    ``answer_first_seen_index`` (optional, recommended for thinking modes) is the
    index of the token where the final answer value first appears anywhere in the
    generated text, e.g. inside ``<think>`` before the model starts double-checking.
    It lets replay judge whether an early exit would still give the right answer.
    """

    sample_id: str
    split: str
    profile: str
    reasoning_mode: str
    max_new_tokens: int
    input_tokens: int
    output_tokens: int
    correct: bool
    finish_reason: str
    answer_token_index: int | None
    step_confidences: list[float]
    answer_first_seen_index: int | None = None
    family_id: str | None = None
    dataset: str | None = None
    run_id: str | None = None
    seed: int | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    schema_version: str = TRACE_SCHEMA_VERSION

    def validate(self) -> None:
        """Raise ``ValueError`` describing the first problem found."""
        if not isinstance(self.sample_id, str) or not self.sample_id:
            raise ValueError("sample_id must be a non-empty string.")
        for name in ("split", "profile", "reasoning_mode"):
            if not isinstance(getattr(self, name), str) or not getattr(self, name):
                raise ValueError(f"{self.sample_id}: {name} must be a non-empty string.")
        for name in ("max_new_tokens", "input_tokens", "output_tokens"):
            if not _is_int(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{self.sample_id}: {name} must be a non-negative integer.")
        if self.max_new_tokens == 0:
            raise ValueError(f"{self.sample_id}: max_new_tokens must be positive.")
        if self.output_tokens > self.max_new_tokens:
            raise ValueError(f"{self.sample_id}: output_tokens exceeds max_new_tokens.")
        if not isinstance(self.correct, bool):
            raise ValueError(f"{self.sample_id}: correct must be true or false.")
        if self.finish_reason not in FINISH_REASONS:
            raise ValueError(f"{self.sample_id}: finish_reason must be one of {FINISH_REASONS}.")
        if self.finish_reason == "length" and self.output_tokens != self.max_new_tokens:
            raise ValueError(f"{self.sample_id}: finish_reason 'length' requires output_tokens == max_new_tokens.")
        if self.answer_token_index is not None:
            if not _is_int(self.answer_token_index) or not 0 <= self.answer_token_index < self.output_tokens:
                raise ValueError(f"{self.sample_id}: answer_token_index must be in [0, output_tokens) or null.")
        if self.correct and self.answer_token_index is None:
            raise ValueError(f"{self.sample_id}: a correct sample must have an answer_token_index.")
        first = self.answer_first_seen_index
        if first is not None:
            if not _is_int(first) or not 0 <= first < self.output_tokens:
                raise ValueError(f"{self.sample_id}: answer_first_seen_index must be in [0, output_tokens) or null.")
            if self.answer_token_index is not None and first > self.answer_token_index:
                raise ValueError(f"{self.sample_id}: answer_first_seen_index cannot be after answer_token_index.")
        if len(self.step_confidences) != self.output_tokens:
            raise ValueError(f"{self.sample_id}: step_confidences must have one value per output token.")
        for value in self.step_confidences:
            if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or not 0.0 <= value <= 1.0:
                raise ValueError(f"{self.sample_id}: step_confidences must be probabilities in [0, 1].")

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "SampleTrace":
        known = {f.name for f in fields(cls)}
        unknown = set(data) - known
        if unknown:
            raise ValueError(f"Unknown trace fields: {sorted(unknown)}")
        trace = cls(**data)
        trace.validate()
        return trace


def save_traces_jsonl(traces: Iterable[SampleTrace], path: str | Path, decimals: int = 4) -> None:
    """Write traces as JSON lines (confidences rounded to keep files small)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for trace in traces:
            trace.validate()
            data = trace.to_dict()
            data["step_confidences"] = [round(float(c), decimals) for c in trace.step_confidences]
            handle.write(json.dumps(data, separators=(",", ":")) + "\n")


def load_traces_jsonl(path: str | Path) -> list[SampleTrace]:
    traces = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line_no, line in enumerate(handle, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                traces.append(SampleTrace.from_dict(json.loads(line)))
            except (ValueError, TypeError, json.JSONDecodeError) as exc:
                raise ValueError(f"{path}:{line_no}: {exc}") from None
    return traces


# --------------------------------------------------------------------------- #
# Helpers for the metrics logger
# --------------------------------------------------------------------------- #
def confidences_from_logits(step_logits: Sequence[Any], token_ids: Sequence[int]) -> list[float]:
    """Probability of each generated token from raw per-step logits.

    Works with ``model.generate(..., output_logits=True, return_dict_in_generate=True)``:
    pass ``out.logits`` (one tensor per step, shape [batch, vocab] -> use one row)
    and the generated token ids. Also accepts plain Python lists (used in tests).
    """
    if len(step_logits) != len(token_ids):
        raise ValueError("Need one logits vector per generated token.")
    if not step_logits:
        return []
    first = step_logits[0]
    if hasattr(first, "detach"):  # torch tensors
        import torch

        stacked = torch.stack([row.reshape(-1) for row in step_logits]).float()
        log_probs = torch.log_softmax(stacked, dim=-1)
        ids = torch.as_tensor(list(token_ids), device=log_probs.device).long().unsqueeze(1)
        return log_probs.gather(1, ids).squeeze(1).exp().tolist()

    probs = []
    for row, token_id in zip(step_logits, token_ids):
        peak = max(row)
        denom = sum(math.exp(v - peak) for v in row)
        probs.append(math.exp(row[token_id] - peak) / denom)
    return probs


def answer_token_index_from_texts(token_texts: Sequence[str], answer_char_end: int | None) -> int | None:
    """Map the character position where the final answer ends to a token index.

    ``token_texts`` are the decoded pieces of each generated token (their
    concatenation is the generated text); ``answer_char_end`` is the end offset of
    the extracted answer in that text (``None`` if no answer was found).
    """
    if answer_char_end is None:
        return None
    if answer_char_end <= 0:
        raise ValueError("answer_char_end must be positive.")
    position = 0
    for index, piece in enumerate(token_texts):
        position += len(piece)
        if position >= answer_char_end:
            return index
    return None
