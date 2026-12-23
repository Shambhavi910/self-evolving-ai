"""Q3 log replay: estimate a configuration's cost from recorded traces, before running it.

For a candidate profile we pick recorded traces with the same ``reasoning_mode``
and replay each one under the candidate's token budget and early-exit rule:

* shorter budget  -> cut the trace; the answer survives only if it was complete
                     before the cut (``answer_token_index < budget``);
* early exit      -> stop where a sliding-window mean of the per-step confidences
                     first reaches the threshold, plus a few tokens to emit the answer;
* larger budget than the recorded run -> the continuation is unknown, so the
                     estimate becomes an interval.

Everything that cannot be known from the logs is reported as a [low, high] range
instead of being guessed. Accuracy is bounded the same way: ``accuracy_low``
counts unknown outcomes as wrong, ``accuracy_high`` counts them as right. The
point estimate ``accuracy`` uses ``answer_first_seen_index`` when the logger
records it (an early exit after the answer first appeared probably keeps it),
and counts other unknown outcomes as half right.

Assumptions (also listed in the docs): replay is exact for budget truncation
when sampling settings match the recorded run; with different temperature/top-p
it is an approximation (flagged), and the effect of verification steps on
accuracy is not modelled (flagged).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Iterable, Sequence

from .flops import QWEN3_0_6B, ModelSpec, analytical_flops
from .trace import FORBIDDEN_SPLITS, SampleTrace

ESTIMATE_QUALITIES = ("replayed", "partial", "bound")


@dataclass(frozen=True)
class ReplayConfig:
    early_exit_window: int = 16
    early_exit_min_tokens: int = 32
    early_exit_answer_overhead: int = 24
    verification_tokens_per_step: int = 128

    def __post_init__(self) -> None:
        if self.early_exit_window < 1 or self.early_exit_min_tokens < 1:
            raise ValueError("early_exit_window and early_exit_min_tokens must be at least 1.")
        if self.early_exit_answer_overhead < 0 or self.verification_tokens_per_step < 0:
            raise ValueError("Token overheads cannot be negative.")

    @classmethod
    def from_dict(cls, data: dict) -> "ReplayConfig":
        unknown = set(data) - {f for f in cls.__dataclass_fields__}
        if unknown:
            raise ValueError(f"Unknown replay config keys: {sorted(unknown)}")
        return cls(**data)


@dataclass(frozen=True)
class SampleReplay:
    output_tokens_low: int
    output_tokens_high: int
    correct: bool | None  # None = cannot be known from the log
    exited_early: bool
    truncated: bool
    # Best guess when ``correct`` is None (used only for the point estimate, never for bounds).
    likely_correct: bool | None = None


@dataclass
class ReplayEstimate:
    n_samples: int
    quality: str
    source_profile: str | None
    source_max_new_tokens: int | None
    mean_input_tokens: float
    mean_output_tokens: float
    mean_output_tokens_low: float
    mean_output_tokens_high: float
    mean_flops: float
    mean_flops_low: float
    mean_flops_high: float
    accuracy: float | None
    accuracy_low: float | None
    accuracy_high: float | None
    unknown_fraction: float
    early_exit_fraction: float
    truncated_fraction: float
    flags: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    def as_metrics(self, n_samples: int | None = None) -> dict:
        """Metrics in the Verification Engine format, from point estimates.

        Only for offline dry runs: these are estimates, not measurements.
        """
        n = n_samples or self.n_samples
        return {
            "accuracy": self.accuracy if self.accuracy is not None else 0.0,
            "flops": self.mean_flops * n,
            "flops_per_sample": self.mean_flops,
            "generated_tokens": int(round(self.mean_output_tokens * n)),
            "evaluation_mode": "replay",
            "replay_quality": self.quality,
        }


def first_early_exit(confidences: Sequence[float], threshold: float, window: int, min_tokens: int) -> int | None:
    """Number of tokens generated when the exit rule first fires, or ``None``.

    Rule: after at least ``min_tokens`` tokens, stop as soon as the mean confidence
    of the last ``window`` tokens is >= ``threshold``.
    """
    running = 0.0
    for i, value in enumerate(confidences):
        running += value
        if i >= window:
            running -= confidences[i - window]
        produced = i + 1
        if produced >= window and produced >= min_tokens and running / window >= threshold:
            return produced
    return None


def replay_sample(trace: SampleTrace, budget: int, threshold: float | None, config: ReplayConfig) -> SampleReplay:
    """Replay one recorded run under a new token budget and early-exit threshold."""
    length = trace.output_tokens
    answer = trace.answer_token_index

    exit_at = None
    if threshold is not None:
        exit_at = first_early_exit(
            trace.step_confidences, threshold, config.early_exit_window, config.early_exit_min_tokens
        )
    if exit_at is not None and exit_at < min(length, budget):
        produced = min(exit_at + config.early_exit_answer_overhead, budget)
        if answer is not None and answer < exit_at:
            return SampleReplay(produced, produced, trace.correct, True, False)
        # The model is forced to answer from unfinished reasoning. If the final answer
        # had already appeared (e.g. inside <think>), it will most likely repeat it.
        likely = None
        first_seen = trace.answer_first_seen_index
        if answer is not None and first_seen is not None:
            likely = trace.correct if first_seen < exit_at else False
        return SampleReplay(produced, produced, None, True, False, likely)

    if trace.finish_reason == "eos" or budget <= length:
        if length <= budget:
            return SampleReplay(length, length, trace.correct, False, False)
        answer_done = answer is not None and answer < budget
        return SampleReplay(budget, budget, trace.correct and answer_done, False, True)

    # The recorded run was cut at its own budget and the candidate allows more tokens:
    # we cannot see what the model would have generated next.
    if trace.correct:
        return SampleReplay(length, budget, True, False, False)
    return SampleReplay(length, budget, None, False, False)


class TraceLibrary:
    """Validated traces grouped by (profile, reasoning_mode, max_new_tokens).

    Traces from the Locked Holdout are refused; traces from other splits that are
    not in ``allowed_splits`` are ignored (counted in ``excluded``).
    """

    def __init__(self, traces: Iterable[SampleTrace], allowed_splits: Sequence[str] = ("search",)) -> None:
        allowed = set(allowed_splits)
        if allowed & FORBIDDEN_SPLITS:
            raise ValueError("The locked holdout split must never be used for search or replay.")
        self.allowed_splits = tuple(sorted(allowed))
        self.traces: list[SampleTrace] = []
        self.excluded = 0
        for trace in traces:
            trace.validate()
            if trace.split in FORBIDDEN_SPLITS:
                raise ValueError(f"Trace {trace.sample_id} comes from the locked holdout split '{trace.split}'.")
            if trace.split not in allowed:
                self.excluded += 1
                continue
            self.traces.append(trace)
        if not self.traces:
            raise ValueError(f"No traces left after filtering to splits {self.allowed_splits}.")
        self._groups: dict[tuple[str, str, int], list[SampleTrace]] = {}
        for trace in self.traces:
            key = (trace.profile, trace.reasoning_mode, trace.max_new_tokens)
            self._groups.setdefault(key, []).append(trace)

    @property
    def groups(self) -> dict[tuple[str, str, int], list[SampleTrace]]:
        return self._groups

    def profiles(self) -> list[str]:
        return sorted({key[0] for key in self._groups})

    def best_source(self, reasoning_mode: str, budget: int) -> tuple[str, int, list[SampleTrace]] | None:
        """Prefer a group whose budget covers the candidate's (exact truncation replay),
        then the largest sample count, then the largest budget."""
        options = [(key, traces) for key, traces in self._groups.items() if key[1] == reasoning_mode]
        if not options:
            return None
        covering = [opt for opt in options if opt[0][2] >= budget]
        pool = covering or options
        (profile, _, source_budget), traces = max(pool, key=lambda opt: (len(opt[1]), opt[0][2], opt[0][0]))
        return profile, source_budget, traces

    def baseline_stats(self, profile: str, spec: ModelSpec = QWEN3_0_6B) -> dict:
        traces = [t for t in self.traces if t.profile == profile]
        if not traces:
            raise ValueError(f"No traces for baseline profile '{profile}'. Available: {self.profiles()}")
        n = len(traces)
        return {
            "profile": profile,
            "n_samples": n,
            "accuracy": sum(t.correct for t in traces) / n,
            "mean_input_tokens": sum(t.input_tokens for t in traces) / n,
            "mean_output_tokens": sum(t.output_tokens for t in traces) / n,
            "mean_flops": sum(analytical_flops(t.input_tokens, t.output_tokens, spec) for t in traces) / n,
        }


class ReplayEstimator:
    """Estimate cost and accuracy of a candidate profile by replaying recorded traces."""

    def __init__(self, library: TraceLibrary, spec: ModelSpec = QWEN3_0_6B, config: ReplayConfig | None = None) -> None:
        self.library = library
        self.spec = spec
        self.config = config or ReplayConfig()

    def _verification_flops(self, input_tokens: float, output_tokens: float, steps: int) -> float:
        """Each verification step re-reads prompt + answer and generates a short check."""
        extra = self.config.verification_tokens_per_step
        return steps * analytical_flops(input_tokens + output_tokens, extra, self.spec) if steps > 0 else 0.0

    def estimate(self, genome: dict) -> ReplayEstimate:
        mode = genome["reasoning_mode"]
        budget = int(genome["max_new_tokens"])
        threshold = genome.get("early_exit_threshold")
        steps = int(genome.get("verification_steps") or 0)
        flags: list[str] = []
        if steps > 0:
            flags.append("verification_effect_on_accuracy_unmodelled")

        source = self.library.best_source(mode, budget)
        if source is None:
            return self._bound_estimate(budget, steps, flags + [f"no_traces_for_reasoning_mode:{mode}"])
        profile, source_budget, traces = source
        if budget > source_budget:
            flags.append("budget_exceeds_recorded_runs")
        if self._sampling_differs(genome, traces):
            flags.append("sampling_params_differ_from_recorded_runs")

        n = len(traces)
        extra_out = steps * self.config.verification_tokens_per_step
        sums = dict.fromkeys(("inp", "out", "out_lo", "out_hi", "fl", "fl_lo", "fl_hi"), 0.0)
        right = unknown = exited = truncated = ranged = 0
        guessed = 0.0
        for trace in traces:
            rep = replay_sample(trace, budget, threshold, self.config)
            mid = (rep.output_tokens_low + rep.output_tokens_high) / 2.0
            inp = trace.input_tokens
            sums["inp"] += inp
            sums["out"] += mid + extra_out
            sums["out_lo"] += rep.output_tokens_low + extra_out
            sums["out_hi"] += rep.output_tokens_high + extra_out
            sums["fl"] += analytical_flops(inp, mid, self.spec) + self._verification_flops(inp, mid, steps)
            sums["fl_lo"] += analytical_flops(inp, rep.output_tokens_low, self.spec) + self._verification_flops(
                inp, rep.output_tokens_low, steps
            )
            sums["fl_hi"] += analytical_flops(inp, rep.output_tokens_high, self.spec) + self._verification_flops(
                inp, rep.output_tokens_high, steps
            )
            if rep.correct is None:
                unknown += 1
                guessed += 0.5 if rep.likely_correct is None else float(rep.likely_correct)
            elif rep.correct:
                right += 1
            exited += rep.exited_early
            truncated += rep.truncated
            ranged += rep.output_tokens_high > rep.output_tokens_low

        quality = "replayed" if unknown == 0 and ranged == 0 and not flags else "partial"
        return ReplayEstimate(
            n_samples=n,
            quality=quality,
            source_profile=profile,
            source_max_new_tokens=source_budget,
            mean_input_tokens=sums["inp"] / n,
            mean_output_tokens=sums["out"] / n,
            mean_output_tokens_low=sums["out_lo"] / n,
            mean_output_tokens_high=sums["out_hi"] / n,
            mean_flops=sums["fl"] / n,
            mean_flops_low=sums["fl_lo"] / n,
            mean_flops_high=sums["fl_hi"] / n,
            accuracy=(right + guessed) / n,
            accuracy_low=right / n,
            accuracy_high=(right + unknown) / n,
            unknown_fraction=unknown / n,
            early_exit_fraction=exited / n,
            truncated_fraction=truncated / n,
            flags=flags,
        )

    def _bound_estimate(self, budget: int, steps: int, flags: list[str]) -> ReplayEstimate:
        """No recorded runs for this reasoning mode: only a worst-case cost bound is possible."""
        traces = self.library.traces
        n = len(traces)
        inp = sum(t.input_tokens for t in traces) / n
        extra_out = steps * self.config.verification_tokens_per_step
        high = analytical_flops(inp, budget, self.spec) + self._verification_flops(inp, budget, steps)
        low = analytical_flops(inp, 0, self.spec)
        return ReplayEstimate(
            n_samples=0,
            quality="bound",
            source_profile=None,
            source_max_new_tokens=None,
            mean_input_tokens=inp,
            mean_output_tokens=float(budget + extra_out),
            mean_output_tokens_low=0.0,
            mean_output_tokens_high=float(budget + extra_out),
            mean_flops=high,
            mean_flops_low=low,
            mean_flops_high=high,
            accuracy=None,
            accuracy_low=None,
            accuracy_high=None,
            unknown_fraction=1.0,
            early_exit_fraction=0.0,
            truncated_fraction=0.0,
            flags=flags,
        )

    @staticmethod
    def _sampling_differs(genome: dict, traces: list[SampleTrace]) -> bool:
        for name in ("temperature", "top_p", "top_k"):
            recorded = {getattr(t, name) for t in traces if getattr(t, name) is not None}
            if recorded and genome.get(name) not in recorded:
                return True
        return False
