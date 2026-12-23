"""Q3 Cost Gate: decide, before running a candidate, whether it is worth evaluating.

Research question Q3 (Section 21): "How should the system estimate the
computational cost of a proposed modification before executing it?"

For every candidate proposed by the Evolutionary Discovery Engine the gate:

1. estimates its per-execution cost and accuracy by log replay (``replay.py``);
2. projects the savings against the baseline, the cost of evaluating it, its
   break-even point and the net savings S_net at the deployment horizon (Section 16);
3. returns ``pass`` or ``reject`` with the reasons.

A candidate is rejected only when even the *optimistic* end of the estimate fails
a rule, so uncertainty never causes a good candidate to be thrown away:

* optimistic relative saving  < ``min_relative_savings``;
* Wilson upper bound of the optimistic replayed accuracy < baseline accuracy - ``accuracy_margin``;
* it could not recover the cost of its own evaluation within ``horizon_executions``.

Seeds and candidates whose reasoning mode has no recorded traces are passed
(``on_unavailable: pass``) because nothing reliable can be said about them.
"""

from __future__ import annotations

import math
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Sequence

import yaml

from .flops import QWEN3_0_6B, ModelSpec
from .replay import ReplayConfig, ReplayEstimator, TraceLibrary
from .savings import break_even_point, json_safe, net_computational_savings, wilson_interval
from .trace import FORBIDDEN_SPLITS, SampleTrace, load_traces_jsonl

REPORT_SCHEMA_VERSION = "cost-gate-1.0"
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = PROJECT_ROOT / "configs" / "cost_gate.yaml"


@dataclass
class CostGateConfig:
    baseline_profile: str = "default"
    horizon_executions: int = 10_000
    eval_samples_per_candidate: int | None = None
    min_relative_savings: float | None = 0.05
    accuracy_margin: float = 0.02
    wilson_z: float = 1.96
    on_unavailable: str = "pass"
    allowed_splits: list = field(default_factory=lambda: ["search"])
    model: ModelSpec = field(default_factory=lambda: QWEN3_0_6B)
    replay: ReplayConfig = field(default_factory=ReplayConfig)

    def __post_init__(self) -> None:
        if self.horizon_executions <= 0:
            raise ValueError("horizon_executions must be positive.")
        if self.eval_samples_per_candidate is not None and self.eval_samples_per_candidate <= 0:
            raise ValueError("eval_samples_per_candidate must be positive or null.")
        if self.accuracy_margin < 0:
            raise ValueError("accuracy_margin cannot be negative.")
        if self.wilson_z <= 0:
            raise ValueError("wilson_z must be positive.")
        if self.on_unavailable not in ("pass", "reject"):
            raise ValueError("on_unavailable must be 'pass' or 'reject'.")
        if set(self.allowed_splits) & FORBIDDEN_SPLITS:
            raise ValueError("The locked holdout split must never be used by the cost gate.")

    @classmethod
    def from_dict(cls, data: dict) -> "CostGateConfig":
        values = {k: v for k, v in data.items() if k != "cost_gate_version"}
        unknown = set(values) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"Unknown cost gate config keys: {sorted(unknown)}")
        if isinstance(values.get("model"), dict):
            values["model"] = ModelSpec.from_dict(values["model"])
        if isinstance(values.get("replay"), dict):
            values["replay"] = ReplayConfig.from_dict(values["replay"])
        return cls(**values)

    @classmethod
    def from_yaml(cls, path: str | Path = DEFAULT_CONFIG_PATH) -> "CostGateConfig":
        with open(path, "r", encoding="utf-8") as handle:
            return cls.from_dict(yaml.safe_load(handle) or {})

    def to_dict(self) -> dict:
        data = asdict(self)
        data["model"] = self.model.to_dict()
        return data


@dataclass
class CostGateReport:
    candidate_id: str | None
    decision: str
    reasons: list[str]
    estimate: dict
    baseline: dict
    projected: dict
    report_id: str = field(default_factory=lambda: f"cg-{uuid.uuid4().hex[:12]}")
    created_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    schema_version: str = REPORT_SCHEMA_VERSION

    @property
    def passed(self) -> bool:
        return self.decision == "pass"

    def to_dict(self) -> dict:
        return json_safe(asdict(self))


class CostGate:
    """Pre-evaluation filter for candidate configurations (staged evaluation, Section 19)."""

    def __init__(self, library: TraceLibrary, config: CostGateConfig | None = None, baseline: dict | None = None) -> None:
        self.config = config or CostGateConfig()
        self.library = library
        self.estimator = ReplayEstimator(library, self.config.model, self.config.replay)
        stats = library.baseline_stats(self.config.baseline_profile, self.config.model) if baseline is None else None
        self.baseline = dict(baseline) if baseline is not None else stats
        for key in ("accuracy", "mean_flops"):
            if key not in self.baseline:
                raise ValueError(f"Baseline must provide '{key}'.")
        if self.baseline["mean_flops"] <= 0:
            raise ValueError("Baseline mean_flops must be positive.")

    @classmethod
    def from_traces(cls, traces: Sequence[SampleTrace], config: CostGateConfig | None = None) -> "CostGate":
        config = config or CostGateConfig()
        return cls(TraceLibrary(traces, allowed_splits=config.allowed_splits), config)

    @classmethod
    def from_files(cls, traces_path: str | Path, config_path: str | Path = DEFAULT_CONFIG_PATH) -> "CostGate":
        return cls.from_traces(load_traces_jsonl(traces_path), CostGateConfig.from_yaml(config_path))

    def evaluate(self, genome: dict, candidate_id: str | None = None, search_cost_so_far: float = 0.0) -> CostGateReport:
        """Estimate a candidate and decide whether to spend real compute on it."""
        cfg = self.config
        est = self.estimator.estimate(genome)
        base_flops = float(self.baseline["mean_flops"])
        base_acc = self.baseline.get("accuracy")
        floor = base_acc - cfg.accuracy_margin if base_acc is not None else None
        n_eval = cfg.eval_samples_per_candidate or est.n_samples or int(self.baseline.get("n_samples", 1))

        eval_cost = n_eval * est.mean_flops
        eval_cost_optimistic = n_eval * est.mean_flops_low
        saving = base_flops - est.mean_flops
        saving_optimistic = base_flops - est.mean_flops_low
        relative = saving / base_flops
        relative_optimistic = saving_optimistic / base_flops

        accuracy_upper = None
        if est.accuracy_high is not None and est.n_samples > 0:
            hits = int(round(est.accuracy_high * est.n_samples))
            accuracy_upper = wilson_interval(hits, est.n_samples, cfg.wilson_z)[1]

        break_even_marginal = break_even_point(eval_cost, base_flops, est.mean_flops)
        break_even_optimistic = break_even_point(eval_cost_optimistic, base_flops, est.mean_flops_low)
        c_evolution = max(0.0, float(search_cost_so_far)) + eval_cost
        break_even_cumulative = break_even_point(c_evolution, base_flops, est.mean_flops)
        net_savings = net_computational_savings(c_evolution, cfg.horizon_executions, est.mean_flops, base_flops)

        reasons: list[str] = []
        rejected = False
        if est.quality == "bound":
            if cfg.on_unavailable == "reject":
                rejected = True
                reasons.append("no recorded traces for this reasoning mode, and on_unavailable is 'reject'")
            else:
                reasons.append("no recorded traces for this reasoning mode; passed on to real evaluation")
        else:
            if cfg.min_relative_savings is not None and relative_optimistic < cfg.min_relative_savings:
                rejected = True
                reasons.append(
                    f"projected saving {relative_optimistic:.1%} (optimistic) is below the required "
                    f"{cfg.min_relative_savings:.1%}"
                )
            if accuracy_upper is not None and floor is not None and accuracy_upper < floor:
                rejected = True
                reasons.append(
                    f"replayed accuracy upper bound {accuracy_upper:.3f} is below the floor {floor:.3f} "
                    f"(baseline {base_acc:.3f} - margin {cfg.accuracy_margin:.3f})"
                )
            if saving_optimistic > 0 and break_even_optimistic > cfg.horizon_executions:
                rejected = True
                reasons.append(
                    f"needs {break_even_optimistic:,.0f} executions to repay its own evaluation, "
                    f"more than the horizon of {cfg.horizon_executions:,}"
                )
            if not rejected:
                reasons.append(
                    f"projected saving {relative:.1%} per execution; break-even after "
                    f"{break_even_marginal:,.1f} executions"
                    if math.isfinite(break_even_marginal)
                    else "passes all rules under the optimistic estimate"
                )

        return CostGateReport(
            candidate_id=candidate_id,
            decision="reject" if rejected else "pass",
            reasons=reasons,
            estimate=est.to_dict(),
            baseline=dict(self.baseline),
            projected={
                "cost_unit": "analytical_flops",
                "savings_per_execution": saving,
                "relative_savings": relative,
                "relative_savings_optimistic": relative_optimistic,
                "evaluation_samples": n_eval,
                "evaluation_cost": eval_cost,
                "search_cost_so_far": float(search_cost_so_far),
                "break_even_executions_marginal": break_even_marginal,
                "break_even_executions_cumulative": break_even_cumulative,
                "net_savings_percent_at_horizon": net_savings,
                "horizon_executions": cfg.horizon_executions,
                "accuracy_floor": floor,
                "accuracy_upper_bound": accuracy_upper,
            },
        )


def prediction_error(report: CostGateReport | dict, measured: dict) -> dict:
    """Compare a gate estimate with real measurements (to validate Q3 estimates).

    ``measured`` may contain ``accuracy``, ``flops_per_sample`` and ``mean_output_tokens``.
    """
    data = report.to_dict() if hasattr(report, "to_dict") else report
    est = data["estimate"]
    out: dict[str, Any] = {"candidate_id": data.get("candidate_id"), "quality": est.get("quality")}
    if measured.get("flops_per_sample") is not None and est.get("mean_flops"):
        real = float(measured["flops_per_sample"])
        out["flops_relative_error"] = (float(est["mean_flops"]) - real) / real if real else None
        out["flops_within_bounds"] = float(est["mean_flops_low"]) <= real <= float(est["mean_flops_high"])
    if measured.get("mean_output_tokens") is not None:
        real = float(measured["mean_output_tokens"])
        out["output_tokens_error"] = float(est["mean_output_tokens"]) - real
    if measured.get("accuracy") is not None and est.get("accuracy") is not None:
        real = float(measured["accuracy"])
        out["accuracy_error"] = float(est["accuracy"]) - real
        out["accuracy_within_bounds"] = float(est["accuracy_low"]) <= real <= float(est["accuracy_high"])
    return out
