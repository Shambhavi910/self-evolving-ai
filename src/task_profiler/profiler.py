"""Deterministic task profiling and collection of baseline measurements.

The difficulty estimate is a transparent heuristic. It can be calibrated using
benchmark results without changing the profile interface.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from typing import Any

from .calibration import calibrated_prediction

SCHEMA_VERSION = "1.0"
DIFFICULTIES = ("easy", "medium", "hard")
COMPUTE_BUDGETS = ("low", "medium", "high")
DATASET_CATEGORIES = {
    "gsm8k": "math",
    "mbpp": "code",
    "humaneval": "code",
    "openai_humaneval": "code",
}
REASONING_CUES = re.compile(
    r"\b(?:then|after|before|therefore|subsequently|each|remaining|first|finally)\b", re.I
)
CONSTRAINT_CUES = re.compile(r"\b(?:must|only|exactly|at least|at most|without|unless)\b", re.I)
ADVANCED_CODE_CUES = re.compile(
    r"\b(?:recursion|recursive|dynamic programming|graph|matrix|"
    r"regular expression|regex|complexity|nested|backtracking)\b", re.I
)
CODE_CUES = re.compile(r"\b(?:python|function|algorithm|implement|code|class)\b", re.I)
MATH_CUES = re.compile(r"\b(?:calculate|equation|sum|difference|product|number|total)\b", re.I)
TOKEN_PATTERN = re.compile(r"\w+|[^\w\s]", re.UNICODE)


@dataclass(frozen=True)
class ProfilerConfig:
    """Thresholds for the initial, uncalibrated difficulty heuristic."""

    medium_tokens: int = 80
    hard_tokens: int = 180
    medium_score: int = 2
    hard_score: int = 4

    def __post_init__(self) -> None:
        values = (self.medium_tokens, self.hard_tokens, self.medium_score, self.hard_score)
        if any(type(value) is not int or value <= 0 for value in values):
            raise ValueError("Profiler thresholds must be positive integers.")
        if self.hard_tokens <= self.medium_tokens or self.hard_score <= self.medium_score:
            raise ValueError("Hard thresholds must be greater than medium thresholds.")


def resource_snapshot() -> dict[str, Any]:
    """Read CUDA availability on request. PyTorch is optional for profiling."""
    try:
        import torch
    except ImportError:
        return {"status": "torch_unavailable", "cuda_available": False}
    if not torch.cuda.is_available():
        return {"status": "cuda_unavailable", "cuda_available": False}
    try:
        device = torch.cuda.current_device()
        free_bytes, total_bytes = torch.cuda.mem_get_info()
        return {
            "status": "cuda",
            "cuda_available": True,
            "device_name": torch.cuda.get_device_name(device),
            "free_vram_mb": free_bytes / (1024 ** 2),
            "total_vram_mb": total_bytes / (1024 ** 2),
        }
    except RuntimeError as exc:
        return {"status": "cuda_probe_failed", "cuda_available": True, "error": str(exc)}


def _category(text: str, dataset: str | None) -> tuple[str, str]:
    if dataset:
        key = dataset.lower().rstrip("/").split("/")[-1]
        if key in DATASET_CATEGORIES:
            return DATASET_CATEGORIES[key], "dataset"
    if CODE_CUES.search(text):
        return "code", "text"
    if MATH_CUES.search(text):
        return "math", "text"
    return "general", "fallback"


def _nonnegative_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _validate_limits(values: Mapping[str, Any] | None, kind: str) -> dict[str, Any]:
    result = dict(values or {})
    allowed = (
        {"min_accuracy", "max_latency_seconds", "max_peak_vram_mb"}
        if kind == "performance" else
        {"max_new_tokens", "max_flops", "max_gpu_seconds", "max_vram_mb", "max_evaluations"}
    )
    unknown = set(result) - allowed
    if unknown:
        raise ValueError(f"Unknown {kind} fields: {sorted(unknown)}")
    for key, value in result.items():
        if not _nonnegative_number(value):
            raise ValueError(f"{key} must be a finite, non-negative number.")
        if key in {"max_new_tokens", "max_evaluations"} and (type(value) is not int or value < 1):
            raise ValueError(f"{key} must be a positive integer.")
        if key == "min_accuracy" and value > 1:
            raise ValueError("min_accuracy must be between 0 and 1.")
    return result


def _baseline_record(metrics: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if metrics is None:
        return None
    record = dict(metrics)
    if not isinstance(record.get("run_id"), str) or not record["run_id"].strip():
        raise ValueError("Baseline measurements must include a run_id.")
    split = record.get("split")
    if not isinstance(split, str) or not split.strip():
        raise ValueError("Baseline measurements must include their split.")
    if re.sub(r"[ -]+", "_", split.lower().strip()) in {"holdout", "locked_holdout"}:
        raise ValueError("Locked holdout measurements cannot be used for profiling.")
    for key in ("accuracy", "flops", "generated_tokens"):
        if not _nonnegative_number(record.get(key)):
            raise ValueError(f"Baseline {key} must be a finite, non-negative number.")
    if record["accuracy"] > 1 or type(record["generated_tokens"]) is not int:
        raise ValueError("Baseline accuracy must be at most 1 and generated_tokens an integer.")
    # Reject values that cannot be written to the team's JSON experiment logs.
    json.dumps(record, allow_nan=False)
    return record


def _check_requirements(
    requirements: Mapping[str, Any], baseline: Mapping[str, Any] | None
) -> dict[str, bool | None]:
    result: dict[str, bool | None] = {}
    for requirement, metric in (
        ("min_accuracy", "accuracy"),
        ("max_latency_seconds", "latency_seconds"),
        ("max_peak_vram_mb", "peak_vram_mb"),
    ):
        if requirement not in requirements:
            continue
        measured = baseline.get(metric) if baseline and baseline.get("complete") is not False else None
        if not _nonnegative_number(measured):
            result[requirement] = None
        elif requirement == "min_accuracy":
            result[requirement] = measured >= requirements[requirement]
        else:
            result[requirement] = measured <= requirements[requirement]
    return result


def profile_task(
    task: str | Mapping[str, Any],
    *,
    compute_budget: str,
    dataset: str | None = None,
    performance_requirements: Mapping[str, Any] | None = None,
    resource_limits: Mapping[str, Any] | None = None,
    baseline_metrics: Mapping[str, Any] | None = None,
    baseline_measure: Callable[[Mapping[str, Any]], Mapping[str, Any]] | None = None,
    tokenizer: Any = None,
    probe_device: bool = False,
    difficulty_override: str | None = None,
    config: ProfilerConfig | None = None,
    calibration: Mapping[str, Any] | None = None,
    calibration_context: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Profile a task and attach supplied or freshly collected baseline metrics.

    A task can be text or a baseline problem with id, dataset, text and prompt.
    The profiler reads only the text or prompt and identification fields.
    """
    if isinstance(task, str):
        problem: Mapping[str, Any] = {"text": task}
    elif isinstance(task, Mapping):
        problem = task
    else:
        raise TypeError("task must be text or a mapping.")
    text = problem.get("text") or problem.get("prompt")
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Task text or prompt must be a non-empty string.")
    dataset = dataset or problem.get("dataset")
    if dataset is not None and not isinstance(dataset, str):
        raise ValueError("dataset must be a string.")
    if not isinstance(compute_budget, str) or compute_budget.strip().lower() not in COMPUTE_BUDGETS:
        raise ValueError(f"compute_budget must be one of {COMPUTE_BUDGETS}.")
    budget = compute_budget.strip().lower()
    if baseline_metrics is not None and baseline_measure is not None:
        raise ValueError("Provide baseline_metrics or baseline_measure, not both.")
    requirements = _validate_limits(performance_requirements, "performance")
    limits = _validate_limits(resource_limits, "resource")
    cfg = config or ProfilerConfig()

    if tokenizer is None:
        input_tokens = len(TOKEN_PATTERN.findall(text))
        token_source = "regex_estimate"
    else:
        input_tokens = len(tokenizer.encode(text, add_special_tokens=False))
        token_source = "tokenizer"
    category, category_source = _category(text, dataset)
    features = {
        "input_tokens": input_tokens,
        "token_count_source": token_source,
        "word_count": len(re.findall(r"\b\w+\b", text)),
        "number_count": len(re.findall(r"\b\d+(?:\.\d+)?\b", text)),
        "reasoning_cues": len(REASONING_CUES.findall(text)),
        "constraint_cues": len(CONSTRAINT_CUES.findall(text)),
        "advanced_code_cues": len({cue.lower() for cue in ADVANCED_CODE_CUES.findall(text)}),
    }
    score = int(input_tokens >= cfg.medium_tokens) + int(input_tokens >= cfg.hard_tokens)
    score += int(features["reasoning_cues"] >= 1) + int(features["reasoning_cues"] >= 3)
    score += int(features["constraint_cues"] >= 2)
    if category == "math":
        score += int(features["number_count"] >= 3) + int(features["number_count"] >= 6)
    if category == "code":
        score += min(2, features["advanced_code_cues"])
    difficulty = "hard" if score >= cfg.hard_score else "medium" if score >= cfg.medium_score else "easy"
    difficulty_source = "heuristic"
    success_probability = None
    calibration_id = None
    calibration_method = None
    if calibration is not None:
        if calibration_context is None:
            raise ValueError("calibration_context is required with a calibration.")
        if calibration_context.get("dataset") != dataset:
            raise ValueError("Calibration dataset does not match the task dataset.")
        difficulty, success_probability = calibrated_prediction(features, calibration, calibration_context)
        calibration_id = calibration["calibration_id"]
        calibration_method = calibration["method"]
        difficulty_source = "calibrated"
    elif calibration_context is not None:
        raise ValueError("calibration_context requires a calibration.")
    if difficulty_override is not None:
        if not isinstance(difficulty_override, str) or difficulty_override.strip().lower() not in DIFFICULTIES:
            raise ValueError(f"difficulty_override must be one of {DIFFICULTIES}.")
        difficulty = difficulty_override.strip().lower()
        difficulty_source = "override"

    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    task_id = problem.get("id")
    if task_id is None:
        task_id = problem.get("task_id")
    if task_id is None:
        task_id = f"task-{digest[:16]}"
    if (not isinstance(task_id, (str, int)) or isinstance(task_id, bool)
            or isinstance(task_id, str) and not task_id.strip()):
        raise ValueError("Task ID must be a non-empty string or integer.")
    if baseline_measure is not None:
        split = re.sub(r"[ -]+", "_", str(problem.get("split", "")).lower().strip())
        if split in {"holdout", "locked_holdout"}:
            raise ValueError("Locked holdout tasks cannot be used for baseline profiling.")
        baseline_metrics = baseline_measure(problem)
        if baseline_metrics is None:
            raise ValueError("baseline_measure must return baseline measurements.")
    baseline = _baseline_record(baseline_metrics)
    cap = limits.get("max_new_tokens")
    return {
        "schema_version": SCHEMA_VERSION,
        "task_id": str(task_id),
        "text_sha256": digest,
        "dataset": dataset,
        "task_category": category,
        "category_source": category_source,
        "task_difficulty": difficulty,
        "difficulty_source": difficulty_source,
        "difficulty_score": score,
        "estimated_success_probability": success_probability,
        "calibration_id": calibration_id,
        "calibration_method": calibration_method,
        "profiler_config": asdict(cfg),
        "features": features,
        "compute_budget": budget,
        "performance_requirements": requirements,
        "initial_computational_requirements": {
            "input_tokens": input_tokens,
            "max_new_tokens": cap,
            "context_tokens_with_cap": input_tokens + cap if cap is not None else None,
            "resource_limits": limits,
        },
        "resource_snapshot": resource_snapshot() if probe_device else None,
        "baseline_metrics": baseline,
        "baseline_meets_requirements": _check_requirements(requirements, baseline),
    }


def initial_compute_config(profile: Mapping[str, Any]) -> dict[str, Any]:
    """Get the controller's initial policy and apply an explicit output-token cap."""
    from src.adaptive_compute.controller import get_compute_config

    if profile.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported task profile schema version.")
    config = get_compute_config(profile["task_difficulty"], profile["compute_budget"])
    cap = profile["initial_computational_requirements"]["max_new_tokens"]
    if cap is not None:
        if type(cap) is not int or cap < 1:
            raise ValueError("max_new_tokens must be a positive integer.")
        config["max_new_tokens"] = min(config["max_new_tokens"], cap)
    return config
