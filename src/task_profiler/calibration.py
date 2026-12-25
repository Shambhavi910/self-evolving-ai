"""Fit and apply a small, reproducible model of benchmark success probability."""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Mapping, Sequence
from typing import Any

CALIBRATION_VERSION = "1.0"
FEATURES = ("input_tokens", "word_count", "number_count", "reasoning_cues",
            "constraint_cues", "advanced_code_cues")
CONTEXT_KEYS = ("model_id", "model_revision", "policy_id", "dataset", "token_count_source")
EASY_PROBABILITY = 0.75
HARD_PROBABILITY = 0.40
MIN_BRIER_GAIN = 0.01


def _canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def make_calibration_context(
    model_id: str, model_revision: str, profile_name: str, policy: Mapping[str, Any],
    dataset: str, token_count_source: str = "regex_estimate",
) -> dict[str, str]:
    """Identify the exact model and policy used to collect a baseline."""
    policy_hash = hashlib.sha256(_canonical(policy).encode()).hexdigest()
    return {"model_id": model_id, "model_revision": model_revision,
            "policy_id": f"{profile_name}:{policy_hash}", "dataset": dataset,
            "token_count_source": token_count_source}


def _vector(features: Mapping[str, Any]) -> list[float]:
    values = []
    for name in FEATURES:
        value = features.get(name)
        if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
            raise ValueError(f"Feature {name} must be a finite non-negative number.")
        values.append(math.log1p(value))
    return values


def _sigmoid(value: float) -> float:
    if value >= 0:
        return 1.0 / (1.0 + math.exp(-value))
    exp = math.exp(value)
    return exp / (1.0 + exp)


def _fit(rows: Sequence[dict], iterations: int = 1000) -> dict:
    vectors = [_vector(row["features"]) for row in rows]
    n, width = len(vectors), len(FEATURES)
    means = [sum(v[j] for v in vectors) / n for j in range(width)]
    deviations = [math.sqrt(sum((v[j] - means[j]) ** 2 for v in vectors) / n)
                  for j in range(width)]
    scales = [value if value >= 1e-8 else 1.0 for value in deviations]
    x = [[(v[j] - means[j]) / scales[j] for j in range(width)] for v in vectors]
    y = [int(row["correct"]) for row in rows]
    weights, intercept = [0.0] * width, 0.0
    # L2 regularization, fixed iterations and full-batch updates make the fit repeatable.
    for _ in range(iterations):
        errors = [_sigmoid(intercept + sum(a * b for a, b in zip(weights, v))) - target
                  for v, target in zip(x, y)]
        rate = 0.1
        intercept -= rate * sum(errors) / n
        for j in range(width):
            gradient = sum(error * v[j] for error, v in zip(errors, x)) / n + weights[j] / n
            weights[j] -= rate * gradient
    return {"means": means, "scales": scales, "weights": weights, "intercept": intercept}


def _predict(model: Mapping[str, Any], features: Mapping[str, Any]) -> float:
    vector = _vector(features)
    z = [(v - mean) / scale for v, mean, scale in zip(vector, model["means"], model["scales"])]
    return _sigmoid(model["intercept"] + sum(w * v for w, v in zip(model["weights"], z)))


def _fold(family: str, folds: int) -> int:
    digest = hashlib.sha256(f"profiler-calibration-v1:{family}".encode()).digest()
    return int.from_bytes(digest[:8], "big") % folds


def fit_calibration(
    records: Sequence[Mapping[str, Any]], context: Mapping[str, Any], *, folds: int = 5
) -> dict[str, Any]:
    """Fit on Search records and assess predictions on held-out families within Search."""
    if any(key not in context for key in CONTEXT_KEYS):
        raise ValueError(f"Calibration context must include {CONTEXT_KEYS}.")
    if context["token_count_source"] not in {"regex_estimate", "tokenizer"}:
        raise ValueError("Unsupported token count source.")
    if type(folds) is not int or folds < 2:
        raise ValueError("folds must be an integer of at least 2.")
    rows, seen = [], set()
    for record in records:
        row = dict(record)
        if row.get("split") != "search":
            raise ValueError("Calibration accepts Search records only.")
        if row.get("dataset") != context["dataset"]:
            raise ValueError("Record dataset does not match calibration context.")
        sample, family = row.get("sample_id"), row.get("family_id")
        if not isinstance(sample, str) or not sample or sample in seen:
            raise ValueError("Each record needs a unique sample_id.")
        if not isinstance(family, str) or not family or type(row.get("correct")) is not bool:
            raise ValueError("Each record needs a family_id and a boolean correct value.")
        if row["features"].get("token_count_source") != context["token_count_source"]:
            raise ValueError("Record token count source does not match calibration context.")
        _vector(row["features"])
        seen.add(sample)
        rows.append(row)
    rows.sort(key=lambda row: row["sample_id"])
    if len({r["family_id"] for r in rows}) < max(20, folds * 2) or len({r["correct"] for r in rows}) < 2:
        raise ValueError("Calibration needs at least 20 families and both correct and incorrect outcomes.")

    predictions = []
    for fold in range(folds):
        train = [r for r in rows if _fold(r["family_id"], folds) != fold]
        validation = [r for r in rows if _fold(r["family_id"], folds) == fold]
        if not validation:
            continue
        if not train or len({r["correct"] for r in train}) < 2:
            raise ValueError("A training fold lacks both outcomes. Collect more Search measurements.")
        model = _fit(train)
        mean = sum(r["correct"] for r in train) / len(train)
        predictions.extend((_predict(model, r["features"]), mean, int(r["correct"])) for r in validation)
    n = len(predictions)
    model_brier = sum((p - y) ** 2 for p, _, y in predictions) / n
    constant_brier = sum((p - y) ** 2 for _, p, y in predictions) / n
    use_features = constant_brier - model_brier >= MIN_BRIER_GAIN
    rate = sum(r["correct"] for r in rows) / len(rows)
    model = _fit(rows) if use_features else None
    # Record the selection rule so a weak feature model cannot imply reliable difficulty ranking.
    training_hash = hashlib.sha256(_canonical([
        [r["sample_id"], r["family_id"], r["features"], r["correct"]] for r in rows
    ]).encode()).hexdigest()
    identity = hashlib.sha256(_canonical([dict(context), training_hash, folds]).encode()).hexdigest()
    return {
        "schema_version": CALIBRATION_VERSION,
        "calibration_id": identity,
        "context": dict(context),
        "feature_names": list(FEATURES),
        "method": "regularized_logistic" if use_features else "constant_rate",
        "model": model,
        "base_success_rate": rate,
        "thresholds": {"easy": EASY_PROBABILITY, "hard": HARD_PROBABILITY},
        "training": {"split": "search", "samples": len(rows),
                     "families": len({r["family_id"] for r in rows}), "sha256": training_hash},
        "cross_validation": {"method": "grouped_hash_folds", "folds": folds,
                             "samples": n, "model_brier": model_brier,
                             "constant_brier": constant_brier, "minimum_brier_gain": MIN_BRIER_GAIN,
                             "selected_brier": model_brier if use_features else constant_brier},
    }


def calibrated_prediction(
    features: Mapping[str, Any], calibration: Mapping[str, Any], context: Mapping[str, Any]
) -> tuple[str, float]:
    if calibration.get("schema_version") != CALIBRATION_VERSION:
        raise ValueError("Unsupported calibration version.")
    if dict(context) != calibration.get("context"):
        raise ValueError("Calibration context does not match the requested model, policy and dataset.")
    if features.get("token_count_source") != context.get("token_count_source"):
        raise ValueError("Calibration token count source does not match the task profile.")
    if calibration.get("feature_names") != list(FEATURES):
        raise ValueError("Calibration feature definitions do not match this profiler.")
    method = calibration.get("method")
    if method == "regularized_logistic":
        probability = _predict(calibration["model"], features)
    elif method == "constant_rate":
        probability = float(calibration["base_success_rate"])
    else:
        raise ValueError("Unknown calibration method.")
    thresholds = calibration["thresholds"]
    difficulty = "easy" if probability >= thresholds["easy"] else "hard" if probability < thresholds["hard"] else "medium"
    return difficulty, probability
