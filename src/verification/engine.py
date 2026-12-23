import re
import math
from datetime import datetime, timezone
import uuid

def normalize_answer(answer: str) -> str:
    """Normalize an answer before comparing it."""

    answer = answer.strip().lower()
    answer = re.sub(r"[^a-z0-9\s]", "", answer)
    answer = re.sub(r"\s+", " ", answer)

    return answer


def check_exact_match(predicted_answer: str, expected_answer: str) -> bool:
    """Check whether two normalized answers match."""

    predicted = normalize_answer(predicted_answer)
    expected = normalize_answer(expected_answer)

    return predicted == expected

def evaluate_answers(predictions: list[str], expected_answers: list[str]) -> dict:
    """Evaluate model predictions against expected answers."""

    if len(predictions) != len(expected_answers):
        raise ValueError("Predictions and expected answers must have equal lengths.")

    if not predictions:
        raise ValueError("Answer lists cannot be empty.")

    correct = sum(
        check_exact_match(predicted, expected)
        for predicted, expected in zip(predictions, expected_answers)
    )

    total = len(expected_answers)
    accuracy = correct / total

    return {
        "correct": correct,
        "total": total,
        "accuracy": accuracy
    }


def validate_metrics(metrics: dict) -> None:
    """Validate evaluation and optional GPU performance metrics."""

    required_keys = {"accuracy", "flops", "generated_tokens"}

    if not isinstance(metrics, dict):
        raise ValueError("Metrics must be a dictionary.")

    if not required_keys.issubset(metrics):
        raise ValueError("Missing required evaluation metrics.")

    accuracy = metrics["accuracy"]
    flops = metrics["flops"]
    tokens = metrics["generated_tokens"]

    if not isinstance(accuracy, (int, float)) or isinstance(accuracy, bool):
        raise ValueError("Accuracy must be a number.")

    if not math.isfinite(accuracy) or not 0 <= accuracy <= 1:
        raise ValueError("Accuracy must be a finite number between 0 and 1.")

    if not isinstance(flops, (int, float)) or isinstance(flops, bool):
        raise ValueError("FLOPs must be a number.")

    if not math.isfinite(flops) or flops < 0:
        raise ValueError("FLOPs must be finite and non-negative.")

    if not isinstance(tokens, int) or isinstance(tokens, bool):
        raise ValueError("Generated tokens must be an integer.")

    if tokens < 0:
        raise ValueError("Generated tokens cannot be negative.")

    # Validate optional GPU metrics
    gpu_seconds = metrics.get("gpu_seconds")

    if gpu_seconds is not None:
        if not isinstance(gpu_seconds, (int, float)) or isinstance(gpu_seconds, bool):
            raise ValueError("GPU seconds must be a number.")

        if not math.isfinite(gpu_seconds) or gpu_seconds < 0:
            raise ValueError("GPU seconds must be finite and non-negative.")

    peak_vram_mb = metrics.get("peak_vram_mb")

    if peak_vram_mb is not None:
        if not isinstance(peak_vram_mb, (int, float)) or isinstance(peak_vram_mb, bool):
            raise ValueError("Peak VRAM must be a number.")

        if not math.isfinite(peak_vram_mb) or peak_vram_mb < 0:
            raise ValueError("Peak VRAM must be finite and non-negative.")


def compare_configurations(baseline: dict, candidate: dict) -> dict:
    """Compare candidate performance against the stable baseline."""

    validate_metrics(baseline)
    validate_metrics(candidate)

    accuracy_ok = candidate["accuracy"] >= baseline["accuracy"]

    flops_ok = candidate["flops"] <= baseline["flops"]

    tokens_ok = (
        candidate["generated_tokens"] <= baseline["generated_tokens"]
    )

    cost_improved = (
        candidate["flops"] < baseline["flops"]
        or candidate["generated_tokens"] < baseline["generated_tokens"]
    )

    accepted = accuracy_ok and flops_ok and tokens_ok and cost_improved

    return {
        "accepted": accepted,
        "accuracy_ok": accuracy_ok,
        "flops_ok": flops_ok,
        "tokens_ok": tokens_ok,
        "cost_improved": cost_improved
    }





def create_experiment_record(config: dict, metrics: dict) -> dict:
    """Create a structured record for an experiment."""

    validate_metrics(metrics)

    return {
        "run_id": str(uuid.uuid4()),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "config": config,
        "metrics": metrics,
        "status": "pending"
    }

def verify_experiment(record: dict, baseline_metrics: dict) -> dict:
    """Verify an experiment against the stable baseline."""

    if not isinstance(record, dict):
        raise ValueError("Experiment record must be a dictionary.")

    if "metrics" not in record:
        raise ValueError("Experiment record is missing metrics.")

    comparison = compare_configurations(
        baseline_metrics,
        record["metrics"]
    )

    record["status"] = (
        "accepted" if comparison["accepted"] else "rejected"
    )

    record["comparison"] = comparison

    return record

def create_baseline_snapshot(
    baseline_path: str,
    snapshot_dir: str
) -> str:
    """Create a separate backup of the stable baseline configuration."""

    import shutil
    from pathlib import Path

    source = Path(baseline_path)
    destination_dir = Path(snapshot_dir)

    if not source.is_file():
        raise FileNotFoundError("Baseline configuration not found.")

    destination_dir.mkdir(parents=True, exist_ok=True)

    snapshot_path = destination_dir / (
        f"baseline_policy_{uuid.uuid4().hex}.yaml"
    )

    shutil.copy2(source, snapshot_path)

    return str(snapshot_path)

def save_experiment_record(record: dict, output_dir: str) -> str:
    """Save an experiment record as a JSON file."""

    import json
    from pathlib import Path

    validate_experiment_record(record)

    directory = Path(output_dir)
    directory.mkdir(parents=True, exist_ok=True)

    file_path = directory / f"{record['run_id']}.json"
    if file_path.exists():
        raise FileExistsError("Experiment record already exists.")

    with file_path.open("w", encoding="utf-8") as file:
        json.dump(record, file, indent=4)

    return str(file_path)

def load_experiment_record(file_path: str) -> dict:
    """Load a saved experiment record from a JSON file."""

    import json
    from pathlib import Path

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError("Experiment record not found.")

    with path.open("r", encoding="utf-8") as file:
        record = json.load(file)

    validate_experiment_record(record)

    return record

def load_all_experiment_records(output_dir: str) -> list[dict]:
    """Load all saved experiment records from a directory."""

    from pathlib import Path

    directory = Path(output_dir)

    if not directory.is_dir():
        raise FileNotFoundError("Experiment directory not found.")

    records = []

    for file_path in sorted(directory.glob("*.json")):
        record = load_experiment_record(str(file_path))
        records.append(record)

    return records

def validate_experiment_record(record: dict) -> None:
    """Validate the structure and contents of an experiment record."""

    required_keys = {
        "run_id",
        "timestamp",
        "config",
        "metrics",
        "status"
    }

    if not isinstance(record, dict):
        raise ValueError("Experiment record must be a dictionary.")

    if not required_keys.issubset(record):
        raise ValueError("Experiment record is missing required fields.")

    if not isinstance(record["run_id"], str) or not record["run_id"].strip():
        raise ValueError("Invalid run_id.")

    if not isinstance(record["timestamp"], str) or not record["timestamp"].strip():
        raise ValueError("Invalid timestamp.")

    if not isinstance(record["config"], dict):
        raise ValueError("Config must be a dictionary.")

    if not isinstance(record["status"], str) or record["status"] not in {
    "pending",
    "accepted",
    "rejected"
    }:
        raise ValueError("Invalid experiment status.")

    validate_metrics(record["metrics"])

