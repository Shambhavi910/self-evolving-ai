import pytest

from src.verification.engine import check_exact_match
from src.verification.engine import compare_configurations
from src.verification.engine import validate_metrics


def test_exact_match():
    assert check_exact_match("42", "42") is True


def test_case_insensitive_match():
    assert check_exact_match("Hello", "hello") is True


def test_match_with_extra_spaces():
    assert check_exact_match(" 42 ", "42") is True


def test_different_answers():
    assert check_exact_match("42", "50") is False

def test_punctuation_normalization():
    assert check_exact_match("Hello, World!", "hello world") is True


def test_multiple_spaces_normalization():
    assert check_exact_match("Hello    World", "hello world") is True

from src.verification.engine import evaluate_answers


def test_evaluate_all_correct():
    result = evaluate_answers(
        ["42", "hello"],
        ["42", "hello"]
    )
    assert result["correct"] == 2
    assert result["total"] == 2
    assert result["accuracy"] == 1.0


def test_evaluate_partially_correct():
    result = evaluate_answers(
        ["42", "wrong"],
        ["42", "hello"]
    )
    assert result["correct"] == 1
    assert result["total"] == 2
    assert result["accuracy"] == 0.5


def test_evaluate_empty_answers():
    with pytest.raises(ValueError):
        evaluate_answers([], [])

def test_accept_improved_candidate():
    baseline = {
        "accuracy": 0.8,
        "flops": 1000,
        "generated_tokens": 500
    }
    candidate = {
        "accuracy": 0.8,
        "flops": 800,
        "generated_tokens": 400
    }

    result = compare_configurations(baseline, candidate)
    assert result["accepted"] is True


def test_reject_lower_accuracy():
    baseline = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 500
    }
    candidate = {
        "accuracy": 0.8,
        "flops": 800,
        "generated_tokens": 400
    }

    result = compare_configurations(baseline, candidate)
    assert result["accepted"] is False


def test_reject_higher_cost():
    baseline = {
        "accuracy": 0.8,
        "flops": 1000,
        "generated_tokens": 500
    }
    candidate = {
        "accuracy": 0.9,
        "flops": 1200,
        "generated_tokens": 600
    }

    result = compare_configurations(baseline, candidate)
    assert result["accepted"] is False

def test_reject_increased_flops():
    baseline = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 500
    }
    candidate = {
        "accuracy": 0.9,
        "flops": 1200,
        "generated_tokens": 400
    }

    result = compare_configurations(baseline, candidate)
    assert result["accepted"] is False


def test_reject_increased_tokens():
    baseline = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 500
    }
    candidate = {
        "accuracy": 0.9,
        "flops": 800,
        "generated_tokens": 600
    }

    result = compare_configurations(baseline, candidate)
    assert result["accepted"] is False


def test_reject_no_cost_improvement():
    baseline = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 500
    }
    candidate = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 500
    }

    result = compare_configurations(baseline, candidate)
    assert result["accepted"] is False

def test_reject_invalid_accuracy():
    metrics = {
        "accuracy": 1.5,
        "flops": 1000,
        "generated_tokens": 500
    }

    with pytest.raises(ValueError):
        validate_metrics(metrics)


def test_reject_negative_flops():
    metrics = {
        "accuracy": 0.9,
        "flops": -100,
        "generated_tokens": 500
    }

    with pytest.raises(ValueError):
        validate_metrics(metrics)

def test_reject_negative_tokens():
    metrics = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": -50
    }

    with pytest.raises(ValueError):
        validate_metrics(metrics)


def test_reject_missing_metrics():
    metrics = {
        "accuracy": 0.9,
        "flops": 1000
    }

    with pytest.raises(ValueError):
        validate_metrics(metrics)

def test_reject_nan_accuracy():
    metrics = {
        "accuracy": float("nan"),
        "flops": 1000,
        "generated_tokens": 500
    }

    with pytest.raises(ValueError):
        validate_metrics(metrics)


def test_reject_infinite_flops():
    metrics = {
        "accuracy": 0.9,
        "flops": float("inf"),
        "generated_tokens": 500
    }

    with pytest.raises(ValueError):
        validate_metrics(metrics)

def test_create_experiment_record():
    from src.verification.engine import create_experiment_record

    config = {"temperature": 0.6}
    metrics = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 200
    }

    record = create_experiment_record(config, metrics)

    assert record["run_id"]
    assert record["timestamp"]
    assert record["config"] == config
    assert record["metrics"] == metrics
    assert record["status"] == "pending"

def test_verify_experiment():
    from src.verification.engine import (
        create_experiment_record,
        verify_experiment
    )

    baseline = {
        "accuracy": 0.85,
        "flops": 2000,
        "generated_tokens": 300
    }

    candidate = {
        "accuracy": 0.90,
        "flops": 1500,
        "generated_tokens": 250
    }

    record = create_experiment_record(
        {"temperature": 0.6},
        candidate
    )

    result = verify_experiment(record, baseline)

    assert result["status"] == "accepted"
    assert result["comparison"]["accepted"] is True

def test_reject_experiment():
    from src.verification.engine import (
        create_experiment_record,
        verify_experiment
    )

    baseline = {
        "accuracy": 0.90,
        "flops": 2000,
        "generated_tokens": 300
    }

    candidate = {
        "accuracy": 0.80,
        "flops": 1500,
        "generated_tokens": 250
    }

    record = create_experiment_record(
        {"temperature": 0.7},
        candidate
    )

    result = verify_experiment(record, baseline)

    assert result["status"] == "rejected"
    assert result["comparison"]["accepted"] is False

def test_create_baseline_snapshot(tmp_path):
    from pathlib import Path
    from src.verification.engine import create_baseline_snapshot

    baseline = tmp_path / "baseline_policy.yaml"
    snapshot_dir = tmp_path / "snapshots"

    baseline.write_text(
        "policy_version: 1\nactive_profile: default\n",
        encoding="utf-8"
    )

    snapshot_path = create_baseline_snapshot(
        str(baseline),
        str(snapshot_dir)
    )

    snapshot = Path(snapshot_path)

    assert snapshot.exists()
    assert snapshot.read_text(encoding="utf-8") == baseline.read_text(
        encoding="utf-8"
    )
    assert baseline.exists()

def test_snapshot_missing_baseline(tmp_path):
    import pytest
    from src.verification.engine import create_baseline_snapshot

    missing_file = tmp_path / "missing.yaml"
    snapshot_dir = tmp_path / "snapshots"

    with pytest.raises(FileNotFoundError):
        create_baseline_snapshot(
            str(missing_file),
            str(snapshot_dir)
        )

def test_save_experiment_record(tmp_path):
    import json
    from src.verification.engine import (
        create_experiment_record,
        save_experiment_record
    )

    record = create_experiment_record(
        {"temperature": 0.6},
        {
            "accuracy": 0.9,
            "flops": 1000,
            "generated_tokens": 200
        }
    )

    file_path = save_experiment_record(record, str(tmp_path))

    with open(file_path, "r", encoding="utf-8") as file:
        saved_record = json.load(file)

    assert saved_record["run_id"] == record["run_id"]
    assert saved_record["status"] == "pending"
    assert saved_record["metrics"] == record["metrics"]

def test_prevent_experiment_overwrite(tmp_path):
    import pytest
    from src.verification.engine import save_experiment_record

    record = {
    "run_id": "test-run-001",
    "timestamp": "2026-12-17T10:00:00+00:00",
    "config": {},
    "status": "pending",
    "metrics": {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 200
        }
    }

    save_experiment_record(record, str(tmp_path))

    with pytest.raises(FileExistsError):
        save_experiment_record(record, str(tmp_path))

def test_load_experiment_record(tmp_path):
    from src.verification.engine import (
        create_experiment_record,
        save_experiment_record,
        load_experiment_record
    )

    record = create_experiment_record(
        {"temperature": 0.6},
        {
            "accuracy": 0.9,
            "flops": 1000,
            "generated_tokens": 200
        }
    )

    file_path = save_experiment_record(record, str(tmp_path))
    loaded_record = load_experiment_record(file_path)

    assert loaded_record["run_id"] == record["run_id"]
    assert loaded_record["config"] == record["config"]
    assert loaded_record["metrics"] == record["metrics"]
    assert loaded_record["status"] == "pending"

def test_load_all_experiment_records(tmp_path):
    from src.verification.engine import (
        create_experiment_record,
        save_experiment_record,
        load_all_experiment_records
    )

    for i in range(3):
        record = create_experiment_record(
            {"temperature": 0.6 + i * 0.1},
            {
                "accuracy": 0.9,
                "flops": 1000,
                "generated_tokens": 200
            }
        )
        save_experiment_record(record, str(tmp_path))

    records = load_all_experiment_records(str(tmp_path))

    assert len(records) == 3
    assert all("run_id" in record for record in records)

def test_validate_experiment_record():
    from src.verification.engine import (
        create_experiment_record,
        validate_experiment_record
    )

    record = create_experiment_record(
        {"temperature": 0.6},
        {
            "accuracy": 0.9,
            "flops": 1000,
            "generated_tokens": 200
        }
    )

    # Should not raise an error for a valid record.
    validate_experiment_record(record)

def test_reject_invalid_status_type():
    import pytest
    from src.verification.engine import validate_experiment_record

    record = {
        "run_id": "test-run-002",
        "timestamp": "2026-12-17T10:00:00+00:00",
        "config": {},
        "metrics": {
            "accuracy": 0.9,
            "flops": 1000,
            "generated_tokens": 200
        },
        "status": ["pending"]
    }

    with pytest.raises(ValueError):
        validate_experiment_record(record)

def test_validate_gpu_metrics():
    from src.verification.engine import validate_metrics

    metrics = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 200,
        "gpu_seconds": 12.5,
        "peak_vram_mb": 2048
    }

    validate_metrics(metrics)

def test_reject_negative_gpu_seconds():
    import pytest
    from src.verification.engine import validate_metrics

    metrics = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 200,
        "gpu_seconds": -5,
        "peak_vram_mb": 2048
    }

    with pytest.raises(ValueError):
        validate_metrics(metrics)

def test_reject_negative_peak_vram():
    import pytest
    from src.verification.engine import validate_metrics

    metrics = {
        "accuracy": 0.9,
        "flops": 1000,
        "generated_tokens": 200,
        "gpu_seconds": 12.5,
        "peak_vram_mb": -100
    }

    with pytest.raises(ValueError):
        validate_metrics(metrics)