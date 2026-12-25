"""Fit a task profiler calibration from Search measurements."""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.task_profiler import fit_calibration, make_calibration_context, profile_task  # noqa: E402


def baseline_records(db: Path, run_id: str, manifest: Path, dataset_name: str, model_id: str):
    """Join one Search run to pinned problem text without using answer keys."""
    from datasets import load_dataset

    raw_manifest = manifest.read_bytes()
    frozen = json.loads(raw_manifest)
    search = frozen["splits"]["search"]
    revision = frozen["revisions"][model_id]
    uri = db.resolve().as_uri() + "?mode=ro"
    with sqlite3.connect(uri, uri=True) as connection:
        rows = connection.execute(
            "SELECT sample_id, trace, record FROM runs WHERE run_id=? ORDER BY sample_id", (run_id,)
        ).fetchall()
    if not rows:
        raise ValueError("No records found for the requested run ID.")
    selected, context = [], None
    for sample_id, trace_json, record_json in rows:
        trace, record = json.loads(trace_json), json.loads(record_json)
        if trace.get("split") != "search":
            raise ValueError("The requested run is not a Search run.")
        if trace.get("dataset") != dataset_name:
            continue
        if sample_id not in search or trace.get("family_id") != search[sample_id]:
            raise ValueError(f"Search manifest or family mismatch for {sample_id}.")
        if record.get("env", {}).get("model_revision") != revision:
            raise ValueError("Model revision differs from the pinned manifest.")
        current = make_calibration_context(
            model_id, revision, trace["profile"], record["policy"], dataset_name
        )
        if context is not None and current != context:
            raise ValueError("The run mixes policies or model revisions.")
        context = current
        selected.append((sample_id, trace["correct"], search[sample_id]))
    if not selected:
        raise ValueError("No measurements for the requested dataset in this run.")

    specs = {
        "gsm8k": ("openai/gsm8k", "main", "question", None),
        "mbpp": ("google-research-datasets/mbpp", "sanitized", "prompt", "task_id"),
        "humaneval": ("openai/openai_humaneval", None, "prompt", "task_id"),
    }
    path, config, text_field, id_field = specs[dataset_name]
    data = load_dataset(path, config, split="test", revision=frozen["revisions"][path])
    texts = data.select_columns([text_field])
    if id_field:
        ids = data.select_columns([id_field])[id_field]
        index_by_id = {
            (f"{dataset_name}/{value}" if dataset_name == "mbpp" else str(value)): i
            for i, value in enumerate(ids)
        }
    else:
        index_by_id = {f"gsm8k/{i}": i for i in range(len(data))}
    records = []
    for sample_id, correct, family in selected:
        if sample_id not in index_by_id or type(correct) is not bool:
            raise ValueError(f"Missing source task or invalid result for {sample_id}.")
        text = texts[index_by_id[sample_id]][text_field]
        profile = profile_task({"id": sample_id, "dataset": dataset_name, "text": text},
                               compute_budget="medium")
        records.append({"sample_id": sample_id, "family_id": family, "split": "search",
                        "dataset": dataset_name, "features": profile["features"], "correct": correct})
    prefix = "HumanEval/" if dataset_name == "humaneval" else dataset_name + "/"
    expected = sum(sample_id.startswith(prefix) for sample_id in search)
    provenance = {"type": "project_baseline", "run_id": run_id,
                  "manifest_sha256": hashlib.sha256(raw_manifest).hexdigest(),
                  "measured_samples": len(records), "expected_search_samples": expected,
                  "complete_search_dataset": len(records) == expected}
    return records, context, provenance


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    fit = sub.add_parser("fit", help="Fit from derived Search records in JSONL.")
    fit.add_argument("--records", type=Path, required=True)
    fit.add_argument("--context", type=Path, required=True)
    fit.add_argument("--provenance", type=Path)
    baseline = sub.add_parser("baseline", help="Fit from the Phase 2 SQLite baseline logger.")
    baseline.add_argument("--db", type=Path, required=True)
    baseline.add_argument("--run-id", required=True)
    baseline.add_argument("--splits", type=Path, required=True)
    baseline.add_argument("--dataset", choices=("gsm8k", "mbpp", "humaneval"), required=True)
    baseline.add_argument("--model-id", default="Qwen/Qwen3-0.6B")
    for command in (fit, baseline):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()
    if args.command == "fit":
        with args.records.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        context = json.loads(args.context.read_text(encoding="utf-8"))
        provenance = json.loads(args.provenance.read_text(encoding="utf-8")) if args.provenance else {}
    else:
        records, context, provenance = baseline_records(
            args.db, args.run_id, args.splits, args.dataset, args.model_id
        )
    artifact = fit_calibration(records, context, folds=args.folds)
    artifact["provenance"] = provenance
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(args.output.suffix + ".tmp")
    temporary.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(args.output)
    print(json.dumps({"output": str(args.output), "calibration_id": artifact["calibration_id"],
                      "method": artifact["method"], "cross_validation": artifact["cross_validation"]}, indent=2))


if __name__ == "__main__":
    main()
