"""Reproduce the exploratory GSM8K calibration from the pinned public outputs."""
from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.task_profiler import fit_calibration, profile_task  # noqa: E402

SOURCE = ("https://raw.githubusercontent.com/Anirudhcheruvu/Qwen3-0.6B-GSM8K-Experiments/"
          "a01e11415c47aac7e1f12f12c7ebc6988af78a36/inference_scores/thinking_model_outputs_reduced_batch.jsonl")
PROVENANCE = {
    "type": "external_preliminary",
    "source": "https://github.com/Anirudhcheruvu/Qwen3-0.6B-GSM8K-Experiments/blob/a01e11415c47aac7e1f12f12c7ebc6988af78a36/inference_scores/thinking_model_outputs_reduced_batch.jsonl",
    "source_model_note": "Repository describes Qwen3-0.6B thinking outputs. Exact model revision, seed, and truncation status are not recorded in the output file.",
    "grading": "Project Phase 2 grade_math with truncated=false because the source does not record finish reason.",
    "matching": "Only project Search IDs were used. Questions and gold answers matched the pinned GSM8K revision.",
    "limitations": "External prompt and generation settings differ from the project baseline. This artifact is exploratory and must not be used for project policy without matching calibration.",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits/splits_v1.json")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    from datasets import load_dataset
    from src.baseline.grading import grade_math

    manifest = json.loads(args.splits.read_text(encoding="utf-8"))
    ids = {int(sid.split("/")[1]): family for sid, family in manifest["splits"]["search"].items()
           if sid.startswith("gsm8k/")}
    data = load_dataset("openai/gsm8k", "main", split="test",
                        revision=manifest["revisions"]["openai/gsm8k"]).select_columns(["question", "answer"])
    records = []
    request = urllib.request.Request(SOURCE, headers={"User-Agent": "task-profiler-research"})
    with urllib.request.urlopen(request, timeout=90) as response:
        for raw in response:
            match = re.match(rb'\s*\{\s*"id"\s*:\s*(\d+)', raw)
            if not match:
                continue
            index = int(match.group(1))
            if index not in ids:
                continue
            row, official = json.loads(raw), data[index]
            if row.get("question") != official["question"] or row.get("ground_truth_answer", "").strip() != official["answer"].strip():
                continue
            output = row.get("model_output")
            if not isinstance(output, str):
                continue
            correct, _ = grade_math(output, official["answer"].split("####")[-1].strip(), False)
            profile = profile_task({"id": f"gsm8k/{index}", "dataset": "gsm8k", "text": official["question"]},
                                   compute_budget="medium")
            records.append({"sample_id": f"gsm8k/{index}", "family_id": ids[index], "split": "search",
                            "dataset": "gsm8k", "features": profile["features"], "correct": bool(correct)})
    context = {"model_id": "Qwen/Qwen3-0.6B", "model_revision": None,
               "policy_id": "external-thinking-a01e11415c47aac7e1f12f12c7ebc6988af78a36",
               "dataset": "gsm8k", "token_count_source": "regex_estimate"}
    artifact = fit_calibration(records, context)
    artifact["provenance"] = PROVENANCE
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(artifact, indent=2, sort_keys=True, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.output} from {len(records)} matching Search records.")


if __name__ == "__main__":
    main()
