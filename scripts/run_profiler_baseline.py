"""Collect one policy's Search measurements for profiler calibration on Colab."""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def search_problems(manifest: dict, dataset_name: str, sample_ids: list[str]) -> dict:
    """Read only the selected Search problems from the pinned benchmark."""
    from datasets import load_dataset

    specs = {
        "gsm8k": ("openai/gsm8k", "main"),
        "mbpp": ("google-research-datasets/mbpp", "sanitized"),
        "humaneval": ("openai/openai_humaneval", None),
    }
    path, config = specs[dataset_name]
    data = load_dataset(path, config, split="test", revision=manifest["revisions"][path])
    if dataset_name == "gsm8k":
        index = {f"gsm8k/{i}": i for i in range(len(data))}
        columns = ["question", "answer"]
    else:
        source_ids = data.select_columns(["task_id"])["task_id"]
        index = {(f"mbpp/{value}" if dataset_name == "mbpp" else str(value)): i
                 for i, value in enumerate(source_ids)}
        columns = (["prompt", "test_imports", "test_list"] if dataset_name == "mbpp"
                   else ["prompt", "test", "entry_point"])
    selected = data.select_columns(columns)
    problems = {}
    for sample_id in sample_ids:
        if sample_id not in index:
            raise ValueError(f"Unknown Search sample {sample_id}.")
        row = selected[index[sample_id]]
        if dataset_name == "gsm8k":
            text = row["question"]
            gold = row["answer"].split("####")[-1].strip()
            prompt = text + "\nPut the final answer in \\boxed{}."
        elif dataset_name == "mbpp":
            text = row["prompt"]
            gold = "\n".join(row["test_imports"] + row["test_list"])
            prompt = (text + "\nYour code must pass:\n" + "\n".join(row["test_list"])
                      + "\nReturn the code in one ```python block.")
        else:
            text = row["prompt"]
            gold = row["test"] + f"\ncheck({row['entry_point']})"
            prompt = ("Complete this function. Return the full program, including the given code, "
                      "in one ```python block.\n\n" + text)
        problems[sample_id] = {"id": sample_id, "dataset": dataset_name, "text": text,
                               "gold": gold, "prompt": prompt}
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", type=Path, default=ROOT / "data/splits/splits_v1.json")
    parser.add_argument("--dataset", choices=("gsm8k", "mbpp", "humaneval"), required=True)
    parser.add_argument("--profile", choices=("default", "low_budget", "high_budget"), default="default")
    parser.add_argument("--db", type=Path, default=ROOT / "results/profiler_baseline/runs.sqlite")
    parser.add_argument("--limit", type=int, help="Optional pilot size. Omit for the full Search split.")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive.")

    # These are the Phase 2 harness interfaces used for the team baseline.
    import torch
    import transformers
    import yaml
    from src.baseline.logger import RunLogger, summarize
    from src.baseline.runner import Runner

    if not torch.cuda.is_available():
        raise SystemExit("Select a CUDA GPU runtime, such as a Colab T4.")
    manifest_bytes = args.splits.read_bytes()
    manifest = json.loads(manifest_bytes)
    policy = yaml.safe_load((ROOT / "configs/baseline_policy.yaml").read_text(encoding="utf-8"))
    model_id, seed = policy["model_id"], policy["seed"]
    revision = manifest["revisions"][model_id]
    config = policy["profiles"][args.profile]
    prefix = "HumanEval/" if args.dataset == "humaneval" else args.dataset + "/"
    members = manifest["splits"]["search"]
    ids = sorted((sid for sid in members if sid.startswith(prefix)),
                 key=lambda sid: hashlib.sha256(sid.encode()).hexdigest())
    if not ids:
        raise SystemExit("No Search members found for this dataset.")
    ids = ids[:args.limit]
    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True,
                            text=True, check=True).stdout.strip()
    identity = json.dumps([model_id, revision, args.profile, config, seed, args.dataset, commit],
                          sort_keys=True).encode() + manifest_bytes
    run_id = f"profiler-{args.dataset}-{args.profile}-{hashlib.sha256(identity).hexdigest()[:12]}"
    problems = search_problems(manifest, args.dataset, ids)
    tokenizer = transformers.AutoTokenizer.from_pretrained(model_id, revision=revision)
    model = transformers.AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, torch_dtype=torch.float16
    ).cuda().eval()
    runner = Runner(model, tokenizer)
    env = {"gpu": torch.cuda.get_device_name(), "torch": torch.__version__,
           "transformers": transformers.__version__, "git_commit": commit, "model_revision": revision}
    args.db.parent.mkdir(parents=True, exist_ok=True)
    logger = RunLogger(args.db)
    done = logger.done(run_id)
    for number, sid in enumerate(ids, 1):
        if sid not in done:
            trace, record = runner.run(problems[sid], args.profile, config, "search", members[sid], run_id, seed)
            logger.log(trace, {**record, "schema_version": "baseline-1.0", "policy": config, "env": env})
        print(f"{number}/{len(ids)} {sid}", flush=True)
    summary = summarize(logger.rows(run_id), run_id, "search", len(ids))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
