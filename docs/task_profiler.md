# 8.1 Task and Resource Profiler

The profiler accepts a task, describes its characteristics, estimates difficulty,
and records the caller's performance requirements and compute budget. It can
attach baseline measurements from the existing evaluation harness. The output is
a versioned dictionary that can be serialized as JSON.

## Usage

```python
from src.task_profiler import initial_compute_config, profile_task

problem = {
    "id": "gsm8k/example",
    "dataset": "gsm8k",
    "text": "A shop has 12 boxes. Each box holds 6 pencils. How many pencils are there?",
}
profile = profile_task(
    problem,
    compute_budget="medium",
    performance_requirements={"min_accuracy": 0.8},
    resource_limits={"max_new_tokens": 512, "max_evaluations": 20},
)
config = initial_compute_config(profile)
```

The helper calls the controller to choose the inference policy and applies the
explicit output token cap when present. Other resource limits in the profile
describe constraints for the coordinator and execution harness to enforce.
They do not reserve GPU memory or automatically stop an execution.

## Inputs and output

- A string or a problem dictionary with `text` or `prompt`. Optional `id`,
  `task_id`, and `dataset` identify the task. Answer keys are not used for
  classification.
- `compute_budget` is `low`, `medium`, or `high`. The caller supplies the
  available budget tier. Optional `resource_limits` fields are
  `max_new_tokens`, `max_flops`, `max_gpu_seconds`, `max_vram_mb`, and
  `max_evaluations`.
- Optional `performance_requirements` fields are `min_accuracy`,
  `max_latency_seconds`, and `max_peak_vram_mb`. Accuracy is in the range
  0 to 1. Latency is compared only when a baseline provides
  `latency_seconds` in the same units.
- Pass `baseline_metrics` from a measured run, or a `baseline_measure` callable
  that receives the problem and returns those metrics. The record must include
  `run_id`, `split`, `accuracy`, `flops`, and `generated_tokens`. Optional
  fields such as `peak_vram_mb` are retained. Locked holdout measurements are
  rejected. No measurement is invented when none is supplied.
- Set `probe_device=True` to include a CUDA availability and memory snapshot.
  PyTorch is optional for profiling. A snapshot describes the current device
  and can change as other processes allocate memory.
- Pass a Hugging Face tokenizer to count input tokens with it. Without one,
  the profiler reports a regular expression estimate. Counts exclude chat
  template tokens.

The result contains the category, difficulty, evidence features, compute tier,
resource limits, baseline record, and checks against requested performance
requirements. A check is `null` when the corresponding measurement is missing
or the baseline record is marked incomplete.
The output includes a text hash for identification without copying the task text.

## Difficulty estimation

Without a calibration artifact the profiler uses deterministic rules based on input length, reasoning and
constraint cues, numbers in math tasks, and common advanced programming terms.
Known benchmark names determine the category when available. Otherwise the
profiler uses text cues and falls back to `general`.

These rules are initial estimates. Use `ProfilerConfig` to adjust thresholds
or `difficulty_override` to supply a reviewed label. Record the chosen settings
when comparing runs.

## Calibration from benchmark measurements

After the Phase 2 baseline run, fit a separate artifact for each dataset and
policy using its Search run ID. The script reads the SQLite logger and pinned
split manifest, joins only Search outcomes to the corresponding task text, and
records the model revision, policy hash, manifest hash and sample coverage.

```bash
python scripts/calibrate_task_profiler.py baseline --db results/baseline/runs.sqlite --run-id RUN_ID_FROM_METRICS --splits data/splits/splits_v1.json --dataset gsm8k --output configs/calibration/gsm8k_default.json
```

Use the `run_id` from `metrics.json` for the chosen profile and Search split.
Repeat for MBPP or HumanEval and for each policy being used. A partial baseline
is marked as such in the artifact. At least 20 families and both outcomes are
required. The baseline dependencies, including `datasets`, are needed for this
command.

For a focused Colab run, collect just one dataset and policy on Search:

```bash
python scripts/run_profiler_baseline.py --dataset gsm8k --profile default
```

This prints a run ID. Pass it to the calibration command with
`--db results/profiler_baseline/runs.sqlite`. Repeat for other datasets or
profiles as needed. The collector uses the Phase 2 runner, logger and grading
code, so the team's Phase 2 baseline branch and Cost Gate must be merged into
the working branch first. Install the Phase 2 dependencies with
`pip install -r requirements-baseline.txt` in Colab. Code benchmark grading executes generated Python.
Use the isolated Colab runtime intended for the project. An optional
`--limit` makes a pilot run and the artifact records incomplete coverage.

The fitter predicts observed Pass@1 success from task features using
regularized logistic regression. It compares predictions with a constant
success-rate estimate in five deterministic folds grouped by family. Lower
Brier score is better. If the feature model improves the score by less than
0.01, the artifact uses the measured constant rate. The artifact maps predicted
success of at least 0.75 to `easy`, below 0.40 to `hard`, and the rest to
`medium`. These are policy thresholds and can be revised with new evidence.
Cross-validation is an estimate of performance on Search families. It does not
replace independent Promotion evaluation. The model selection and reported
score use the same folds, so the selected score can be optimistic.

Apply the artifact only with the same model revision, policy, dataset and token
count method. For example, with the policy and revision used for the baseline

```python
import json
from pathlib import Path
import yaml
from src.task_profiler import make_calibration_context, profile_task

artifact = json.loads(Path("configs/calibration/gsm8k_default.json").read_text())
policy = yaml.safe_load(Path("configs/baseline_policy.yaml").read_text())
manifest = json.loads(Path("data/splits/splits_v1.json").read_text())
model_id = policy["model_id"]
model_revision = manifest["revisions"][model_id]
problem = {"dataset": "gsm8k", "text": "A shop has 12 boxes of 6 pencils each."}
context = make_calibration_context(
    model_id, model_revision, "default", policy["profiles"]["default"], "gsm8k"
)
profile = profile_task(problem, compute_budget="medium",
                       calibration=artifact, calibration_context=context)
```

The profiler rejects a mismatched context. A supplied tokenizer changes the
token count method to `tokenizer`, so it needs a matching calibration.
Without an artifact the output explicitly reports `difficulty_source` as
`heuristic`. With one it includes the calibration ID and estimated success.
The `calibration_method` field identifies a constant estimate when the feature
model did not meet the improvement threshold.

## Preliminary external measurement

`reports/calibration/gsm8k_external_preliminary.json` contains an exploratory
fit on 63 project Search questions matched to published Qwen3 GSM8K outputs.
The project grader marked 35 correct. The feature model's grouped Brier score
was 0.301, compared with 0.253 for the constant estimate, so the artifact
selects the constant rate. The external prompt differs from the project policy,
and its exact model revision, seed and finish reasons are unavailable.
This artifact cannot establish task difficulty for the project policy or for
code tasks. Use the project baseline command above for those calibrations.
To reproduce the exploratory artifact after merging Phase 2, run
`python scripts/reproduce_external_calibration.py --output reports/calibration/gsm8k_external_preliminary.json`.
