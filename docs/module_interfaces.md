# Module Interface Contracts

## 1. General Contract

- Model: Qwen3-0.6B
- Configuration: configs/baseline_policy.yaml
- Communication: Structured Python objects / JSON
- All experiment records must be versioned.

## 8.1 Task and Resource Profiler

Call `src.task_profiler.profile_task(task, compute_budget=...)`. The task can
contain `id`, `dataset`, and `text` or `prompt`. The output includes
`task_difficulty` (`easy`, `medium`, or `hard`) and `compute_budget`
(`low`, `medium`, or `high`) for the Adaptive Compute Controller.
The versioned profile also records task features, resource limits, performance
requirements, and optional baseline measurements. See [the profiler guide](task_profiler.md).

## 2. Self-Analysis Engine

### Inputs
- Experiment metrics
- Current model configuration
- Task profile
- Previous experiment results

### Outputs
- Analysis ID
- Identified inefficiencies
- Supporting evidence
- Optimization hypotheses
- Suggested configuration changes

## 3. Evolution Coordinator

### Inputs
- Self-analysis reports
- Candidate configurations
- Verification reports
- Cost Gate reports
- Task profiles
- Retrieved evolutionary memories
- Computational budget

### Outputs
- Evolution decision
- Selected candidate ID
- Accepted or rejected status
- Stable configuration version
- Experimental configuration version
- Budget allocation
- Decision explanation

## 4. Validation Rules

- All configurations must follow baseline_policy.yaml.
- All experiment records must contain run IDs.
- Invalid candidates must be rejected.
- Unverified candidates must not replace the stable configuration.
