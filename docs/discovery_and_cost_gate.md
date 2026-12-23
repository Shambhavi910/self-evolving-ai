# 8.3 Evolutionary Discovery Engine + Q3 Cost Gate

Owner: Utkarsh. Code: `src/discovery/`, `src/cost_gate/`. Configs: `configs/search_space.yaml`,
`configs/discovery.yaml`, `configs/cost_gate.yaml`. Tests: `tests/test_discovery_*.py`, `tests/test_cost_gate_*.py`.

## 1. What the two modules do

**Evolutionary Discovery Engine (8.3)** searches for cheaper inference configurations. A candidate is a full
profile in the same format as `configs/baseline_policy.yaml` (reasoning mode, token budget, early-exit threshold,
sampling settings). The engine keeps a population of candidates, creates new ones by mutation, crossover, random
immigrants, Self-Analysis hints and (optionally) LLM proposals, and keeps the best trade-offs between accuracy and
cost (a Pareto front, NSGA-II). Candidates whose accuracy falls more than `accuracy_margin` below the baseline are
treated as constraint violations (Section 7.1).

**Q3 Cost Gate** answers research question Q3: *"How should the system estimate the computational cost of a proposed
modification before executing it?"* Before a candidate is evaluated on the GPU, the gate replays the recorded Phase 2
traces under the candidate's settings, estimates its cost and accuracy, and rejects it if, even optimistically, it
would not save enough, would fall below the accuracy floor, or could not repay the cost of its own evaluation within
the deployment horizon (break-even, Section 16). Rejected candidates use no evaluation budget.

```
Coordinator (8.7)
  │ seeds: baseline profiles + Evolutionary Memory retrievals (8.6)
  │ hints: Self-Analysis suggested changes (8.2)
  ▼
Discovery Engine ── ask() ──► proposal ──► Cost Gate (Q3, log replay) ──reject──► archive (gated_out)
      ▲                                         │ pass
      │                                         ▼
      └──── tell(results) ◄── Verification Engine (8.5) runs Qwen3 on the Search split
                                                 
  pareto_front() / recommend() ──► Coordinator ──► Promotion split ──► accept / reject ──► Memory
```

## 2. Using it

```python
from src.discovery import SearchSpace, DiscoveryConfig, EvolutionaryDiscoveryEngine, load_policy, seeds_from_policy
from src.cost_gate import CostGate

policy = load_policy()
space = SearchSpace.from_yaml()                      # configs/search_space.yaml
gate = CostGate.from_files("data/traces/gsm8k_search.jsonl")   # configs/cost_gate.yaml
engine = EvolutionaryDiscoveryEngine(space, DiscoveryConfig.from_yaml(), cost_gate=gate, seed=policy["seed"])

# Phase 2 metrics for the 3 baseline profiles, so they are not evaluated again
batch = engine.initialize(seeds=seeds_from_policy(policy, phase2_metrics),
                          hints=self_analysis_report.get("suggested_changes"))
if batch:
    engine.tell(evaluate(batch))
while not engine.is_done():
    batch = engine.ask()            # candidates that passed the Cost Gate
    if not batch:
        break
    engine.tell(evaluate(batch))    # [{"candidate_id": ..., "metrics": {...}} | {"candidate_id": ..., "error": "..."}]
result = engine.finalize()          # writes results/discovery/<run_id>/final.json
best = engine.recommend()           # cheapest candidate within the accuracy margin
```

Offline dry run (no GPU, replay instead of real evaluation):
`python scripts/run_discovery_replay.py --synthetic` or `--traces <file.jsonl>`.

Tests: `python -m pytest tests/test_discovery_*.py tests/test_cost_gate_*.py` from the repository root.

## 3. Interface contracts

### 3.1 Evaluation results (from the Verification Engine / integration harness)

Per candidate: `{"candidate_id": str, "metrics": dict}` or `{"candidate_id": str, "error": str}`.
Metric names follow `src/verification/engine.py`:

| key | required | meaning |
|---|---|---|
| `accuracy` | yes | Pass@1 on the evaluated Search-split problems, 0–1 |
| `flops` | yes | **total** analytical FLOPs spent evaluating this candidate (added to the search cost C_evolution) |
| `generated_tokens` | recommended | total generated tokens |
| `gpu_seconds`, `peak_vram_mb` | recommended | measured cost (logged, not optimised by default) |

Objectives and the cost metric are configurable in `configs/discovery.yaml`.

### 3.2 Seeds (Coordinator / Evolutionary Memory)

`[{"name": str, "genome": <profile dict>, "metrics": dict | None}, ...]`. Seeds bypass the Cost Gate. Seeds with
metrics are not re-evaluated. The seed named `default` sets the accuracy floor unless `baseline_metrics` is given.

### 3.3 Hints (Self-Analysis Engine)

```python
{"field": "max_new_tokens", "value": 384}
{"field": "max_new_tokens", "direction": "decrease"}            # x0.75, or "factor": 0.5, or "amount": 64
{"changes": {"reasoning_mode": "no_think", "max_new_tokens": 256}}
```
Invalid hints are recorded in `engine.rejected_proposals`, never applied.

### 3.4 Outputs

* `engine.ask()` → list of `Candidate` (`candidate_id`, `genome`, `origin`, `parent_ids`, `changes`, `gate_report`).
* `engine.pareto_front()`, `engine.recommend()` → `Candidate`.
* `engine.result()` / `final.json` → run summary, Pareto front, archive of **every** candidate (evaluated,
  failed and gated out, FR-12), operator statistics, search cost (FR-15), per-step history.
* `CostGateReport.to_dict()` → `decision` (`pass`/`reject`), `reasons`, `estimate` (replay estimate with
  low/high bounds), `baseline`, `projected` (savings per execution, evaluation cost, break-even executions,
  S_net at the horizon, accuracy floor and upper bound). All JSON is strict (no NaN/Infinity) and carries a
  `schema_version`.

## 4. Trace contract for the Phase 2 metrics logger (needed for Q3 log replay)

One JSON line per (problem, profile, run), validated by `src/cost_gate/trace.py::SampleTrace`.

| field | type | meaning |
|---|---|---|
| `sample_id` | str | problem id |
| `family_id` | str, optional | paraphrase family id from the grouped splits |
| `dataset` | str, optional | `gsm8k`, `mbpp`, `humaneval` |
| `split` | str | `search`, `promotion` (`locked_holdout` is refused by the gate) |
| `profile` | str | profile name in `baseline_policy.yaml` |
| `reasoning_mode` | str | profile's `reasoning_mode` |
| `max_new_tokens` | int | budget used in this run |
| `input_tokens` | int | prompt tokens |
| `output_tokens` | int | generated tokens (including EOS) |
| `correct` | bool | Pass@1 outcome |
| `finish_reason` | `eos` \| `length` | stopped naturally or hit the budget |
| `answer_token_index` | int \| null | index of the generated token where the **final** answer is complete; null if none |
| `answer_first_seen_index` | int \| null, optional | index where the final answer value **first** appears (e.g. inside `<think>`) |
| `step_confidences` | list[float] | probability of each generated token (softmax of raw logits), length = `output_tokens` |
| `temperature`, `top_p`, `top_k`, `seed`, `run_id` | optional | sampling settings and provenance |

Producing the fields with Hugging Face `generate` (sketch):

```python
from src.cost_gate import analytical_flops, confidences_from_logits, answer_token_index_from_texts

out = model.generate(**inputs, max_new_tokens=budget, do_sample=True, temperature=t, top_p=p, top_k=k,
                     output_logits=True, return_dict_in_generate=True)
gen_ids = out.sequences[0, inputs["input_ids"].shape[1]:].tolist()      # strip padding after EOS if batched
confidences = confidences_from_logits([step[0] for step in out.logits], gen_ids)
pieces = tokenizer.batch_decode([[i] for i in gen_ids])                 # one string per token
text = "".join(pieces)
answer_end = extract_answer_span_end(text)                              # same extraction used for grading
answer_token_index = answer_token_index_from_texts(pieces, answer_end)
flops = analytical_flops(n_input_tokens, len(gen_ids))                  # same FLOPs units everywhere
```

FLOPs convention: `FLOPs = 2·N·T + L·d·T²` with T = input + output tokens, N = non-embedding parameters
(440,467,456 for Qwen3-0.6B, computed from its config), L = 28 layers, d = 2048 (16 heads × 128). Use
`src/cost_gate/flops.py::analytical_flops` in the logger so every module uses the same unit.

## 5. How replay estimates a candidate

Traces with the candidate's `reasoning_mode` are replayed one by one:

* **smaller budget**: the trace is cut; the answer survives only if `answer_token_index < budget`;
* **early exit**: exit when the mean confidence of the last `early_exit_window` tokens reaches the threshold
  (after `early_exit_min_tokens`), plus `early_exit_answer_overhead` tokens to state the answer. If the final answer
  was already complete the outcome is unchanged; otherwise it is unknown (likely right if
  `answer_first_seen_index` is before the exit point);
* **larger budget than recorded**: the continuation is unknown, so cost and accuracy become intervals.

Unknown outcomes give an interval `[accuracy_low, accuracy_high]`; the gate rejects only when the optimistic end
(Wilson upper bound) fails, so uncertainty never discards a good candidate. `prediction_error()` compares estimates
with real measurements to validate the method for the paper.

## 6. Mapping to the research document

| requirement | where |
|---|---|
| 8.3 generate candidates, mutation and crossover, population, selection, diversity, feedback | `engine.py`, `operators.py`, `selection.py` (NSGA-II, crowding distance, duplicate filtering, immigrants, adaptive operator probabilities) |
| 6.3 LLM-guided generation with independent validation | `proposers.py::LLMProposer` |
| 7.1 accuracy within a margin of the baseline | constraint violation in NSGA-II, gate accuracy floor |
| 7.2 Pareto frontier over accuracy and cost | `engine.pareto_front()` |
| 11.5 / Section 19 search budgets, staged evaluation | `max_evaluations`, `max_generations`, Cost Gate |
| Section 16 net savings and break-even | `cost_gate/savings.py`, `projected` in gate reports |
| Q3 cost estimate before execution | `cost_gate/replay.py`, `cost_gate/gate.py` |
| Q5 locked holdout untouched | `TraceLibrary` refuses `locked_holdout` traces |
| FR-04, FR-05, FR-11 | engine |
| FR-07 complexity measurement | analytical FLOPs, replay estimates |
| FR-12 store failed attempts | archive keeps gated-out and failed candidates with reasons |
| FR-15 cumulative optimisation overhead | `engine.search_cost` |
| FR-16, FR-17, FR-18 versioned, reproducible, logged | seeded RNG, content-hashed candidate ids, `step_XXX.json`, `final.json`, `checkpoint.json` (resume after a Colab disconnect) |

## 7. Assumptions and open points for the team

1. **Trace fields**: the metrics logger needs to write the fields in Section 4 (especially `step_confidences`,
   `answer_token_index`, and ideally `answer_first_seen_index`).
2. **Early-exit rule**: replay assumes the sliding-window confidence rule above. The inference harness must use the
   same rule, or `first_early_exit` must be updated to match what is implemented.
3. **Budget cut**: replay assumes no "budget forcing" (if the budget runs out before the answer, the sample is wrong).
4. **Split names**: `search`, `promotion`, `locked_holdout` are assumed. If the splits use other names, update
   `FORBIDDEN_SPLITS` in `src/cost_gate/trace.py` and `allowed_splits` in `configs/cost_gate.yaml`.
5. **`flops` in evaluation metrics** is the total over the evaluated problems.
6. **`accuracy_margin`** appears in `discovery.yaml` and `cost_gate.yaml`; it should eventually be owned by the
   Evolution Coordinator.
7. Replay is exact for budget truncation with the recorded sampling settings; with other temperature/top-p values it
   is an approximation (flagged in the report). The accuracy effect of verification steps is not modelled (flagged).
8. Synthetic traces (`src/cost_gate/synthetic.py`) are only for tests and dry runs.

## 8. Section for `docs/module_interfaces.md`

```markdown
## Evolutionary Discovery Engine (8.3)

### Inputs
- Search space (configs/search_space.yaml) and discovery settings (configs/discovery.yaml)
- Seeds: baseline profiles and retrieved evolutionary memories, with metrics if known
- Baseline metrics (accuracy floor = baseline accuracy - accuracy_margin)
- Self-analysis suggested changes (hints)
- Evaluation results per candidate: candidate_id + metrics (accuracy, flops, generated_tokens, ...) or error
- Computational budget (max_evaluations, max_generations)

### Outputs
- Candidate configurations (profiles following baseline_policy.yaml) with candidate IDs, parents, changes
- Pareto front and recommended candidate
- Archive of all candidates, including failed and gated-out ones
- Cumulative search cost (C_evolution)
- Versioned run records (results/discovery/<run_id>/)

## Q3 Cost Gate

### Inputs
- Candidate configuration
- Phase 2 per-sample traces from the Search split (step confidences, answer positions, token counts)
- Baseline profile, deployment horizon, accuracy margin (configs/cost_gate.yaml)
- Search cost so far

### Outputs
- Cost Gate report: pass/reject decision with reasons
- Estimated cost (analytical FLOPs) and accuracy, with bounds
- Projected savings per execution, evaluation cost, break-even executions, net savings at the horizon
```
