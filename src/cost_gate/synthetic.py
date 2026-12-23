"""Synthetic traces for tests and offline dry runs ONLY.

They imitate the shape of real Qwen3 runs so the code can be exercised before the
Phase 2 baseline runs exist:

* no_think answers are short and the answer comes at the end;
* thinking modes "overthink": the answer first appears part-way through the
  reasoning and the rest is double-checking; confidence rises to a plateau once
  the answer is reached (higher when the answer is right).

Never report results computed from these traces; they are marked ``dataset="synthetic"``.
"""

from __future__ import annotations

import math
import random

from .trace import SampleTrace

# (reasoning_mode, max_new_tokens, temperature, top_p, top_k) of the three baseline profiles.
DEFAULT_PROFILES = {
    "default": ("default", 512, 0.6, 0.95, 20),
    "low_budget": ("no_think", 256, 0.7, 0.8, 20),
    "high_budget": ("long_cot", 1024, 0.6, 0.95, 20),
}
_MEDIAN_LENGTH = {"no_think": 90, "default": 330, "long_cot": 560}
_BASE_ACCURACY = {"no_think": 0.42, "default": 0.60, "long_cot": 0.65}


def _confidences(rng: random.Random, length: int, first_seen: int, correct: bool) -> list[float]:
    plateau = 0.93 if correct else 0.84
    values = []
    for i in range(length):
        if i < first_seen:
            mean = 0.55 + 0.25 * (i / max(1, first_seen))
            noise = 0.08
        else:
            mean, noise = plateau, 0.04
        values.append(min(0.999, max(0.01, rng.gauss(mean, noise))))
    return values


def make_synthetic_traces(
    n_samples: int = 120,
    seed: int = 0,
    profiles: dict | None = None,
    split: str = "search",
) -> list[SampleTrace]:
    """One trace per (sample, profile). Deterministic for a given seed."""
    rng = random.Random(seed)
    profiles = profiles or DEFAULT_PROFILES
    traces: list[SampleTrace] = []
    for k in range(n_samples):
        difficulty = rng.random()
        prompt_tokens = max(30, int(rng.gauss(120, 30)))
        for profile, (mode, budget, temperature, top_p, top_k) in profiles.items():
            natural = max(24, int(_MEDIAN_LENGTH[mode] * (0.55 + difficulty) * math.exp(rng.gauss(0, 0.25))))
            final_answer = natural - rng.randint(3, 12)
            if mode == "no_think":
                first_seen = final_answer
            else:
                first_seen = int(natural * rng.uniform(0.30, 0.85))
            first_seen = min(first_seen, final_answer)
            p_correct = min(0.95, max(0.05, _BASE_ACCURACY[mode] + 0.35 * (0.5 - difficulty)))
            correct = rng.random() < p_correct
            confidences = _confidences(rng, natural, first_seen, correct)

            if natural <= budget:
                output, finish, answer, seen = natural, "eos", final_answer, first_seen
            else:  # cut by the token budget
                output, finish = budget, "length"
                answer = final_answer if final_answer < budget else None
                seen = first_seen if first_seen < budget else None
                correct = correct and answer is not None
                confidences = confidences[:budget]
            traces.append(
                SampleTrace(
                    sample_id=f"synthetic-{k:04d}",
                    family_id=f"synthetic-fam-{k // 2:04d}",
                    dataset="synthetic",
                    split=split,
                    profile=profile,
                    reasoning_mode=mode,
                    max_new_tokens=budget,
                    input_tokens=prompt_tokens + (4 if mode == "no_think" else 0),
                    output_tokens=output,
                    correct=correct,
                    finish_reason=finish,
                    answer_token_index=answer,
                    answer_first_seen_index=seen,
                    step_confidences=confidences,
                    seed=seed,
                    temperature=temperature,
                    top_p=top_p,
                    top_k=top_k,
                )
            )
    return traces
