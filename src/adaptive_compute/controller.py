from pathlib import Path
from typing import Any

import yaml

def load_baseline_policy():
    """Load the shared baseline policy from the project config file."""

    project_root = Path(__file__).resolve().parents[2]
    config_path = project_root / "configs" / "baseline_policy.yaml"

    with open(config_path, "r", encoding="utf-8") as file:
        policy = yaml.safe_load(file)

    return policy

def select_profile(task_difficulty: str, compute_budget: str) -> str:
    """Select a reasoning profile based on task difficulty and compute budget."""

    task_difficulty = task_difficulty.lower().strip()
    compute_budget = compute_budget.lower().strip()

    valid_difficulties = {"easy", "medium", "hard"}
    valid_budgets = {"low", "medium", "high"}

    if task_difficulty not in valid_difficulties:
        raise ValueError("Invalid task difficulty.")

    if compute_budget not in valid_budgets:
        raise ValueError("Invalid compute budget.")

    if compute_budget == "low":
        return "low_budget"

    if task_difficulty == "hard" and compute_budget == "high":
        return "high_budget"

    return "default"

def select_verification_steps(
    task_difficulty: str,
    compute_budget: str
) -> int:
    """Choose verification effort based on task difficulty and compute budget."""

    task_difficulty = task_difficulty.lower().strip()
    compute_budget = compute_budget.lower().strip()

    verification_policy = {
        "easy": {"low": 0, "medium": 0, "high": 0},
        "medium": {"low": 0, "medium": 1, "high": 1},
        "hard": {"low": 0, "medium": 1, "high": 2}
    }

    if task_difficulty not in verification_policy:
        raise ValueError("Invalid task difficulty.")

    if compute_budget not in {"low", "medium", "high"}:
        raise ValueError("Invalid compute budget.")

    return verification_policy[task_difficulty][compute_budget]

def get_compute_config(task_difficulty: str, compute_budget: str) -> dict[str, Any]:
    """Return the selected profile and its adaptive configuration settings."""

    policy = load_baseline_policy()

    profile_name = select_profile(task_difficulty, compute_budget)

    profile_config = policy["profiles"][profile_name].copy()

    verification_steps = select_verification_steps(
        task_difficulty,
        compute_budget
    )

    max_tokens = profile_config["max_new_tokens"]

    allocated_tokens = select_token_budget(
        task_difficulty,
        max_tokens
    )

    sampling_params = select_sampling_params(
        task_difficulty,
        profile_config
    )

    early_exit_threshold = select_early_exit_threshold(task_difficulty)

    return {
        "profile_name": profile_name,
        **profile_config,
        "max_new_tokens": allocated_tokens,
        "verification_steps": verification_steps,
        **sampling_params,
        "early_exit_threshold": early_exit_threshold,
    }

def select_token_budget(task_difficulty: str, max_tokens: int) -> int:
    """Dynamically allocate tokens based on task difficulty."""

    task_difficulty = task_difficulty.lower().strip()

    token_ratios = {
        "easy": 0.50,
        "medium": 0.75,
        "hard": 1.00
    }

    if task_difficulty not in token_ratios:
        raise ValueError("Invalid task difficulty.")

    if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens <= 0:
        raise ValueError("Maximum tokens must be a positive integer.")

    allocated_tokens = int(max_tokens * token_ratios[task_difficulty])

    return max(1, allocated_tokens)

def select_sampling_params(
    task_difficulty: str,
    profile_config: dict[str, Any]
) -> dict[str, Any]:
    """Adjust sampling parameters based on task difficulty."""

    task_difficulty = task_difficulty.lower().strip()

    if task_difficulty not in {"easy", "medium", "hard"}:
        raise ValueError("Invalid task difficulty.")

    temperature = profile_config["temperature"]
    top_p = profile_config["top_p"]
    top_k = profile_config["top_k"]

    if task_difficulty == "easy":
        temperature = 0.3
        top_p = 0.8

    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k
    }

def select_early_exit_threshold(task_difficulty: str) -> float | None:
    """Select an early-exit threshold based on task difficulty."""

    task_difficulty = task_difficulty.lower().strip()

    thresholds = {
        "easy": 0.8,
        "medium": None,
        "hard": None
    }

    if task_difficulty not in thresholds:
        raise ValueError("Invalid task difficulty.")

    return thresholds[task_difficulty]