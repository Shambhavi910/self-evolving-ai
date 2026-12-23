import pytest

from src.adaptive_compute.controller import (
    select_profile,
    get_compute_config,
    select_token_budget,
    select_sampling_params,
    select_early_exit_threshold
)


def test_low_budget_selection():
    assert select_profile("easy", "low") == "low_budget"


def test_high_budget_selection():
    assert select_profile("hard", "high") == "high_budget"


def test_default_selection():
    assert select_profile("medium", "medium") == "default"


def test_invalid_difficulty():
    with pytest.raises(ValueError):
        select_profile("difficult", "high")


def test_invalid_budget():
    with pytest.raises(ValueError):
        select_profile("easy", "unlimited")


def test_compute_config():
    config = get_compute_config("hard", "high")

    assert config["profile_name"] == "high_budget"
    assert config["max_new_tokens"] == 1024
    assert config["reasoning_mode"] == "long_cot"

def test_uppercase_input():
    assert select_profile("HARD", "HIGH") == "high_budget"


def test_input_with_spaces():
    assert select_profile(" hard ", " high ") == "high_budget"

def test_easy_task_verification():
    config = get_compute_config("easy", "high")
    assert config["verification_steps"] == 0


def test_medium_task_verification():
    config = get_compute_config("medium", "high")
    assert config["verification_steps"] == 1


def test_hard_task_verification():
    config = get_compute_config("hard", "high")
    assert config["verification_steps"] == 2

def test_hard_task_low_budget():
    config = get_compute_config("hard", "low")
    assert config["verification_steps"] == 0


def test_hard_task_medium_budget():
    config = get_compute_config("hard", "medium")
    assert config["verification_steps"] == 1


def test_hard_task_high_budget():
    config = get_compute_config("hard", "high")
    assert config["verification_steps"] == 2

def test_easy_token_budget():
    assert select_token_budget("easy", 512) == 256


def test_medium_token_budget():
    assert select_token_budget("medium", 512) == 384


def test_hard_token_budget():
    assert select_token_budget("hard", 1024) == 1024


def test_invalid_token_budget():
    with pytest.raises(ValueError):
        select_token_budget("easy", 0)


def test_dynamic_tokens_in_compute_config():
    config = get_compute_config("easy", "high")
    assert config["max_new_tokens"] == 256

def test_easy_task_sampling():
    config = get_compute_config("easy", "high")

    assert config["temperature"] == 0.3
    assert config["top_p"] == 0.8


def test_medium_task_sampling():
    config = get_compute_config("medium", "high")

    assert config["temperature"] == 0.6
    assert config["top_p"] == 0.95


def test_hard_task_sampling():
    config = get_compute_config("hard", "high")

    assert config["temperature"] == 0.6
    assert config["top_p"] == 0.95
    assert config["top_k"] == 20

def test_easy_early_exit_threshold():
    config = get_compute_config("easy", "high")
    assert config["early_exit_threshold"] == 0.8


def test_medium_early_exit_threshold():
    config = get_compute_config("medium", "high")
    assert config["early_exit_threshold"] is None


def test_hard_early_exit_threshold():
    config = get_compute_config("hard", "high")
    assert config["early_exit_threshold"] is None

