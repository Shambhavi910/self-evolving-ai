import math

import pytest

from src.cost_gate.flops import QWEN3_0_6B, ModelSpec, analytical_flops
from src.cost_gate.savings import (
    break_even_point,
    json_safe,
    net_computational_savings,
    savings_table,
    wilson_interval,
)
from src.cost_gate.trace import (
    SampleTrace,
    answer_token_index_from_texts,
    confidences_from_logits,
    load_traces_jsonl,
    save_traces_jsonl,
)

QWEN3_0_6B_CONFIG = {
    "model_type": "qwen3",
    "hidden_size": 1024,
    "intermediate_size": 3072,
    "num_hidden_layers": 28,
    "num_attention_heads": 16,
    "num_key_value_heads": 8,
    "head_dim": 128,
    "attention_bias": False,
    "vocab_size": 151936,
}


def make_trace(**overrides):
    values = dict(
        sample_id="s1", split="search", profile="default", reasoning_mode="default", max_new_tokens=8,
        input_tokens=10, output_tokens=5, correct=True, finish_reason="eos", answer_token_index=3,
        step_confidences=[0.5, 0.6, 0.7, 0.8, 0.9],
    )
    values.update(overrides)
    return SampleTrace(**values)


# ----------------------------- FLOPs ----------------------------- #
def test_qwen3_spec_matches_hf_config():
    spec = ModelSpec.from_hf_config(QWEN3_0_6B_CONFIG, name="Qwen/Qwen3-0.6B")
    assert spec.n_params == QWEN3_0_6B.n_params == 440_467_456  # model card: 0.44B non-embedding
    assert spec.n_layers == 28 and spec.d_attn == 2048


def test_analytical_flops_formula():
    spec = ModelSpec(name="tiny", n_params=100, n_layers=2, d_attn=4)
    # T = 3 + 2 = 5 -> 2*100*5 + 2*4*25 = 1000 + 200
    assert analytical_flops(3, 2, spec) == 1200.0
    assert analytical_flops(0, 0, spec) == 0.0
    with pytest.raises(ValueError):
        analytical_flops(-1, 2, spec)


def test_flops_grow_with_tokens():
    assert analytical_flops(100, 200) < analytical_flops(100, 400)


def test_model_spec_validation():
    with pytest.raises(ValueError):
        ModelSpec(n_params=0)
    with pytest.raises(ValueError):
        ModelSpec.from_dict({"n_params": 5, "colour": "red"})


# ----------------------------- savings (Section 16) ----------------------------- #
def test_break_even_example_from_research_doc():
    # 100 units to discover, saves 10 units per execution -> break-even after 10 executions
    assert break_even_point(100, 30, 20) == 10


def test_net_savings_formula():
    # C_base = 10 * 30 = 300; C_opt = 100 + 10 * 20 = 300 -> 0 %
    assert net_computational_savings(100, 10, 20, 30) == pytest.approx(0.0)
    # From the 11th execution the optimisation is ahead
    assert net_computational_savings(100, 11, 20, 30) > 0
    assert net_computational_savings(100, 1_000_000, 20, 30) == pytest.approx(100 * (1 - 2 / 3), rel=1e-3)


def test_break_even_is_infinite_without_savings():
    assert math.isinf(break_even_point(100, 20, 20))
    assert math.isinf(break_even_point(100, 20, 25))


def test_savings_validation():
    with pytest.raises(ValueError):
        net_computational_savings(-1, 10, 1, 2)
    with pytest.raises(ValueError):
        net_computational_savings(1, 0, 1, 2)
    with pytest.raises(ValueError):
        net_computational_savings(1, 10, 1, 0)


def test_savings_table_is_json_safe():
    table = savings_table(100, 20, 20, horizons=(10, 100))
    assert table["break_even_executions"] == "inf"
    assert [row["executions"] for row in table["rows"]] == [10, 100]


def test_wilson_interval():
    low, high = wilson_interval(50, 100)
    assert low == pytest.approx(0.4038, abs=1e-3) and high == pytest.approx(0.5962, abs=1e-3)
    assert wilson_interval(0, 10)[0] == 0.0
    assert wilson_interval(10, 10)[1] == 1.0
    with pytest.raises(ValueError):
        wilson_interval(11, 10)


def test_json_safe_converts_non_finite():
    assert json_safe({"a": math.inf, "b": [-math.inf, math.nan, 1.5]}) == {"a": "inf", "b": ["-inf", "nan", 1.5]}


# ----------------------------- trace schema ----------------------------- #
def test_valid_trace_passes():
    make_trace().validate()


@pytest.mark.parametrize(
    "overrides",
    [
        {"step_confidences": [0.5]},                        # length mismatch
        {"output_tokens": 9},                               # more than max_new_tokens
        {"finish_reason": "length"},                        # 'length' needs output == budget
        {"answer_token_index": 5},                          # out of range
        {"answer_token_index": None},                       # correct sample without answer
        {"step_confidences": [0.5, 0.6, 0.7, 0.8, 1.5]},    # not a probability
        {"finish_reason": "stop"},                          # unknown finish reason
        {"answer_first_seen_index": 4},                     # after the final answer
        {"correct": 1},                                     # must be a bool
    ],
)
def test_invalid_traces_are_rejected(overrides):
    with pytest.raises(ValueError):
        make_trace(**overrides).validate()


def test_traces_round_trip_through_jsonl(tmp_path):
    traces = [make_trace(), make_trace(sample_id="s2", correct=False, answer_token_index=None)]
    path = tmp_path / "traces.jsonl"
    save_traces_jsonl(traces, path)
    loaded = load_traces_jsonl(path)
    assert [t.sample_id for t in loaded] == ["s1", "s2"]
    assert loaded[0].step_confidences == traces[0].step_confidences


def test_loading_reports_bad_line(tmp_path):
    path = tmp_path / "bad.jsonl"
    path.write_text('{"sample_id": "x"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="bad.jsonl:1"):
        load_traces_jsonl(path)


def test_confidences_from_logits_pure_python():
    probs = confidences_from_logits([[0.0, 0.0], [math.log(3), 0.0]], [1, 0])
    assert probs == pytest.approx([0.5, 0.75])


def test_answer_token_index_from_texts():
    pieces = ["The", " answer", " is", " 4", "2", "."]
    text = "".join(pieces)
    end = text.index("42") + 2
    assert answer_token_index_from_texts(pieces, end) == 4
    assert answer_token_index_from_texts(pieces, None) is None
