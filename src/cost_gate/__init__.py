"""Q3 Cost Gate: estimate a candidate's cost before running it (log replay + analytical FLOPs).

Public API::

    from src.cost_gate import CostGate, CostGateConfig, SampleTrace, analytical_flops
"""

from .flops import QWEN3_0_6B, ModelSpec, analytical_flops
from .gate import CostGate, CostGateConfig, CostGateReport, prediction_error
from .replay import ReplayConfig, ReplayEstimate, ReplayEstimator, TraceLibrary, replay_sample
from .savings import break_even_point, net_computational_savings, savings_table, wilson_interval
from .trace import (
    FORBIDDEN_SPLITS,
    SampleTrace,
    answer_token_index_from_texts,
    confidences_from_logits,
    load_traces_jsonl,
    save_traces_jsonl,
)

__all__ = [
    "FORBIDDEN_SPLITS",
    "QWEN3_0_6B",
    "CostGate",
    "CostGateConfig",
    "CostGateReport",
    "ModelSpec",
    "ReplayConfig",
    "ReplayEstimate",
    "ReplayEstimator",
    "SampleTrace",
    "TraceLibrary",
    "analytical_flops",
    "answer_token_index_from_texts",
    "break_even_point",
    "confidences_from_logits",
    "load_traces_jsonl",
    "net_computational_savings",
    "prediction_error",
    "replay_sample",
    "save_traces_jsonl",
    "savings_table",
    "wilson_interval",
]
