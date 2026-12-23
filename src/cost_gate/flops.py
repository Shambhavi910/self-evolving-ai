"""Analytical FLOPs model: FLOPs = 2·N·T + L·d·T².

This is the decoder-only estimate from Kaplan et al. (2020) summed over a
sequence of T tokens (prompt + generated):

* 2·N·T     — dense matrix multiplies, N = non-embedding parameters;
* L·d·T²    — attention over the growing context, L = layers, d = attention width
              (num_attention_heads × head_dim).

It is hardware-independent, so it is the primary cost unit for the cost gate and
for C_evolution / C_inference in the net-savings formula (Section 16). Measured
GPU-seconds are logged separately, as Section 6.5 asks ("theoretical complexity
vs. measured runtime").

IMPORTANT: the metrics logger should call :func:`analytical_flops` with the same
:class:`ModelSpec`, so every module uses identical units.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True)
class ModelSpec:
    """Size constants used in the FLOPs formula."""

    name: str = "Qwen/Qwen3-0.6B"
    n_params: int = 440_467_456  # non-embedding parameters (see from_hf_config)
    n_layers: int = 28
    d_attn: int = 2048  # 16 attention heads × head_dim 128

    def __post_init__(self) -> None:
        for field_name in ("n_params", "n_layers", "d_attn"):
            value = getattr(self, field_name)
            if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"ModelSpec.{field_name} must be a positive integer.")

    @classmethod
    def from_dict(cls, data: dict) -> "ModelSpec":
        unknown = set(data) - {"name", "n_params", "n_layers", "d_attn"}
        if unknown:
            raise ValueError(f"Unknown model spec keys: {sorted(unknown)}")
        return cls(**data)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_hf_config(cls, config: Any, name: str | None = None) -> "ModelSpec":
        """Compute the spec from a Hugging Face config (object or dict) of a
        Llama/Qwen-style decoder (gated MLP, RMSNorm, optional q/k norm).

        Counts every parameter except the token embedding / tied LM head.
        """

        def get(key: str, default: Any = None) -> Any:
            if isinstance(config, dict):
                return config.get(key, default)
            return getattr(config, key, default)

        hidden = int(get("hidden_size"))
        intermediate = int(get("intermediate_size"))
        layers = int(get("num_hidden_layers"))
        heads = int(get("num_attention_heads"))
        kv_heads = int(get("num_key_value_heads", heads) or heads)
        head_dim = int(get("head_dim", None) or hidden // heads)
        bias = bool(get("attention_bias", False))
        model_type = str(get("model_type", "") or "")

        q_width, kv_width = heads * head_dim, kv_heads * head_dim
        attention = hidden * q_width + 2 * hidden * kv_width + q_width * hidden
        if bias:
            attention += q_width + 2 * kv_width
        if model_type.startswith("qwen3"):
            attention += 2 * head_dim  # q_norm and k_norm
        mlp = 3 * hidden * intermediate  # gate, up, down projections
        norms = 2 * hidden  # input + post-attention RMSNorm
        n_params = layers * (attention + mlp + norms) + hidden  # + final norm

        return cls(
            name=name or str(get("_name_or_path", "") or model_type or "model"),
            n_params=n_params,
            n_layers=layers,
            d_attn=q_width,
        )


QWEN3_0_6B = ModelSpec()


def analytical_flops(input_tokens: float, output_tokens: float, spec: ModelSpec = QWEN3_0_6B) -> float:
    """FLOPs of one generation call: 2·N·T + L·d·T² with T = input + output tokens."""
    if input_tokens < 0 or output_tokens < 0:
        raise ValueError("Token counts cannot be negative.")
    total = float(input_tokens) + float(output_tokens)
    return 2.0 * spec.n_params * total + spec.n_layers * spec.d_attn * total * total
