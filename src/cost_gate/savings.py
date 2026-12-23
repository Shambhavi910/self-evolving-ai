"""Net computational savings and break-even analysis (Section 16), plus small statistics helpers.

    C_optimized,total = C_evolution + N × C_optimized,inference
    C_baseline        = N × C_baseline,inference
    S_net             = (C_baseline − C_optimized,total) / C_baseline × 100
    Break-even        = C_evolution / (C_baseline,inference − C_optimized,inference)

All costs must use the same unit (analytical FLOPs by default).
"""

from __future__ import annotations

import math
from typing import Any, Iterable


def _check_cost(name: str, value: float) -> float:
    if not isinstance(value, (int, float)) or isinstance(value, bool) or not math.isfinite(value) or value < 0:
        raise ValueError(f"{name} must be a finite, non-negative number.")
    return float(value)


def net_computational_savings(
    c_evolution: float,
    n_executions: float,
    c_optimized_inference: float,
    c_baseline_inference: float,
) -> float:
    """S_net in percent. Negative means the optimisation has not paid for itself yet."""
    c_evolution = _check_cost("c_evolution", c_evolution)
    c_opt = _check_cost("c_optimized_inference", c_optimized_inference)
    c_base = _check_cost("c_baseline_inference", c_baseline_inference)
    if not isinstance(n_executions, (int, float)) or n_executions <= 0:
        raise ValueError("n_executions must be positive.")
    if c_base == 0:
        raise ValueError("c_baseline_inference must be positive.")
    baseline_total = n_executions * c_base
    optimized_total = c_evolution + n_executions * c_opt
    return (baseline_total - optimized_total) / baseline_total * 100.0


def break_even_point(c_evolution: float, c_baseline_inference: float, c_optimized_inference: float) -> float:
    """Executions needed to recover C_evolution. ``math.inf`` if there is no per-execution saving."""
    c_evolution = _check_cost("c_evolution", c_evolution)
    saving = _check_cost("c_baseline_inference", c_baseline_inference) - _check_cost(
        "c_optimized_inference", c_optimized_inference
    )
    if saving <= 0:
        return math.inf
    return c_evolution / saving


def savings_table(
    c_evolution: float,
    c_baseline_inference: float,
    c_optimized_inference: float,
    horizons: Iterable[int] = (100, 1_000, 10_000, 100_000, 1_000_000),
) -> dict:
    """S_net at several deployment horizons plus the break-even point (for RQ6 reporting)."""
    rows = [
        {
            "executions": int(n),
            "net_savings_percent": net_computational_savings(c_evolution, n, c_optimized_inference, c_baseline_inference),
        }
        for n in horizons
    ]
    return {
        "c_evolution": float(c_evolution),
        "c_baseline_inference": float(c_baseline_inference),
        "c_optimized_inference": float(c_optimized_inference),
        "break_even_executions": json_safe(break_even_point(c_evolution, c_baseline_inference, c_optimized_inference)),
        "rows": rows,
    }


def wilson_interval(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion (robust for small n and p near 0/1)."""
    if n <= 0:
        raise ValueError("n must be positive.")
    if not 0 <= successes <= n:
        raise ValueError("successes must be between 0 and n.")
    p = successes / n
    denom = 1.0 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def json_safe(obj: Any) -> Any:
    """Make an object strict-JSON serialisable (inf/nan become strings)."""
    if isinstance(obj, float):
        if math.isnan(obj):
            return "nan"
        if math.isinf(obj):
            return "inf" if obj > 0 else "-inf"
        return obj
    if isinstance(obj, dict):
        return {str(key): json_safe(value) for key, value in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [json_safe(value) for value in obj]
    return obj
