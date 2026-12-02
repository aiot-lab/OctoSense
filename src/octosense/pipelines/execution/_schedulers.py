"""Learning-rate multipliers used by component training."""

import math


def warmup_cosine_multiplier(
    step: int,
    *,
    warmup: int,
    total: int,
    cosine_horizon: str = "post_warmup",
    warmup_zero_start: bool = False,
) -> float:
    """Linearly warm up, then decay over the configured cosine horizon."""
    if not isinstance(cosine_horizon, str) or cosine_horizon not in {"post_warmup", "total"}:
        raise ValueError(f"cosine_horizon must be 'post_warmup' or 'total', got {cosine_horizon!r}")
    if not isinstance(warmup_zero_start, bool):
        raise TypeError(f"warmup_zero_start must be a bool, got {type(warmup_zero_start).__name__}")
    if cosine_horizon == "total":
        ramp_num = float(step) if warmup_zero_start else float(step + 1)
        return min(
            ramp_num / (float(warmup) + 1e-8),
            0.5 * (1.0 + math.cos(math.pi * step / total)),
        )
    if step < warmup:
        return (float(step) if warmup_zero_start else float(step + 1)) / max(1, warmup)
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return 0.5 * (1.0 + math.cos(math.pi * progress))
