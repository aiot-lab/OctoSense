"""Input conversion shared by the canonical benchmark metric families."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch


def as_tensor(value: Any, *, name: str = "input") -> torch.Tensor:
    """Return finite, nonempty real observations without moving an existing tensor."""
    if not isinstance(value, (torch.Tensor, np.ndarray)):
        try:
            # Preserve Python float precision before integer-index validation.
            value = np.asarray(value)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"Benchmark {name} must contain numeric observations") from exc
    if isinstance(value, np.ndarray):
        if np.ma.is_masked(value):
            raise ValueError(f"Benchmark {name} contains masked observations")
        if any(stride < 0 for stride in value.strides) or not value.dtype.isnative:
            # torch.as_tensor cannot share reversed or non-native byte-order arrays.
            value = value.astype(value.dtype.newbyteorder("="), order="C", copy=True)
    try:
        tensor = torch.as_tensor(value)
    except (ValueError, TypeError, RuntimeError, OverflowError) as exc:
        raise ValueError(f"Benchmark {name} must contain numeric observations") from exc
    if tensor.is_complex():
        raise ValueError(f"Benchmark {name} must contain real-valued observations")
    if tensor.numel() == 0:
        raise ValueError(f"Benchmark {name} must contain at least one observation")
    if tensor.is_floating_point() and not torch.isfinite(tensor).all().item():
        raise ValueError(f"Benchmark {name} contains a non-finite observation")
    return tensor
