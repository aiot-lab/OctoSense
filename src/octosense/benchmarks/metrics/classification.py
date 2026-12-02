"""Classification benchmark metrics."""

from __future__ import annotations

import math
from numbers import Real
from typing import Any

import torch

from ._inputs import as_tensor


def _as_label_tensor(value: Any, name: str) -> torch.Tensor:
    if isinstance(value, (list, tuple)) and value and all(isinstance(v, Real) for v in value):
        # Mixed Python integer/float sequences must not coerce large IDs to float64.
        if any(not -(2**63) <= v < 2**63 for v in value):
            raise ValueError(f"Benchmark {name} contains a class index outside the int64 range")
        if any(not math.isfinite(v) or v != int(v) for v in value):
            raise ValueError(f"Benchmark {name} contains a fractional class index")
        value = [int(v) for v in value]
    tensor = as_tensor(value, name=name)
    if tensor.ndim > 1:
        if tensor.dtype == torch.bool:
            tensor = tensor.long()
        tensor = tensor.argmax(dim=-1)
    elif tensor.is_floating_point():
        if (tensor != tensor.trunc()).any().item():
            raise ValueError(f"Benchmark {name} contains a fractional class index")
        if ((tensor < -(2**63)) | (tensor >= 2**63)).any().item():
            raise ValueError(f"Benchmark {name} contains a class index outside the int64 range")
    elif tensor.dtype == torch.uint64 and (tensor.to(torch.int64) < 0).any().item():
        raise ValueError(f"Benchmark {name} contains a class index outside the int64 range")
    return tensor.reshape(-1).to(dtype=torch.long)


def _macro_f1_score(pred_tensor: torch.Tensor, target_tensor: torch.Tensor) -> float:
    labels = torch.unique(torch.cat((pred_tensor, target_tensor)))

    f1_values: list[torch.Tensor] = []
    for label in labels:
        pred_mask = pred_tensor == label
        target_mask = target_tensor == label
        true_positive = (pred_mask & target_mask).sum().float()
        predicted_positive = pred_mask.sum().float()
        actual_positive = target_mask.sum().float()
        precision = true_positive / predicted_positive.clamp_min(1.0)
        recall = true_positive / actual_positive.clamp_min(1.0)
        f1 = 2.0 * precision * recall / (precision + recall).clamp_min(1e-12)
        f1_values.append(f1)
    return float(torch.stack(f1_values).mean().item())


def classification_metrics(pred: Any, target: Any) -> dict[str, float]:
    """Compute accuracy and macro F1 over the observed label union.

    Args:
        pred (Any): Tensor, numeric scalar, or convertible sequence. Rank above one
            is interpreted as class scores and reduced with last-axis argmax;
            scalar or rank-one class indices must be exactly representable as integers.
        target (Any): Labels or last-axis class encodings processed by the same rule.
            Its resulting label count must match predictions.

    Returns:
        dict[str, float]: Dimensionless ``accuracy`` and ``macro_f1`` plus floating
            ``correct`` and ``count`` label counts. Macro F1 equally weights labels
            observed in either predictions or targets. Inputs must contain finite, real
            observations; no predefined absent classes are included.

    Raises:
        RuntimeError: If resulting label counts or devices are incompatible.
    """
    pred_tensor = _as_label_tensor(pred, "predictions")
    target_tensor = _as_label_tensor(target, "targets")
    target_tensor = target_tensor.reshape_as(pred_tensor)
    correct = float((pred_tensor == target_tensor).sum().item())
    count = float(pred_tensor.numel())
    accuracy = correct / count
    return {
        "accuracy": accuracy,
        "macro_f1": _macro_f1_score(pred_tensor, target_tensor),
        "correct": correct,
        "count": count,
    }


__all__ = ["classification_metrics"]
