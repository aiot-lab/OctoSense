"""Shared regression-style metric helpers for benchmark task families."""

from __future__ import annotations

from typing import Any

import torch

from ._inputs import as_tensor


def reshape_target_like(prediction: torch.Tensor, target: Any) -> torch.Tensor:
    """Convert a target to the prediction dtype and shape.

    Args:
        prediction (torch.Tensor): Reference shape and dtype; its device is not
            automatically applied to the target.
        target (Any): Value accepted by ``as_tensor`` with matching element count.

    Returns:
        torch.Tensor: Reshaped numeric target with the prediction dtype.

    Raises:
        RuntimeError: If element counts do not permit reshaping.
    """
    target_tensor = as_tensor(target, name="targets")
    return target_tensor.to(dtype=prediction.dtype).reshape_as(prediction)


def regression_error(prediction: Any, target: Any) -> torch.Tensor:
    prediction_tensor = as_tensor(prediction, name="predictions").float()
    return prediction_tensor - reshape_target_like(prediction_tensor, target)


def scalar_error_metrics(prediction: Any, target: Any) -> dict[str, float]:
    """Compute both scalar error summaries over the same validated observations."""
    error = regression_error(prediction, target)
    return {
        "mae": float(error.abs().mean().item()),
        "rmse": float(error.square().mean().sqrt().item()),
        "count": float(error.numel()),
    }


def mean_absolute_error(prediction: Any, target: Any) -> tuple[float, float]:
    """Average absolute error across all scalar elements using float32 arithmetic.

    Args:
        prediction (Any): Tensor, numeric scalar, or convertible sequence.
        target (Any): Same number of elements and compatible device as prediction.

    Returns:
        tuple[float, float]: Mean absolute error in input units and scalar-element
            count. Inputs must contain finite, real observations.

    Raises:
        RuntimeError: If target cannot be reshaped or devices are incompatible.
    """
    error = regression_error(prediction, target)
    return float(error.abs().mean().item()), float(error.numel())


def root_mean_square_error(prediction: Any, target: Any) -> float:
    """Compute the square root of mean squared scalar error in float32.

    Args:
        prediction (Any): Tensor, scalar, or convertible sequence.
        target (Any): Matching element count and compatible device.

    Returns:
        float: RMSE in input units across all elements. Inputs must contain
            finite, real observations. No unit conversion is applied.

    Raises:
        RuntimeError: If target shape or device is incompatible.
    """
    error = regression_error(prediction, target)
    return float(error.square().mean().sqrt().item())


__all__ = [
    "as_tensor",
    "mean_absolute_error",
    "reshape_target_like",
    "root_mean_square_error",
]
