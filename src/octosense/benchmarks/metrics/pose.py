"""Pose benchmark metrics."""

from __future__ import annotations

from typing import Any

import torch

from octosense.benchmarks.metrics._regression import regression_error


def pose_metrics(predictions: Any, targets: Any) -> dict[str, float]:
    """Compute mean joint-vector error and scalar-coordinate RMSE.

    Args:
        predictions (Any): Tensor or convertible sequence whose last dimension
            contains each joint's coordinate vector.
        targets (Any): Matching element count and compatible device; reshaped to
            prediction shape and converted to float32.

    Returns:
        dict[str, float]: ``mpjpe`` is the mean last-axis Euclidean norm; ``count``
            counts those joint vectors. ``rmse`` averages squared scalar-coordinate
            errors before taking the square root. Errors retain supplied coordinate
            units, with no alignment or unit conversion. Each observation must
            supply a joint coordinate vector.

    Raises:
        RuntimeError: If target shape or device is incompatible.
    """
    error = regression_error(predictions, targets)
    if error.ndim == 0:
        raise ValueError("Pose predictions require a joint coordinate vector")
    joint_errors = torch.linalg.vector_norm(error, dim=-1)
    return {
        "mpjpe": float(joint_errors.mean().item()),
        "rmse": float(error.square().mean().sqrt().item()),
        "count": float(joint_errors.numel()),
    }


__all__ = ["pose_metrics"]
