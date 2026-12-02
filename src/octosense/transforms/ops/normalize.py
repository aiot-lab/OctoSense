"""Normalization transforms."""

import time
from collections.abc import Sequence
from typing import Literal

import torch
import torch.nn.functional as F

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


def _reduction_size(
    x: torch.Tensor,
    dim: int | tuple[int, ...] | None,
) -> int:
    if dim is None:
        return int(x.numel())
    if isinstance(dim, int):
        return int(x.shape[dim])
    size = 1
    for axis in dim:
        size *= int(x.shape[axis])
    return size


def _validate_zscore_options(correction: int, epsilon_mode: str) -> None:
    if type(correction) is not int or correction < 0:
        raise ValueError("correction must be a nonnegative integer")
    if epsilon_mode not in ("clamp", "add"):
        raise ValueError("epsilon_mode must be 'clamp' or 'add'")


def _complex_std_mean(
    x: torch.Tensor,
    *,
    dim: int | tuple[int, ...] | None = None,
    correction: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    count = _reduction_size(x, dim)
    keepdim = dim is not None
    mean = x.mean(dim=dim, keepdim=keepdim)
    centered = x - mean
    squared = centered.real.square() + centered.imag.square()
    total = squared.sum(dim=dim, keepdim=keepdim)
    if count <= 1:
        return torch.zeros_like(total), mean
    effective_correction = 0 if count <= correction else correction
    variance = total / float(count - effective_correction)
    # At zero variance, PyTorch defines a zero standard-deviation gradient.
    # Keep sqrt's singular derivative out of the backward pass for those groups.
    zero = variance == 0
    std = variance.masked_fill(zero, 1).sqrt().masked_fill(zero, 0)
    return std, mean


def _minmax_normalize(
    x: torch.Tensor,
    *,
    range_min: float = 0.0,
    range_max: float = 1.0,
    dim: int | tuple[int, ...] | None = None,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    if x.dtype == torch.float16:
        return _minmax_normalize(
            x.float(), range_min=range_min, range_max=range_max, dim=dim, epsilon=epsilon
        ).to(x.dtype)
    if dim is None:
        x_min, x_max = x.amin(), x.amax()
    else:
        x_min = x.amin(dim=dim, keepdim=True)
        x_max = x.amax(dim=dim, keepdim=True)
    normalized = (x - x_min) / (x_max - x_min + epsilon)
    return normalized * (range_max - range_min) + range_min


def _zscore_normalize(
    x: torch.Tensor,
    *,
    dim: int | tuple[int, ...] | None = None,
    epsilon: float = 1e-8,
    correction: int = 1,
    epsilon_mode: Literal["clamp", "add"] = "clamp",
) -> torch.Tensor:
    if x.dtype == torch.float16:
        return _zscore_normalize(
            x.float(), dim=dim, epsilon=epsilon, correction=correction, epsilon_mode=epsilon_mode
        ).to(x.dtype)
    if torch.is_complex(x):
        std, mean = _complex_std_mean(x, dim=dim, correction=correction)
    else:
        count = _reduction_size(x, dim)
        effective_correction = 0 if count <= correction else correction
        if dim is None:
            std, mean = torch.std_mean(x, correction=effective_correction)
        else:
            std, mean = torch.std_mean(x, dim=dim, keepdim=True, correction=effective_correction)
    denominator = std + epsilon if epsilon_mode == "add" else std.clamp_min(epsilon)
    return (x - mean) / denominator


def _l2_normalize(
    x: torch.Tensor,
    *,
    dim: int | tuple[int, ...] | None = None,
    epsilon: float = 1e-8,
) -> torch.Tensor:
    if x.dtype == torch.float16:
        return _l2_normalize(x.float(), dim=dim, epsilon=epsilon).to(x.dtype)
    if dim is None:
        flat = x.reshape(1, -1)
        return F.normalize(flat, p=2.0, dim=1, eps=epsilon).reshape_as(x)
    if isinstance(dim, int):
        return F.normalize(x, p=2.0, dim=dim, eps=epsilon)
    denom = torch.linalg.vector_norm(x, ord=2, dim=dim, keepdim=True).clamp_min(epsilon)
    normalized: torch.Tensor = x / denom
    return normalized


@registered_operator(required_axes=[], description="Min-max, z-score, or L2 normalization.")
class Normalize(BaseTransform):
    """Normalize RadioTensor values using min-max, z-score, or L2 normalization.

    Supports per-sample or global normalization and optional axis exclusion.
    """

    def __init__(
        self,
        method: Literal["minmax", "zscore", "l2"] = "minmax",
        target_range: tuple[float, float] = (0.0, 1.0),
        per_sample: bool = True,
        epsilon: float = 1e-8,
        *,
        exclude_axes: Sequence[str] | None = None,
        correction: int = 1,
        epsilon_mode: Literal["clamp", "add"] = "clamp",
    ) -> None:
        """Initialize Normalize transform.

        Args:
            method: Normalization method ("minmax", "zscore", or "l2")
            target_range: Target range for minmax (default: (0.0, 1.0))
            per_sample: Normalize each sample independently (default: True)
            epsilon: Numerical stability constant
            exclude_axes: Optional axis names kept independent (not reduced over)
            correction: Nonnegative integer degrees-of-freedom correction for zscore.
            epsilon_mode: Zscore denominator: max(std, epsilon) or std + epsilon.
                Other methods ignore these two zscore options. If the correction
                exhausts the reduction size, zscore uses population variance.
        """
        super().__init__()
        _validate_zscore_options(correction, epsilon_mode)
        self.correction = correction
        self.epsilon_mode = epsilon_mode
        self.method = method
        self.target_range = tuple(float(bound) for bound in target_range)
        self.per_sample = per_sample
        self.epsilon = float(epsilon)
        self.exclude_axes: tuple[str, ...] = (
            tuple(str(axis) for axis in exclude_axes) if exclude_axes is not None else ()
        )

    @property
    def input_contract(self) -> AxisContract:
        """Works with any dtype and axes."""
        return AxisContract(required_axes=[])

    @property
    def output_contract(self) -> AxisContract:
        """Output has same axes as input."""
        return AxisContract()

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Normalize globally or independently over non-excluded axes.

        Args:
            x (RadioTensor): Numeric input. Min-max normalization requires real data.

        Returns:
            RadioTensor: Same-shaped normalized data and schema.

        Raises:
            ValueError: If the method is unknown or all axes are excluded.
        """
        data = x.as_tensor()
        if not (data.is_floating_point() or data.is_complex()):
            data = data.float()

        # Determine normalization dimensions
        excluded = set(self.exclude_axes)
        if self.per_sample and "batch" in x.axis_schema.axes:
            excluded.add("batch")

        if excluded:
            dims: tuple[int, ...] | None = tuple(
                idx for idx, axis_name in enumerate(x.axis_schema.axes) if axis_name not in excluded
            )
            if not dims and self.exclude_axes:
                raise ValueError(
                    "Normalize requires at least one reduction axis; "
                    f"exclude_axes={self.exclude_axes} removed all axes from {x.axis_schema.axes}"
                )
        else:
            dims = None

        # An empty reduction tuple means global reduction in PyTorch. Give each
        # scalar sample its own singleton dimension instead.
        scalar_samples = dims == ()
        if scalar_samples:
            data = data.unsqueeze(-1)
            dims = (-1,)

        # Apply normalization
        if self.method == "minmax":
            normalized = _minmax_normalize(
                data,
                range_min=self.target_range[0],
                range_max=self.target_range[1],
                dim=dims,
                epsilon=self.epsilon,
            )
        elif self.method == "zscore":
            normalized = _zscore_normalize(
                data,
                dim=dims,
                epsilon=self.epsilon,
                correction=self.correction,
                epsilon_mode=self.epsilon_mode,
            )
        elif self.method == "l2":
            normalized = _l2_normalize(
                data,
                dim=dims,
                epsilon=self.epsilon,
            )
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")

        if scalar_samples:
            normalized = normalized.squeeze(-1)

        # Update metadata (skip when not tracking)
        if is_tracking_meta():
            new_metadata = x.metadata.copy()
            record_params: dict[str, object] = {
                "method": self.method,
                "target_range": list(self.target_range),
                "per_sample": self.per_sample,
                "epsilon": self.epsilon,
                "correction": self.correction,
                "epsilon_mode": self.epsilon_mode,
            }
            if self.exclude_axes:
                record_params["exclude_axes"] = list(self.exclude_axes)
            new_metadata.transforms.append(
                TransformRecord(
                    name="Normalize",
                    params=record_params,
                    timestamp=time.time(),
                )
            )
        else:
            new_metadata = x.metadata

        return RadioTensor(
            data=normalized.contiguous(),
            axis_schema=x.axis_schema,
            metadata=new_metadata,
        )


__all__ = ["Normalize"]
