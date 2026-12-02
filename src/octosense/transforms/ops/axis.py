"""Axis-aware normalization transforms."""

import time
from typing import Literal

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.io.tensor import RadioTensor
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator
from octosense.transforms.ops.normalize import _l2_normalize, _zscore_normalize


@registered_operator(required_axes=[], description="Per-axis L2/max normalization.")
class AxisNormalize(BaseTransform):
    """Normalize along a named axis.

    Supports:
    - L2 normalization along a specific axis
    - Z-score normalization along a specific axis
    """

    def __init__(
        self,
        axis_name: str,
        method: Literal["l2", "zscore"] = "l2",
        epsilon: float = 1e-8,
    ) -> None:
        """Configure normalization over one named axis.

        Args:
            axis_name (str): Axis name or semantic ID to reduce independently at every
                position in the remaining dimensions.
            method (str, optional): ``"l2"`` divides by ``max(norm, epsilon)``;
                ``"zscore"`` subtracts the mean and divides by clamped standard
                deviation with correction one (population variance for singleton
                axes). Default: ``"l2"``.
            epsilon (float, optional): Denominator lower bound. Default: ``1e-8``.
        """
        super().__init__()
        self.axis_name = axis_name
        self.method = method
        self.epsilon = epsilon

    @property
    def input_contract(self) -> AxisContract:
        """Require the configured normalization axis."""
        return AxisContract(
            required_axes=[self.axis_name],
        )

    @property
    def output_contract(self) -> AxisContract:
        """Preserve the input axis names and order."""
        return AxisContract()

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Normalize values along the configured axis without changing their shape.

        Args:
            x (RadioTensor): Input with the configured axis.

        Returns:
            RadioTensor: Normalized data with the original schema and copied metadata.

        Raises:
            ValueError: If the axis or normalization method is invalid.
        """
        axis_idx = x.get_axis_index(self.axis_name)
        data = x.as_tensor()

        if self.method == "l2":
            normalized = _l2_normalize(data, dim=axis_idx, epsilon=self.epsilon)
        elif self.method == "zscore":
            normalized = _zscore_normalize(data, dim=axis_idx, epsilon=self.epsilon)
        else:
            raise ValueError(f"Unknown normalization method: {self.method}")

        new_metadata = x.metadata.copy()
        new_metadata.transforms.append(
            TransformRecord(
                name="AxisNormalize",
                params={
                    "axis_name": self.axis_name,
                    "method": self.method,
                    "epsilon": self.epsilon,
                },
                timestamp=time.time(),
            )
        )

        return RadioTensor(
            data=normalized,
            axis_schema=x.axis_schema,
            metadata=new_metadata,
        )


__all__ = ["AxisNormalize"]
