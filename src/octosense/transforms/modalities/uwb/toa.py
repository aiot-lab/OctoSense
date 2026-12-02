"""UWB time-of-arrival estimation transforms."""

from __future__ import annotations

import math

import torch

from octosense.core.contracts import AxisContract, MetadataRequirement
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator

_SPEED_OF_LIGHT_M_PER_S = 299_792_458.0


@registered_operator(
    required_axes=[],
    required_meta=["bandwidth"],
    description="Estimate Time-of-Arrival from UWB CIR leading edge.",
)
class ToAEstimation(BaseTransform):
    """Estimate UWB time-of-arrival from a CIR tap axis."""

    def __init__(self, threshold: float = 0.5, axis: str = "tap") -> None:
        """Configure power-threshold time-of-arrival annotation.

        Args:
            threshold (float, optional): Inclusive fraction of peak power. Default: ``0.5``.
            axis (str, optional): CIR tap axis. Default: ``"tap"``.
        """
        super().__init__()
        if not math.isfinite(threshold) or threshold <= 0:
            raise ValueError("ToAEstimation requires a finite positive power threshold")
        self.threshold = threshold
        self.axis = axis

    @property
    def input_contract(self) -> AxisContract:
        """Require complex taps and bandwidth metadata in Hz."""
        return AxisContract(
            required_axes=[self.axis],
            dtype_constraint="complex",
            required_metadata=[
                MetadataRequirement("bandwidth", "physical", required=True),
            ],
        )

    @property
    def output_contract(self) -> AxisContract:
        """Retain the selected tap axis without reducing the data tensor."""
        return AxisContract(output_axes=[self.axis])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Estimate threshold arrival times and annotate the unchanged CIR.

        Args:
            x (RadioTensor): Complex CIR with nonzero bandwidth in Hz.

        Returns:
            RadioTensor: Original tensor storage and schema. When history tracking is
                enabled, history records the operation. Copied metadata always includes
                ``toa`` in seconds, ``range_estimate`` in meters using ``c * toa / 2``,
                and ``tap_resolution = 1 / bandwidth`` in seconds. Estimates omit the tap
                dimension.

        Raises:
            ValueError: The bandwidth or CIR power is invalid, or a trace has no
                signal or no threshold crossing.
        """

        dim = x.axis_schema.index(self.axis)
        data = x.as_tensor()
        if data.numel() == 0:
            raise ValueError("ToAEstimation requires a nonempty CIR")
        power = torch.abs(data) ** 2
        if not torch.isfinite(power).all():
            raise ValueError("ToAEstimation requires finite CIR power")
        peak_power, _ = torch.max(power, dim=dim, keepdim=True)
        if not (peak_power > 0).all():
            raise ValueError("ToAEstimation found a CIR trace with no signal")
        threshold_mask = (power > 0) & (power >= self.threshold * peak_power)
        if not threshold_mask.any(dim=dim).all():
            raise ValueError("ToAEstimation found a CIR trace with no threshold crossing")
        leading_edge_indices = torch.argmax(threshold_mask.int(), dim=dim)

        bandwidth = x.metadata.bandwidth
        if bandwidth is None or not math.isfinite(bandwidth) or bandwidth <= 0:
            raise ValueError("ToAEstimation requires finite positive bandwidth in Hz")
        tap_resolution = 1.0 / bandwidth
        toa = leading_edge_indices.float() * tap_resolution
        range_estimate = _SPEED_OF_LIGHT_M_PER_S * toa / 2.0

        metadata = x.metadata.copy()
        metadata.extra["toa"] = toa.cpu().numpy()
        metadata.extra["range_estimate"] = range_estimate.cpu().numpy()
        metadata.extra["tap_resolution"] = tap_resolution
        if is_tracking_meta():
            metadata.add_transform(
                "ToAEstimation",
                {"threshold": self.threshold, "axis": self.axis},
            )

        return RadioTensor(data, x.axis_schema, metadata)


__all__ = ["ToAEstimation"]
