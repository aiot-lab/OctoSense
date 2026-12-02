"""UWB CIR-specific transforms."""

from __future__ import annotations

import torch

from octosense.core.contracts import AxisContract, MetadataRequirement
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator

# ---------------------------------------------------------------------------
# LeadingEdgeDetection
# ---------------------------------------------------------------------------


@registered_operator(
    required_axes=[],
    required_meta=["bandwidth"],
    description="Detect leading edge (first path) in UWB CIR.",
)
class LeadingEdgeDetection(BaseTransform):
    """Zero CIR taps before the first power-threshold crossing.

    Return the masked complex CIR, not a binary mask. The detected index is a
    threshold estimate and does not establish that the path is line of sight.
    """

    def __init__(self, threshold: float = 0.5, axis: str = "tap") -> None:
        """Configure leading-edge thresholding along the CIR tap axis.

        Args:
            threshold (float, optional): Fraction of peak power used with an inclusive
                comparison. Default: ``0.5``.
            axis (str, optional): CIR tap axis. Default: ``"tap"``.
        """
        super().__init__()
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
        """Retain the selected CIR tap axis."""
        return AxisContract(output_axes=[self.axis])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Suppress taps before the first inclusive peak-power threshold crossing.

        Args:
            x (RadioTensor): Complex CIR containing the configured tap axis.

        Returns:
            RadioTensor: Same-shaped masked CIR. With history tracking enabled, copied
                metadata receives leading-edge indices with the tap dimension removed.
                Otherwise metadata is shared. An all-zero CIR crosses at the first tap;
                if no tap crosses, all output taps are zero. Input values are not mutated.
        """

        dim = x.axis_schema.index(self.axis)
        data = x.as_tensor()

        # Compute power profile
        power = torch.abs(data) ** 2

        # Find peak power along tap axis
        peak_power, _ = torch.max(power, dim=dim, keepdim=True)

        # Threshold: first tap exceeding threshold * peak_power
        threshold_mask = power >= self.threshold * peak_power

        # Find leading edge index (first True along tap axis)
        # Use cumsum trick: first nonzero after cumsum == 1 marks the leading edge
        cumsum = torch.cumsum(threshold_mask.int(), dim=dim)
        leading_edge_mask = cumsum >= 1

        # Store leading edge indices in metadata
        track_meta = is_tracking_meta()
        meta = x.metadata.copy() if track_meta else x.metadata
        if track_meta:
            # Extract per-(time, ant) leading edge tap index
            # argmax on threshold_mask along tap dim gives first True index
            le_indices = torch.argmax(threshold_mask.int(), dim=dim)
            meta.extra["leading_edge_indices"] = le_indices.cpu().numpy()
            meta.add_transform(
                "LeadingEdgeDetection",
                {"threshold": self.threshold, "axis": self.axis},
            )

        # Output: original CIR masked to start from leading edge
        out = data * leading_edge_mask.to(data.dtype)

        return RadioTensor(out, x.axis_schema, meta)


@registered_operator(
    required_axes=[],
    required_meta=[],
    description="Normalize UWB CIR power (max-peak normalization).",
)
class CIRNormalize(BaseTransform):
    """Normalize UWB CIR by peak power.

    Divides the CIR by its peak magnitude along the tap axis so that
    the maximum amplitude is 1.0. This is useful for comparing CIR
    shapes across different measurements.

    Args:
        axis: CIR tap axis name (default ``"tap"``).
        eps: Small constant to avoid division by zero (default 1e-12).
    """

    def __init__(self, axis: str = "tap", eps: float = 1e-12) -> None:
        """Configure peak-magnitude normalization of CIR taps.

        Args:
            axis (str, optional): Reduction axis. Default: ``"tap"``.
            eps (float, optional): Minimum peak-magnitude denominator. Default: ``1e-12``.
        """
        super().__init__()
        self.axis = axis
        self.eps = eps

    @property
    def input_contract(self) -> AxisContract:
        """Require complex data on the selected tap axis."""
        return AxisContract(
            required_axes=[self.axis],
            dtype_constraint="complex",
        )

    @property
    def output_contract(self) -> AxisContract:
        """Retain the selected tap axis."""
        return AxisContract(output_axes=[self.axis])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Divide each CIR by its peak magnitude, clamped below by epsilon.

        Args:
            x (RadioTensor): Complex CIR signal.

        Returns:
            RadioTensor: Same-shaped complex data with relative phase retained.
                Metadata is copied when tracking history, otherwise shared.
        """

        dim = x.axis_schema.index(self.axis)
        data = x.as_tensor()

        # Peak magnitude along tap axis
        peak_mag, _ = torch.max(torch.abs(data), dim=dim, keepdim=True)
        peak_mag = torch.clamp(peak_mag, min=self.eps)

        # Normalize
        out = data / peak_mag

        # Metadata update
        track_meta = is_tracking_meta()
        meta = x.metadata.copy() if track_meta else x.metadata
        if track_meta:
            meta.add_transform(
                "CIRNormalize",
                {"axis": self.axis, "eps": self.eps},
            )

        return RadioTensor(out, x.axis_schema, meta)


__all__ = ["CIRNormalize", "LeadingEdgeDetection"]
