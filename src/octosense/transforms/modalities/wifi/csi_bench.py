"""Source-position CSI-Bench HumanIdentification input transform."""

from __future__ import annotations

import torch

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


@registered_operator(
    required_axes=[],
    description=(
        "Apply CSI-Bench supervised positional permutation, sample z-score, and top-left pad."
    ),
)
class CSIBenchSupervisedInput(BaseTransform):
    """Mirror the cached supervised loader without generic resize or normalization."""

    @property
    def input_contract(self) -> AxisContract:
        """Accept source positional layouts without named-axis constraints."""
        return AxisContract()

    @property
    def output_contract(self) -> AxisContract:
        """Declare real ``(channel, height, width)`` output."""
        return AxisContract(output_axes=["channel", "height", "width"], dtype_constraint="real")

    def expected_output_schema(self, _: RadioTensor) -> AxisSchema:
        """Declare model positions, without claiming physical image coordinates."""
        return AxisSchema(
            ("channel", "height", "width"),
            axis_metadata={
                "channel": AxisMetadata("channel", description="CSI-Bench source loader channel"),
                "height": AxisMetadata(
                    "height",
                    description="Source loader row position, formerly time; not physical height",
                ),
                "width": AxisMetadata(
                    "width",
                    description=(
                        "Source loader column position, formerly feature; not physical width"
                    ),
                ),
            },
        )

    def forward(self, value: RadioTensor) -> RadioTensor:
        """Apply the CSI-Bench supervised positional permutation and crop/pad protocol.

        Args:
            value (RadioTensor): Rank-two or rank-three source array. Rank three uses
                positional permutation ``(2, 1, 0)``; rank two gains a channel axis.

        Returns:
            RadioTensor: Contiguous float32 ``(1, 500, 232)``. Each channel is z-scored
                with sample standard deviation clamped at ``1e-8`` before top-left
                crop/padding. Metadata is copied, source coordinates invalidated, and
                legacy subcarrier indices cleared. Spatial names denote model positions.

        Raises:
            ValueError: If source rank is unsupported or the result has multiple channels.
        """
        tensor = value.as_tensor().float()
        if tensor.ndim == 3:
            tensor = tensor.permute(2, 1, 0)
        elif tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        else:
            raise ValueError(
                f"CSI-Bench input must be rank two or three, got {tuple(tensor.shape)}"
            )
        std = tensor.std(dim=(1, 2), keepdim=True).clamp_min(1e-8)
        tensor = (tensor - tensor.mean(dim=(1, 2), keepdim=True)) / std
        output = torch.zeros((tensor.shape[0], 500, 232), dtype=tensor.dtype, device=tensor.device)
        output[:, : min(500, tensor.shape[1]), : min(232, tensor.shape[2])] = tensor[:, :500, :232]
        if output.shape[0] != 1:
            raise ValueError(
                f"CSI-Bench HumanIdentification requires one channel, got {output.shape[0]}"
            )
        metadata = value.metadata.copy()
        metadata.drop_coords_for_axes(
            value.axis_schema.axes, "csi_bench protocol redefines source coordinate axes"
        )
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="CSIBenchSupervisedInput",
                    params={"target_shape": [1, 500, 232], "padding": "top_left"},
                    consumed_axes=list(value.axis_schema.axes),
                    produced_axes=["channel", "height", "width"],
                    derivation=(
                        "Source loader positional permutation (2,1,0) for rank three, "
                        "or channel insertion for rank two; per-channel sample z-score; "
                        "top-left crop/pad. Model height/width denote row/column positions, "
                        "not physical spatial coordinates."
                    ),
                )
            )
        return RadioTensor(output.contiguous(), self.expected_output_schema(value), metadata)


__all__ = ["CSIBenchSupervisedInput"]
