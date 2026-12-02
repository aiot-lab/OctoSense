"""FallDar's source-defined Intel 5300 CSI sequence preparation."""

from __future__ import annotations

import torch

from octosense.core.contracts import AxisContract
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


@registered_operator(
    required_axes=["time", "subc", "tx", "rx"],
    description=(
        "Prepare FallDar Intel 5300 CSI as a finite, magnitude, time-feature "
        "sequence with center crop/tail padding and population z-score."
    ),
)
class FallDarCSIInput(BaseTransform):
    """Produce FallDar's declared ``(time, feature)`` CNN input.

    This is intentionally a task-specific operator: interpolation and generic
    normalization would change the FallDar protocol's center-crop, tail-pad,
    and post-padding population-statistics order.
    """

    def __init__(self, *, target_length: int = 256) -> None:
        """Configure the FallDar center-crop and tail-pad sequence length.

        Args:
            target_length (int, optional): Positive output frame count. Default: ``256``.

        Raises:
            ValueError: If length is nonpositive or boolean.
        """
        super().__init__()
        if isinstance(target_length, bool) or int(target_length) <= 0:
            raise ValueError("FallDar target_length must be a positive integer")
        self.target_length = int(target_length)

    @property
    def input_contract(self) -> AxisContract:
        """Require complex time/subcarrier/TX/RX CSI."""
        return AxisContract(
            required_axes=["time", "subc", "tx", "rx"],
            dtype_constraint="complex",
        )

    @property
    def output_contract(self) -> AxisContract:
        """Defer the time-feature output layout to the output schema."""
        return AxisContract()

    def expected_output_schema(self, _: RadioTensor) -> AxisSchema:
        """Return the positional ``(time, feature)`` model-entry schema."""
        return AxisSchema(("time", "feature"))

    def forward(self, value: RadioTensor) -> RadioTensor:
        """Clean CSI, take magnitudes, crop/pad, then apply population z-score.

        Args:
            value (RadioTensor): Four-axis complex CSI in any named storage order.

        Returns:
            RadioTensor: Contiguous float32 ``(target_length, subc * tx * rx)``.
                Nonfinite complex values become zero before magnitude. Long sequences
                are center-cropped, short sequences tail-padded, then the entire result
                is normalized using population standard deviation. Constant inputs are
                only mean-centered. Metadata is copied and source coordinates invalidated.
        """
        axis_order = tuple(
            value.axis_schema.index(axis_name) for axis_name in ("time", "subc", "tx", "rx")
        )
        raw = value.as_tensor().permute(axis_order)
        # Clean complex components before magnitude, so NaN/Inf never changes
        # the crop/pad or sample statistics that both implementations share.
        finite_raw = torch.where(torch.isfinite(raw), raw, torch.zeros_like(raw))
        sequence = finite_raw.abs().reshape(finite_raw.shape[0], -1).to(torch.float32)
        time_steps = int(sequence.shape[0])
        if time_steps > self.target_length:
            start = (time_steps - self.target_length) // 2
            sequence = sequence[start : start + self.target_length]
        elif time_steps < self.target_length:
            padded = torch.zeros(
                (self.target_length, sequence.shape[1]),
                dtype=sequence.dtype,
                device=sequence.device,
            )
            padded[:time_steps] = sequence
            sequence = padded
        mean = sequence.mean()
        std = sequence.std(unbiased=False)
        if float(std.detach().cpu()) > 0.0:
            sequence = (sequence - mean) / std
        else:
            sequence = sequence - mean
        metadata = value.metadata.copy()
        metadata.drop_coords_for_axes(
            value.axis_schema.axes, "falldar protocol redefines source coordinate axes"
        )
        return RadioTensor(
            sequence.contiguous(),
            AxisSchema(
                ("time", "feature"),
                axis_metadata={
                    "time": AxisMetadata(
                        "time",
                        description="FallDar center-cropped or tail-padded packet index",
                    ),
                    "feature": AxisMetadata(
                        "feature",
                        description="Flattened subcarrier, tx, rx magnitude feature",
                    ),
                },
            ),
            metadata,
        )


__all__ = ["FallDarCSIInput"]
