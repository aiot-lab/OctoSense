"""OctoNet source-layout WiFi multi-node representations."""

from __future__ import annotations

import torch

from octosense.core.contracts import AxisContract
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


@registered_operator(
    required_axes=["node", "time", "rx", "subc"],
    description="OctoNet multi-node CSI source representation",
)
class OctonetWiFiMultiNodeInput(BaseTransform):
    """Convert multi-node CSI magnitudes into OctoNet image or sequence layouts."""

    def __init__(self, *, layout: str = "bchw", target_time: int = 420) -> None:
        """Configure OctoNet source-layout conversion and prefix length.

        Args:
            layout (str, optional): ``"bchw"`` for channel/time/subcarrier images or
                ``"blc"`` for time/feature sequences, without an added batch axis.
                Default: ``"bchw"``.
            target_time (int, optional): Positive output frame count. Default: ``420``.
        """
        super().__init__()
        self.layout = layout
        self.target_time = int(target_time)

    @property
    def input_contract(self) -> AxisContract:
        """Require complex data with node, time, RX, and subcarrier axes."""
        return AxisContract(
            required_axes=["node", "time", "rx", "subc"], dtype_constraint="complex"
        )

    @property
    def output_contract(self) -> AxisContract:
        """Defer image-versus-sequence axis selection to the configured layout."""
        return AxisContract()

    def expected_output_schema(self, _: RadioTensor) -> AxisSchema:
        """Return ``(time, feature)`` for BLC or ``(channel, time, subc)`` otherwise."""
        return AxisSchema(
            ("time", "feature") if self.layout == "blc" else ("channel", "time", "subc")
        )

    def forward(self, value: RadioTensor) -> RadioTensor:
        """Take magnitudes, retain the temporal prefix, and tail-pad short recordings.

        Args:
            value (RadioTensor): Complex four-axis node/time/RX/subcarrier data.

        Returns:
            RadioTensor: Contiguous float32 data shaped ``(nodes * rx, target_time, subc)``
                for BCHW or ``(target_time, nodes * rx * subc)`` for BLC. Metadata is copied;
                merged-axis coordinates are removed, and time coordinates are sliced for
                crops or invalidated for padding. Input values are not mutated.

        Raises:
            ValueError: If the layout is neither ``"blc"`` nor ``"bchw"``.
        """
        x = (
            value.as_tensor()
            .permute(*(value.axis_schema.index(a) for a in ("node", "time", "rx", "subc")))
            .abs()
            .float()
        )
        out = torch.zeros(
            (x.shape[0], self.target_time, x.shape[2], x.shape[3]), dtype=x.dtype, device=x.device
        )
        out[:, : min(x.shape[1], self.target_time)] = x[:, : self.target_time]
        axes: tuple[str, ...]
        if self.layout == "blc":
            out = out.permute(1, 0, 2, 3).reshape(self.target_time, -1)
            axes = ("time", "feature")
        elif self.layout == "bchw":
            out = out.permute(0, 2, 1, 3).reshape(-1, self.target_time, out.shape[-1])
            axes = ("channel", "time", "subc")
        else:
            raise ValueError("OctoNet WiFi layout must be 'blc' or 'bchw'")
        metadata = value.metadata.copy()
        consumed = ["node", "rx"] + (["subc"] if self.layout == "blc" else [])
        metadata.drop_coords_for_axes(consumed, "OctoNet WiFi merges source axes")
        if x.shape[1] < self.target_time:
            metadata.drop_coords_for_axes(
                ["time"], "OctoNet WiFi pads time without measured coordinates"
            )
        else:
            metadata.slice_coords({"time": slice(0, self.target_time)})
        return RadioTensor(out.contiguous(), AxisSchema(axes), metadata)
