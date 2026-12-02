"""RadioTensor reshaping utilities for model input."""

import time

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


@registered_operator(
    required_axes=[],
    description="Reshape RadioTensor to image layout (C,H,W).",
)
class ToImage(BaseTransform):
    """Merge selected axes into an image channel dimension.

    Output axes are ``(*remaining_axes, channel, height_axis, width_axis)``.
    A batch dimension is retained only when present in the remaining axes.
    """

    def __init__(
        self,
        channel_axes: tuple[str, ...] | None = None,
        height_axis: str = "freq",
        width_axis: str = "frame",
        stack_other: bool = True,
    ) -> None:
        """Configure channel grouping and spatial axis order.

        Args:
            channel_axes (tuple[str, ...], optional): Axes merged in this exact order.
            height_axis (str, optional): Image height axis. Default: ``"freq"``.
            width_axis (str, optional): Image width axis. Default: ``"frame"``.
            stack_other (bool, optional): Append unselected non-spatial axes, excluding
                ``batch``, to the channel group in source order. Default: ``True``.
        """
        super().__init__()
        self.channel_axes = channel_axes
        self.height_axis = height_axis
        self.width_axis = width_axis
        self.stack_other = bool(stack_other)

    def _resolve_channel_axes(self, x: RadioTensor) -> tuple[str, ...]:
        resolved = tuple(self.channel_axes or ())
        if self.stack_other:
            excluded = {self.height_axis, self.width_axis, "batch", *resolved}
            resolved = resolved + tuple(
                axis_name for axis_name in x.axis_schema.axes if axis_name not in excluded
            )
        if not resolved:
            raise ValueError(
                "ToImage could not resolve channel axes. Specify "
                "channel_axes=... or set stack_other=True "
                "with non-spatial axes available."
            )
        return resolved

    @property
    def input_contract(self) -> AxisContract:
        """Require the spatial axes and any explicitly selected channel axes."""
        required = [self.height_axis, self.width_axis]
        if self.channel_axes is not None:
            required = list(self.channel_axes) + required
        return AxisContract(required_axes=required)

    @property
    def output_contract(self) -> AxisContract:
        """Leave dynamic image-layout inference to ``expected_output_schema``."""
        return AxisContract()

    def expected_output_schema(self, input_rt: RadioTensor) -> AxisSchema:
        """Return remaining axes followed by ``channel`` and the two configured spatial axes."""
        axes = list(input_rt.axis_schema.axes)
        height_idx = input_rt.get_axis_index(self.height_axis)
        width_idx = input_rt.get_axis_index(self.width_axis)
        channel_axes = self._resolve_channel_axes(input_rt)
        channel_indices = [input_rt.get_axis_index(ax) for ax in channel_axes]
        remaining = [
            i for i in range(len(axes)) if i not in channel_indices + [height_idx, width_idx]
        ]
        new_axes = [axes[i] for i in remaining] + ["channel", self.height_axis, self.width_axis]
        axis_metadata = {
            k: v for k, v in input_rt.axis_schema.axis_metadata.items() if k in new_axes
        }
        axis_metadata.setdefault("channel", AxisMetadata("channel", None, "Merged channel axis"))
        return AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Permute and flatten selected channels into a contiguous image layout.

        Args:
            x (RadioTensor): Signal containing distinct channel and spatial axes.

        Returns:
            RadioTensor: Data shaped ``(*remaining_sizes, product(channel_sizes), H, W)``.
                Storage may be shared when already compatible. Metadata is copied;
                a single channel-axis rename updates coordinate dimensions, while merged
                channel coordinates are invalidated.

        Raises:
            ValueError: If channel axes cannot be resolved or a selected axis is absent.
        """
        axes = list(x.axis_schema.axes)
        height_idx = x.get_axis_index(self.height_axis)
        width_idx = x.get_axis_index(self.width_axis)
        channel_axes = self._resolve_channel_axes(x)
        channel_indices = [x.get_axis_index(ax) for ax in channel_axes]

        # Determine remaining axes (e.g., batch)
        remaining = [
            i for i in range(len(axes)) if i not in channel_indices + [height_idx, width_idx]
        ]

        # Permute to (remaining..., channel_axes..., height, width)
        perm = remaining + channel_indices + [height_idx, width_idx]
        data = x.as_tensor().permute(perm)

        # Merge channel axes into a single channel dim
        channel_size = 1
        for idx in channel_indices:
            channel_size *= x.shape[idx]

        if remaining:
            leading_shape = [x.shape[i] for i in remaining]
            data = data.reshape(
                *leading_shape,
                channel_size,
                x.shape[height_idx],
                x.shape[width_idx],
            )
        else:
            data = data.reshape(channel_size, x.shape[height_idx], x.shape[width_idx])
        data = data.contiguous()

        # Build new schema
        new_axes = []
        if remaining:
            new_axes.extend([axes[i] for i in remaining])
        new_axes.extend(["channel", self.height_axis, self.width_axis])
        axis_metadata = {k: v for k, v in x.axis_schema.axis_metadata.items() if k in new_axes}
        axis_metadata.setdefault(
            "channel",
            AxisMetadata("channel", None, "Merged channel axis"),
        )
        new_schema = AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

        new_metadata = x.metadata.copy()
        if len(channel_axes) == 1:
            new_metadata.rename_coord_dims({channel_axes[0]: "channel"})
        else:
            new_metadata.drop_coords_for_axes(channel_axes, reason="ToImage: merged channels")
        if is_tracking_meta():
            new_metadata.transforms.append(
                TransformRecord(
                    name="ToImage",
                    params={
                        "channel_axes": channel_axes,
                        "height_axis": self.height_axis,
                        "width_axis": self.width_axis,
                        "stack_other": self.stack_other,
                    },
                    timestamp=time.time(),
                )
            )

        return RadioTensor(data=data, axis_schema=new_schema, metadata=new_metadata)
