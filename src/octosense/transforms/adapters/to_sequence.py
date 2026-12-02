"""Sequence-oriented transforms for recurrent RF models."""

from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Literal

import numpy as np
import torch

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


@registered_operator(
    required_axes=[],
    description="Flatten named RF axes into a feature dimension for sequence models.",
)
class ToSequence(BaseTransform):
    """Convert a RadioTensor into a ``(time, feature)``-style sequence."""

    def __init__(
        self,
        flatten_axes: Sequence[str] | None = None,
        *,
        time_axis: str = "time",
        value: Literal["magnitude", "real", "imag"] = "magnitude",
    ) -> None:
        """Configure feature flattening and scalar projection for a sequence.

        Args:
            flatten_axes (Sequence[str], optional): Nonempty group merged in the supplied
                order. When ``None``, all non-batch axes other than ``time_axis`` are
                flattened in source order.
            time_axis (str, optional): Retained temporal axis. Default: ``"time"``.
            value (str, optional): ``"magnitude"``, ``"real"``, or ``"imag"`` projection.
                Imaginary projection requires complex data. Default: ``"magnitude"``.

        Raises:
            ValueError: If an empty ``flatten_axes`` sequence is explicitly supplied.
        """
        super().__init__()
        if flatten_axes is not None:
            resolved = tuple(str(axis) for axis in flatten_axes)
            if not resolved:
                raise ValueError("flatten_axes must not be empty")
            self.flatten_axes: tuple[str, ...] | None = resolved
        else:
            self.flatten_axes = None
        self.time_axis = time_axis
        self.value = value

    def _resolve_flatten_axes(self, x: RadioTensor) -> tuple[str, ...]:
        if self.flatten_axes is not None:
            return self.flatten_axes
        inferred = tuple(
            axis_name
            for axis_name in x.axis_schema.axes
            if axis_name not in {self.time_axis, "batch"}
        )
        if not inferred:
            raise ValueError(
                "ToSequence could not infer flatten_axes from "
                f"{x.axis_schema.axes} with time_axis={self.time_axis!r}"
            )
        return inferred

    @property
    def input_contract(self) -> AxisContract:
        """Require the configured time axis and any explicitly specified flatten axes."""
        required = [self.time_axis, *(self.flatten_axes or ())]
        return AxisContract(required_axes=required)

    @property
    def output_contract(self) -> AxisContract:
        """Preserve remaining axes and append the temporal and feature axes."""
        return AxisContract()

    def expected_output_schema(self, input_rt: RadioTensor) -> AxisSchema:
        """Infer remaining axes followed by the configured time axis and ``feature``."""
        axis_names = list(input_rt.axis_schema.axes)
        time_idx = input_rt.get_axis_index(self.time_axis)
        flatten_axes = self._resolve_flatten_axes(input_rt)
        flatten_indices = [input_rt.get_axis_index(name) for name in flatten_axes]
        remaining = [
            idx for idx in range(len(axis_names)) if idx not in flatten_indices and idx != time_idx
        ]
        new_axes = [axis_names[idx] for idx in remaining] + [self.time_axis, "feature"]
        axis_metadata = {
            key: value
            for key, value in input_rt.axis_schema.axis_metadata.items()
            if key in new_axes
        }
        axis_metadata["feature"] = AxisMetadata("feature", None, "Flattened RF feature axis")
        return AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Project values to float32 and merge selected feature dimensions.

        Args:
            x (RadioTensor): Signal containing distinct time and flatten axes.

        Returns:
            RadioTensor: Contiguous float32 data shaped ``(*remaining_sizes, T, F)``
                where ``F`` is the product of flatten-axis sizes. Metadata is copied;
                coordinates depending on flattened axes are invalidated.

        Raises:
            ValueError: If the value projection is unsupported.
            RuntimeError: If imaginary projection is requested for real input, or axis
                groups produce an invalid tensor permutation.
        """
        axis_names = list(x.axis_schema.axes)
        time_idx = x.get_axis_index(self.time_axis)
        flatten_axes = self._resolve_flatten_axes(x)
        flatten_indices = [x.get_axis_index(name) for name in flatten_axes]
        remaining = [
            idx for idx in range(len(axis_names)) if idx not in flatten_indices and idx != time_idx
        ]

        perm = remaining + [time_idx] + flatten_indices
        data = x.as_tensor().permute(perm)
        if self.value == "magnitude":
            data = data.abs().float()
        elif self.value == "real":
            data = data.real.float()
        elif self.value == "imag":
            data = data.imag.float()
        else:
            raise ValueError(f"Unsupported value projection: {self.value}")

        feature_size = 1
        for idx in flatten_indices:
            feature_size *= int(x.shape[idx])

        if remaining:
            leading_shape = [int(x.shape[idx]) for idx in remaining]
            data = data.reshape(*leading_shape, int(x.shape[time_idx]), feature_size)
        else:
            data = data.reshape(int(x.shape[time_idx]), feature_size)
        data = data.contiguous()

        new_axes = [axis_names[idx] for idx in remaining] + [self.time_axis, "feature"]
        axis_metadata = {
            key: value for key, value in x.axis_schema.axis_metadata.items() if key in new_axes
        }
        axis_metadata["feature"] = AxisMetadata("feature", None, "Flattened RF feature axis")

        metadata = x.metadata.copy()
        metadata.drop_coords_for_axes(flatten_axes, "ToSequence flattens feature axes")
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="ToSequence",
                    params={
                        "flatten_axes": list(flatten_axes),
                        "time_axis": self.time_axis,
                        "value": self.value,
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(data, AxisSchema(tuple(new_axes), axis_metadata=axis_metadata), metadata)


@registered_operator(
    required_axes=[],
    description="Pool variable-size point clouds into fixed-width sequence features.",
)
class PointStatsSequence(BaseTransform):
    """Aggregate a time/point/feature cloud into fixed-width sequence features.

    Each frame is pooled over valid points with the configured statistics. The
    output feature width equals input feature width times the number of statistics.
    """

    def __init__(
        self,
        *,
        time_axis: str = "time",
        point_axis: str = "point",
        feature_axis: str = "feature",
        stats: tuple[str, ...] = ("mean", "max", "std"),
    ) -> None:
        """Configure per-frame point-cloud statistics.

        Args:
            time_axis (str, optional): Frame axis. Default: ``"time"``.
            point_axis (str, optional): Variable point axis. Default: ``"point"``.
            feature_axis (str, optional): Per-point feature axis. Default: ``"feature"``.
            stats (tuple[str, ...], optional): Nonempty sequence of ``"mean"``, ``"max"``,
                or population ``"std"`` statistics. Default: ``("mean", "max", "std")``.

        Raises:
            ValueError: If the statistics list is empty or contains an unsupported name.
        """
        super().__init__()
        if not stats:
            raise ValueError("stats must not be empty")
        invalid = set(stats) - {"mean", "max", "std"}
        if invalid:
            raise ValueError(f"Unsupported point-pooling stats: {sorted(invalid)}")
        self.time_axis = time_axis
        self.point_axis = point_axis
        self.feature_axis = feature_axis
        self.stats = stats

    @property
    def input_contract(self) -> AxisContract:
        """Require the configured time, point, and feature axes."""
        return AxisContract(required_axes=[self.time_axis, self.point_axis, self.feature_axis])

    @property
    def output_contract(self) -> AxisContract:
        """Remove points and retain a new concatenated feature axis."""
        return AxisContract()

    def expected_output_schema(self, input_rt: RadioTensor) -> AxisSchema:
        """Infer remaining axes followed by time and the pooled ``feature`` axis."""
        axis_names = list(input_rt.axis_schema.axes)
        remaining = [
            idx
            for idx in range(len(axis_names))
            if axis_names[idx] not in {self.time_axis, self.point_axis, self.feature_axis}
        ]
        new_axes = [axis_names[idx] for idx in remaining] + [self.time_axis, "feature"]
        axis_metadata = {
            key: value
            for key, value in input_rt.axis_schema.axis_metadata.items()
            if key in new_axes
        }
        axis_metadata["feature"] = AxisMetadata("feature", None, "Pooled point-cloud feature axis")
        return AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Pool valid points per frame and concatenate statistics in configured order.

        Args:
            x (RadioTensor): Point cloud with optional ``metadata.extra["point_counts"]``
                of length T. Counts are clamped to the available point dimension;
                without counts, every point is used.

        Returns:
            RadioTensor: Contiguous float32 real data shaped
                ``(*remaining_sizes, T, F * len(stats))``. Complex imaginary parts
                are discarded. Empty point
                frames produce zeros. Metadata is copied and dependent point/feature
                coordinates replaced with a feature index coordinate.

        Raises:
            ValueError: If point-count length differs from the time-axis length.
        """

        axis_names = list(x.axis_schema.axes)
        time_idx = x.get_axis_index(self.time_axis)
        point_idx = x.get_axis_index(self.point_axis)
        feature_idx = x.get_axis_index(self.feature_axis)
        remaining = [
            idx for idx in range(len(axis_names)) if idx not in {time_idx, point_idx, feature_idx}
        ]

        perm = remaining + [time_idx, point_idx, feature_idx]
        data = x.as_tensor().permute(perm)
        if torch.is_complex(data):
            data = data.real
        data = data.float().contiguous()

        leading_shape = data.shape[:-3]
        time_steps = int(data.shape[-3])
        point_dim = int(data.shape[-2])
        feature_dim = int(data.shape[-1])
        if data.numel() == 0:
            pooled_feature_dim = feature_dim * len(self.stats)
            pooled_shape = (*leading_shape, time_steps, pooled_feature_dim)
            if not leading_shape:
                pooled_shape = (time_steps, pooled_feature_dim)
            pooled = torch.zeros(pooled_shape, dtype=data.dtype, device=data.device)
            new_axes = [axis_names[idx] for idx in remaining] + [self.time_axis, "feature"]
            axis_metadata = {
                key: value for key, value in x.axis_schema.axis_metadata.items() if key in new_axes
            }
            axis_metadata["feature"] = AxisMetadata(
                "feature",
                None,
                "Pooled point-cloud feature axis",
            )
            metadata = x.metadata.copy()
            metadata.drop_coords_for_axes(
                (self.point_axis, self.feature_axis),
                "PointStatsSequence pools and concatenates statistics",
            )
            metadata.set_coord("feature", np.arange(pooled_feature_dim), unit="index")
            if is_tracking_meta():
                metadata.transforms.append(
                    TransformRecord(
                        name="PointStatsSequence",
                        params={
                            "time_axis": self.time_axis,
                            "point_axis": self.point_axis,
                            "feature_axis": self.feature_axis,
                            "stats": list(self.stats),
                        },
                        timestamp=time.time(),
                    )
                )
            return RadioTensor(
                pooled,
                AxisSchema(tuple(new_axes), axis_metadata=axis_metadata),
                metadata,
            )

        flat = data.reshape(-1, time_steps, point_dim, feature_dim)
        raw_point_counts = x.metadata.extra.get("point_counts")
        if raw_point_counts is None:
            counts = torch.full((time_steps,), point_dim, dtype=torch.long, device=flat.device)
        else:
            counts = torch.as_tensor(
                raw_point_counts,
                dtype=torch.long,
                device=flat.device,
            ).reshape(-1)
            if counts.numel() != time_steps:
                raise ValueError(
                    "point_counts length must match the time axis length: "
                    f"{counts.numel()} != {time_steps}"
                )
            counts = counts.clamp(min=0, max=point_dim)

        # Reduce each valid frame with the same shape as an unpadded frame.
        # Including masked padding changes float32 reduction order; computing
        # variance from second moments also loses small motions at large offsets.
        point_counts = counts.tolist()
        pooled_batches: list[torch.Tensor] = []
        for sequence in flat:
            pooled_frames: list[torch.Tensor] = []
            for frame, count in zip(sequence, point_counts, strict=True):
                if count == 0:
                    pooled_frames.append(frame.new_zeros(feature_dim * len(self.stats)))
                    continue
                points = frame[:count].contiguous()
                parts: list[torch.Tensor] = []
                for stat in self.stats:
                    if stat == "mean":
                        parts.append(points.mean(dim=0))
                    elif stat == "max":
                        parts.append(points.amax(dim=0))
                    elif stat == "std":
                        parts.append(points.std(dim=0, correction=0))
                pooled_frames.append(torch.cat(parts, dim=-1))
            pooled_batches.append(torch.stack(pooled_frames))
        pooled = torch.stack(pooled_batches)

        if leading_shape:
            pooled = pooled.reshape(*leading_shape, time_steps, pooled.shape[-1])
        else:
            pooled = pooled.reshape(time_steps, pooled.shape[-1])

        new_axes = [axis_names[idx] for idx in remaining] + [self.time_axis, "feature"]
        axis_metadata = {
            key: value for key, value in x.axis_schema.axis_metadata.items() if key in new_axes
        }
        axis_metadata["feature"] = AxisMetadata("feature", None, "Pooled point-cloud feature axis")

        metadata = x.metadata.copy()
        metadata.drop_coords_for_axes(
            (self.point_axis, self.feature_axis),
            "PointStatsSequence pools and concatenates statistics",
        )
        metadata.set_coord("feature", np.arange(int(pooled.shape[-1])), unit="index")
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="PointStatsSequence",
                    params={
                        "time_axis": self.time_axis,
                        "point_axis": self.point_axis,
                        "feature_axis": self.feature_axis,
                        "stats": list(self.stats),
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(
            pooled,
            AxisSchema(tuple(new_axes), axis_metadata=axis_metadata),
            metadata,
        )


__all__ = ["PointStatsSequence", "ToSequence"]
