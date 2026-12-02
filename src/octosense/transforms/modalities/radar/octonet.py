"""OctoNet source-layout mmWave point-cloud representation."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence

import numpy as np
import torch

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


@registered_operator(
    required_axes=["node", "time", "point", "feature"],
    description="OctoNet multi-node mmWave xyz-velocity representation",
)
class OctonetMMWavePointCloudInput(BaseTransform):
    """Prepare OctoNet multi-node xyz/velocity point clouds for model input."""

    def __init__(self, *, target_time: int = 54, target_points: int = 150) -> None:
        """Configure prefix lengths for time and point dimensions.

        Args:
            target_time (int, optional): Output frame count. Default: ``54``.
            target_points (int, optional): Output points per frame. Default: ``150``.
                Supply positive lengths; constructor conversion does not validate them.
        """
        super().__init__()
        self.target_time = int(target_time)
        self.target_points = int(target_points)

    @property
    def input_contract(self) -> AxisContract:
        """Require node, time, point, and feature axes."""
        return AxisContract(required_axes=["node", "time", "point", "feature"])

    @property
    def output_contract(self) -> AxisContract:
        """Defer the channel/time/point layout to the output schema."""
        return AxisContract()

    def expected_output_schema(self, _: RadioTensor) -> AxisSchema:
        """Return ``(channel, time, point)`` independently of input values."""
        return AxisSchema(("channel", "time", "point"))

    def forward(self, value: RadioTensor) -> RadioTensor:
        """Clean, prefix-crop, and zero-pad four-feature multi-node point clouds.

        Args:
            value (RadioTensor): Data with node, time, point, feature axes and four
                features in xyz/velocity order. Other axes are not supported.

        Returns:
            RadioTensor: Contiguous float32 ``(4 * nodes, target_time, target_points)``
                in node-major feature order. Nonfinite values and magnitudes at least
                ``1e10`` become zero; features are clamped to [-5,5], [0,3], [-5,5],
                and [-2,2]. Source storage is not mutated. Copied metadata slices cropped
                coordinates and invalidates coordinates for padded or merged dimensions.
        """
        x = (
            value.as_tensor()
            .permute(*(value.axis_schema.index(a) for a in ("node", "time", "point", "feature")))
            .float()
        )
        metadata = value.metadata.copy()
        metadata.drop_coords_for_axes(["node", "feature"], "OctoNet mmWave merges source axes")
        for axis, size, target in (
            ("time", x.shape[1], self.target_time),
            ("point", x.shape[2], self.target_points),
        ):
            if size < target:
                metadata.drop_coords_for_axes(
                    [axis], f"OctoNet mmWave pads {axis} without measured coordinates"
                )
            else:
                metadata.slice_coords({axis: slice(0, target)})
        # Pointwise cleaning cannot affect discarded time/point coordinates.
        # Trim before allocating intermediates, while keeping source padding
        # and node-major channel order identical.
        x = x[:, : self.target_time, : self.target_points]
        if x.device.type == "cpu" and not x.requires_grad:
            # Dataset transforms run on CPU. NumPy avoids dispatching several
            # threaded Torch kernels per sample (which competes with concurrent
            # loaders) and matches the source converter's float32 arithmetic.
            # Work on a copy: input RadioTensor storage must remain untouched.
            raw = np.nan_to_num(x.detach().numpy(), nan=0.0, posinf=0.0, neginf=0.0)
            raw *= np.abs(raw) < 1e10
            for feature, (low, high) in enumerate(
                ((-5.0, 5.0), (0.0, 3.0), (-5.0, 5.0), (-2.0, 2.0))
            ):
                np.clip(raw[..., feature], low, high, out=raw[..., feature])
            padded = np.zeros((raw.shape[0], self.target_time, self.target_points, 4), np.float32)
            padded[:, : raw.shape[1], : raw.shape[2]] = raw
            out = torch.from_numpy(
                padded.transpose(0, 3, 1, 2)
                .reshape(-1, self.target_time, self.target_points)
                .copy()
            )
            return RadioTensor(out, AxisSchema(("channel", "time", "point")), metadata)
        # Source custom_collate first replaces all nonfinite point values by
        # zero; DataConverter subsequently masks finite extremes and clamps.
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = x * (torch.abs(x) < 1e10)
        limits = torch.tensor([5.0, 3.0, 5.0, 2.0], device=x.device).view(1, 1, 1, 4)
        lower = torch.tensor([-5.0, 0.0, -5.0, -2.0], device=x.device).view(1, 1, 1, 4)
        x = torch.maximum(torch.minimum(x, limits), lower)
        out = torch.zeros(
            (x.shape[0], self.target_time, self.target_points, 4), dtype=x.dtype, device=x.device
        )
        out[:, : min(x.shape[1], self.target_time), : min(x.shape[2], self.target_points)] = x[
            :, : self.target_time, : self.target_points
        ]
        out = out.permute(0, 3, 1, 2).reshape(-1, self.target_time, self.target_points)
        return RadioTensor(out.contiguous(), AxisSchema(("channel", "time", "point")), metadata)


@registered_operator(
    required_axes=["feature"],
    description=(
        "Sanitize non-finite/extreme point-cloud values and clamp feature coordinate ranges."
    ),
)
class PointCloudClamp(BaseTransform):
    """Replace non-finite or extreme values with zero and clamp per-feature bounds."""

    def __init__(
        self,
        *,
        bounds: Sequence[tuple[float, float]],
        feature_axis: str = "feature",
        max_abs: float = 1e10,
    ) -> None:
        super().__init__()
        if not str(feature_axis).strip():
            raise ValueError("PointCloudClamp feature_axis must be non-empty")
        resolved_bounds = tuple((float(low), float(high)) for low, high in bounds)
        if not resolved_bounds:
            raise ValueError("PointCloudClamp bounds must be non-empty")
        for low, high in resolved_bounds:
            if not (math.isfinite(low) and math.isfinite(high)):
                raise ValueError(f"PointCloudClamp bounds must be finite, got ({low}, {high})")
            if low > high:
                raise ValueError(f"PointCloudClamp bound low > high: ({low}, {high})")
        resolved_max_abs = float(max_abs)
        if not math.isfinite(resolved_max_abs) or resolved_max_abs <= 0.0:
            raise ValueError(f"PointCloudClamp max_abs must be finite and > 0, got {max_abs}")
        self.feature_axis = str(feature_axis)
        self.bounds = resolved_bounds
        self.max_abs = resolved_max_abs

    @property
    def input_contract(self) -> AxisContract:
        return AxisContract(required_axes=[self.feature_axis])

    @property
    def output_contract(self) -> AxisContract:
        return AxisContract(required_axes=[self.feature_axis])

    def forward(self, value: RadioTensor) -> RadioTensor:
        axis_name = value.axis_schema.resolve_axis_name(self.feature_axis)
        feat_idx = value.get_axis_index(axis_name)
        tensor = value.as_tensor().float()
        if int(tensor.shape[feat_idx]) != len(self.bounds):
            raise ValueError(
                f"PointCloudClamp expects {len(self.bounds)} features along '{axis_name}', "
                f"got {tensor.shape[feat_idx]}"
            )
        if tensor.device.type == "cpu" and not tensor.requires_grad:
            moved = np.moveaxis(tensor.detach().numpy(), feat_idx, -1)
            cleaned = np.nan_to_num(moved, nan=0.0, posinf=0.0, neginf=0.0)
            cleaned *= np.abs(cleaned) < self.max_abs
            for idx, (low, high) in enumerate(self.bounds):
                np.clip(cleaned[..., idx], low, high, out=cleaned[..., idx])
            out = torch.from_numpy(np.ascontiguousarray(np.moveaxis(cleaned, -1, feat_idx))).float()
        else:
            moved_tensor = tensor.movedim(feat_idx, -1)
            cleaned_t = torch.nan_to_num(moved_tensor, nan=0.0, posinf=0.0, neginf=0.0)
            cleaned_t = cleaned_t * (torch.abs(cleaned_t) < self.max_abs)
            lower = torch.tensor(
                [low for low, _ in self.bounds], dtype=cleaned_t.dtype, device=cleaned_t.device
            )
            upper = torch.tensor(
                [high for _, high in self.bounds], dtype=cleaned_t.dtype, device=cleaned_t.device
            )
            cleaned_t = torch.maximum(torch.minimum(cleaned_t, upper), lower)
            out = cleaned_t.movedim(-1, feat_idx).contiguous()

        metadata = value.metadata.copy()
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="PointCloudClamp",
                    params={
                        "feature_axis": self.feature_axis,
                        "bounds": [list(pair) for pair in self.bounds],
                        "max_abs": self.max_abs,
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(out, value.axis_schema, metadata)


__all__ = ["OctonetMMWavePointCloudInput", "PointCloudClamp"]
