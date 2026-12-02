"""Semantic axis resize operators."""

from __future__ import annotations

import time
from collections.abc import Mapping

import numpy as np
import torch
import torch.nn.functional as F

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.core.errors import MetadataError
from octosense.io.semantics.metadata import CoordinateAxis, SamplingState
from octosense.io.semantics.sampling import (
    capture_sampling,
    derive_sampling,
    uniform_coordinate_sample_rate,
)
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator

_INTERPOLATE_MODES_BY_RANK = {
    1: {"nearest", "linear"},
    2: {"nearest", "bilinear", "bicubic"},
    3: {"nearest", "trilinear"},
}


@registered_operator(
    required_axes=[],
    description="Resize one or more named semantic axes with torch-native interpolation.",
)
class AxisResize(BaseTransform):
    """Resize named axes while preserving axis order and metadata.

    ``AxisResize`` is intentionally semantic-axis driven: callers specify target
    sizes by axis name, and the operator rearranges only for interpolation.
    """

    def __init__(
        self,
        *,
        target_sizes: Mapping[str, int],
        mode: str | None = None,
        align_corners: bool = False,
    ) -> None:
        """Configure interpolation of up to three named axes.

        Args:
            target_sizes (Mapping[str, int]): Axis names or semantic IDs mapped to
                positive output sizes, in interpolation-axis order.
            mode (str, optional): Interpolation mode. Defaults to linear, bilinear, or
                trilinear for one, two, or three axes. Nearest supports all three ranks;
                bicubic supports two axes only.
            align_corners (bool, optional): Endpoint alignment for non-nearest modes.
                Default: ``False``.

        Raises:
            ValueError: If the mapping is empty, a size is below one, more than three
                axes are specified, or the mode is incompatible with the rank.
        """
        super().__init__()
        normalized = {str(axis): int(size) for axis, size in dict(target_sizes).items()}
        if not normalized:
            raise ValueError("AxisResize target_sizes must contain at least one axis.")
        bad_sizes = {axis: size for axis, size in normalized.items() if size < 1}
        if bad_sizes:
            raise ValueError(f"AxisResize target sizes must be >= 1, got {bad_sizes!r}")
        if len(normalized) > 3:
            raise ValueError("AxisResize supports at most three axes per operator call.")
        rank = len(normalized)
        resolved_mode = mode or {1: "linear", 2: "bilinear", 3: "trilinear"}[rank]
        if resolved_mode not in _INTERPOLATE_MODES_BY_RANK[rank]:
            allowed = sorted(_INTERPOLATE_MODES_BY_RANK[rank])
            raise ValueError(
                f"AxisResize mode={resolved_mode!r} is invalid for {rank} resized axes; "
                f"allowed modes: {allowed}"
            )
        self.target_sizes = normalized
        self.mode = resolved_mode
        self.align_corners = bool(align_corners)

    @property
    def input_contract(self) -> AxisContract:
        """Require every axis named in the target-size mapping."""
        return AxisContract(required_axes=list(self.target_sizes))

    @property
    def output_contract(self) -> AxisContract:
        """Preserve the resized axes and the surrounding axis layout."""
        return AxisContract(required_axes=list(self.target_sizes))

    def _interpolate(self, values: torch.Tensor) -> torch.Tensor:
        axes = tuple(self.target_sizes)
        target_shape = tuple(self.target_sizes[axis] for axis in axes)
        rank = len(axes)
        leading_shape = tuple(values.shape[:-rank])
        flat = values.reshape(-1, 1, *values.shape[-rank:])
        resized = F.interpolate(
            flat,
            size=target_shape,
            mode=self.mode,
            align_corners=self.align_corners if self.mode != "nearest" else None,
        )
        return resized.reshape(*leading_shape, *target_shape)

    @staticmethod
    def _resize_coord(
        coord: CoordinateAxis,
        target_size: int,
        *,
        mode: str,
        align_corners: bool,
    ) -> CoordinateAxis | None:
        if coord.values is None or len(coord.values) == 0:
            return CoordinateAxis(coord.axis_name, values=coord.values, unit=coord.unit)
        raw_values = np.asarray(coord.values)
        if raw_values.size == target_size:
            resized_values = raw_values
        elif mode == "nearest":
            positions = torch.arange(raw_values.size, dtype=torch.float64, device="cpu").reshape(
                1, 1, -1
            )
            selected = F.interpolate(positions, size=target_size, mode="nearest")
            resized_values = raw_values[selected.reshape(-1).numpy().astype(np.intp)]
        elif np.issubdtype(raw_values.dtype, np.number) and not np.iscomplexobj(raw_values):
            values = torch.as_tensor(raw_values.astype(np.float64), device="cpu").reshape(1, 1, -1)
            if mode == "bicubic":
                sampled = F.interpolate(
                    values.unsqueeze(2),
                    size=(1, target_size),
                    mode="bicubic",
                    align_corners=align_corners,
                )
            else:
                sampled = F.interpolate(
                    values, size=target_size, mode="linear", align_corners=align_corners
                )
            resized_values = sampled.reshape(-1).numpy()
        else:
            return None
        return CoordinateAxis(coord.axis_name, values=resized_values, unit=coord.unit)

    def _history_params(self) -> dict[str, object]:
        return {
            "target_sizes": dict(self.target_sizes),
            "mode": self.mode,
            "align_corners": self.align_corners,
        }

    def _resized_sampling(
        self, state: SamplingState, axis_name: str, source_size: int, target_size: int
    ) -> SamplingState:
        rate = None
        origin = state.origin_s
        reason = state.reason
        if state.domain != "time":
            reason = "Resizing Fourier bins does not define an inverse sampling grid"
        elif state.rate_hz is not None:
            positions = CoordinateAxis(
                axis_name,
                np.arange(source_size) / state.rate_hz,
                "s",
            )
            mapped = self._resize_coord(
                positions, target_size, mode=self.mode, align_corners=self.align_corners
            )
            if mapped is not None and mapped.values is not None:
                if state.origin_s is not None and mapped.values.size:
                    origin = state.origin_s + float(mapped.values[0])
                try:
                    rate = uniform_coordinate_sample_rate(mapped)
                except MetadataError as error:
                    reason = str(error)
            else:
                reason = "Resampling has no defined time-coordinate mapping"
        return derive_sampling(
            state,
            type(self).__name__,
            rate_hz=rate,
            origin_s=origin,
            parameters={
                "axis": axis_name,
                "source_size": source_size,
                "target_size": target_size,
                "mode": self.mode,
                "align_corners": self.align_corners,
            },
            reason=reason if rate is None else "",
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Interpolate selected dimensions and update their coordinate semantics.

        Args:
            x (RadioTensor): Input containing each configured axis exactly once.

        Returns:
            RadioTensor: Contiguous output in the original axis order, with target sizes
                applied. Real interpolation uses float32 internally before casting back;
                resized complex values use independently interpolated float32 components.
                Unchanged sizes may share storage. Metadata is copied; compatible 1D
                coordinates are interpolated and other dependent coordinates invalidated.
                Effective rates are derived from the mapped time grid when uniform,
                otherwise marked indeterminate. Acquisition sample rate is preserved.

        Raises:
            ValueError: If multiple configured names resolve to the same source axis.
        """
        target_sizes = {}
        for axis, size in self.target_sizes.items():
            canonical = x.axis_schema.resolve_axis_name(axis)
            if canonical in target_sizes:
                raise ValueError(f"AxisResize references the same source axis twice: {canonical!r}")
            target_sizes[canonical] = size
        resize_axes = tuple(target_sizes)
        axis_indices = [x.get_axis_index(axis_name) for axis_name in resize_axes]
        original_order = tuple(range(x.as_tensor().ndim))
        remaining = [idx for idx in original_order if idx not in axis_indices]
        permutation = [*remaining, *axis_indices]
        inverse = [0] * len(permutation)
        for new_idx, old_idx in enumerate(permutation):
            inverse[old_idx] = new_idx

        values = x.as_tensor().permute(permutation).contiguous()
        current_sizes = tuple(values.shape[-len(resize_axes) :])
        if current_sizes == tuple(target_sizes.values()):
            resized = values
        elif torch.is_complex(values):
            real = self._interpolate(values.real.float())
            imag = self._interpolate(values.imag.float())
            resized = torch.complex(real, imag)
        else:
            resized = self._interpolate(values.float()).to(dtype=values.dtype)

        output = resized.permute(inverse).contiguous()
        metadata = x.metadata.copy()
        for axis_name, target_size in target_sizes.items():
            source_size = int(x.shape[x.get_axis_index(axis_name)])
            if source_size == target_size:
                continue
            sampling = capture_sampling(x, axis_name)
            coord = metadata.get_coord(axis_name)
            replacement = (
                self._resize_coord(
                    coord, target_size, mode=self.mode, align_corners=self.align_corners
                )
                if coord is not None and coord.dims == (axis_name,)
                else None
            )
            metadata.drop_coords_for_axes(
                (axis_name,), reason=f"{type(self).__name__}: resampled axis"
            )
            if replacement is not None:
                metadata.coords[axis_name] = replacement
            if sampling is not None:
                metadata.sampling[axis_name] = self._resized_sampling(
                    sampling, axis_name, source_size, target_size
                )
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name=type(self).__name__,
                    params=self._history_params(),
                    timestamp=time.time(),
                )
            )
        return RadioTensor(output, x.axis_schema, metadata)


__all__ = ["AxisResize"]
