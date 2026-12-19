"""Canonical temporal operators.

Temporal operators live here; representation adapters remain under
``octosense.transforms.adapters``.
"""

from __future__ import annotations

import math
import time
from functools import lru_cache
from typing import Literal

import numpy as np
import torch
from scipy.signal import butter, filtfilt

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.core.errors import MetadataError
from octosense.io.semantics.metadata import SamplingState
from octosense.io.semantics.sampling import (
    capture_sampling,
    derive_sampling,
    is_temporal_axis,
    resolve_sampling,
    validate_sample_rate,
)
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator
from octosense.transforms.ops.resize import AxisResize


@registered_operator(
    required_axes=[],
    description="Resize a named temporal axis to a fixed number of samples.",
)
class TemporalResize(AxisResize):
    """Resize a temporal axis with torch-native interpolation."""

    def __init__(
        self,
        *,
        axis_name: str = "time",
        target_length: int,
        mode: str = "linear",
        align_corners: bool = False,
    ) -> None:
        """Configure interpolation of one temporal axis.

        Args:
            axis_name (str, optional): Axis to resize. Default: ``"time"``.
            target_length (int): Positive number of output samples.
            mode (str, optional): ``"linear"`` or ``"nearest"``. Default: ``"linear"``.
            align_corners (bool, optional): Preserve endpoint alignment for linear
                interpolation. Ignored for nearest interpolation. Default: ``False``.

        Raises:
            ValueError: If length is below one or the mode is unsupported.
        """
        if int(target_length) < 1:
            raise ValueError("TemporalResize target_length must be >= 1")
        if mode not in {"linear", "nearest"}:
            raise ValueError("TemporalResize only supports mode='linear' or mode='nearest'")
        super().__init__(
            target_sizes={axis_name: int(target_length)}, mode=mode, align_corners=align_corners
        )
        self.axis_name = axis_name
        self.target_length = int(target_length)
        self.mode = mode
        self.align_corners = bool(align_corners)

    def _history_params(self) -> dict[str, object]:
        return {
            "axis_name": self.axis_name,
            "target_length": self.target_length,
            "mode": self.mode,
            "align_corners": self.align_corners,
        }


@registered_operator(
    required_axes=[],
    description="Keep the prefix of a named axis and zero-pad only its tail to a fixed length.",
)
class PrefixPadOrCrop(BaseTransform):
    """Prefix-crop or tail-zero-pad one named axis without interpolation.

    This is intentionally distinct from :class:`TemporalResize`: source
    sequence protocols that prescribe prefix retention and tail padding must
    not resample values.
    """

    def __init__(self, *, axis_name: str = "time", target_length: int) -> None:
        """Configure prefix retention and tail padding along one axis.

        Args:
            axis_name (str, optional): Nonempty axis name. Default: ``"time"``.
            target_length (int): Positive output length; boolean values are rejected.

        Raises:
            ValueError: If axis name is empty or the target length is invalid.
        """
        super().__init__()
        if not str(axis_name).strip():
            raise ValueError("PrefixPadOrCrop axis_name must be non-empty")
        if isinstance(target_length, bool) or int(target_length) < 1:
            raise ValueError("PrefixPadOrCrop target_length must be >= 1")
        self.axis_name = str(axis_name)
        self.target_length = int(target_length)

    @property
    def input_contract(self) -> AxisContract:
        """Require the axis selected for prefix cropping or tail padding."""
        return AxisContract(required_axes=[self.axis_name])

    @property
    def output_contract(self) -> AxisContract:
        """Retain the selected axis and all other input axes."""
        return AxisContract(required_axes=[self.axis_name])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Keep the leading samples or append zeros to reach the target length.

        Args:
            x (RadioTensor): Input containing the selected axis.

        Returns:
            RadioTensor: Contiguous data with the selected dimension resized and all
                other sizes unchanged. Crops can share input storage; padding allocates
                new storage. Metadata is copied. Cropping slices dependent coordinates;
                padding invalidates them because the tail has no source coordinates.
                Time-domain sampling rate is retained; changing Fourier-bin length
                invalidates the inverse sampling grid. Acquisition rate is unchanged.
        """
        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        axis_index = x.get_axis_index(axis_name)
        values = x.as_tensor()
        source_length = int(values.shape[axis_index])
        if source_length >= self.target_length:
            output = values.narrow(axis_index, 0, self.target_length).contiguous()
            operation = "prefix_crop" if source_length > self.target_length else "identity"
        else:
            target_shape = list(values.shape)
            target_shape[axis_index] = self.target_length
            output = torch.zeros(
                target_shape,
                dtype=values.dtype,
                device=values.device,
            )
            output.narrow(axis_index, 0, source_length).copy_(values)
            operation = "tail_zero_pad"

        metadata = x.metadata.copy()
        sampling = capture_sampling(x, axis_name)
        if source_length >= self.target_length:
            metadata.slice_coords({axis_name: slice(0, self.target_length)})
        else:
            metadata.drop_coords_for_axes(
                (axis_name,), reason="PrefixPadOrCrop: tail has no coordinates"
            )
        if sampling is not None:
            changed_fourier_grid = sampling.domain == "fourier" and operation != "identity"
            metadata.sampling[axis_name] = derive_sampling(
                sampling,
                "PrefixPadOrCrop",
                rate_hz=None if changed_fourier_grid else sampling.rate_hz,
                origin_s=sampling.origin_s,
                parameters={
                    "axis": axis_name,
                    "source_length": source_length,
                    "target_length": self.target_length,
                    "operation": operation,
                },
                reason=(
                    "Changing Fourier-bin length does not define an inverse sampling grid"
                    if changed_fourier_grid
                    else sampling.reason
                ),
            )
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="PrefixPadOrCrop",
                    params={
                        "axis_name": self.axis_name,
                        "target_length": self.target_length,
                        "source_length": source_length,
                        "operation": operation,
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(output, x.axis_schema, metadata)


@registered_operator(
    required_axes=[],
    description="Center-crop long sequences or tail-zero-pad short sequences along a named axis.",
)
class CenterCropOrTailPad(BaseTransform):
    """Center-crop long sequences or tail-zero-pad short sequences along one named axis."""

    def __init__(self, *, axis_name: str = "time", target_length: int) -> None:
        super().__init__()
        if not str(axis_name).strip():
            raise ValueError("CenterCropOrTailPad axis_name must be non-empty")
        if isinstance(target_length, bool) or int(target_length) < 1:
            raise ValueError("CenterCropOrTailPad target_length must be >= 1")
        self.axis_name = str(axis_name)
        self.target_length = int(target_length)

    @property
    def input_contract(self) -> AxisContract:
        return AxisContract(required_axes=[self.axis_name])

    @property
    def output_contract(self) -> AxisContract:
        return AxisContract(required_axes=[self.axis_name])

    def forward(self, x: RadioTensor) -> RadioTensor:
        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        axis_index = x.get_axis_index(axis_name)
        values = x.as_tensor()
        source_length = int(values.shape[axis_index])
        if source_length >= self.target_length:
            start = (source_length - self.target_length) // 2
            output = values.narrow(axis_index, start, self.target_length).contiguous()
            operation = "center_crop" if source_length > self.target_length else "identity"
        else:
            start = 0
            target_shape = list(values.shape)
            target_shape[axis_index] = self.target_length
            output = torch.zeros(
                target_shape,
                dtype=values.dtype,
                device=values.device,
            )
            output.narrow(axis_index, 0, source_length).copy_(values)
            operation = "tail_zero_pad"

        metadata = x.metadata.copy()
        sampling = capture_sampling(x, axis_name)
        if source_length >= self.target_length:
            metadata.slice_coords({axis_name: slice(start, start + self.target_length)})
        else:
            metadata.drop_coords_for_axes(
                (axis_name,), reason="CenterCropOrTailPad: tail has no coordinates"
            )
        if sampling is not None:
            changed_fourier_grid = sampling.domain == "fourier" and operation != "identity"
            resolved_origin_s: float | None
            updated_sampling = metadata.sampling.get(axis_name)
            if updated_sampling is not None and updated_sampling.origin_s is not None:
                resolved_origin_s = updated_sampling.origin_s
            elif (
                operation == "center_crop"
                and start > 0
                and sampling.origin_s is not None
                and sampling.rate_hz is not None
                and sampling.rate_hz > 0
            ):
                resolved_origin_s = float(sampling.origin_s) + float(start) / float(
                    sampling.rate_hz
                )
            else:
                resolved_origin_s = sampling.origin_s
            metadata.sampling[axis_name] = derive_sampling(
                sampling,
                "CenterCropOrTailPad",
                rate_hz=None if changed_fourier_grid else sampling.rate_hz,
                origin_s=resolved_origin_s,
                parameters={
                    "axis": axis_name,
                    "source_length": source_length,
                    "target_length": self.target_length,
                    "operation": operation,
                },
                reason=(
                    "Changing Fourier-bin length does not define an inverse sampling grid"
                    if changed_fourier_grid
                    else sampling.reason
                ),
            )
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="CenterCropOrTailPad",
                    params={
                        "axis_name": self.axis_name,
                        "target_length": self.target_length,
                        "source_length": source_length,
                        "operation": operation,
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(output, x.axis_schema, metadata)


@lru_cache(maxsize=16)
def _butterworth_coefficients(
    order: int, cutoff: float, sample_rate: float, btype: Literal["low", "high"]
) -> tuple[np.ndarray, np.ndarray]:
    return butter(order, cutoff, btype, fs=sample_rate)


@registered_operator(
    required_axes=[],
    description="Zero-phase Butterworth filter along a named temporal axis.",
)
class ButterworthFilter(BaseTransform):
    """Apply a zero-phase SciPy Butterworth filter along one named axis.

    Specify exactly one cutoff. With ``cutoff_hz``, an omitted sample rate uses
    the input's effective sampling grid. An explicit rate must agree with that
    grid and can also describe an input with no sampling metadata. Existing
    invalid or unknown derived grids are rejected in this mode.

    With ``cutoff_cycles_per_sample`` in (0, 0.5), filter by sample order.
    Consecutive samples are one index apart even across acquisition gaps.
    This preserves the original timestamps and makes no claim about a cutoff
    in Hz. Any timestamps must be chronological, finite and in seconds.
    """

    def __init__(
        self,
        *,
        axis_name: str = "time",
        cutoff_hz: float | None = None,
        cutoff_cycles_per_sample: float | None = None,
        sample_rate: float | None = None,
        order: int = 6,
        btype: Literal["low", "high"] = "low",
        passes: int = 1,
    ) -> None:
        super().__init__()
        if not str(axis_name).strip():
            raise ValueError("ButterworthFilter axis_name must be non-empty")
        if isinstance(order, bool) or int(order) < 1:
            raise ValueError("ButterworthFilter order must be >= 1")
        if isinstance(passes, bool) or int(passes) < 1:
            raise ValueError("ButterworthFilter passes must be >= 1")
        if (cutoff_hz is None) == (cutoff_cycles_per_sample is None):
            raise ValueError("Specify exactly one of cutoff_hz or cutoff_cycles_per_sample")
        if cutoff_cycles_per_sample is not None:
            if sample_rate is not None:
                raise ValueError("sample_rate cannot be used with cutoff_cycles_per_sample")
            if not 0.0 < cutoff_cycles_per_sample < 0.5:
                raise ValueError("ButterworthFilter cutoff_cycles_per_sample must lie in (0, 0.5)")
        resolved_rate = validate_sample_rate(sample_rate) if sample_rate is not None else None
        nyquist = resolved_rate / 2.0 if resolved_rate is not None else float("inf")
        if cutoff_hz is not None and not 0.0 < float(cutoff_hz) < nyquist:
            raise ValueError(
                f"ButterworthFilter cutoff_hz must lie in (0, {nyquist}), got {cutoff_hz}"
            )
        if btype not in {"low", "high"}:
            raise ValueError(f"ButterworthFilter btype must be 'low' or 'high', got {btype!r}")
        self.axis_name = str(axis_name)
        self.cutoff_hz = float(cutoff_hz) if cutoff_hz is not None else None
        self.cutoff_cycles_per_sample = (
            float(cutoff_cycles_per_sample) if cutoff_cycles_per_sample is not None else None
        )
        self.sample_rate = resolved_rate
        self.order = int(order)
        self.btype = btype
        self.passes = int(passes)

    @property
    def input_contract(self) -> AxisContract:
        return AxisContract(required_axes=[self.axis_name])

    @property
    def output_contract(self) -> AxisContract:
        return AxisContract(required_axes=[self.axis_name])

    def _physical_rate(self, x: RadioTensor, axis_name: str) -> float:
        if (
            self.sample_rate is not None
            and x.metadata.sample_rate is None
            and axis_name not in x.metadata.sampling
            and x.metadata.get_coord(axis_name) is None
        ):
            return self.sample_rate
        sample_rate = resolve_sampling(x, axis_name).require_rate_hz()
        if self.sample_rate is not None and not np.isclose(
            self.sample_rate, sample_rate, rtol=1e-5, atol=0
        ):
            raise MetadataError(
                f"ButterworthFilter sample_rate ({self.sample_rate} Hz) conflicts with "
                f"the effective sampling rate on '{axis_name}' ({sample_rate} Hz)"
            )
        return sample_rate

    @staticmethod
    def _validate_sample_order(x: RadioTensor, axis_name: str, length: int) -> None:
        state = x.metadata.sampling.get(axis_name)
        if state is not None and state.domain != "time":
            raise MetadataError(f"ButterworthFilter requires a time-domain axis, got '{axis_name}'")
        coord = x.metadata.get_coord(axis_name)
        if coord is None:
            return
        timestamps = np.asarray(coord.values, dtype=np.float64)
        if (
            coord.dims != (axis_name,)
            or coord.unit != "s"
            or timestamps.shape != (length,)
            or length < 2
            or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) < 0)
            or timestamps[-1] <= timestamps[0]
        ):
            raise MetadataError(
                f"ButterworthFilter requires finite chronological timestamps in seconds "
                f"on '{axis_name}'"
            )

    def forward(self, x: RadioTensor) -> RadioTensor:
        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        axis_index = x.get_axis_index(axis_name)
        if self.cutoff_hz is not None:
            sample_rate = self._physical_rate(x, axis_name)
            if self.cutoff_hz >= sample_rate / 2.0:
                raise ValueError(
                    f"ButterworthFilter cutoff_hz must lie in (0, {sample_rate / 2.0}), "
                    f"got {self.cutoff_hz}"
                )
            b, a = _butterworth_coefficients(self.order, self.cutoff_hz, sample_rate, self.btype)
            design = {"cutoff_hz": self.cutoff_hz, "sample_rate": sample_rate}
        else:
            self._validate_sample_order(x, axis_name, int(x.shape[axis_index]))
            cutoff = self.cutoff_cycles_per_sample
            assert cutoff is not None
            # SciPy's fs uses the units of the cutoff, here one sample per index.
            b, a = _butterworth_coefficients(self.order, cutoff, 1.0, self.btype)
            design = {"cutoff_cycles_per_sample": cutoff}
        values = x.as_tensor()
        np_dtype = np.complex128 if values.is_complex() else np.float64
        filtered = np.asarray(values.detach().cpu().numpy(), dtype=np_dtype)
        for _ in range(self.passes):
            filtered = filtfilt(b, a, filtered, axis=axis_index)
        output = torch.as_tensor(
            np.ascontiguousarray(filtered),
            dtype=values.dtype,
            device=values.device,
        )
        metadata = x.metadata.copy()
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="ButterworthFilter",
                    params={
                        "axis_name": self.axis_name,
                        **design,
                        "order": self.order,
                        "btype": self.btype,
                        "passes": self.passes,
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(output, x.axis_schema, metadata)


@registered_operator(
    required_axes=[],
    description="Resample a named temporal axis from explicit seconds onto a uniform time grid.",
)
class ResampleTime(BaseTransform):
    """Physically interpolate a named temporal axis onto a uniform time grid.

    Requires an explicit one-dimensional second-valued coordinate on the target
    axis and linearly interpolates real or complex samples onto a uniform grid
    without modifying acquisition ``metadata.sample_rate``.
    """

    def __init__(
        self,
        *,
        axis_name: str = "time",
        rate_hz: float | None = None,
        target_length: int | None = None,
        allow_reorder: bool = False,
        duplicate_policy: Literal["error", "keep_first", "mean"] = "error",
    ) -> None:
        """Configure physical temporal resampling along one axis.

        Args:
            axis_name (str, optional): Nonempty temporal axis name. Default: ``"time"``.
            rate_hz (float, optional): Target uniform sampling rate in Hz.
            target_length (int, optional): Target output length (>= 2).
            allow_reorder (bool, optional): Whether to stable-sort out-of-order
                timestamps before interpolating. Default: ``False`` (fail closed).
            duplicate_policy (str, optional): How to handle duplicate timestamps:
                ``"error"`` (default, fail closed), ``"keep_first"``, or ``"mean"``.

        Raises:
            ValueError: If axis name is empty, both ``rate_hz`` and ``target_length``
                are omitted, ``rate_hz`` is boolean, ``target_length`` is below two,
                or ``duplicate_policy`` is unsupported.
            TypeError: If ``allow_reorder`` is not a boolean.
            MetadataError: If ``rate_hz`` is not finite and positive.
        """
        super().__init__()
        if not isinstance(axis_name, str) or not axis_name.strip():
            raise ValueError("ResampleTime axis_name must be non-empty")
        if rate_hz is None and target_length is None:
            raise ValueError("ResampleTime requires at least one of rate_hz or target_length")
        resolved_rate: float | None = None
        if rate_hz is not None:
            if isinstance(rate_hz, bool):
                raise ValueError("ResampleTime rate_hz must be a finite positive number in Hz")
            resolved_rate = validate_sample_rate(rate_hz)
        resolved_length: int | None = None
        if target_length is not None:
            if isinstance(target_length, bool) or int(target_length) < 2:
                raise ValueError("ResampleTime target_length must be >= 2")
            resolved_length = int(target_length)
        if not isinstance(allow_reorder, bool):
            raise TypeError(
                f"ResampleTime allow_reorder must be a bool, got {type(allow_reorder).__name__}"
            )
        if not isinstance(duplicate_policy, str) or duplicate_policy not in {
            "error",
            "keep_first",
            "mean",
        }:
            raise ValueError(
                "ResampleTime duplicate_policy must be 'error', 'keep_first', or 'mean', "
                f"got {duplicate_policy!r}"
            )
        self.axis_name = axis_name
        self.rate_hz = resolved_rate
        self.target_length = resolved_length
        self.allow_reorder = allow_reorder
        self.duplicate_policy: Literal["error", "keep_first", "mean"] = duplicate_policy

    @property
    def input_contract(self) -> AxisContract:
        """Require the temporal axis selected for resampling."""
        return AxisContract(required_axes=[self.axis_name])

    @property
    def output_contract(self) -> AxisContract:
        """Retain the selected temporal axis and all other input axes."""
        return AxisContract(required_axes=[self.axis_name])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Linearly interpolate samples onto a uniform second-valued time grid.

        Args:
            x (RadioTensor): Input containing the target axis with explicit 1D
                second-valued coordinates.

        Returns:
            RadioTensor: Contiguous resampled signal with a uniform second-valued
                coordinate and derived time-domain sampling provenance. Acquisition
                ``metadata.sample_rate`` is left unchanged.

        Raises:
            MetadataError: If the axis is non-time-domain, lacks valid 1D second
                coordinates, has reversed or degenerate timestamps, or requests
                extrapolation past the recorded time span.
        """
        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        axis_index = x.get_axis_index(axis_name)
        existing_state = x.metadata.sampling.get(axis_name)
        if existing_state is not None and existing_state.domain != "time":
            raise MetadataError(
                f"ResampleTime requires a time-domain axis, got domain={existing_state.domain!r} "
                f"on '{axis_name}'"
            )

        coord = x.metadata.get_coord(axis_name)
        if coord is None or coord.unit != "s" or coord.dims != (axis_name,) or coord.values is None:
            raise MetadataError(
                f"ResampleTime requires an explicit 1D coordinate in seconds ('s') "
                f"on axis '{axis_name}'"
            )
        source_length = int(x.shape[axis_index])
        ts = np.asarray(coord.values, dtype=np.float64)
        if ts.ndim != 1 or ts.size != source_length or ts.size < 2 or not np.all(np.isfinite(ts)):
            raise MetadataError(
                f"ResampleTime requires at least 2 finite 1D timestamps matching axis "
                f"'{axis_name}' length ({source_length})"
            )

        values = x.as_tensor()
        if values.dtype == torch.bool or not (values.is_floating_point() or values.is_complex()):
            raise MetadataError(
                f"ResampleTime requires floating-point or complex tensor values on "
                f"'{axis_name}', got dtype={values.dtype}"
            )
        if values.dtype == torch.bfloat16:
            np_values = values.detach().to(torch.float32).cpu().numpy()
        else:
            np_values = values.detach().cpu().numpy()
        arr = np.moveaxis(np_values, axis_index, 0)

        reordered = False
        deduplicated_count = 0
        diffs = np.diff(ts)
        if np.any(diffs < 0.0):
            if not self.allow_reorder:
                raise MetadataError(
                    f"ResampleTime requires increasing timestamps on '{axis_name}'; "
                    "found out-of-order timestamps (pass allow_reorder=True to sort)"
                )
            order = np.argsort(ts, kind="mergesort")
            ts = ts[order]
            arr = arr[order]
            reordered = True
            diffs = np.diff(ts)

        if np.any(diffs == 0.0):
            if self.duplicate_policy == "error":
                raise MetadataError(
                    f"ResampleTime found duplicate timestamps on '{axis_name}' "
                    "(pass duplicate_policy='keep_first' or 'mean' to deduplicate)"
                )
            if self.duplicate_policy == "keep_first":
                ts_unique, uniq_idx = np.unique(ts, return_index=True)
                deduplicated_count = int(ts.size - ts_unique.size)
                ts = ts_unique
                arr = arr[uniq_idx]
            else:
                ts_unique, uniq_idx, counts = np.unique(ts, return_index=True, return_counts=True)
                deduplicated_count = int(ts.size - ts_unique.size)
                reduce_dtype = np.complex128 if values.is_complex() else np.float64
                summed = np.add.reduceat(arr.astype(reduce_dtype, copy=False), uniq_idx, axis=0)
                arr = summed / counts.reshape((-1,) + (1,) * (arr.ndim - 1))
                ts = ts_unique

        if ts.size < 2 or float(ts[-1]) <= float(ts[0]):
            raise MetadataError(
                f"ResampleTime requires at least 2 distinct increasing timestamps on '{axis_name}'"
            )

        t0 = float(ts[0])
        t_end = float(ts[-1])
        span = t_end - t0
        if self.rate_hz is not None and self.target_length is None:
            n_out = int(math.floor(span * self.rate_hz + 1e-12)) + 1
            if n_out < 2:
                raise MetadataError(
                    f"ResampleTime recorded span ({span:.6g} s) is shorter than one target "
                    f"period ({1.0 / self.rate_hz:.6g} s) on '{axis_name}'"
                )
            t_grid = t0 + np.arange(n_out, dtype=np.float64) / self.rate_hz
            out_rate = float(self.rate_hz)
        elif self.rate_hz is None and self.target_length is not None:
            n_out = self.target_length
            t_grid = np.linspace(t0, t_end, n_out, dtype=np.float64)
            out_rate = validate_sample_rate(float(n_out - 1) / span)
        else:
            assert self.rate_hz is not None and self.target_length is not None
            n_out = self.target_length
            t_grid = t0 + np.arange(n_out, dtype=np.float64) / self.rate_hz
            out_rate = float(self.rate_hz)
            if float(t_grid[-1]) > t_end + 1e-9:
                raise MetadataError(
                    f"ResampleTime target grid spans {float(t_grid[-1]) - t0:.6g} s "
                    f"({n_out} samples at {self.rate_hz:.6g} Hz), exceeding recorded span "
                    f"{span:.6g} s on '{axis_name}'; extrapolation is not permitted"
                )

        t_eval = np.clip(t_grid, t0, t_end)
        idx_hi = np.searchsorted(ts, t_eval, side="right")
        idx_hi = np.clip(idx_hi, 1, ts.size - 1)
        idx_lo = idx_hi - 1
        denom = ts[idx_hi] - ts[idx_lo]
        alpha = ((t_eval - ts[idx_lo]) / denom).reshape((-1,) + (1,) * (arr.ndim - 1))
        if values.is_complex():
            real_arr = arr.real.astype(np.float64, copy=False)
            imag_arr = arr.imag.astype(np.float64, copy=False)
            real_out = (1.0 - alpha) * real_arr[idx_lo] + alpha * real_arr[idx_hi]
            imag_out = (1.0 - alpha) * imag_arr[idx_lo] + alpha * imag_arr[idx_hi]
            interpolated: np.ndarray = real_out + 1j * imag_out
        else:
            real_arr = arr.astype(np.float64, copy=False)
            interpolated = (1.0 - alpha) * real_arr[idx_lo] + alpha * real_arr[idx_hi]
        restored = np.ascontiguousarray(np.moveaxis(interpolated, 0, axis_index))
        output = torch.as_tensor(restored, dtype=values.dtype).to(values.device)

        captured = capture_sampling(x, axis_name)
        assert captured is not None
        metadata = x.metadata.copy()
        metadata.drop_coords_for_axes(
            (axis_name,),
            reason="ResampleTime replaces source timestamps with uniform resampled grid",
        )
        metadata.set_coord(axis_name, t_grid, unit="s")
        sampling_params: dict[str, object] = {
            "axis": axis_name,
            "source_length": source_length,
            "target_length": int(n_out),
            "rate_hz": out_rate,
        }
        if reordered:
            sampling_params["reordered"] = True
        if deduplicated_count > 0:
            sampling_params["deduplicated_count"] = deduplicated_count
        metadata.sampling[axis_name] = derive_sampling(
            captured,
            "ResampleTime",
            rate_hz=out_rate,
            origin_s=float(t_grid[0]),
            domain="time",
            parameters=sampling_params,
            reason="",
        )
        if is_tracking_meta():
            transform_params: dict[str, object] = {
                "axis_name": self.axis_name,
                "rate_hz": self.rate_hz,
                "target_length": self.target_length,
                "allow_reorder": self.allow_reorder,
                "duplicate_policy": self.duplicate_policy,
                "output_rate_hz": out_rate,
                "output_length": int(n_out),
            }
            if reordered:
                transform_params["reordered"] = True
            if deduplicated_count > 0:
                transform_params["deduplicated_count"] = deduplicated_count
            metadata.transforms.append(
                TransformRecord(
                    name="ResampleTime",
                    params=transform_params,
                    timestamp=time.time(),
                )
            )
        return RadioTensor(output, x.axis_schema, metadata)


@registered_operator(
    required_axes=[],
    description="Attach a nominal uniform packet rate to a temporal axis without altering samples.",
)
class AssumeNominalRate(BaseTransform):
    """Declare a nominal uniform sampling rate without modifying tensor values.

    Replaces jittered or missing temporal coordinates with a uniform nominal
    grid after verifying that any observed rate does not drift beyond
    ``max_drift``. Acquisition ``metadata.sample_rate`` is left unchanged.
    """

    def __init__(
        self,
        *,
        axis_name: str = "time",
        rate_hz: float,
        max_drift: float = 0.1,
    ) -> None:
        """Configure nominal uniform rate assignment along one axis.

        Args:
            axis_name (str, optional): Nonempty temporal axis name. Default: ``"time"``.
            rate_hz (float): Nominal uniform rate in Hz.
            max_drift (float, optional): Maximum allowed relative drift against
                observed acquisition, coordinate, or sampling rates. Default: ``0.1``.

        Raises:
            ValueError: If axis name is empty, ``rate_hz`` is boolean, or
                ``max_drift`` is boolean, non-finite, or negative.
            MetadataError: If ``rate_hz`` is not finite and positive.
        """
        super().__init__()
        if not isinstance(axis_name, str) or not axis_name.strip():
            raise ValueError("AssumeNominalRate axis_name must be non-empty")
        if isinstance(rate_hz, bool):
            raise ValueError("AssumeNominalRate rate_hz must be a finite positive number in Hz")
        resolved_rate = validate_sample_rate(rate_hz)
        if isinstance(max_drift, bool):
            raise ValueError("AssumeNominalRate max_drift must be a finite number >= 0")
        try:
            resolved_max_drift = float(max_drift)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("AssumeNominalRate max_drift must be a finite number >= 0") from exc
        if not np.isfinite(resolved_max_drift) or resolved_max_drift < 0.0:
            raise ValueError(
                f"AssumeNominalRate max_drift must be a finite number >= 0, got {max_drift!r}"
            )
        self.axis_name = axis_name
        self.rate_hz = resolved_rate
        self.max_drift = resolved_max_drift

    @property
    def input_contract(self) -> AxisContract:
        """Require the temporal axis receiving the nominal rate."""
        return AxisContract(required_axes=[self.axis_name])

    @property
    def output_contract(self) -> AxisContract:
        """Retain the selected temporal axis and all other input axes."""
        return AxisContract(required_axes=[self.axis_name])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Attach a nominal uniform grid while preserving tensor storage zero-copy.

        Args:
            x (RadioTensor): Input containing the target temporal axis.

        Returns:
            RadioTensor: Zero-copy tensor passthrough with a uniform second-valued
                coordinate and derived time-domain sampling provenance. Acquisition
                ``metadata.sample_rate`` is left unchanged.

        Raises:
            MetadataError: If the axis is empty, non-time-domain, carries corrupted
                timestamps, or exhibits rate drift exceeding ``max_drift``.
        """
        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        axis_index = x.get_axis_index(axis_name)
        n_samples = int(x.shape[axis_index])
        if n_samples < 1:
            raise MetadataError(
                f"AssumeNominalRate requires at least 1 sample on axis '{axis_name}', "
                f"got {n_samples}"
            )

        state = x.metadata.sampling.get(axis_name)
        if state is not None and state.domain != "time":
            raise MetadataError(
                f"AssumeNominalRate requires a time-domain axis, got domain={state.domain!r} "
                f"on '{axis_name}'"
            )

        measured_rate: float | None = None
        temporal_axes = [ax for ax in x.axis_schema.axes if is_temporal_axis(x, ax)]
        acq_axis = (
            "sample"
            if "sample" in temporal_axes
            else (temporal_axes[0] if len(temporal_axes) == 1 else None)
        )
        if x.metadata.sample_rate is not None and acq_axis == axis_name:
            acq_rate = validate_sample_rate(x.metadata.sample_rate)
            measured_rate = acq_rate
            drift = abs(acq_rate - self.rate_hz) / acq_rate
            if drift > self.max_drift:
                raise MetadataError(
                    f"AssumeNominalRate rate_hz ({self.rate_hz:.6g} Hz) drifts {drift:.2%} from "
                    f"metadata.sample_rate ({acq_rate:.6g} Hz) on '{axis_name}', exceeding "
                    f"max_drift={self.max_drift:.2%}"
                )

        coord = x.metadata.get_coord(axis_name)
        coord_ts: np.ndarray | None = None
        if coord is not None:
            if coord.dims != (axis_name,) or coord.unit != "s" or coord.values is None:
                raise MetadataError(
                    f"AssumeNominalRate requires a 1D coordinate in seconds ('s') on axis "
                    f"'{axis_name}', got dims={coord.dims!r}, unit={coord.unit!r}"
                )
            coord_ts = np.asarray(coord.values, dtype=np.float64)
            if coord_ts.ndim != 1 or coord_ts.size != n_samples:
                raise MetadataError(
                    f"AssumeNominalRate requires a 1D coordinate of length {n_samples} on axis "
                    f"'{axis_name}', got shape {coord_ts.shape}"
                )
            if not np.all(np.isfinite(coord_ts)):
                raise MetadataError(
                    f"AssumeNominalRate found non-finite timestamps on axis '{axis_name}'"
                )
            if n_samples >= 2:
                diffs = np.diff(coord_ts)
                median_dt = float(np.median(diffs))
                if (
                    not np.all(diffs >= 0.0)
                    or float(coord_ts[-1]) <= float(coord_ts[0])
                    or median_dt <= 0.0
                ):
                    raise MetadataError(
                        f"AssumeNominalRate rejected non-monotonic or corrupted timestamps "
                        f"on '{axis_name}'"
                    )
                coord_rate = 1.0 / median_dt
                measured_rate = coord_rate
                drift = abs(coord_rate - self.rate_hz) / coord_rate
                if drift > self.max_drift:
                    raise MetadataError(
                        f"AssumeNominalRate rate_hz ({self.rate_hz:.6g} Hz) drifts {drift:.2%} "
                        f"from coordinate median rate ({coord_rate:.6g} Hz) on '{axis_name}', "
                        f"exceeding max_drift={self.max_drift:.2%}"
                    )
                span_rate = float(n_samples - 1) / float(coord_ts[-1] - coord_ts[0])
                span_drift = abs(span_rate - self.rate_hz) / span_rate
                if span_drift > self.max_drift:
                    raise MetadataError(
                        f"AssumeNominalRate rate_hz ({self.rate_hz:.6g} Hz) drifts "
                        f"{span_drift:.2%} from coordinate span rate ({span_rate:.6g} Hz) on "
                        f"'{axis_name}', exceeding max_drift={self.max_drift:.2%}"
                    )

        if state is not None and state.rate_hz is not None:
            prev_rate = validate_sample_rate(state.rate_hz)
            drift = abs(prev_rate - self.rate_hz) / prev_rate
            if drift > self.max_drift:
                raise MetadataError(
                    f"AssumeNominalRate rate_hz ({self.rate_hz:.6g} Hz) drifts {drift:.2%} from "
                    f"existing sampling rate ({prev_rate:.6g} Hz) on '{axis_name}', exceeding "
                    f"max_drift={self.max_drift:.2%}"
                )

        if coord_ts is not None:
            origin_s = float(coord_ts[0])
        elif state is not None and state.origin_s is not None:
            origin_s = float(state.origin_s)
        else:
            origin_s = 0.0

        captured = capture_sampling(x, axis_name)
        if captured is None:
            captured = SamplingState(
                None,
                None,
                domain="time",
                reason="No prior sampling state",
                acquisition_rate_hz=(
                    validate_sample_rate(x.metadata.sample_rate)
                    if x.metadata.sample_rate is not None
                    else None
                ),
            )

        output = x.as_tensor()
        metadata = x.metadata.copy()
        metadata.drop_coords_for_axes(
            (axis_name,),
            reason="AssumeNominalRate replaces coordinate with nominal uniform packet grid",
        )
        t_grid = origin_s + np.arange(n_samples, dtype=np.float64) / self.rate_hz
        metadata.set_coord(axis_name, t_grid, unit="s")
        metadata.sampling[axis_name] = derive_sampling(
            captured,
            "AssumeNominalRate",
            rate_hz=self.rate_hz,
            origin_s=origin_s,
            domain="time",
            parameters={
                "axis": axis_name,
                "nominal_rate_hz": self.rate_hz,
                "measured_rate_hz": measured_rate,
                "max_drift": self.max_drift,
                "size": n_samples,
            },
            reason="",
        )
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="AssumeNominalRate",
                    params={
                        "axis_name": self.axis_name,
                        "rate_hz": self.rate_hz,
                        "max_drift": self.max_drift,
                        "measured_rate_hz": measured_rate,
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(output, x.axis_schema, metadata)


__all__ = [
    "AssumeNominalRate",
    "ButterworthFilter",
    "CenterCropOrTailPad",
    "PrefixPadOrCrop",
    "ResampleTime",
    "TemporalResize",
]
