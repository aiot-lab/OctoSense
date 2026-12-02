"""WiFi sanitation operators."""

from __future__ import annotations

import time
from dataclasses import replace
from operator import index as integer_index
from typing import Any, Literal

import torch
import torch.nn.functional as F

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.core.errors import DimensionError
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.sampling import resolve_sampling, validate_sample_rate
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.backends.cuda.tensor import (
    butterworth_iir,
    filter_along_axis_batched,
    lfilter_initial_state,
)
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


def _rename_radiotensor_axes(
    rt: RadioTensor,
    mapping: dict[str, str],
    *,
    record_name: str | None = None,
    record_params: dict[str, Any] | None = None,
) -> RadioTensor:
    new_axes = tuple(mapping.get(axis_name, axis_name) for axis_name in rt.axis_schema.axes)
    axis_metadata: dict[str, AxisMetadata] = {}
    for axis_name in rt.axis_schema.axes:
        metadata = rt.axis_schema.get_metadata(axis_name)
        if metadata is None:
            continue
        renamed = mapping.get(axis_name, axis_name)
        axis_metadata[renamed] = replace(metadata, name=renamed)

    new_metadata = rt.metadata.copy()
    new_metadata.rename_coord_dims(mapping)

    if record_name is not None and is_tracking_meta():
        new_metadata.transforms.append(
            TransformRecord(
                name=record_name,
                params=record_params or dict(mapping),
                consumed_axes=list(mapping.keys()),
                produced_axes=list(mapping.values()),
                timestamp=time.time(),
            )
        )

    return RadioTensor(
        rt.as_tensor(), AxisSchema(new_axes, axis_metadata=axis_metadata), new_metadata
    )


def _resolve_repair_indices(
    *,
    metadata: SignalMetadata,
    subc_count: int,
    explicit_indices: tuple[int, ...] | None,
    metadata_key: str | None,
) -> tuple[int, ...]:
    """Resolve pilot/null repair positions from explicit spec-owned inputs only."""
    raw_indices = explicit_indices
    if raw_indices is None:
        raw_indices = metadata.extra.get(metadata_key, ()) if metadata_key is not None else ()
    try:
        indices = tuple(integer_index(position) for position in raw_indices)
    except TypeError as exc:
        raise ValueError("PilotSubcarrierInterpolate requires integer repair indices") from exc
    if any(not 0 <= position < subc_count for position in indices):
        raise ValueError(
            f"PilotSubcarrierInterpolate repair indices {indices!r} must be in [0, {subc_count})"
        )
    if len(set(indices)) != len(indices):
        raise ValueError("PilotSubcarrierInterpolate repair indices must be unique")
    return indices


def _linear_interp_rows(
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    target_x: torch.Tensor,
) -> torch.Tensor:
    right = torch.searchsorted(source_x, target_x, right=True).clamp(1, int(source_x.numel()) - 1)
    left = right - 1
    x0 = source_x[left]
    x1 = source_x[right]
    y0 = source_y[..., left]
    y1 = source_y[..., right]
    weight = ((target_x - x0) / (x1 - x0).clamp_min(torch.finfo(source_x.dtype).eps)).to(
        source_y.dtype
    )
    return torch.lerp(y0, y1, weight.unsqueeze(0))


def _cubic_interp_rows(
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    target_x: torch.Tensor,
) -> torch.Tensor:
    center = torch.searchsorted(source_x, target_x).clamp(1, int(source_x.numel()) - 2)
    start = (center - 2).clamp(0, int(source_x.numel()) - 4)
    idx = start.unsqueeze(-1) + torch.arange(4, device=source_x.device)
    xs = source_x[idx]
    ys = source_y[:, idx]
    weights = []
    for basis_idx in range(4):
        basis = torch.ones_like(target_x, dtype=source_y.dtype)
        for other_idx in range(4):
            if other_idx == basis_idx:
                continue
            numerator = target_x - xs[:, other_idx]
            denominator = _safe_denominator(
                xs[:, basis_idx] - xs[:, other_idx],
                torch.finfo(source_x.dtype).eps,
            )
            basis = basis * (numerator / denominator).to(source_y.dtype)
        weights.append(basis)
    stacked_weights = torch.stack(weights, dim=-1)
    return (ys * stacked_weights.unsqueeze(0)).sum(dim=-1)


def _interp_rows(
    source_x: torch.Tensor,
    source_y: torch.Tensor,
    target_x: torch.Tensor,
    method: str,
) -> torch.Tensor:
    if method == "linear":
        return _linear_interp_rows(source_x, source_y, target_x)
    return _cubic_interp_rows(source_x, source_y, target_x)


def _safe_denominator(values: torch.Tensor, eps: float) -> torch.Tensor:
    signs = torch.where(values < 0, values.new_tensor(-1.0), values.new_tensor(1.0))
    return torch.where(values.abs() < eps, signs * eps, values)


def _unwrap_phase_rows(phase: torch.Tensor) -> torch.Tensor:
    if phase.shape[-1] <= 1:
        return phase
    diffs = phase[..., 1:] - phase[..., :-1]
    wrapped = (diffs + torch.pi) % (2 * torch.pi) - torch.pi
    wrapped = torch.where((wrapped == -torch.pi) & (diffs > 0), wrapped + 2 * torch.pi, wrapped)
    unwrapped = phase.clone()
    unwrapped[..., 1:] = phase[..., :1] + torch.cumsum(wrapped, dim=-1)
    return unwrapped


def _temporal_filter_coefficients(
    *,
    sample_rate: float,
    lowpass_cutoff_hz: float,
    highpass_cutoff_hz: float,
    lowpass_order: int,
    highpass_order: int,
    dtype: torch.dtype = torch.float64,
    device: torch.device | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build WiFi temporal filter coefficients from owner-provided policy values."""
    half_rate = float(sample_rate) / 2.0
    upper_cutoff = min(float(lowpass_cutoff_hz), half_rate - 1.0)
    if upper_cutoff <= 0.0:
        raise ValueError(
            "lowpass_cutoff_hz must remain below Nyquist after clipping, "
            f"got sample_rate={sample_rate}, lowpass_cutoff_hz={lowpass_cutoff_hz}"
        )
    low_num, low_den = butterworth_iir(
        order=int(lowpass_order),
        cutoff_hz=upper_cutoff,
        sample_rate=float(sample_rate),
        btype="low",
        dtype=dtype,
        device=device,
    )
    high_num, high_den = butterworth_iir(
        order=int(highpass_order),
        cutoff_hz=float(highpass_cutoff_hz),
        sample_rate=float(sample_rate),
        btype="high",
        dtype=dtype,
        device=device,
    )
    return low_num, low_den, high_num, high_den


@registered_operator(required_axes=[])
class SubcarrierL1Normalize(BaseTransform):
    """Normalize complex CSI over the subcarrier axis."""

    def __init__(
        self,
        *,
        subc_axis: str = "subc",
    ) -> None:
        """Select the subcarrier axis for L1 normalization.

        Args:
            subc_axis (str, optional): Normalization dimension. Default: ``"subc"``.
        """
        super().__init__()
        self.subc_axis = subc_axis

    @property
    def input_contract(self) -> AxisContract:
        """Require complex CSI and the selected subcarrier axis."""
        return AxisContract(required_axes=[self.subc_axis], dtype_constraint="complex")

    @property
    def output_contract(self) -> AxisContract:
        """Retain complex CSI and the selected subcarrier axis."""
        return AxisContract(required_axes=[self.subc_axis], dtype_constraint="complex")

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Divide CSI by its subcarrier L1 norm with dtype-epsilon clamping.

        Args:
            x (RadioTensor): Complex CSI signal.

        Returns:
            RadioTensor: Contiguous, same-shaped normalized values with copied metadata.
                The denominator lower bound is the real dtype's machine epsilon.
        """
        metadata = x.metadata.copy()
        subc_dim = x.get_axis_index(self.subc_axis)
        data = x.as_tensor()
        metadata.transforms.append(
            TransformRecord(
                name="SubcarrierL1Normalize",
                params={"subc_axis": self.subc_axis},
                timestamp=time.time(),
            )
        )
        normalized = F.normalize(data, p=1.0, dim=subc_dim, eps=torch.finfo(data.real.dtype).eps)
        return RadioTensor(normalized.contiguous(), x.axis_schema, metadata)


@registered_operator(required_axes=[])
class AdjacentRxConjugate(BaseTransform):
    """Multiply each RX stream with its adjacent or reference conjugate counterpart."""

    def __init__(
        self,
        *,
        rx_axis: str = "rx",
        mode: Literal["adjacent", "reference"] = "adjacent",
        ref_rx: int = 0,
        axis_name: str | None = None,
        new_axis: str | None = None,
    ) -> None:
        """Select the receiver axis and conjugate pairing mode.

        Args:
            rx_axis (str, optional): Receiver axis. Default: ``"rx"``.
            mode (str, optional): ``"adjacent"`` multiplies neighboring receivers;
                ``"reference"`` broadcasts ``conj(rx[ref_rx])`` across all receivers.
                Default: ``"adjacent"``.
            ref_rx (int, optional): Reference receiver index when ``mode="reference"``.
                Default: ``0``.
            axis_name (str, optional): Feature axis to relabel when ``mode="reference"``
                and ``new_axis`` is set (defaults to ``"subc"`` when ``new_axis`` is given).
            new_axis (str, optional): Optional derived feature axis name when
                ``mode="reference"``.
        """
        super().__init__()
        if mode not in {"adjacent", "reference"}:
            raise ValueError(
                f"AdjacentRxConjugate mode must be 'adjacent' or 'reference', got {mode!r}"
            )
        self.rx_axis = rx_axis
        self.mode: Literal["adjacent", "reference"] = mode
        self.ref_rx = int(ref_rx)
        self.axis_name = (
            axis_name if axis_name is not None else ("subc" if new_axis is not None else None)
        )
        self.new_axis = new_axis

    @property
    def input_contract(self) -> AxisContract:
        """Require complex CSI with the selected receiver axis."""
        if self.mode == "reference":
            required = [self.axis_name] if self.axis_name is not None else []
            return AxisContract(required_axes=[*required, self.rx_axis], dtype_constraint="complex")
        return AxisContract(required_axes=[self.rx_axis], dtype_constraint="complex")

    @property
    def output_contract(self) -> AxisContract:
        """Retain complex output (or declare optional derived feature-axis relabeling)."""
        if self.mode == "reference" and self.axis_name is not None and self.new_axis is not None:
            return AxisContract(required_axes=[self.axis_name], output_axes=[self.new_axis])
        return AxisContract(dtype_constraint="complex")

    def _forward_reference(self, x: RadioTensor, rx_dim: int) -> RadioTensor:
        if not 0 <= self.ref_rx < x.shape[rx_dim]:
            raise ValueError(
                f"ref_rx={self.ref_rx} is out of range for axis '{self.rx_axis}' "
                f"with size {x.shape[rx_dim]}"
            )

        data = x.as_tensor()
        ref = data.select(rx_dim, self.ref_rx).unsqueeze(rx_dim)
        conjugated = (data * ref.conj()).contiguous()

        out_rt = RadioTensor(conjugated, x.axis_schema, x.metadata.copy())
        if self.axis_name is not None and self.new_axis is not None:
            out_rt = _rename_radiotensor_axes(out_rt, {self.axis_name: self.new_axis})
        if is_tracking_meta():
            out_rt.metadata.transforms.append(
                TransformRecord(
                    name="AdjacentRxConjugate",
                    params={
                        "mode": "reference",
                        "rx_axis": self.rx_axis,
                        "ref_rx": self.ref_rx,
                        "axis_name": self.axis_name,
                        "new_axis": self.new_axis,
                    },
                    consumed_axes=[
                        ax for ax in (self.axis_name, x.axis_schema.axes[rx_dim]) if ax is not None
                    ],
                    produced_axes=[
                        ax
                        for ax in (self.new_axis or self.axis_name, x.axis_schema.axes[rx_dim])
                        if ax is not None
                    ],
                    derivation="Multiply each RX channel with the conjugate of one reference RX.",
                    timestamp=time.time(),
                )
            )
        return out_rt

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Form adjacent or reference receiver conjugate products."""
        rx_axis = x.axis_schema.resolve_axis_name(self.rx_axis)
        rx_dim = x.axis_schema.index(rx_axis)
        num_rx = x.shape[rx_dim]
        if num_rx < 2:
            raise ValueError(
                f"AdjacentRxConjugate requires at least 2 receivers on axis {rx_axis!r}, "
                f"got {num_rx}"
            )
        if self.mode == "reference":
            return self._forward_reference(x, rx_dim)

        data = x.as_tensor().movedim(rx_dim, -1)
        if num_rx == 2:
            cleaned = (data[..., 0] * data[..., 1].conj()).unsqueeze(-1)
        else:
            cleaned = data * torch.roll(data.conj(), shifts=-1, dims=-1)

        metadata = x.metadata.copy()
        rx_coord = x.metadata.get_coord(rx_axis) or x.metadata.get_coord(self.rx_axis)
        if (
            rx_coord is not None
            and rx_coord.values is not None
            and rx_coord.values.ndim == 1
            and len(rx_coord.values) == num_rx
        ):
            rx_labels: list[object] = list(rx_coord.values.tolist())
        else:
            rx_labels = list(range(num_rx))
        if num_rx == 2:
            rx_pairs = [(rx_labels[0], rx_labels[1])]
        else:
            rx_pairs = [(rx_labels[k], rx_labels[(k + 1) % num_rx]) for k in range(num_rx)]
        metadata.drop_coords_for_axes(
            {self.rx_axis, rx_axis},
            "AdjacentRxConjugate combines adjacent receivers into differential pairs",
        )
        metadata.extra["rx_conjugate_pairs"] = rx_pairs
        cleaned = cleaned.movedim(-1, rx_dim).contiguous()
        record_params = {"rx_axis": self.rx_axis, "mode": "adjacent", "rx_pairs": rx_pairs}
        metadata.transforms.append(
            TransformRecord(
                name="AdjacentRxConjugate",
                params=record_params,
                timestamp=time.time(),
            )
        )
        return RadioTensor(cleaned, x.axis_schema, metadata)


@registered_operator(required_axes=[])
class TemporalFilter(BaseTransform):
    """Apply one owner-configured low-pass and high-pass cascade along time."""

    def __init__(
        self,
        *,
        time_axis: str = "time",
        sample_rate: float | None = None,
        lowpass_cutoff_hz: float,
        highpass_cutoff_hz: float,
        lowpass_order: int,
        highpass_order: int,
    ) -> None:
        """Configure a low-pass then high-pass Butterworth cascade.

        Args:
            time_axis (str, optional): Filtering axis. Default: ``"time"``.
            sample_rate (float, optional): Explicit filter-design rate in Hz.
                When ``None``, resolved from input signal sampling metadata.
            lowpass_cutoff_hz (float): Low-pass cutoff, clipped below Nyquist by 1 Hz.
            highpass_cutoff_hz (float): High-pass cutoff in Hz, strictly below Nyquist.
            lowpass_order (int): Positive low-pass filter order.
            highpass_order (int): Positive high-pass filter order.
        """
        super().__init__()
        self.time_axis = time_axis
        self.sample_rate: float | None = (
            validate_sample_rate(sample_rate) if sample_rate is not None else None
        )
        self.lowpass_cutoff_hz = float(lowpass_cutoff_hz)
        self.highpass_cutoff_hz = float(highpass_cutoff_hz)
        self.lowpass_order = int(lowpass_order)
        self.highpass_order = int(highpass_order)

    @property
    def input_contract(self) -> AxisContract:
        """Require complex input and the named temporal axis."""
        return AxisContract(required_axes=[self.time_axis], dtype_constraint="complex")

    @property
    def output_contract(self) -> AxisContract:
        """Retain complex data and the temporal axis."""
        return AxisContract(required_axes=[self.time_axis], dtype_constraint="complex")

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Apply forward-backward low-pass and high-pass filtering."""
        axis_name = x.axis_schema.resolve_axis_name(self.time_axis)
        resolved_rate = (
            self.sample_rate
            if self.sample_rate is not None
            else resolve_sampling(x, axis_name).require_rate_hz()
        )
        metadata = x.metadata.copy()
        low_num_t, low_den_t, high_num_t, high_den_t = _temporal_filter_coefficients(
            sample_rate=resolved_rate,
            lowpass_cutoff_hz=self.lowpass_cutoff_hz,
            highpass_cutoff_hz=self.highpass_cutoff_hz,
            lowpass_order=self.lowpass_order,
            highpass_order=self.highpass_order,
            dtype=torch.float64,
            device=x.device,
        )

        time_dim = x.get_axis_index(axis_name)
        low_zi = lfilter_initial_state(low_num_t, low_den_t)
        high_zi = lfilter_initial_state(high_num_t, high_den_t)
        data = filter_along_axis_batched(
            x.as_tensor(),
            axis=time_dim,
            stages=((low_num_t, low_den_t, low_zi), (high_num_t, high_den_t, high_zi)),
        )

        metadata.transforms.append(
            TransformRecord(
                name="TemporalFilter",
                params={
                    "time_axis": self.time_axis,
                    "sample_rate": resolved_rate,
                    "lowpass_cutoff_hz": self.lowpass_cutoff_hz,
                    "highpass_cutoff_hz": self.highpass_cutoff_hz,
                    "lowpass_order": self.lowpass_order,
                    "highpass_order": self.highpass_order,
                },
                timestamp=time.time(),
            )
        )
        return RadioTensor(data.contiguous(), x.axis_schema, metadata)


@registered_operator(
    required_axes=[],
)
class HampelFilter(BaseTransform):
    """Replace magnitude outliers with a complex sample from the local median rank.

    For each position, compare magnitude deviation with
    ``threshold * 1.4826 * median_absolute_deviation`` in a truncated sliding
    window. Outliers receive the original complex sample at the middle sorted
    magnitude rank, retaining that sample's phase. Selection is discrete and is
    not a smooth robust-loss operation.
    """

    def __init__(
        self,
        axis: str = "time",
        window_size: int = 11,
        threshold: float = 3.0,
    ) -> None:
        """Initialize HampelFilter.

        Args:
            axis: Axis along which to apply the filter.
            window_size: Size of the sliding window (must be odd).
            threshold: Number of MAD deviations to classify as outlier.
        """
        super().__init__()
        if window_size % 2 == 0:
            raise ValueError(
                f"HampelFilter window_size must be odd, got {window_size}. "
                f"Fix: Use an odd window size (e.g., {window_size + 1})."
            )
        self.axis = axis
        self.window_size = window_size
        self.threshold = threshold
        self._mad_scale = 1.4826

    @property
    def input_contract(self) -> AxisContract:
        """Require complex data and the selected filtering axis."""
        return AxisContract(
            required_axes=[self.axis],
            dtype_constraint="complex",
        )

    @property
    def output_contract(self) -> AxisContract:
        """Retain complex dtype and the selected axis."""
        return AxisContract(
            required_axes=[self.axis],
            dtype_constraint="complex",
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Replace local magnitude outliers without mutating the source tensor.

        Args:
            x (RadioTensor): Complex signal with the configured filtering axis.

        Returns:
            RadioTensor: Same-shaped complex data using truncated windows at boundaries.
                For even boundary windows, replacement uses the upper-middle sorted
                sample, while PyTorch median statistics use the lower-middle value.
                Metadata is copied when tracking history, otherwise shared.

        Raises:
            DimensionError: If the selected axis is missing.
        """
        data = x.as_tensor()

        if not x.axis_schema.has_axis(self.axis):
            raise DimensionError(
                f"HampelFilter requires axis '{self.axis}'.",
                available_axes=list(x.axis_schema.axes),
                suggestion=x.axis_schema.suggest_axis_name(self.axis),
            )
        ax_dim = x.axis_schema.index(self.axis)
        n = data.shape[ax_dim]

        half_win = self.window_size // 2
        data_t = data.movedim(ax_dim, 0)
        magnitude = data_t.abs()
        result = data_t.clone()

        for i in range(n):
            lo = max(0, i - half_win)
            hi = min(n, i + half_win + 1)
            window_mag = magnitude[lo:hi]
            window_csi = data_t[lo:hi]

            med_mag = window_mag.median(dim=0).values
            mad = (window_mag - med_mag.unsqueeze(0)).abs().median(dim=0).values
            sigma = self._mad_scale * mad

            deviation = (magnitude[i] - med_mag).abs()
            is_outlier = deviation > self.threshold * sigma

            win_size = window_mag.shape[0]
            med_idx = win_size // 2
            sorted_idx = window_mag.argsort(dim=0)
            gather_idx = sorted_idx[med_idx : med_idx + 1]
            med_complex = torch.gather(window_csi, 0, gather_idx.expand_as(window_csi[:1])).squeeze(
                0
            )

            result[i] = torch.where(is_outlier, med_complex, result[i])

        output = result.movedim(0, ax_dim)

        track_meta = is_tracking_meta()
        new_metadata = x.metadata.copy() if track_meta else x.metadata
        if track_meta:
            new_metadata.transforms.append(
                TransformRecord(
                    name="HampelFilter",
                    params={
                        "axis": self.axis,
                        "window_size": self.window_size,
                        "threshold": self.threshold,
                    },
                    timestamp=time.time(),
                )
            )

        return RadioTensor(
            data=output,
            axis_schema=x.axis_schema,
            metadata=new_metadata,
        )


@registered_operator(
    required_axes=[],
    required_meta=[],
    description=(
        "Interpolate sparse pilot-grouped WiFi CSI onto the "
        "reader's canonical dense subcarrier grid."
    ),
)
class PilotSubcarrierInterpolate(BaseTransform):
    """Repair selected pilot/null positions on a copy of the existing subcarrier grid.

    The axis is not densified and source tensor storage is not modified. Real
    values are interpolated directly; complex values use magnitude and unwrapped
    phase interpolation.
    """

    def __init__(
        self,
        axis_name: str = "subc",
        method: str = "linear",
        repair_indices: tuple[int, ...] | list[int] | None = None,
        metadata_key: str | None = "pilot_indices",
    ) -> None:
        """Configure explicitly selected subcarrier repairs.

        Args:
            axis_name (str, optional): Subcarrier axis. Default: ``"subc"``.
            method (str, optional): ``"linear"`` with at least two known points or
                ``"cubic"`` with at least four. Default: ``"linear"``.
            repair_indices (tuple[int, ...] or list[int], optional): Zero-based storage
                positions to repair; overrides metadata, including when empty.
            metadata_key (str, optional): Extra-metadata key used when explicit positions
                are omitted. ``None`` disables lookup. Default: ``"pilot_indices"``.

        Raises:
            ValueError: If interpolation method is unsupported.
        """
        super().__init__()
        if method not in {"cubic", "linear"}:
            raise ValueError("PilotSubcarrierInterpolate only supports method='cubic' or 'linear'")
        self.axis_name = axis_name
        self.method = method
        self.repair_indices = None if repair_indices is None else tuple(repair_indices)
        self.metadata_key = None if metadata_key is None else str(metadata_key)

    @property
    def input_contract(self) -> AxisContract:
        """Require the configured subcarrier axis."""
        return AxisContract(
            required_axes=[self.axis_name],
        )

    @property
    def output_contract(self) -> AxisContract:
        """Preserve the existing subcarrier axis and size."""
        return AxisContract(
            required_axes=[self.axis_name],
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Interpolate selected grid positions from the remaining subcarriers.

        Args:
            x (RadioTensor): Real or complex signal. When repairs are requested, the
                requested method's minimum number of known subcarriers must remain.

        Returns:
            RadioTensor: Copied or newly materialized data with unchanged shape and
                schema. Complex interpolation uses unwrapped radians and magnitudes;
                edge repairs extrapolate from nearest known points. Metadata is copied
                and records repair positions and strategy even if no repairs are needed.
        """
        subc_dim = x.get_axis_index(self.axis_name)
        values = x.as_tensor().movedim(subc_dim, -1).contiguous()
        repair_indices = _resolve_repair_indices(
            metadata=x.metadata,
            subc_count=values.shape[-1],
            explicit_indices=self.repair_indices,
            metadata_key=self.metadata_key,
        )

        if not repair_indices:
            data = x.as_tensor().clone()
        else:
            known_count = values.shape[-1] - len(repair_indices)
            minimum = 2 if self.method == "linear" else 4
            if known_count < minimum:
                raise ValueError(
                    f"PilotSubcarrierInterpolate method={self.method!r} requires at least "
                    f"{minimum} known subcarriers, got {known_count}"
                )
            flat = values.reshape(-1, values.shape[-1])
            source_x = torch.arange(values.shape[-1], device=values.device, dtype=torch.float64)
            repair_idx_tensor = torch.tensor(repair_indices, device=values.device, dtype=torch.long)
            repair_x = repair_idx_tensor.to(dtype=torch.float64)
            known_mask = torch.ones(values.shape[-1], device=values.device, dtype=torch.bool)
            known_mask[repair_idx_tensor] = False
            known_x = source_x[known_mask]
            repaired = flat.clone()
            if repaired.is_complex():
                magnitude = repaired.abs().to(torch.float64)
                phase = _unwrap_phase_rows(torch.angle(repaired).to(torch.float64))
                repaired_magnitude = _interp_rows(
                    known_x,
                    magnitude[..., known_mask],
                    repair_x,
                    self.method,
                )
                repaired_phase = _interp_rows(
                    known_x,
                    phase[..., known_mask],
                    repair_x,
                    self.method,
                )
                complex_updates = torch.polar(
                    repaired_magnitude.to(repaired.real.dtype),
                    repaired_phase.to(repaired.real.dtype),
                ).to(repaired.dtype)
                repaired[..., repair_idx_tensor] = complex_updates
                strategy = "magnitude_phase_unwrap"
            else:
                repaired[..., repair_idx_tensor] = _interp_rows(
                    known_x,
                    repaired[..., known_mask].to(torch.float64),
                    repair_x,
                    self.method,
                ).to(repaired.dtype)
                strategy = "amplitude_only"

            data = repaired.reshape(values.shape).movedim(-1, subc_dim).contiguous()

        metadata = x.metadata.copy()
        metadata.extra["pilot_interpolated"] = bool(repair_indices) or bool(
            metadata.extra.get("pilot_interpolated", False)
        )
        metadata.extra["pilot_interpolation"] = {
            "pilot_indices": list(repair_indices),
            "method": self.method,
            "metadata_key": self.metadata_key,
            "strategy": strategy
            if repair_indices
            else ("magnitude_phase_unwrap" if x.as_tensor().is_complex() else "amplitude_only"),
            "interpolated": bool(repair_indices),
            "reader_id": metadata.reader_id,
            "capture_device": metadata.capture_device,
            "bandwidth": metadata.bandwidth,
            "subc_count": int(values.shape[-1]),
        }
        metadata.add_transform(
            "PilotSubcarrierInterpolate",
            {
                "axis_name": self.axis_name,
                "method": self.method,
                "metadata_key": self.metadata_key,
                "pilot_indices": list(repair_indices),
            },
            consumed_axes=[self.axis_name],
            produced_axes=[self.axis_name],
            derivation=(
                "Repair pilot/null subcarriers in-place using amplitude interpolation for "
                "real inputs and amplitude plus unwrapped-phase interpolation for complex inputs."
            ),
        )

        axis_metadata = dict(x.axis_schema.axis_metadata)
        schema = (
            AxisSchema(x.axis_schema.axes, axis_metadata=axis_metadata)
            if axis_metadata
            else x.axis_schema
        )

        return RadioTensor(data=data, axis_schema=schema, metadata=metadata)


__all__ = [
    "AdjacentRxConjugate",
    "HampelFilter",
    "PilotSubcarrierInterpolate",
    "SubcarrierL1Normalize",
    "TemporalFilter",
]
