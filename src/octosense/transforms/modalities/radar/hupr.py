"""HuPR raw heatmap and tensor adapters shared by case2 HuPR helpers."""

from __future__ import annotations

from collections.abc import Callable
from typing import Literal

import numpy as np
import torch
import torch.nn as nn
from numpy.typing import NDArray

from octosense.core.contracts import AxisContract
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator

HuPRFormat = Literal["polar", "cartesian", "complex", "magnitude"]
HuPRModelInputShape = Literal["BCHW", "BLC", "BLC-2", "BTCHW", "B2CNFT"]
HuPRNonMagnitudeFormat = Literal["polar", "cartesian", "complex"]
ComplexArray = NDArray[np.complex64]

DEFAULT_NUM_RX = 4
DEFAULT_NUM_ADC_SAMPLES = 256
DEFAULT_NUM_CHIRPS_PER_FRAME = 64 * 3
DEFAULT_PROC_CHIRPS = 64
DEFAULT_GROUP_CHIRPS = 4
DEFAULT_ADC_RATIO = 4
DEFAULT_NUM_ANGLE_BINS = DEFAULT_NUM_ADC_SAMPLES // DEFAULT_ADC_RATIO
DEFAULT_NUM_ELEVATION_BINS = 8
DEFAULT_OUTPUT_CHIRPS = DEFAULT_PROC_CHIRPS // DEFAULT_GROUP_CHIRPS


def _copy_metadata_for_axes(
    metadata: SignalMetadata, axes: tuple[str, ...], *, consumed_axes: tuple[str, ...] = ()
) -> SignalMetadata:
    copied = metadata.copy()
    removed = {dim for coord in copied.coords.values() for dim in coord.validated_dims()} - set(
        axes
    )
    copied.drop_coords_for_axes(removed | set(consumed_axes), "HuPR representation consumes axes")
    return copied


def remove_static_clutter(input_val: ComplexArray, *, axis: int = 0) -> ComplexArray:
    """Apply the HuPR source mean-subtraction routine and return complex64 data.

    Args:
        input_val (numpy.ndarray): Complex radar array.
        axis (int, optional): Axis exchanged with dimension zero. Default: ``0``.
            The supported HuPR path uses zero. For other axes the historical
            routine computes the mean after swapping back, so it is not a general
            axis-wise demeaning implementation and may fail broadcasting.

    Returns:
        numpy.ndarray: Complex64 mean-subtracted array in the source dimension order.
    """
    reordering = np.arange(len(input_val.shape))
    reordering[0] = axis
    reordering[axis] = 0
    input_val = input_val.transpose(reordering)
    mean = input_val.transpose(reordering).mean(0)
    output_val = input_val - np.expand_dims(mean, axis=0)
    return np.asarray(output_val.transpose(reordering), dtype=np.complex64)


def postprocess_fft3d(data_fft: ComplexArray) -> ComplexArray:
    """Shift two FFT axes, rotate storage order, and reverse the angular axes.

    Args:
        data_fft (numpy.ndarray): Three-dimensional complex array.

    Returns:
        numpy.ndarray: Complex64 output after shifting axes 0/1, transposing to
            ``(2, 0, 1)``, and flipping output axes 1/2. Storage may be noncontiguous.
    """
    data_fft = np.fft.fftshift(data_fft, axes=(0, 1))
    data_fft = np.transpose(data_fft, (2, 0, 1))
    data_fft = np.flip(data_fft, axis=(1, 2))
    return np.asarray(data_fft, dtype=np.complex64)


def generate_hupr_heatmap(
    frame: ComplexArray,
    *,
    num_rx: int = DEFAULT_NUM_RX,
    num_chirp: int = DEFAULT_NUM_CHIRPS_PER_FRAME,
    num_adc_samples: int = DEFAULT_NUM_ADC_SAMPLES,
    idx_proc_chirp: int = DEFAULT_PROC_CHIRPS,
    num_group_chirp: int = DEFAULT_GROUP_CHIRPS,
    adc_ratio: int = DEFAULT_ADC_RATIO,
    num_angle_bins: int = DEFAULT_NUM_ANGLE_BINS,
    num_ele_bins: int = DEFAULT_NUM_ELEVATION_BINS,
) -> ComplexArray:
    """Generate the source-defined HuPR complex radar heatmap on CPU.

    Args:
        frame (numpy.ndarray): Complex ADC frame shaped ``(rx, chirp, adc)``.
        num_rx (int, optional): Receiver count. Default: ``4``.
        num_chirp (int, optional): Interleaved chirp count. Default: ``192``.
        num_adc_samples (int, optional): Samples per chirp. Default: ``256``.
        idx_proc_chirp (int, optional): Chirps retained per TX group. Default: ``64``.
        num_group_chirp (int, optional): Divisor controlling the central Doppler
            group width. Default: ``4``.
        adc_ratio (int, optional): Divisor of ADC count for range selection. Default: ``4``.
        num_angle_bins (int, optional): Padded azimuth FFT size. Default: ``64``.
        num_ele_bins (int, optional): Padded elevation FFT size. Default: ``8``.

    Returns:
        numpy.ndarray: Complex64 heatmap with axes for grouped chirps, reduced
            ADC bins, angle bins, and elevation bins. The first two sizes are
            ``idx_proc_chirp // num_group_chirp`` and ``num_adc_samples // adc_ratio``;
            the last two are ``num_angle_bins`` and ``num_ele_bins``. Defaults
            yield ``(16, 64, 64, 8)``. Source data is not mutated.

    Note:
        The source algorithm assumes three interleaved TX groups and selects the
        fixed descending ADC-bin list 94 through 31. Parameters must remain
        compatible with these assumptions; this is not a generic radar FFT routine.
    """
    data_radar = np.empty((num_rx * 2, idx_proc_chirp, num_adc_samples), dtype=np.complex64)
    data_radar[:num_rx] = frame[:num_rx, 0:num_chirp:3, :num_adc_samples]
    data_radar[num_rx:] = frame[:num_rx, 2:num_chirp:3, :num_adc_samples]
    data_radar2 = np.asarray(frame[:num_rx, 1:num_chirp:3, :num_adc_samples], dtype=np.complex64)

    data_radar = data_radar - data_radar.mean(axis=1, keepdims=True)
    data_radar2 = data_radar2 - data_radar2.mean(axis=1, keepdims=True)

    chirp_pad = idx_proc_chirp // num_group_chirp
    c_start = idx_proc_chirp // 2 - chirp_pad // 2
    c_end = idx_proc_chirp // 2 + chirp_pad // 2
    reduced_adc = num_adc_samples // adc_ratio
    idx_adc_specific = np.arange(94, 94 - reduced_adc, -1)

    f1 = np.fft.fftshift(np.fft.fft2(data_radar, axes=(-2, -1)), axes=-2)[
        :, c_start:c_end, idx_adc_specific
    ]
    f2 = np.fft.fftshift(np.fft.fft2(data_radar2, axes=(-2, -1)), axes=-2)[
        :, c_start:c_end, idx_adc_specific
    ]

    data_merge = np.zeros(
        (num_ele_bins, num_angle_bins, chirp_pad, reduced_adc), dtype=np.complex64
    )
    data_merge[0, : num_rx * 2] = f1
    data_merge[1, 2 : 2 + num_rx] = f2

    data_merge[:, 2 : 2 + num_rx] = np.fft.fft(data_merge[:, 2 : 2 + num_rx], axis=0)
    angle_fft = np.fft.fft(data_merge, axis=1)

    shifted = np.fft.fftshift(angle_fft, axes=(0, 1))
    out = np.flip(np.transpose(shifted, (2, 3, 1, 0)), axis=(2, 3))
    return np.ascontiguousarray(out, dtype=np.complex64)


def generate_hupr_radar_map_2d(
    frame: ComplexArray,
    *,
    num_rx: int = DEFAULT_NUM_RX,
    num_chirp: int = DEFAULT_NUM_CHIRPS_PER_FRAME,
    num_adc_samples: int = DEFAULT_NUM_ADC_SAMPLES,
    idx_proc_chirp: int = DEFAULT_PROC_CHIRPS,
    num_group_chirp: int = DEFAULT_GROUP_CHIRPS,
    adc_ratio: int = DEFAULT_ADC_RATIO,
    num_angle_bins: int = DEFAULT_NUM_ANGLE_BINS,
    num_ele_bins: int = DEFAULT_NUM_ELEVATION_BINS,
) -> ComplexArray:
    """Compute the Doppler-averaged ``(64, 64, 8)`` complex HuPR radar map directly from raw ADC.

    Mathematically equivalent to ``generate_hupr_heatmap(frame).mean(axis=0)`` by
    linearity of the elevation/azimuth FFTs, while performing 16x fewer angular FFTs.
    """
    data_radar = np.empty((num_rx * 2, idx_proc_chirp, num_adc_samples), dtype=np.complex64)
    data_radar[:num_rx] = frame[:num_rx, 0:num_chirp:3, :num_adc_samples]
    data_radar[num_rx:] = frame[:num_rx, 2:num_chirp:3, :num_adc_samples]
    data_radar2 = np.asarray(frame[:num_rx, 1:num_chirp:3, :num_adc_samples], dtype=np.complex64)

    data_radar = data_radar - data_radar.mean(axis=1, keepdims=True)
    data_radar2 = data_radar2 - data_radar2.mean(axis=1, keepdims=True)

    chirp_pad = idx_proc_chirp // num_group_chirp
    c_start = idx_proc_chirp // 2 - chirp_pad // 2
    c_end = idx_proc_chirp // 2 + chirp_pad // 2
    reduced_adc = num_adc_samples // adc_ratio
    idx_adc_specific = np.arange(94, 94 - reduced_adc, -1)

    f1 = np.fft.fftshift(np.fft.fft2(data_radar, axes=(-2, -1)), axes=-2)[
        :, c_start:c_end, idx_adc_specific
    ].mean(axis=1)
    f2 = np.fft.fftshift(np.fft.fft2(data_radar2, axes=(-2, -1)), axes=-2)[
        :, c_start:c_end, idx_adc_specific
    ].mean(axis=1)

    data_merge = np.zeros((num_ele_bins, num_angle_bins, reduced_adc), dtype=np.complex64)
    data_merge[0, : num_rx * 2] = f1
    data_merge[1, 2 : 2 + num_rx] = f2

    data_merge[:, 2 : 2 + num_rx] = np.fft.fft(data_merge[:, 2 : 2 + num_rx], axis=0)
    angle_fft = np.fft.fft(data_merge, axis=1)

    shifted = np.fft.fftshift(angle_fft, axes=(0, 1))
    out = np.flip(np.transpose(shifted, (2, 1, 0)), axis=(1, 2))
    return np.ascontiguousarray(out, dtype=np.complex64)


def stack_hupr_radar_maps(horizontal: ComplexArray, vertical: ComplexArray) -> ComplexArray:
    """Stack HuPR horizontal/vertical complex radar maps before representation bridges."""

    return np.stack([horizontal, vertical], axis=-1).astype(np.complex64, copy=False)


def parse_hupr_preload_representation(
    representation: str,
) -> tuple[HuPRModelInputShape, HuPRFormat] | None:
    """Parse a recognized HuPR RF-CRATE representation identifier.

    Args:
        representation (str): Case-insensitive ID with ``hupr_rfcrate_`` prefix;
            surrounding whitespace is ignored.

    Returns:
        tuple or None: ``(model_input_shape, data_format)`` for recognized IDs,
            otherwise ``None``. Magnitude is supported only for BCHW.
    """
    prefix = "hupr_rfcrate_"
    candidate = representation.strip().lower()
    if not candidate.startswith(prefix):
        return None
    suffix = candidate[len(prefix) :]
    if suffix == "bchw_magnitude":
        return "BCHW", "magnitude"
    shape_aliases: dict[str, HuPRModelInputShape] = {
        "bchw": "BCHW",
        "blc": "BLC",
        "blc_2": "BLC-2",
        "btchw": "BTCHW",
        "b2cnft": "B2CNFT",
    }
    data_formats: tuple[HuPRNonMagnitudeFormat, ...] = ("polar", "cartesian", "complex")
    for shape_key, shape in shape_aliases.items():
        for data_format in data_formats:
            token = f"{shape_key}_{data_format}"
            if suffix == token:
                return shape, data_format
    return None


def _hupr_radar_map_as_model_tensor(
    radar_map: np.ndarray | torch.Tensor,
    *,
    data_format: HuPRFormat,
    model_input_shape: HuPRModelInputShape,
) -> torch.Tensor:
    tensor = torch.as_tensor(radar_map, dtype=torch.complex64)
    if tensor.ndim != 4:
        raise ValueError(
            "HuPR RF-CRATE representation expects shape "
            "(range, azimuth, elevation, sensor), "
            f"got {tuple(tensor.shape)}."
        )
    if tuple(tensor.shape) != (64, 64, 8, 2):
        raise ValueError(
            f"HuPR RF-CRATE representation expects shape (64, 64, 8, 2), got {tuple(tensor.shape)}."
        )
    if data_format == "magnitude":
        tensor = torch.abs(tensor)
    elif data_format == "polar":
        tensor = torch.stack((torch.abs(tensor), torch.angle(tensor)), dim=-1)
    elif data_format == "cartesian":
        tensor = torch.stack((tensor.real, tensor.imag), dim=-1)
    elif data_format == "complex":
        pass
    else:
        raise ValueError(f"Unsupported HuPR data_format {data_format!r}.")

    if data_format == "magnitude":
        if model_input_shape != "BCHW":
            raise ValueError("HuPR magnitude format only supports BCHW.")
        return tensor.permute(3, 2, 0, 1).reshape(16, 64, 64).contiguous().float()

    if data_format in {"polar", "cartesian"}:
        if model_input_shape == "BCHW":
            return (
                tensor.reshape(
                    tensor.shape[0],
                    tensor.shape[1],
                    tensor.shape[2] * tensor.shape[3] * tensor.shape[4],
                )
                .permute(2, 0, 1)
                .contiguous()
                .float()
            )
        if model_input_shape == "BLC":
            return (
                tensor.reshape(
                    tensor.shape[0],
                    tensor.shape[1] * tensor.shape[2] * tensor.shape[3] * tensor.shape[4],
                )
                .contiguous()
                .float()
            )
        if model_input_shape == "BLC-2":
            return (
                tensor.reshape(
                    tensor.shape[0] * tensor.shape[1],
                    tensor.shape[2] * tensor.shape[3] * tensor.shape[4],
                )
                .contiguous()
                .float()
            )
        if model_input_shape == "BTCHW":
            return (
                tensor.reshape(
                    tensor.shape[0],
                    tensor.shape[1],
                    tensor.shape[2],
                    tensor.shape[3] * tensor.shape[4],
                )
                .permute(0, 3, 1, 2)
                .contiguous()
                .float()
            )
        if model_input_shape == "B2CNFT":
            return tensor.permute(4, 2, 3, 1, 0).contiguous().float()
        raise ValueError(f"Unsupported HuPR model_input_shape {model_input_shape!r}.")

    if model_input_shape != "BCHW":
        raise ValueError(
            "HuPR complex format only supports RF-CRATE BCHW conversion; "
            f"got {model_input_shape!r}."
        )
    return (
        tensor.reshape(tensor.shape[0], tensor.shape[1], tensor.shape[2] * tensor.shape[3])
        .permute(2, 0, 1)
        .contiguous()
    )


def hupr_radar_map_to_model_tensor(
    radar_map: np.ndarray | torch.Tensor,
    *,
    data_format: HuPRFormat,
    model_input_shape: HuPRModelInputShape,
) -> torch.Tensor:
    """Compatibility wrapper for legacy tests; prefer RadioTensor bridges."""

    return _hupr_radar_map_as_model_tensor(
        radar_map,
        data_format=data_format,
        model_input_shape=model_input_shape,
    )


def hupr_representation_shape(
    *,
    model_input_shape: HuPRModelInputShape,
    data_format: HuPRFormat,
) -> tuple[int, ...]:
    """Compute the per-sample shape of a HuPR RF-CRATE representation.

    Args:
        model_input_shape (str): BCHW, BLC, BLC-2, BTCHW, or B2CNFT layout name.
        data_format (str): Complex, polar, cartesian, or BCHW-only magnitude format.

    Returns:
        tuple[int, ...]: Shape obtained by converting a canonical ``(64, 64, 8, 2)``
            complex map. No extra batch dimension is introduced.

    Raises:
        ValueError: If layout or format is unsupported.
    """
    exemplar = np.zeros((64, 64, 8, 2), dtype=np.complex64)
    return tuple(
        int(dim)
        for dim in _hupr_radar_map_as_model_tensor(
            exemplar,
            data_format=data_format,
            model_input_shape=model_input_shape,
        ).shape
    )


def _rfcrate_axes_for_shape(
    *,
    model_input_shape: HuPRModelInputShape,
) -> tuple[str, ...]:
    if model_input_shape == "BCHW":
        return ("channel", "height", "width")
    if model_input_shape in {"BLC", "BLC-2"}:
        return ("time", "feature")
    if model_input_shape == "BTCHW":
        return ("time", "channel", "height", "width")
    if model_input_shape == "B2CNFT":
        return ("component", "elevation", "sensor", "azimuth", "range")
    raise ValueError(f"Unsupported HuPR model_input_shape {model_input_shape!r}.")


def _set_hupr_rfcrate_coords(
    metadata: SignalMetadata,
    *,
    axes: tuple[str, ...],
    shape: tuple[int, ...],
) -> None:
    units = {
        "channel": "representation_channel",
        "height": "range_bin",
        "width": "azimuth_bin",
        "time": "sequence_index",
        "feature": "representation_feature",
        "component": "real_imag_or_polar_component",
        "elevation": "elevation_bin",
        "sensor": "sensor_index",
        "view": "view_index",
        "azimuth": "azimuth_bin",
        "range": "range_bin",
    }
    metadata.drop_coords_for_axes(axes, "HuPR representation redefines coordinate semantics")
    for axis_name, size in zip(axes, shape, strict=True):
        metadata.set_coord(axis_name, np.arange(int(size), dtype=np.int64), unit=units[axis_name])


def _set_hupr_representation_signal_runtime(
    metadata: SignalMetadata,
    *,
    representation_id: str,
) -> None:
    source_signal_runtime = metadata.signal_runtime
    source_signal_semantic_id = (
        source_signal_runtime.semantic_id if source_signal_runtime is not None else None
    )
    metadata.signal_runtime = None
    provenance = {"source": "RF-CRATE-V2 Datasets/HuPR.py"}
    if source_signal_semantic_id is not None:
        provenance["source_signal_semantic_id"] = source_signal_semantic_id
    metadata.set_signal_runtime_binding(
        f"mmwave.hupr.{representation_id.removeprefix('hupr_')}",
        exported_name="signal",
        status="ready",
        representation_id=representation_id,
        provenance=provenance,
    )


def hupr_radar_map_to_radiotensor(
    radar_map: np.ndarray | torch.Tensor,
    *,
    data_format: HuPRFormat,
    model_input_shape: HuPRModelInputShape,
    metadata: SignalMetadata,
    representation_id: str | None = None,
) -> RadioTensor:
    """Convert a HuPR radar map with explicit RF-CRATE representation metadata."""

    data = _hupr_radar_map_as_model_tensor(
        radar_map,
        data_format=data_format,
        model_input_shape=model_input_shape,
    )
    return hupr_model_tensor_to_radiotensor(
        data,
        data_format=data_format,
        model_input_shape=model_input_shape,
        metadata=metadata,
        representation_id=representation_id,
    )


def hupr_model_tensor_to_radiotensor(
    tensor: torch.Tensor,
    *,
    data_format: HuPRFormat,
    model_input_shape: HuPRModelInputShape,
    metadata: SignalMetadata,
    representation_id: str | None = None,
) -> RadioTensor:
    """Attach HuPR RF-CRATE semantic metadata to an already materialized tensor."""

    data = tensor.contiguous()
    axes = _rfcrate_axes_for_shape(model_input_shape=model_input_shape)
    if data.ndim != len(axes):
        raise ValueError(
            "HuPR RF-CRATE tensor rank does not match its model_input_shape: "
            f"shape={tuple(data.shape)}, axes={axes}."
        )
    output_metadata = _copy_metadata_for_axes(metadata, axes)
    _set_hupr_rfcrate_coords(
        output_metadata,
        axes=axes,
        shape=tuple(int(dim) for dim in data.shape),
    )
    resolved_representation_id = representation_id or (
        f"hupr_rfcrate_{model_input_shape.lower().replace('-', '_')}_{data_format}"
    )
    output_metadata.extra["rfcrate_representation"] = {
        "id": resolved_representation_id,
        "source_axes": ["range", "azimuth", "elevation", "sensor"],
        "output_axes": list(axes),
        "data_format": data_format,
        "model_input_shape": model_input_shape,
        "dtype": str(data.dtype).replace("torch.", ""),
    }
    if is_tracking_meta():
        output_metadata.add_transform(
            resolved_representation_id,
            params={"format": data_format, "model_input_shape": model_input_shape},
            consumed_axes=["range", "azimuth", "elevation", "sensor"],
            produced_axes=list(axes),
            derivation=(
                "RF-CRATE HuPR_data_shape_converter represented as an OctoSense RadioTensor bridge."
            ),
        )
    _set_hupr_representation_signal_runtime(
        output_metadata,
        representation_id=resolved_representation_id,
    )
    return RadioTensor(data=data, axis_schema=AxisSchema(axes), metadata=output_metadata)


def normalize_spatial_channels(channels: torch.Tensor, *, epsilon: float = 1e-8) -> torch.Tensor:
    """Min-max scale then sample-z-score each channel's spatial values.

    Args:
        channels (torch.Tensor): Real tensor shaped ``(channel, H, W)``.
        epsilon (float, optional): Lower bound for range and standard-deviation
            denominators. Default: ``1e-8``.

    Returns:
        torch.Tensor: Same-shaped normalized values without mutating the input.
            Standard deviation uses correction one; a singleton spatial plane can
            therefore produce undefined statistics.

    Raises:
        ValueError: If input is not three-dimensional.
    """
    if channels.ndim != 3:
        raise ValueError(f"Expected [channel, H, W], got {tuple(channels.shape)}")
    flattened = channels.reshape(channels.shape[0], -1)
    min_values = flattened.min(dim=1).values.view(-1, 1, 1)
    zeroed = channels - min_values
    max_values = zeroed.reshape(zeroed.shape[0], -1).max(dim=1).values.view(-1, 1, 1)
    normalized = zeroed / max_values.clamp_min(epsilon)
    flattened = normalized.reshape(normalized.shape[0], -1)
    std, mean = torch.std_mean(flattened, dim=1, unbiased=True)
    return (normalized - mean.view(-1, 1, 1)) / std.clamp_min(epsilon).view(-1, 1, 1)


class _HuPRMap(nn.Module):
    def __init__(self, fn: Callable[..., object]) -> None:
        super().__init__()
        self._fn = fn

    def forward(self, sample: object) -> object:
        return self._fn(sample)


def select_view(
    view_name: str,
    *,
    view_to_index: dict[str, int],
) -> nn.Module:
    """Build a module selecting one named HuPR view from a RadioTensor.

    Args:
        view_name (str): View key present in ``view_to_index``.
        view_to_index (dict[str, int]): View name to index mapping.

    Returns:
        nn.Module: Selector that removes the ``view`` axis, copies metadata,
            slices coordinates, and records ``selected_view``.

    Raises:
        KeyError: If the requested view is absent from the mapping.
    """
    view_index = view_to_index[view_name]

    def _forward(sample: RadioTensor) -> RadioTensor:
        axis = sample.get_axis_index("view")
        data = sample.as_tensor().select(axis, view_index)
        axes = tuple(axis_name for axis_name in sample.axis_schema.axes if axis_name != "view")
        metadata = sample.metadata.copy()
        metadata.slice_coords({"view": view_index})
        metadata.extra["selected_view"] = view_name
        return RadioTensor(data=data, axis_schema=AxisSchema(axes), metadata=metadata)

    return _HuPRMap(_forward)


def take_center_frames(
    *,
    num_frames: int,
) -> nn.Module:
    """Build a module retaining a centered contiguous group of processing frames.

    Args:
        num_frames (int): Number of frames, no larger than the source dimension.

    Returns:
        nn.Module: RadioTensor transform that selects the named ``proc_chirp``
            axis, renames it ``frame``, and copies and slices metadata coordinates.
    """

    def _forward_radiotensor(sample: RadioTensor) -> RadioTensor:
        sample_axis = sample.get_axis_index("proc_chirp")
        start = sample.shape[sample_axis] // 2 - num_frames // 2
        indexes = torch.arange(start, start + num_frames, device=sample.as_tensor().device)
        data = sample.as_tensor().index_select(sample_axis, indexes)
        axes = list(sample.axis_schema.axes)
        axes[sample_axis] = "frame"
        axis_names = tuple(axes)
        metadata = sample.metadata.copy()
        metadata.slice_coords({"proc_chirp": slice(start, start + num_frames)})
        metadata.rename_coord_dims({"proc_chirp": "frame"})
        return RadioTensor(
            data=data,
            axis_schema=AxisSchema(axis_names),
            metadata=metadata,
        )

    return _HuPRMap(_forward_radiotensor)


def _hupr_rfcrate_bchw_tensor(sample: torch.Tensor) -> torch.Tensor:
    if sample.ndim != 4:
        raise ValueError(f"HuPR RF-CRATE BCHW expects [64, 64, 8, 2], got {tuple(sample.shape)}")
    if tuple(sample.shape) != (64, 64, 8, 2):
        raise ValueError(f"HuPR RF-CRATE BCHW expects [64, 64, 8, 2], got {tuple(sample.shape)}")
    if not torch.is_complex(sample):
        raise TypeError("HuPR RF-CRATE BCHW expects complex-valued input.")
    return _hupr_radar_map_as_model_tensor(
        sample,
        data_format="complex",
        model_input_shape="BCHW",
    )


_HUPR_RADAR_MAP_AXIS_VARIANTS: tuple[tuple[str, ...], ...] = (
    ("range", "azimuth", "elevation", "view"),
    ("range", "azimuth", "elevation", "sensor"),
)


def _hupr_rfcrate_bchw_complex_radiotensor(sample: RadioTensor) -> RadioTensor:
    """Apply the metadata-aware HuPR RF-CRATE bridge to a semantic sample."""

    ready_axes = ("channel", "height", "width")
    if sample.axis_schema.axes == ready_axes:
        representation = sample.metadata.extra.get("rfcrate_representation", {})
        if (
            isinstance(representation, dict)
            and representation.get("id") == "hupr_rfcrate_bchw_complex"
        ):
            if tuple(sample.shape) != (16, 64, 64):
                raise ValueError(
                    "Preconverted HuPR RF-CRATE BCHW sample must have shape "
                    f"(16, 64, 64), got {tuple(sample.shape)}."
                )
            if not torch.is_complex(sample.as_tensor()):
                raise TypeError("Preconverted HuPR RF-CRATE BCHW sample must be complex-valued.")
            return sample
    if sample.axis_schema.axes not in _HUPR_RADAR_MAP_AXIS_VARIANTS:
        raise ValueError(
            "HuPR RF-CRATE BCHW expects axes ('range', 'azimuth', 'elevation', 'view') "
            "or ('range', 'azimuth', 'elevation', 'sensor'), "
            f"got {sample.axis_schema.axes!r}."
        )
    source_axes = sample.axis_schema.axes
    data = _hupr_rfcrate_bchw_tensor(sample.as_tensor())
    axes = ("channel", "height", "width")
    metadata = _copy_metadata_for_axes(sample.metadata, axes)
    metadata.set_coord("channel", np.arange(16, dtype=np.int64), unit="elevation_sensor")
    metadata.set_coord("height", np.arange(64, dtype=np.int64), unit="range_bin")
    metadata.set_coord("width", np.arange(64, dtype=np.int64), unit="azimuth_bin")
    metadata.extra["rfcrate_representation"] = {
        "id": "hupr_rfcrate_bchw_complex",
        "source_axes": list(source_axes),
        "output_axes": list(axes),
        "channel_layout": "elevation major, sensor minor",
        "dtype": "complex64",
    }
    if is_tracking_meta():
        metadata.add_transform(
            "hupr_rfcrate_bchw_complex",
            params={"format": "complex", "model_input_shape": "BCHW"},
            consumed_axes=list(source_axes),
            produced_axes=list(axes),
            derivation=(
                "RF-CRATE HuPR_data_shape_converter for format=complex, model_input_shape=BCHW."
            ),
        )
    _set_hupr_representation_signal_runtime(
        metadata,
        representation_id="hupr_rfcrate_bchw_complex",
    )
    return RadioTensor(
        data=data,
        axis_schema=AxisSchema(axes),
        metadata=metadata,
    )


def hupr_rfcrate_bchw_complex() -> nn.Module:
    """Convert HuPR complex radar maps to RF-CRATE's complex BCHW sample contract."""

    return _HuPRMap(_hupr_rfcrate_bchw_complex_radiotensor)


@registered_operator(
    required_axes=["range", "azimuth", "elevation"],
    description="Convert HuPR complex radar maps to RF-CRATE BCHW complex layout.",
)
class HuPRRFCRateBCHWComplex(BaseTransform):
    """Spec-serializable HuPR RF-CRATE BCHW complex transform."""

    def __init__(self) -> None:
        """Initialize the serializable HuPR BCHW bridge."""
        super().__init__()

    @property
    def input_contract(self) -> AxisContract:
        """Require complex range/azimuth/elevation radar maps with view or legacy sensor axis."""
        return AxisContract(
            required_axes=["range", "azimuth", "elevation"],
            dtype_constraint="complex",
        )

    @property
    def output_contract(self) -> AxisContract:
        """Replace the radar-map axes by channel, height, and width."""
        return AxisContract(
            add_axes=["channel", "height", "width"],
            remove_axes=["range", "azimuth", "elevation", "view", "sensor"],
            dtype_constraint="complex",
        )

    def forward(self, sample: RadioTensor) -> RadioTensor:
        """Convert the canonical HuPR radar map to the RF-CRATE complex image layout.

        Args:
            sample (RadioTensor): Complex ``(64, 64, 8, 2)`` map stored in exact
                range/azimuth/elevation/(view|sensor) order.

        Returns:
            RadioTensor: Contiguous complex64 ``(16, 64, 64)`` with elevation-major,
                sensor-minor channels. Metadata is copied and rewritten with explicit
                representation identity and index-based model coordinates.

        Raises:
            ValueError: If shape or source axes are incompatible.
            TypeError: If data is not complex.
        """
        return _hupr_rfcrate_bchw_complex_radiotensor(sample)

    def to_dict(self) -> dict[str, object]:
        """Serialize the registered operator ID and empty parameter map."""
        return {
            "operator_id": "HuPRRFCRateBCHWComplex",
            "params": {},
        }


@registered_operator(
    required_axes=["view", "rx", "chirp", "adc"],
    description="Convert paired HuPR raw ADC frames into RF-CRATE model input layouts.",
)
class HuPRRawADCToRFCRate(BaseTransform):
    """Spec-serializable HuPR raw ADC to RF-CRATE pose tensor transform."""

    def __init__(
        self,
        *,
        data_format: HuPRFormat = "polar",
        model_input_shape: HuPRModelInputShape = "BCHW",
    ) -> None:
        super().__init__()
        self.data_format: HuPRFormat = data_format
        self.model_input_shape: HuPRModelInputShape = model_input_shape

    @property
    def input_contract(self) -> AxisContract:
        return AxisContract(
            required_axes=["view", "rx", "chirp", "adc"],
            dtype_constraint="complex",
        )

    @property
    def output_contract(self) -> AxisContract:
        return AxisContract(
            add_axes=list(_rfcrate_axes_for_shape(model_input_shape=self.model_input_shape)),
            remove_axes=["view", "rx", "chirp", "adc"],
        )

    def forward(self, sample: RadioTensor) -> RadioTensor:
        expected_axes = ("view", "rx", "chirp", "adc")
        if sample.axis_schema.axes != expected_axes:
            raise ValueError(
                f"HuPRRawADCToRFCRate expects axes {expected_axes!r}, "
                f"got {sample.axis_schema.axes!r}."
            )
        raw = np.asarray(sample.as_tensor().detach().cpu().numpy(), dtype=np.complex64)
        if raw.ndim != 4 or raw.shape[0] != 2:
            raise ValueError(
                "HuPRRawADCToRFCRate expects paired (2, rx, chirp, "
                f"adc) input, got {tuple(raw.shape)}."
            )
        hori = generate_hupr_radar_map_2d(raw[0])
        vert = generate_hupr_radar_map_2d(raw[1])
        radar_map = stack_hupr_radar_maps(hori, vert)
        return hupr_radar_map_to_radiotensor(
            radar_map,
            data_format=self.data_format,
            model_input_shape=self.model_input_shape,
            metadata=sample.metadata,
        )

    def to_dict(self) -> dict[str, object]:
        return {
            "operator_id": "HuPRRawADCToRFCRate",
            "params": {
                "data_format": self.data_format,
                "model_input_shape": self.model_input_shape,
            },
        }


@registered_operator(
    required_axes=["view", "rx", "chirp", "adc"],
    description="Convert dual-view raw IWR1843 ADC frames to 3D MIMO radar spectrum.",
)
class HuPRRadarMap(BaseTransform):
    """Compute the dual-view complex ``(range, azimuth, elevation, view)`` radar map."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def input_contract(self) -> AxisContract:
        return AxisContract(
            required_axes=["view", "rx", "chirp", "adc"],
            dtype_constraint="complex",
        )

    @property
    def output_contract(self) -> AxisContract:
        return AxisContract(
            output_axes=["range", "azimuth", "elevation", "view"],
            dtype_constraint="complex",
        )

    def expected_output_schema(self, _: RadioTensor) -> AxisSchema:
        return AxisSchema(("range", "azimuth", "elevation", "view"))

    def forward(self, value: RadioTensor) -> RadioTensor:
        required_axes = ("view", "rx", "chirp", "adc")
        if len(value.axis_schema.axes) != len(required_axes) or set(value.axis_schema.axes) != set(
            required_axes
        ):
            raise ValueError(
                "HuPRRadarMap expects exactly 4 axes ('view', 'rx', 'chirp', 'adc'), "
                f"got {value.axis_schema.axes}"
            )
        ordered = (
            value.as_tensor()
            .permute(*(value.axis_schema.index(axis) for axis in required_axes))
            .detach()
            .cpu()
        )
        if int(ordered.shape[0]) != 2:
            raise ValueError(
                f"HuPRRadarMap expects 2 radar views (hori, vert), got shape {tuple(ordered.shape)}"
            )
        arr = np.asarray(ordered.numpy(), dtype=np.complex64)
        hori = generate_hupr_radar_map_2d(arr[0])
        vert = generate_hupr_radar_map_2d(arr[1])
        stacked = stack_hupr_radar_maps(hori, vert)
        out_axes = ("range", "azimuth", "elevation", "view")
        metadata = _copy_metadata_for_axes(
            value.metadata,
            out_axes,
            consumed_axes=("rx", "chirp", "adc"),
        )
        _set_hupr_rfcrate_coords(
            metadata,
            axes=out_axes,
            shape=tuple(int(dim) for dim in stacked.shape),
        )
        return RadioTensor(
            data=torch.from_numpy(np.ascontiguousarray(stacked)),
            axis_schema=AxisSchema(out_axes),
            metadata=metadata,
        )


__all__ = [
    "HuPRFormat",
    "HuPRModelInputShape",
    "HuPRRadarMap",
    "HuPRRawADCToRFCRate",
    "generate_hupr_heatmap",
    "generate_hupr_radar_map_2d",
    "hupr_radar_map_to_model_tensor",
    "hupr_model_tensor_to_radiotensor",
    "hupr_radar_map_to_radiotensor",
    "hupr_representation_shape",
    "hupr_rfcrate_bchw_complex",
    "HuPRRFCRateBCHWComplex",
    "normalize_spatial_channels",
    "select_view",
    "parse_hupr_preload_representation",
    "stack_hupr_radar_maps",
    "take_center_frames",
]
