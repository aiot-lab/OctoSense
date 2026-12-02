"""Internal dataset-owned pickle decoders for OctoNet sensors."""

from __future__ import annotations

import logging
import pickle
from collections.abc import Mapping
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, SupportsFloat, SupportsIndex

import numpy as np
import torch

from octosense.datasets.base import require_pickle_trust, validate_allow_unsafe_pickle
from octosense.io.profiles.wifi import build_centered_wifi_subcarrier_indices
from octosense.io.readers._base import ReaderError
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema, build_axis_schema
from octosense.io.semantics.vocabulary import load_semantic_bundle
from octosense.io.tensor import RadioTensor, build_axis_schema_for_modality

logger = logging.getLogger(__name__)

_PICKLE_EXTENSIONS = (".pickle", ".pkl")
_PILOT_INDICES_BY_NUM_SUBC: dict[int, tuple[int, ...]] = {
    114: (5, 33, 47, 66, 80, 108),
}
_VAYYAR_AXIS_SCHEMA = AxisSchema(("txrx", "adc", "time"))


def parse_datetime_text(value: str) -> datetime | None:
    """Parse an ISO or supported OctoNet timestamp string."""
    text = value.strip()
    if not text:
        return None
    for candidate in (text, text.replace("Z", "+00:00")):
        try:
            return datetime.fromisoformat(candidate)
        except ValueError:
            pass
    formats = (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%d %H.%M.%S.%f",
        "%Y-%m-%d %H.%M.%S",
        "%Y-%m-%d %I.%M.%S.%f %p",
        "%Y-%m-%d %I.%M.%S %p",
        "%Y%m%d%H%M%S",
    )
    for fmt in formats:
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def timestamp_to_seconds(value: object) -> float:
    """Convert a numeric or datetime-like timestamp to seconds."""
    if isinstance(value, str):
        dt = parse_datetime_text(value)
        if dt is not None:
            return float(dt.timestamp())
        return float(value)
    if isinstance(value, datetime):
        return float(value.timestamp())
    if hasattr(value, "timestamp") and callable(value.timestamp):
        return float(value.timestamp())
    if not isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
        raise TypeError("Expected a numeric timestamp")
    return float(value)


def extract_octonet_wifi_payload(
    payload: Any,
) -> tuple[np.ndarray, list[object], int | None]:
    """Extract CSI frames, raw timestamps, and optional user_id from an OctoNet Wi-Fi pickle."""
    if not isinstance(payload, dict):
        raise ReaderError(f"Expected pickle payload to be a mapping, got {type(payload)!r}")

    user_id = None
    if payload.get("user_id") is not None:
        try:
            user_id = int(str(payload["user_id"]).strip())
        except (TypeError, ValueError) as exc:
            raise ReaderError(f"Invalid payload user_id: {payload['user_id']!r}") from exc

    if "data" in payload:
        frames = np.asarray(payload["data"], dtype=np.complex64)
        timestamps = list(payload.get("timestamp", ()))
    else:
        modality_data = payload.get("modality_data")
        if not isinstance(modality_data, dict):
            raise ReaderError("Missing modality_data in OctoNet WiFi bundle")
        wifi_entries = modality_data.get("wifi")
        if not isinstance(wifi_entries, list) or not wifi_entries:
            raise ReaderError("Missing modality_data['wifi'][0] in OctoNet WiFi bundle")
        wifi_entry = wifi_entries[0]
        if not isinstance(wifi_entry, dict):
            raise ReaderError("WiFi bundle entry must be a mapping")
        frames = np.asarray(wifi_entry["frames"], dtype=np.complex64)
        timestamps = list(wifi_entry.get("timestamps", ()))

    if frames.ndim != 3:
        raise ReaderError(
            f"OctoNet WiFi frames must have shape (time, rx, subc), got {frames.shape}"
        )
    return frames, timestamps, user_id


def _load_validated_wifi_payload(
    path: Path,
    *,
    allow_unsafe_pickle: bool,
) -> tuple[np.ndarray, list[object], int | None]:
    if not path.exists():
        raise ReaderError(f"File not found: {path}")
    if path.suffix.lower() not in _PICKLE_EXTENSIONS:
        raise ReaderError(
            f"Invalid file extension: {path.suffix}. "
            f"OctoNet Wi-Fi pickle decoder expects {', '.join(_PICKLE_EXTENSIONS)} files."
        )
    require_pickle_trust(path, allow_unsafe_pickle)
    try:
        with open(path, "rb") as handle:
            payload = pickle.load(handle)
        return extract_octonet_wifi_payload(payload)
    except Exception as exc:
        raise ReaderError(f"Invalid OctoNet WiFi pickle payload at {path}: {exc}") from exc


def read_octonet_wifi_pickle(
    file_path: str | Path,
    *,
    allow_unsafe_pickle: bool = False,
) -> RadioTensor:
    """Decode a sample-level OctoNet Wi-Fi pickle into one ``(time, subc, tx, rx)`` RadioTensor."""
    trusted = validate_allow_unsafe_pickle(allow_unsafe_pickle)
    path = Path(file_path)
    frames, timestamps, user_id = _load_validated_wifi_payload(path, allow_unsafe_pickle=trusted)
    frame_count = int(frames.shape[0])
    if len(timestamps) != frame_count:
        raise ReaderError(
            "OctoNet WiFi payload must provide one timestamp per frame",
            context={
                "frame_count": frame_count,
                "timestamp_count": len(timestamps),
                "file_path": str(path),
            },
        )
    if frame_count < 2:
        raise ReaderError(
            f"Need at least 2 packets to compute sample_rate, got {frame_count}. "
            f"File: {file_path}"
        )

    frame_timestamp_seconds = [timestamp_to_seconds(timestamp) for timestamp in timestamps]
    timestamps_tensor = torch.tensor(frame_timestamp_seconds, dtype=torch.float64)
    diffs = torch.diff(timestamps_tensor)
    valid_diffs = diffs[diffs > 0]
    sample_rate = float(1.0 / valid_diffs.median().item()) if len(valid_diffs) > 0 else None

    num_rx = int(frames.shape[1])
    num_subc = int(frames.shape[2])
    first_timestamp = str(timestamps[0]) if timestamps else ""
    pilot_indices = list(_PILOT_INDICES_BY_NUM_SUBC.get(num_subc, ()))

    merged_data = (
        torch.from_numpy(np.ascontiguousarray(frames, dtype=np.complex64))
        .to(torch.complex64)
        .permute(0, 2, 1)
        .unsqueeze(2)
        .contiguous()
    )
    metadata = SignalMetadata(
        modality="wifi",
        sample_rate=sample_rate,
        timestamp_start=float(timestamps_tensor[0].item()),
        reader_id="octonet/wifi_pickle",
        capture_device="AX200",
        extra={
            "pilot_indices": pilot_indices,
            "pilot_interpolated": False,
            "sample_id": path.stem,
            "sample_path": str(path),
            "user_id": user_id,
            "timestamp": first_timestamp,
            "raw_shape": [int(dim) for dim in frames.shape],
            "raw_dtype": str(frames.dtype),
        },
    )
    time_values = (timestamps_tensor - timestamps_tensor[0]).detach().cpu().numpy()
    metadata.set_coord("time", time_values, unit="s")
    if num_subc > 0:
        subcarrier_indices = build_centered_wifi_subcarrier_indices(num_subc)
        if subcarrier_indices.size > 0:
            metadata.set_coord("subc", subcarrier_indices, unit="index")
    metadata.set_coord("tx", np.arange(int(merged_data.shape[2])), unit="index")
    metadata.set_coord("rx", np.arange(num_rx), unit="index")

    schema = build_axis_schema_for_modality("wifi")
    merged_tensor = RadioTensor(merged_data, schema, metadata=metadata)
    merged_tensor.validate()
    logger.info(
        "Merged %d packets into time series: shape=%s, sample_rate=%s Hz",
        frame_count,
        tuple(merged_tensor.shape),
        "unknown" if sample_rate is None else f"{sample_rate:.2f}",
    )
    return merged_tensor


@lru_cache(maxsize=1)
def build_octonet_uwb_axis_schema() -> AxisSchema:
    """Return the OctoNet UWB ``(time, tap)`` axis schema."""
    semantic_registry = load_semantic_bundle("uwb")["semantic_registry"]
    return build_axis_schema(("time", "tap"), semantic_registry=semantic_registry)


def _uwb_timestamp_seconds(value: object) -> float:
    if isinstance(value, datetime):
        return float(value.timestamp())
    if isinstance(value, str):
        text = value.strip()
        for candidate in (text, text.replace("Z", "+00:00")):
            try:
                return float(datetime.fromisoformat(candidate).timestamp())
            except ValueError:
                pass
        for fmt in ("%Y-%m-%d %H.%M.%S.%f", "%Y-%m-%d %H:%M:%S.%f"):
            try:
                return float(datetime.strptime(text, fmt).timestamp())
            except ValueError:
                pass
    try:
        if not isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
            raise TypeError("Expected a numeric timestamp")
        return float(value)
    except (TypeError, ValueError) as exc:
        raise ReaderError(f"Invalid OctoNet UWB timestamp: {value!r}") from exc


def _load_uwb_frames(
    path: Path,
    *,
    allow_unsafe_pickle: bool,
) -> tuple[np.ndarray, np.ndarray]:
    if not path.is_file():
        raise ReaderError(f"File not found: {path}")
    if path.suffix.lower() not in _PICKLE_EXTENSIONS:
        raise ReaderError(f"OctoNet UWB decoder expects .pickle or .pkl, got {path.suffix!r}")
    require_pickle_trust(path, allow_unsafe_pickle)
    objects: list[Any] = []
    record_offset = 0
    try:
        with path.open("rb") as handle:
            while handle.peek(1):
                record_offset = handle.tell()
                objects.append(pickle.load(handle))
    except (PermissionError, ReaderError):
        raise
    except Exception as exc:
        raise ReaderError(
            f"Invalid OctoNet UWB pickle stream at {path}: {exc}",
            offset=record_offset,
            context={"file_path": str(path), "record_index": len(objects)},
        ) from exc
    records = objects[0] if len(objects) == 1 and isinstance(objects[0], list) else objects
    if not records:
        raise ReaderError(f"OctoNet UWB pickle contains no records: {path}")
    frames: list[np.ndarray] = []
    timestamps: list[float] = []
    for index, record in enumerate(records):
        if not isinstance(record, dict) or "timestamp" not in record or "frame" not in record:
            raise ReaderError(
                "OctoNet UWB record must contain timestamp and frame",
                context={"file_path": str(path), "record_index": index},
            )
        frame = np.asarray(record["frame"])
        if (
            frame.ndim != 1
            or not np.issubdtype(frame.dtype, np.number)
            or np.iscomplexobj(frame)
        ):
            raise ReaderError(
                "OctoNet UWB frame must be a real numeric CIR vector, "
                f"got {frame.shape}/{frame.dtype}",
                context={"file_path": str(path), "record_index": index},
            )
        frames.append(frame.astype(np.float32, copy=False))
        timestamps.append(_uwb_timestamp_seconds(record["timestamp"]))
    lengths = {int(frame.shape[0]) for frame in frames}
    if len(lengths) != 1:
        raise ReaderError(f"OctoNet UWB CIR length changes within {path}: {sorted(lengths)}")
    times = np.asarray(timestamps, dtype=np.float64)
    if not np.all(np.isfinite(times)):
        raise ReaderError(f"OctoNet UWB timestamps contain non-finite values in {path}")
    if np.any(np.diff(times) < 0):
        raise ReaderError(f"OctoNet UWB timestamps are not monotonic in {path}")
    return np.stack(frames), times


def read_octonet_uwb_pickle(
    file_path: str | Path,
    *,
    allow_unsafe_pickle: bool = False,
) -> RadioTensor:
    """Decode an OctoNet UWB pickle stream into one ``(time, tap)`` RadioTensor."""
    trusted = validate_allow_unsafe_pickle(allow_unsafe_pickle)
    path = Path(file_path)
    frames, timestamps = _load_uwb_frames(path, allow_unsafe_pickle=trusted)
    start = float(timestamps[0])
    metadata = SignalMetadata(
        modality="uwb",
        timestamp_start=start,
        reader_id="octonet/uwb_pickle",
        capture_device="OctoNet UWB (device unspecified)",
        extra={
            "sample_path": str(path),
            "raw_shape": [int(dim) for dim in frames.shape],
            "raw_dtype": str(frames.dtype),
            "tap_unit": "index",
        },
    )
    metadata.set_coord("time", timestamps - start, unit="s")
    metadata.set_coord("tap", np.arange(frames.shape[1], dtype=np.int64), unit="index")
    rt = RadioTensor(
        torch.from_numpy(np.ascontiguousarray(frames)),
        build_octonet_uwb_axis_schema(),
        metadata,
    )
    rt.validate()
    return rt


def _load_fmcw_frames(
    path: Path,
    *,
    allow_unsafe_pickle: bool,
) -> tuple[list[np.ndarray], list[object], list[str]]:
    require_pickle_trust(path, allow_unsafe_pickle)
    frames: list[np.ndarray] = []
    timestamps: list[object] = []
    raw_dtypes: set[str] = set()
    with path.open("rb") as handle:
        # An EOF at the start of the next object ends the stream. EOF inside
        # an object is corruption, not an empty frame or a valid terminator.
        while handle.peek(1):
            try:
                record = pickle.load(handle)
            except Exception as exc:
                raise ReaderError(
                    f"Invalid OctoNet FMCW pickle at frame {len(frames)}: {exc}"
                ) from exc
            if not isinstance(record, dict) or not isinstance(record.get("data"), dict):
                raise ReaderError("OctoNet FMCW frame requires a data mapping")
            data = record["data"]
            if not all(key in data for key in ("x", "y", "z", "velocity")):
                raise ReaderError("OctoNet FMCW frame requires x/y/z/velocity")
            columns = [np.asarray(data[key]) for key in ("x", "y", "z", "velocity")]
            if any(col.ndim != 1 for col in columns) or len({len(col) for col in columns}) != 1:
                raise ReaderError(
                    "OctoNet FMCW feature arrays must be aligned one-dimensional vectors"
                )
            if any(col.dtype.kind not in "fiu" for col in columns):
                raise ReaderError("OctoNet FMCW features must be real numeric arrays")
            count = len(columns[0])
            if "numObj" in data and int(data["numObj"]) != count:
                raise ReaderError("OctoNet FMCW numObj does not match feature lengths")
            raw_dtypes.update(str(col.dtype) for col in columns)
            frames.append(np.stack(columns, axis=-1))
            timestamp = record.get("timestamp")
            timestamps.append(
                timestamp.isoformat()
                if timestamp is not None and hasattr(timestamp, "isoformat")
                else timestamp
            )
    if not frames:
        raise ReaderError(f"OctoNet FMCW file contains no frames: {path}")
    return frames, timestamps, sorted(raw_dtypes)


def read_octonet_fmcw_pickle(
    file_path: str | Path,
    *,
    target_sizes: Mapping[str, int] | None = None,
    config: object = None,
    allow_unsafe_pickle: bool = False,
) -> RadioTensor:
    """Decode an OctoNet sequential-pickle FMCW point cloud preserving all frames."""
    trusted = validate_allow_unsafe_pickle(allow_unsafe_pickle)
    if target_sizes or config:
        raise ReaderError("FMCW point clouds do not support Vayyar cube target_sizes")
    path = Path(file_path)
    frames, timestamps, raw_dtypes = _load_fmcw_frames(path, allow_unsafe_pickle=trusted)
    counts = [len(frame) for frame in frames]
    array = np.zeros(
        (len(frames), max(counts), 4), dtype=np.result_type(*[frame.dtype for frame in frames])
    )
    for index, frame in enumerate(frames):
        array[index, : len(frame)] = frame
    metadata = SignalMetadata(
        modality="mmwave",
        reader_id="octonet/fmcw",
        capture_device="OctoNet FMCW point cloud",
        extra={
            "sample_path": str(path),
            "sample_id": path.stem,
            "representation": "fmcw_point_cloud",
            "point_counts": counts,
            "timestamps": timestamps,
            "feature_names": ["x", "y", "z", "velocity"],
            "raw_dtypes": raw_dtypes,
            "padding": "zero; use point_counts",
            "nonfinite_policy": "preserve_source",
            "nonfinite_values": sum(int((~np.isfinite(frame)).sum()) for frame in frames),
            "nonfinite_points_per_frame": [
                int((~np.isfinite(frame).all(axis=1)).sum()) for frame in frames
            ],
        },
    )
    metadata.set_coord("time", np.arange(len(frames)), unit="frame")
    metadata.set_coord("point", np.arange(max(counts)), unit="index")
    metadata.set_coord("feature", np.arange(4), unit="index")
    rt = RadioTensor(
        torch.from_numpy(array), AxisSchema(("time", "point", "feature")), metadata
    )
    rt.validate()
    return rt


def _config_mapping(config: object | None) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, dict):
        return dict(config)
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if isinstance(payload, dict):
            return dict(payload)
    return {}


def _target_sizes(config: object | None) -> dict[str, int]:
    payload = _config_mapping(config)
    raw_sizes = payload.get("target_sizes") or payload.get("mmwave_materialize_target_sizes")
    if not isinstance(raw_sizes, dict):
        return {}
    allowed = {"txrx", "adc", "time"}
    aliases = {"range": "txrx", "azimuth": "adc"}
    sizes: dict[str, int] = {}
    for axis_name, value in raw_sizes.items():
        axis = aliases.get(str(axis_name), str(axis_name))
        if axis not in allowed:
            continue
        size = int(value)
        if size < 1:
            raise ReaderError(f"OctoNet Vayyar target size for {axis!r} must be >= 1")
        if axis in sizes and sizes[axis] != size:
            raise ReaderError(f"Conflicting OctoNet Vayyar target sizes for {axis!r}")
        sizes[axis] = size
    return sizes


def _thin_indices(length: int, target: int | None) -> slice:
    if target is None or target >= length:
        return slice(None)
    step = max(1, (length + target - 1) // target)
    return slice(0, length, step)


def _materialize_array(
    raw_data: Any,
    *,
    config: object | None,
) -> tuple[np.ndarray, slice | None]:
    data = np.asarray(raw_data)
    if data.ndim != 3:
        return np.asarray(data), None
    sizes = _target_sizes(config)
    time_indices: slice | None = None
    if sizes:
        range_idx = _thin_indices(int(data.shape[0]), sizes.get("txrx"))
        azimuth_idx = _thin_indices(int(data.shape[1]), sizes.get("adc"))
        time_idx = _thin_indices(int(data.shape[2]), sizes.get("time"))
        data = data[range_idx, :, :]
        data = data[:, azimuth_idx, :]
        data = data[:, :, time_idx]
        if time_idx != slice(None):
            time_indices = time_idx
    return np.asarray(data), time_indices


def _json_safe_timestamp(value: Any) -> object:
    isoformat = getattr(value, "isoformat", None)
    if callable(isoformat):
        return str(isoformat())
    if isinstance(value, np.generic):
        return value.item()
    return value


def _extract_vayyar_payload(
    payload: Any,
    *,
    file_path: Path,
    config: object | None = None,
) -> tuple[np.ndarray, list[Any]]:
    if not isinstance(payload, dict):
        raise ReaderError(f"Expected pickle payload to be a mapping, got {type(payload)!r}")
    if "data" not in payload:
        raise ReaderError(
            "OctoNet Vayyar payload is missing 'data'",
            context={
                "file_path": str(file_path),
                "available_keys": sorted(str(key) for key in payload),
            },
        )
    raw_data = np.asarray(payload["data"])
    if raw_data.ndim != 3:
        raise ReaderError(
            f"OctoNet Vayyar data must have shape (txrx, adc, time), got {raw_data.shape}",
            context={"file_path": str(file_path)},
        )
    raw_timestamps = payload.get("timestamps")
    has_timestamps = raw_timestamps is not None
    timestamps = (
        list(np.ravel(np.asarray(raw_timestamps, dtype=object)))
        if has_timestamps
        else []
    )
    if has_timestamps and len(timestamps) != int(raw_data.shape[2]):
        raise ReaderError(
            "OctoNet Vayyar timestamp count must match data time axis",
            context={
                "file_path": str(file_path),
                "timestamp_count": len(timestamps),
                "time_axis": int(raw_data.shape[2]),
            },
        )
    data, time_indices = _materialize_array(raw_data, config=config)
    if timestamps and time_indices is not None:
        timestamps = list(timestamps[time_indices])
    return data, timestamps


def read_octonet_vayyar_pickle(
    file_path: str | Path,
    *,
    target_sizes: Mapping[str, int] | None = None,
    config: object | None = None,
    allow_unsafe_pickle: bool = False,
) -> RadioTensor:
    """Decode an OctoNet Vayyar mmWave radar cube from a pickle."""
    trusted = validate_allow_unsafe_pickle(allow_unsafe_pickle)
    if target_sizes is not None and config is not None:
        raise ValueError("Pass either target_sizes or config, not both")
    effective_config: object | None = (
        {"target_sizes": dict(target_sizes)} if target_sizes is not None else config
    )
    path = Path(file_path)
    if not path.exists():
        raise ReaderError(f"File not found: {path}")
    if path.suffix.lower() not in _PICKLE_EXTENSIONS:
        raise ReaderError(
            f"OctoNet Vayyar decoder expects .pickle/.pkl files, got {path.suffix or '<none>'}"
        )
    try:
        require_pickle_trust(path, trusted)
        with path.open("rb") as handle:
            payload = pickle.load(handle)
        data, timestamps = _extract_vayyar_payload(
            payload, file_path=path, config=effective_config
        )
    except (ReaderError, PermissionError):
        raise
    except Exception as exc:
        raise ReaderError(f"Invalid OctoNet Vayyar pickle payload: {exc}") from exc

    tensor = torch.from_numpy(data).contiguous()
    raw_array = np.asarray(payload["data"])
    metadata = SignalMetadata(
        modality="mmwave",
        reader_id="octonet/vayyar",
        capture_device="Vayyar mmWave",
        extra={
            "sample_id": path.stem,
            "sample_path": str(path),
            "raw_shape": list(raw_array.shape),
            "raw_dtype": str(raw_array.dtype),
            "representation": "vayyar_txrx_adc",
        },
    )
    sizes = _target_sizes(effective_config)
    for axis, length in zip(_VAYYAR_AXIS_SCHEMA.axes, raw_array.shape, strict=True):
        indices = np.arange(length)[_thin_indices(length, sizes.get(axis))]
        metadata.set_coord(axis, indices, unit="frame" if axis == "time" else "index")
    if timestamps:
        metadata.extra["timestamps"] = [_json_safe_timestamp(value) for value in timestamps]
        try:
            metadata.timestamp_start = float(np.ravel(np.asarray(timestamps))[0])
        except (TypeError, ValueError):
            pass
    rt = RadioTensor(tensor, _VAYYAR_AXIS_SCHEMA, metadata)
    rt.validate()
    return rt


__all__ = [
    "build_octonet_uwb_axis_schema",
    "extract_octonet_wifi_payload",
    "parse_datetime_text",
    "read_octonet_fmcw_pickle",
    "read_octonet_uwb_pickle",
    "read_octonet_vayyar_pickle",
    "read_octonet_wifi_pickle",
    "timestamp_to_seconds",
]
