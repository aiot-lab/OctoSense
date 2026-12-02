"""WiFi ingest helpers and dataset materialization for the builtin OctoNet dataset."""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import struct
from collections.abc import Mapping
from dataclasses import dataclass, replace
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from octosense.core import DescribeNode
from octosense.datasets.base import validate_allow_unsafe_pickle
from octosense.datasets.catalog import DatasetCard, get_dataset_card, get_dataset_schema
from octosense.datasets.core.schema import DatasetMetadata, builtin_dataset_metadata
from octosense.datasets.views.dataset_view import deferred_sample_describe_node
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor

from ._decoders import (
    read_octonet_fmcw_pickle,
    read_octonet_uwb_pickle,
    read_octonet_vayyar_pickle,
    read_octonet_wifi_pickle,
)
from .labels import activity_label_mapping, require_known_activities

DATASET_ID = "octonet"


def _octonet_card() -> DatasetCard:
    return get_dataset_card(DATASET_ID)


def _octonet_schema_fields() -> dict[str, Any]:
    return dict(get_dataset_schema(DATASET_ID).fields)


def _octonet_mapping_field(field_name: str) -> dict[str, Any]:
    raw = _octonet_schema_fields().get(field_name, {})
    if not isinstance(raw, dict):
        raise ValueError(f"OctoNet schema.yaml field '{field_name}' must be a mapping")
    return dict(raw)


def _octonet_rf_profile(modality: str) -> dict[str, Any]:
    profiles = _octonet_mapping_field("rf_profiles")
    payload = profiles.get(modality)
    if not isinstance(payload, dict):
        raise ValueError(f"OctoNet schema.yaml rf_profiles.{modality!r} must be a mapping")
    return dict(payload)


_OCTONET_WIFI_PROFILE = _octonet_rf_profile("wifi")
_OCTONET_MMWAVE_PROFILE = _octonet_rf_profile("mmwave")
OCTONET_WIFI_CENTER_FREQ = _OCTONET_WIFI_PROFILE.get("center_freq_hz")
OCTONET_WIFI_BANDWIDTH = float(_OCTONET_WIFI_PROFILE.get("bandwidth_hz", 0.0))
OCTONET_MMWAVE_CENTER_FREQ = _OCTONET_MMWAVE_PROFILE.get("center_freq_hz")
OCTONET_MMWAVE_BANDWIDTH = _OCTONET_MMWAVE_PROFILE.get("bandwidth_hz")
OCTONET_MODALITY_READER_IDS = {
    str(key): str(value) for key, value in _octonet_mapping_field("reader_hints").items()
}


def safe_strip(value: object) -> str:
    """Convert a value to stripped text, treating ``None`` as an empty string.

    Args:
        value (object): Python value to encode, or a typed payload to decode.
    """
    if value is None:
        return ""
    return str(value).strip()


def parse_optional_int(raw_value: object) -> int | None:
    """Parse stripped integer text, returning ``None`` only for ``None`` or blank text.

    Args:
        raw_value (object): Metadata value to interpret as an optional integer.

    Raises:
        ValueError: Non-empty text cannot be parsed as an integer.
    """
    if raw_value is None:
        return None
    text = str(raw_value).strip()
    if not text:
        return None
    return int(text)


def _default_subject_mapping(
    root: Path, column: str, mapping: Mapping[int, int] | None
) -> dict[int, int] | None:
    """Use the pinned publisher map only for original CSVs without a subject column."""
    if mapping is not None:
        return dict(mapping)
    if column != "subject_id":
        return None
    path = _octonet_metadata_path(root)
    if not path.exists():
        return None
    with path.open(newline="", encoding="utf-8", errors="replace") as handle:
        if column in (csv.DictReader(handle).fieldnames or []):
            return None
    identity = Path(__file__).resolve().parents[1] / "sources" / "subject_identity.json"
    payload = json.loads(identity.read_text(encoding="utf-8"))
    return {int(k): int(v) for k, v in payload["experiment_to_subject"].items()}


def _resolve_octonet_subject_id(
    row: dict[str, object],
    column: str,
    *,
    path: Path,
    row_number: int,
    user_id: int,
    subject_id_mapping: Mapping[int, int] | None = None,
) -> int:
    """Read the explicitly configured identity column without trying alternatives."""
    if subject_id_mapping is not None:
        if user_id not in subject_id_mapping:
            raise ValueError(
                f"OctoNet subject_id_mapping has no participant for experiment/user_id "
                f"{user_id} at {path}, row {row_number}"
            )
        mapped_subject = int(subject_id_mapping[user_id])
        raw_declared = safe_strip(row.get(column))
        if raw_declared:
            try:
                declared_subject = int(raw_declared)
            except ValueError as exc:
                raise ValueError(
                    f"Invalid OctoNet subject identity column {column!r} at {path}, "
                    f"row {row_number}: {raw_declared!r}"
                ) from exc
            if declared_subject != mapped_subject:
                raise ValueError(
                    f"OctoNet subject identity conflict at {path}, row {row_number}: "
                    f"{column}={declared_subject}, subject_id_mapping[{user_id}]={mapped_subject}"
                )
        return mapped_subject
    if column not in row:
        raise ValueError(
            f"Missing OctoNet subject identity column {column!r} at {path}, row {row_number}"
        )
    raw_subject = safe_strip(row[column])
    if not raw_subject:
        raise ValueError(
            f"Empty OctoNet subject identity column {column!r} at {path}, row {row_number}"
        )
    try:
        return int(raw_subject)
    except ValueError as exc:
        raise ValueError(
            f"Invalid OctoNet subject identity column {column!r} at {path}, "
            f"row {row_number}: {raw_subject!r}"
        ) from exc


def _resolve_octonet_csv_user_id(row: dict[str, object], path: Path, row_number: int) -> int:
    """CSV user identity is required; malformed rows cannot silently change the cohort."""
    value = row.get("user_id")
    try:
        if value is None or not safe_strip(value):
            raise ValueError("missing or empty")
        return int(safe_strip(value))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid OctoNet CSV user_id at {path}, row {row_number}: {value!r}"
        ) from exc


def _resolve_octonet_source_user_id(
    embedded_user_id: object, csv_user_id: int | None, path: Path
) -> int | None:
    """Reconcile the same user field across payload and CSV, not subject identity."""
    if embedded_user_id is None:
        return csv_user_id
    try:
        embedded = int(safe_strip(embedded_user_id))
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Invalid OctoNet payload user_id at {path}: {embedded_user_id!r}"
        ) from exc
    if csv_user_id is not None and embedded != csv_user_id:
        raise ValueError(
            f"Conflicting OctoNet user_id at {path}: "
            f"payload user_id={embedded}, CSV user_id={csv_user_id}"
        )
    return embedded if csv_user_id is None else csv_user_id


def _octonet_started_at_token(
    row: dict[str, object],
    *,
    relative_path: str,
) -> str:
    for field_name in ("started_at", "start_time", "recording_time"):
        value = safe_strip(row.get(field_name))
        if value:
            return value
    fallback = Path(relative_path).stem.strip()
    if fallback:
        return f"path:{fallback}"
    return "path:unknown"


def _has_local_s2_layout(dataset_path: Path) -> bool:
    """Return True when dataset_path contains publisher S2 modality subdirectories."""
    if not dataset_path.is_dir():
        return False
    if (dataset_path / "vayyar_pickle").is_dir():
        return True
    for node_id in range(1, 6):
        for subdir in ("wifi", "mmWave", "uwb"):
            if (dataset_path / f"node_{node_id}" / subdir).is_dir():
                return True
    return False


def _octonet_metadata_path(dataset_path: Path) -> Path:
    for filename in ("cut_manual.csv", "meta_data_with_cut_points.csv", "meta_data.csv"):
        candidate = dataset_path / filename
        if candidate.exists():
            return candidate
    packaged = Path(__file__).resolve().parents[1] / "sources" / "cut_manual.csv"
    if _has_local_s2_layout(dataset_path) and packaged.is_file():
        return packaged
    return dataset_path / "cut_manual.csv"


class _ReadContext(TypedDict):
    sample_id: str
    dataset_name: str
    node_id: int
    activity: str
    subject_id: int | None
    exp_id: int | None
    scene_id: int | None
    sample_profile: str | None
    user_id: int
    allow_unsafe_pickle: bool


def _read_recording(reader: object, path: Path, **kwargs: Any) -> object:
    read = reader if callable(reader) else getattr(reader, "read", None)
    if not callable(read):
        raise TypeError(
            f"{type(reader).__name__} must expose read() for a single OctoNet recording: {path}"
        )
    return read(path, **kwargs)


@dataclass(frozen=True)
class OctonetWiFiSample:
    """Identify an Octonet node recording or prepared window with source provenance.

    Attributes:
        relative_path (str): Sample path relative to the dataset root.
        user_id (int): Source user or experiment identifier.
        activity (str): Source activity name.
        node_id (int): Acquisition node identifier.
        modality (str): Selected dataset modality.
        started_at (str): Source acquisition start timestamp.
        subject_id (int | None): Physical subject identity when available.
        exp_id (int | None): Source experiment identifier.
        scene_id (int | None): Numeric acquisition-scene identifier.
        scene_name (str | None): Human-readable acquisition scene.
        sample_profile (str | None): Preparation profile attached to the sample.
        window_index (int | None): Prepared window number.
        window_start (str | None): Inclusive source window boundary.
        window_end (str | None): Exclusive source window boundary.
    """

    relative_path: str
    user_id: int
    activity: str
    node_id: int
    modality: str
    started_at: str
    subject_id: int | None = None
    exp_id: int | None = None
    scene_id: int | None = None
    scene_name: str | None = None
    sample_profile: str | None = None
    source_column: str | None = None
    reader_id: str | None = None
    window_index: int | None = None
    window_start: str | None = None
    window_end: str | None = None

    def sample_id(self) -> str:
        """Return the identifier that distinguishes this sample within its dataset."""
        base = (
            f"{self.started_at}|user={self.user_id}|activity={self.activity}|"
            f"modality={self.modality}|node={self.node_id}"
        )
        if self.window_index is None:
            return base
        return f"{base}|window={self.window_index}|start={self.window_start}|end={self.window_end}"

    def group_id(self) -> str:
        """Return the acquisition identity used to group related samples for splitting."""
        return f"{self.started_at}|user={self.user_id}|activity={self.activity}"


def load_octonet_wifi_file_as_radiotensor(
    path: Path,
    *,
    sample_id: str,
    dataset_name: str,
    node_id: int | None,
    activity: str,
    subject_id: int | None,
    exp_id: int | None,
    scene_id: int | None,
    sample_profile: str | None,
    record_id: str | None = None,
    session_id: str | None = None,
    user_id: int | None = None,
    allow_unsafe_pickle: bool = False,
    reader_id: str = "octonet/wifi_pickle",
    reader: Any | None = None,
) -> RadioTensor:
    """Read a Wi-Fi recording and attach source, subject, scene, and sample provenance.

    Args:
        path (Path): Filesystem path to the source or destination described by this operation.
        sample_id (str): Stable identity attached to the decoded sample.
        dataset_name (str): Dataset identity recorded in signal provenance.
        node_id (int | None): Optional sensor-node identifier within the selected modality.
        activity (str): Activity name attached to the sample.
        subject_id (int | None): Physical subject identity attached to provenance.
        exp_id (int | None): Experiment identifier attached to provenance.
        scene_id (int | None): Scene identifier attached to provenance.
        sample_profile (str | None): Preparation profile identifier attached to provenance.
        record_id (str | None): Source record identity retained in provenance.
        session_id (str | None): Acquisition-session identity retained in provenance.
        user_id (int | None): Source user identifier retained in provenance.
        allow_unsafe_pickle (bool): Explicit opt-in for trusted pickle deserialization.
        reader_id (str): Decoder selected from the source file format.
        reader (Any | None): Optional custom decoder callable or reader-like object.
    """
    if reader_id == "octonet/csi_structured":
        return _load_octonet_mini_csi_as_radiotensor(
            _resolve_octonet_mini_csi_path(path),
            sample_id=sample_id,
            dataset_name=dataset_name,
            node_id=node_id,
            activity=activity,
            subject_id=subject_id,
            exp_id=exp_id,
            scene_id=scene_id,
            sample_profile=sample_profile,
            record_id=record_id,
            session_id=session_id,
            user_id=user_id,
        )
    if reader_id != "octonet/wifi_pickle":
        raise ValueError(f"Unsupported OctoNet WiFi reader_id {reader_id!r} for {path}")
    if reader is None:
        signal: object = read_octonet_wifi_pickle(path, allow_unsafe_pickle=allow_unsafe_pickle)
    else:
        signal = _read_recording(reader, path)
    if not isinstance(signal, RadioTensor):
        raise TypeError(f"OctoNet WiFi reader must return RadioTensor, got {type(signal).__name__}")
    user_id = _resolve_octonet_source_user_id(signal.metadata.extra.get("user_id"), user_id, path)
    signal.metadata.extra.update(
        {
            "dataset": dataset_name,
            "sample_id": sample_id,
            "record_id": record_id,
            "session_id": session_id,
            "node_id": node_id,
            "activity": activity,
            "subject_id": subject_id,
            "user_id": user_id,
            "exp_id": exp_id,
            "scene_id": scene_id,
            "sample_profile": sample_profile,
        }
    )
    return signal


def _resolve_octonet_mini_csi_path(path: Path) -> Path:
    if path.is_dir():
        csi_files = sorted(path.glob("*.csi"))
        if len(csi_files) == 1:
            return csi_files[0]
    return path


def _octonet_mini_bytes_to_complex(payload: bytes) -> np.ndarray:
    raw = np.frombuffer(payload, dtype=np.uint8)
    usable = (raw.size // 4) * 4
    if usable == 0:
        return np.empty((0,), dtype=np.complex64)
    values = raw[:usable].reshape(-1, 4).astype(np.int16, copy=False)
    real = np.where(values[:, 1] == 0, values[:, 0], -(256 - values[:, 0]))
    imag = np.where(values[:, 3] == 0, values[:, 2], -(256 - values[:, 2]))
    return (real.astype(np.float32) + 1j * imag.astype(np.float32)).astype(np.complex64)


def _parse_octonet_mini_header(header: bytes) -> dict[str, int | str]:
    def integer(start: int, end: int, *, signed: bool = False) -> int:
        return int.from_bytes(header[start:end], byteorder="little", signed=signed)

    mac_src = ":".join(f"{byte:02X}" for byte in header[68:74]) if len(header) >= 74 else ""
    return {
        "n_link": integer(50, 51) if len(header) >= 51 else 0,
        "n_subc": integer(52, 56) if len(header) >= 56 else 0,
        "rssi_a": integer(60, 64) if len(header) >= 64 else 0,
        "rssi_b": integer(64, 68) if len(header) >= 68 else 0,
        "mac_src": mac_src,
        "seq": integer(76, 77) if len(header) >= 77 else 0,
        "timestamp": integer(88, 92, signed=True) if len(header) >= 92 else 0,
    }


def _read_octonet_mini_csi(
    path: Path,
    *,
    max_frames: int | None = 128,
) -> tuple[np.ndarray, list[int], list[dict[str, int | str]]]:
    frames: list[np.ndarray] = []
    timestamps: list[int] = []
    headers: list[dict[str, int | str]] = []
    with path.open("rb") as handle:
        while True:
            timestamp_bytes = handle.read(19)
            if len(timestamp_bytes) != 19:
                break
            try:
                timestamp = int(timestamp_bytes.decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError(
                    f"Invalid OctoNetMini CSI timestamp in {path}: expected 19 ASCII decimal bytes"
                ) from exc
            header_bytes = handle.read(12)
            if len(header_bytes) != 12:
                break
            header_len, data_num, data_len = struct.unpack(">III", header_bytes)
            header = handle.read(header_len)
            if len(header) != header_len or data_num <= 0:
                break
            data_item_len = int(data_len / data_num)
            complex_rows: list[np.ndarray] = []
            for _ in range(data_num):
                data = handle.read(data_item_len)
                if len(data) != data_item_len:
                    complex_rows = []
                    break
                complex_rows.append(_octonet_mini_bytes_to_complex(data))
            if not complex_rows:
                break
            frame = np.asarray(complex_rows, dtype=np.complex64)
            if frame.ndim != 2 or frame.size == 0:
                continue
            frames.append(frame)
            timestamps.append(timestamp)
            headers.append(_parse_octonet_mini_header(header))
            if max_frames is not None and len(frames) >= int(max_frames):
                break
    if not frames:
        raise ValueError(f"No parseable OctoNetMini CSI frames found in {path}")
    min_links = min(frame.shape[0] for frame in frames)
    min_subc = min(frame.shape[1] for frame in frames)
    clipped = [frame[:min_links, :min_subc] for frame in frames]
    tensor = np.stack(clipped, axis=0).transpose(0, 2, 1)
    return tensor.astype(np.complex64, copy=False), timestamps, headers


def _load_octonet_mini_csi_as_radiotensor(
    path: Path,
    *,
    sample_id: str,
    dataset_name: str,
    node_id: int | None,
    activity: str,
    subject_id: int | None,
    exp_id: int | None,
    scene_id: int | None,
    sample_profile: str | None,
    record_id: str | None,
    session_id: str | None,
    user_id: int | None,
) -> RadioTensor:
    array, timestamps, headers = _read_octonet_mini_csi(path)
    metadata = SignalMetadata(
        modality="wifi",
        reader_id="octonet/csi_structured",
        capture_device="OctoNetMini WiFi",
        extra={
            "dataset": dataset_name,
            "sample_id": sample_id,
            "record_id": record_id,
            "session_id": session_id,
            "node_id": node_id,
            "activity": activity,
            "subject_id": subject_id,
            "user_id": user_id,
            "exp_id": exp_id,
            "scene_id": scene_id,
            "sample_profile": sample_profile,
            "sample_path": str(path),
            "raw_shape": [int(dim) for dim in array.shape],
            "raw_format": "complex64[time,subc,rx]",
            "first_header": headers[0] if headers else {},
        },
    )
    metadata.set_coord("time", np.arange(array.shape[0], dtype=np.float64), unit="frame")
    metadata.set_coord("subc", np.arange(array.shape[1], dtype=np.float64), unit="index")
    metadata.set_coord("rx", np.arange(array.shape[2], dtype=np.float64), unit="index")
    rt = RadioTensor(
        torch.from_numpy(np.ascontiguousarray(array)).to(torch.complex64),
        AxisSchema(("time", "subc", "rx")),
        metadata,
    )
    rt.validate()
    return rt


def load_octonet_mmwave_file_as_radiotensor(
    path: Path,
    *,
    sample_id: str,
    dataset_name: str,
    node_id: int | None,
    activity: str,
    subject_id: int | None,
    exp_id: int | None,
    scene_id: int | None,
    sample_profile: str | None,
    record_id: str | None = None,
    session_id: str | None = None,
    user_id: int | None = None,
    reader_id: str | None = None,
    allow_unsafe_pickle: bool = False,
    reader: Any | None = None,
    materialize_target_sizes: dict[str, int] | None = None,
) -> RadioTensor:
    """Read a mmWave recording with optional materialization sizes and attach provenance.

    Args:
        path (Path): Filesystem path to the source or destination described by this operation.
        sample_id (str): Stable identity attached to the decoded sample.
        dataset_name (str): Dataset identity recorded in signal provenance.
        node_id (int | None): Optional sensor-node identifier within the selected modality.
        activity (str): Activity name attached to the sample.
        subject_id (int | None): Physical subject identity attached to provenance.
        exp_id (int | None): Experiment identifier attached to provenance.
        scene_id (int | None): Scene identifier attached to provenance.
        sample_profile (str | None): Preparation profile identifier attached to provenance.
        record_id (str | None): Source record identity retained in provenance.
        session_id (str | None): Acquisition-session identity retained in provenance.
        user_id (int | None): Source user identifier retained in provenance.
        reader_id (str | None): Optional canonical decoder provenance ID (``octonet/vayyar`` or
            ``octonet/fmcw``).
        allow_unsafe_pickle (bool): Explicit opt-in for trusted pickle deserialization.
        reader (Any | None): Optional custom decoder callable or reader-like object.
        materialize_target_sizes (dict[str, int] | None): Optional named-axis sizes used when
            materializing radar points.
    """
    if reader is not None:
        if materialize_target_sizes:
            signal: object = _read_recording(
                reader, path, target_sizes=dict(materialize_target_sizes)
            )
        else:
            signal = _read_recording(reader, path)
    else:
        resolved_reader_id = reader_id
        if resolved_reader_id == "octonet/fmcw":
            signal = read_octonet_fmcw_pickle(
                path,
                target_sizes=dict(materialize_target_sizes) if materialize_target_sizes else None,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
        elif resolved_reader_id == "octonet/vayyar":
            signal = read_octonet_vayyar_pickle(
                path,
                target_sizes=dict(materialize_target_sizes) if materialize_target_sizes else None,
                allow_unsafe_pickle=allow_unsafe_pickle,
            )
        else:
            raise ValueError(
                f"Unsupported OctoNet mmWave reader_id {resolved_reader_id!r} for {path}"
            )
    if not isinstance(signal, RadioTensor):
        raise TypeError(
            f"OctoNet mmWave reader must return RadioTensor, got {type(signal).__name__}"
        )
    signal.metadata.extra.update(
        {
            "dataset": dataset_name,
            "sample_id": sample_id,
            "record_id": record_id,
            "session_id": session_id,
            "node_id": node_id,
            "activity": activity,
            "subject_id": subject_id,
            "user_id": user_id,
            "exp_id": exp_id,
            "scene_id": scene_id,
            "sample_profile": sample_profile,
        }
    )
    return signal


def load_octonet_uwb_file_as_radiotensor(
    path: Path,
    *,
    sample_id: str,
    dataset_name: str,
    node_id: int | None,
    activity: str,
    subject_id: int | None,
    exp_id: int | None,
    scene_id: int | None,
    sample_profile: str | None,
    window_start: str,
    window_end: str,
    user_id: int | None = None,
    allow_unsafe_pickle: bool = False,
    reader: Any | None = None,
) -> RadioTensor:
    """Read a UWB recording and select the contiguous half-open timestamp window.

    Window boundaries are ISO timestamps. Source relative time coordinates are
    converted to absolute seconds before selecting ``start <= time < end``.

    Args:
        path (Path): Filesystem path to the source or destination described by this operation.
        sample_id (str): Stable identity attached to the decoded sample.
        dataset_name (str): Dataset identity recorded in signal provenance.
        node_id (int | None): Optional sensor-node identifier within the selected modality.
        activity (str): Activity name attached to the sample.
        subject_id (int | None): Physical subject identity attached to provenance.
        exp_id (int | None): Experiment identifier attached to provenance.
        scene_id (int | None): Scene identifier attached to provenance.
        sample_profile (str | None): Preparation profile identifier attached to provenance.
        window_start (str): Inclusive source window boundary retained in provenance.
        window_end (str): Exclusive source window boundary retained in provenance.
        user_id (int | None): Source user identifier retained in provenance.
        allow_unsafe_pickle (bool): Explicit opt-in for trusted pickle deserialization.
        reader (Any | None): Optional custom decoder callable or reader-like object.

    Returns:
        RadioTensor: The selected time interval with sample provenance attached.

    Raises:
        TypeError: The reader does not return exactly one recording-level RadioTensor.
        ValueError: Time coordinates are absent or the selected window is empty or noncontiguous.
    """
    if reader is None:
        recording: object = read_octonet_uwb_pickle(path, allow_unsafe_pickle=allow_unsafe_pickle)
    else:
        recording = _read_recording(reader, path)
    if not isinstance(recording, RadioTensor):
        raise TypeError("OctoNet UWB reader must return one recording-level RadioTensor")
    start_s = datetime.fromisoformat(window_start).timestamp()
    end_s = datetime.fromisoformat(window_end).timestamp()
    time_coord = recording.metadata.get_coord("time")
    if time_coord is None:
        raise ValueError("OctoNet UWB recording is missing its time coordinate")
    timestamp_start = recording.metadata.timestamp_start
    if timestamp_start is None:
        raise ValueError("OctoNet UWB recording is missing its source start timestamp")
    absolute_times = np.asarray(time_coord.values, dtype=np.float64) + timestamp_start
    if not np.isfinite(timestamp_start) or not np.all(np.isfinite(absolute_times)):
        raise ValueError(f"OctoNet UWB timestamps contain non-finite values in {path}")
    indices = np.flatnonzero((absolute_times >= start_s) & (absolute_times < end_s))
    if indices.size == 0:
        raise ValueError(
            f"OctoNet UWB window {window_start}..{window_end} contains no frames in {path}"
        )
    if not np.array_equal(indices, np.arange(indices[0], indices[-1] + 1)):
        raise ValueError("OctoNet UWB window selection must be a contiguous time interval")
    signal: RadioTensor = recording[int(indices[0]) : int(indices[-1]) + 1]
    signal.metadata.extra.update(
        {
            "dataset": dataset_name,
            "sample_id": sample_id,
            "node_id": node_id,
            "activity": activity,
            "subject_id": subject_id,
            "user_id": user_id,
            "exp_id": exp_id,
            "scene_id": scene_id,
            "sample_profile": sample_profile,
            "window_start": window_start,
            "window_end": window_end,
        }
    )
    return signal


class OctonetWiFiDataset(Dataset[tuple[RadioTensor, int]]):
    """Single-modality OctoNet RF dataset materialized from the builtin dataset root."""

    def __init__(
        self,
        dataset_path: str,
        *,
        modality: str = "wifi",
        node_id: int = 1,
        radar_source: str | None = None,
        subject_id_column: str = "subject_id",
        subject_id_mapping: Mapping[int, int] | None = None,
        users: list[int] | None = None,
        experiment_ids: list[int] | None = None,
        activities: list[str] | None = None,
        label_mapping: Mapping[str, int] | None = None,
        mmwave_materialize_target_sizes: dict[str, int] | None = None,
        allow_unsafe_pickle: bool = False,
    ) -> None:
        """Index one Octonet node and resolve physical subject identities from metadata.

        Args:
            dataset_path (str): Local dataset directory. ``None`` uses the registered root resolver.
            modality (str): Signal modality selected from the declared configuration.
            node_id (int): Optional sensor-node identifier within the selected modality.
            subject_id_column (str): Metadata column identifying the physical subject.
            subject_id_mapping (Mapping[int, int] | None): Optional mapping from source user
                identifiers to physical subjects.
            users (list[int] | None): Legacy source experiment identifiers to retain.
            experiment_ids (list[int] | None): Explicit source user_id experiment filter,
                applied before resolving physical participant identities.
            activities (list[str] | None): Activity names to retain.
            label_mapping (Mapping[str, int] | None): Class IDs for the selected activities.
            mmwave_materialize_target_sizes (dict[str, int] | None): Optional named-axis sizes for
                decoded mmWave samples.
            allow_unsafe_pickle (bool): Explicit opt-in for source files requiring unrestricted
                pickle loading.
        """
        self.dataset_path = Path(dataset_path)
        if not isinstance(subject_id_column, str) or not subject_id_column.strip():
            raise ValueError("OctoNet subject_id_column must be a nonempty column name")
        self.subject_id_column = subject_id_column
        self.subject_id_mapping = _default_subject_mapping(
            self.dataset_path, subject_id_column, subject_id_mapping
        )
        self.subject_id_source = (
            "subject_id_mapping[user_id]"
            if self.subject_id_mapping is not None
            else self.subject_id_column
        )
        self.modality = _normalize_octonet_modality(modality)
        self.node_id = node_id
        self.radar_source = radar_source
        self.users = users
        self.experiment_ids = list(experiment_ids) if experiment_ids is not None else None
        self.activities = activities
        self.mmwave_materialize_target_sizes = (
            dict(mmwave_materialize_target_sizes or {}) if self.modality == "mmwave" else {}
        )
        self.allow_unsafe_pickle = validate_allow_unsafe_pickle(allow_unsafe_pickle)
        self._profile = _octonet_rf_profile(self.modality)
        self.samples = self._load_samples()
        if not self.samples:
            raise ValueError(
                f"No OctoNet {self.modality} samples for {self.radar_source or self.modality} "
                f"node {self.node_id} matched the filters in "
                f"{_octonet_metadata_path(self.dataset_path)}"
            )

        unique_activities = sorted({sample.activity for sample in self.samples})
        require_known_activities(unique_activities)
        self.label_mapping = (
            activity_label_mapping() if label_mapping is None else dict(label_mapping)
        )
        self._dataset_metadata = builtin_dataset_metadata(
            "octonet",
            name={"wifi": "OctonetWiFi", "mmwave": "OctonetMmWave", "uwb": "OctonetUWB"}[
                self.modality
            ],
            sample_count=len(self.samples),
            users=sorted(
                {sample.subject_id for sample in self.samples if sample.subject_id is not None}
            ),
            gestures=unique_activities,
            device_type=(
                "OctoNet radar (see sample reader_id)"
                if self.modality == "mmwave"
                else str(self._profile.get("capture_device", ""))
            ),
            center_freq=(
                float(self._profile["center_freq_hz"])
                if self.modality != "mmwave" and self._profile.get("center_freq_hz") is not None
                else None
            ),
            bandwidth=(
                float(self._profile["bandwidth_hz"])
                if self.modality != "mmwave" and self._profile.get("bandwidth_hz") is not None
                else None
            ),
            modalities=(self.modality,),
            extra={
                "experiment_ids": self.experiment_ids,
                "radar_source": self.radar_source,
                "mmwave_materialize_target_sizes_reader": "octonet/vayyar"
                if self.mmwave_materialize_target_sizes
                else None,
                "node_id": node_id,
                "modality": self.modality,
                "row_identity_field": "subject_id",
                "subject_id_source_column": self.subject_id_source,
            },
        )

    def _load_samples(self) -> list[OctonetWiFiSample]:
        meta_path = _octonet_metadata_path(self.dataset_path)
        if not meta_path.exists():
            raise FileNotFoundError(
                "OctoNet metadata CSV not found. Expected cut_manual.csv, "
                f"meta_data_with_cut_points.csv, or meta_data.csv under {self.dataset_path}"
            )
        template, reader_id = _octonet_source_selection(self.modality, self.radar_source)
        data_column = template.format(node_id=self.node_id)
        samples: list[OctonetWiFiSample] = []
        with open(meta_path, newline="", encoding="utf-8", errors="replace") as handle:
            reader = csv.DictReader(handle)
            _require_octonet_columns(
                reader.fieldnames, [data_column], meta_path, self.modality, self.radar_source
            )
            for row in reader:
                raw_path = safe_strip(row.get(data_column))
                if not raw_path:
                    continue
                user_id = _resolve_octonet_csv_user_id(row, meta_path, reader.line_num)
                if self.experiment_ids is not None and user_id not in self.experiment_ids:
                    continue
                activity = row["activity"].strip()
                if self.users is not None and user_id not in self.users:
                    continue
                if self.activities is not None and activity not in self.activities:
                    continue
                subject_id = _resolve_octonet_subject_id(
                    row,
                    self.subject_id_column,
                    path=meta_path,
                    row_number=reader.line_num,
                    user_id=user_id,
                    subject_id_mapping=self.subject_id_mapping,
                )
                exp_id = parse_optional_int(row.get("exp_id"))
                scene_id = parse_optional_int(row.get("scene_id"))
                scene_name = safe_strip(row.get("scene_name")) or None
                structured_csi = self.modality == "wifi" and (
                    _resolve_octonet_mini_csi_path(
                        _resolve_octonet_sample_path(self.dataset_path, raw_path)
                    ).suffix.lower()
                    == ".csi"
                )
                recording = OctonetWiFiSample(
                    relative_path=raw_path,
                    source_column=data_column,
                    reader_id="octonet/csi_structured" if structured_csi else reader_id,
                    user_id=user_id,
                    activity=activity,
                    node_id=self.node_id,
                    modality=self.modality,
                    started_at=_octonet_started_at_token(
                        row,
                        relative_path=raw_path,
                    ),
                    subject_id=subject_id,
                    exp_id=exp_id,
                    scene_id=scene_id,
                    scene_name=scene_name,
                    sample_profile=safe_strip(row.get("sample_profile")) or None,
                )
                if self.modality != "uwb":
                    samples.append(recording)
                    continue
                try:
                    boundaries = ast.literal_eval(str(row.get("cut_timestamps")))
                except (ValueError, SyntaxError) as exc:
                    raise ValueError(
                        f"Invalid OctoNet UWB cut_timestamps at {meta_path}, row {reader.line_num}"
                    ) from exc
                if not isinstance(boundaries, (list, tuple)) or len(boundaries) < 3:
                    raise ValueError(
                        f"OctoNet UWB requires at least three cut boundaries at {meta_path}, "
                        f"row {reader.line_num}"
                    )
                parsed = []
                for value in boundaries:
                    text = str(value)
                    for fmt in ("%Y-%m-%d %H.%M.%S.%f", "%Y-%m-%d %H:%M:%S.%f"):
                        try:
                            parsed.append(datetime.strptime(text, fmt))
                            break
                        except ValueError:
                            continue
                    else:
                        try:
                            parsed.append(datetime.fromisoformat(text))
                        except ValueError as exc:
                            raise ValueError(
                                f"Invalid OctoNet UWB cut boundary {text!r} at {meta_path}, "
                                f"row {reader.line_num}"
                            ) from exc
                # Match the official loader's segment accounting: discard the
                # first interval and the final two intervals.  When there are
                # too few boundaries for that rule, it still exposes the
                # first internal interval as one forced segment.
                window_count = max(len(parsed) - 4, 1)
                for window_index in range(window_count):
                    start, end = parsed[window_index + 1], parsed[window_index + 2]
                    if end <= start:
                        raise ValueError("OctoNet UWB cut boundaries must be strictly increasing")
                    samples.append(
                        replace(
                            recording,
                            window_index=window_index,
                            window_start=start.isoformat(),
                            window_end=end.isoformat(),
                        )
                    )
        return samples

    def _load_radiotensor(self, sample: OctonetWiFiSample) -> RadioTensor:
        sample_path = _resolve_octonet_sample_path(self.dataset_path, sample.relative_path)
        reader_id = sample.reader_id
        if reader_id is None:
            raise ValueError(f"Missing OctoNet {sample.modality} reader for {sample_path}")
        common: _ReadContext = {
            "sample_id": sample.sample_id(),
            "dataset_name": "octonet",
            "node_id": sample.node_id,
            "activity": sample.activity,
            "subject_id": sample.subject_id,
            "exp_id": sample.exp_id,
            "scene_id": sample.scene_id,
            "sample_profile": sample.sample_profile,
            "user_id": sample.user_id,
            "allow_unsafe_pickle": self.allow_unsafe_pickle,
        }
        if sample.modality == "wifi":
            signal = load_octonet_wifi_file_as_radiotensor(
                sample_path, reader_id=reader_id, **common
            )
        elif sample.modality == "mmwave":
            signal = load_octonet_mmwave_file_as_radiotensor(
                sample_path,
                reader_id=reader_id,
                materialize_target_sizes=(
                    self.mmwave_materialize_target_sizes if reader_id == "octonet/vayyar" else None
                ),
                **common,
            )
        else:
            signal = load_octonet_uwb_file_as_radiotensor(
                sample_path,
                window_start=str(sample.window_start),
                window_end=str(sample.window_end),
                **common,
            )
        if sample.modality == "mmwave" and self.mmwave_materialize_target_sizes:
            signal.metadata.extra["materialize_target_sizes"] = {
                "requested": dict(self.mmwave_materialize_target_sizes),
                "applies_to_reader": "octonet/vayyar",
                "applied": reader_id == "octonet/vayyar",
            }
        signal.metadata.extra["subject_id_source_column"] = self.subject_id_source
        signal.metadata.extra["source_column"] = sample.source_column
        return signal

    def __len__(self) -> int:
        """Return the number of samples exposed by this dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[RadioTensor, int]:
        """Decode a node sample and return its signal and integer activity target.

        Args:
            idx (int): Zero-based sample position in this dataset.
        """
        sample = self.samples[idx]
        return self._load_radiotensor(sample), self.label_mapping[sample.activity]

    def get_labels(self) -> list[int]:
        """Return integer classification targets in dataset order."""
        return [self.label_mapping[sample.activity] for sample in self.samples]

    def get_label_mapping(self) -> dict[str, int]:
        """Return a copy of the mapping from class names to integer targets."""
        return self.label_mapping.copy()

    def get_sample(self, idx: int) -> OctonetWiFiSample:
        """Return the stored sample descriptor at ``idx`` without decoding its signal."""
        return self.samples[idx]

    def get_sample_id(self, idx: int) -> str:
        """Return the stable sample identifier at dataset position ``idx``."""
        return self.samples[idx].sample_id()

    def get_group_id(self, idx: int) -> str:
        """Return the acquisition-group identifier at dataset position ``idx``."""
        return self.samples[idx].group_id()

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return metadata records in dataset order without decoding signal payloads."""
        from octosense.datasets.core.source_issues import SourceIssueIndex

        if not hasattr(self, "_source_issue_index"):
            self._source_issue_index = SourceIssueIndex(
                Path(__file__).parents[1] / "sources" / "source_issues.json"
            )
        return [
            {
                **self._source_issue_index.metadata(
                    [
                        (
                            sample.relative_path,
                            _resolve_octonet_sample_path(self.dataset_path, sample.relative_path),
                        )
                    ]
                ),
                "sample_index": int(index),
                "sample_id": sample.sample_id(),
                "sample_group_id": sample.group_id(),
                "node_id": int(sample.node_id),
                "modality": str(sample.modality),
                "source_column": sample.source_column,
                "reader_id": sample.reader_id,
                "activity": str(sample.activity),
                "label": int(self.label_mapping[sample.activity]),
                "user_id": int(sample.user_id),
                "subject_id": int(sample.subject_id) if sample.subject_id is not None else None,
                "subject_id_source_column": self.subject_id_source,
                "exp_id": int(sample.exp_id) if sample.exp_id is not None else None,
                "scene_id": int(sample.scene_id) if sample.scene_id is not None else None,
                "sample_profile": str(sample.sample_profile)
                if sample.sample_profile is not None
                else None,
                "window_index": sample.window_index,
                "window_start": sample.window_start,
                "window_end": sample.window_end,
            }
            for index, sample in enumerate(self.samples)
        ]

    def sample_describe_tree(self) -> DescribeNode:
        """Describe the sample representation from metadata without decoding a sample."""
        reader_ids = sorted(
            {sample.reader_id for sample in self.samples if sample.reader_id is not None}
        )
        fields: dict[str, object] = {
            "dataset": DATASET_ID,
            "variant": None,
            "modality": self.modality,
        }
        if len(reader_ids) == 1:
            fields["reader_id"] = reader_ids[0]
            if reader_ids[0] == "octonet/csi_structured":
                fields["axes"] = ["time", "subc", "rx"]
        elif len(reader_ids) > 1:
            fields["reader_ids"] = reader_ids
        return deferred_sample_describe_node(
            schema_source="octonet/schema.yaml",
            fields=fields,
        )

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        """Return the dataset-level identity, acquisition, and population metadata."""
        return self._dataset_metadata

    @property
    def dataset_card(self) -> DatasetCard:
        """Return the registered dataset card, including access and license information."""
        return _octonet_card()


def detect_octonet_wifi_node_id(dataset_root: Path) -> int:
    """Return the lowest Wi-Fi node identifier with nonempty paths in the annotation CSV.

    Args:
        dataset_root (Path): Explicit dataset root override for artifact construction.
    """
    return detect_octonet_node_id(dataset_root, modality="wifi")


def detect_octonet_node_id(
    dataset_root: Path,
    *,
    modality: str,
    radar_source: str | None = None,
) -> int:
    """Return the lowest node with data for the requested modality and sensor."""
    meta_path = _octonet_metadata_path(dataset_root)
    if not meta_path.exists():
        raise FileNotFoundError(f"OctoNet {modality} metadata CSV not found at {meta_path}")
    modality = _normalize_octonet_modality(modality)
    template, _ = _octonet_source_selection(modality, radar_source)
    column_pattern = re.escape(template).replace(re.escape("{node_id}"), r"(\d+)")
    with open(meta_path, newline="", encoding="utf-8", errors="replace") as handle:
        reader = csv.DictReader(handle)
        nodes = {
            int(match.group(1)): field
            for field in reader.fieldnames or ()
            if (match := re.fullmatch(column_pattern, field)) is not None
        }
        if not nodes:
            raise ValueError(
                f"Missing OctoNet {modality} ({radar_source or modality}) columns "
                f"matching {template!r} in {meta_path}"
            )
        available = {
            node_id
            for row in reader
            for node_id, column in nodes.items()
            if safe_strip(row.get(column))
        }
    if not available:
        raise ValueError(
            f"No OctoNet {modality} ({radar_source or modality}) paths for {template!r} "
            f"in {meta_path}"
        )
    return min(available)


def _normalize_octonet_modality(modality: str) -> str:
    normalized = str(modality).strip().lower()
    if normalized not in {"wifi", "mmwave", "uwb"}:
        raise ValueError("OctoNet currently supports modality='wifi', 'mmwave', or 'uwb'")
    return normalized


def _octonet_source_selection(modality: str, radar_source: str | None) -> tuple[str, str]:
    if modality == "mmwave":
        sources = _octonet_mapping_field("radar_sources")
        if radar_source not in sources:
            raise ValueError("OctoNet mmWave requires radar_source='fmcw' or 'vayyar'")
        profile = sources[radar_source]
    else:
        if radar_source is not None:
            raise ValueError("OctoNet radar_source is only valid for modalities=['mmwave']")
        profile = _octonet_rf_profile(modality)
    return str(profile["data_path_column_template"]), str(profile["reader_id"])


def _require_octonet_columns(
    fieldnames: list[str] | None,
    columns: list[str],
    path: Path,
    modality: str,
    radar_source: str | None,
) -> None:
    missing = [column for column in columns if column not in (fieldnames or ())]
    if missing:
        raise ValueError(
            f"Missing OctoNet {modality} ({radar_source or modality}) columns {missing} in {path}"
        )


# Exact CSV spelling defects in publisher revision 4f2d253596bd06274575b481021cba4007759922.
# Each replacement is authenticated against that revision's LFS size and SHA-256.
# This is not a general filename spelling correction or a legacy-path migration.
_PINNED_SOURCE_PATH_ALIASES = {
    "node_1/1_mmWave_1_7_strechoneself_2_20240527180738.pickle": (
        "node_1/1_mmWave_1_7_stretchoneself_2_20240527180738.pickle",
        625060,
        "2c62043af66ff614967a3399863bd83cd6658fda7e40f319134aaa8747beed56",
    ),
    "node_2/2_mmwave_1_7_strechoneself_2_20240527180738.pickle": (
        "node_2/2_mmwave_1_7_stretchoneself_2_20240527180738.pickle",
        792945,
        "fb675aad6e6900d5ce3fe38c4fcff07731ef9be6f47c17a8fc7da790a7ce231b",
    ),
    "node_3/3_mmwave_1_7_strechoneself_2_20240527180738.pickle": (
        "node_3/3_mmwave_1_7_stretchoneself_2_20240527180738.pickle",
        947421,
        "11a8e8f461115b74945e18e332b2445b73d35f7a3e0eff0fd870015e448ed67d",
    ),
    "node_4/4_mmwave_1_7_strechoneself_2_20240527180738.pickle": (
        "node_4/4_mmwave_1_7_stretchoneself_2_20240527180738.pickle",
        828109,
        "781c4159030113ec15bf4761d0724d90c681a5b4f0e04e05295c29e816216d71",
    ),
    "node_5/5_mmwave_1_7_strechoneself_2_20240527180738.pickle": (
        "node_5/5_mmwave_1_7_stretchoneself_2_20240527180738.pickle",
        793365,
        "be20ccb11ec686b922267aac4bbb5bac2a6ca9d608e94dd38032d9c01411196f",
    ),
    "node_1/1_vayyarmmwave_1_7_strechoneself_2_20240527180738.pickle": (
        "node_1/1_vayyarmmwave_1_7_stretchoneself_2_20240527180738.pickle",
        120323852,
        "7d3b85aa5d5153d0f96fa057309466837a78be04e4b38e35019b3f802d933c8b",
    ),
}


def _resolve_octonet_pinned_source_alias(
    dataset_path: Path, relative_path: str, candidate: Path
) -> Path:
    """Resolve only authenticated publisher spelling aliases, preserving existing paths."""
    alias = _PINNED_SOURCE_PATH_ALIASES.get(relative_path)
    if alias is not None and not candidate.exists():
        replacement, expected_bytes, expected_sha256 = alias
        corrected = dataset_path / replacement
        if not corrected.resolve().is_relative_to(dataset_path.resolve()):
            raise ValueError("OctoNet pinned source alias escapes dataset root")
        if corrected.is_file():
            with corrected.open("rb") as stream:
                if corrected.stat().st_size != expected_bytes or (
                    hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256
                ):
                    raise ValueError("OctoNet pinned source alias size/SHA-256 mismatch")
            return corrected
    return candidate


def _resolve_octonet_sample_path(dataset_path: Path, relative_path: str) -> Path:
    path = Path(relative_path)
    if path.is_absolute():
        candidate = path
    else:
        candidate = dataset_path / path
    candidate = _resolve_octonet_pinned_source_alias(dataset_path, relative_path, candidate)
    if candidate.is_dir():
        pickles = sorted(candidate.glob("*.pickle"))
        if len(pickles) == 1:
            return pickles[0]
    return candidate


__all__ = [
    "DATASET_ID",
    "OCTONET_WIFI_BANDWIDTH",
    "OCTONET_WIFI_CENTER_FREQ",
    "OCTONET_MMWAVE_BANDWIDTH",
    "OCTONET_MMWAVE_CENTER_FREQ",
    "OctonetWiFiDataset",
    "OctonetWiFiSample",
    "OCTONET_MODALITY_READER_IDS",
    "detect_octonet_node_id",
    "detect_octonet_wifi_node_id",
    "load_octonet_mmwave_file_as_radiotensor",
    "load_octonet_uwb_file_as_radiotensor",
    "load_octonet_wifi_file_as_radiotensor",
    "parse_optional_int",
]
