"""Lazy, digest-verified whole recordings from the pinned four-sensor OctoNet release.

No local CSV, participant mapping, or network inventory is needed for the
Hugging Face per-record release. Source user IDs are experiment IDs; this
whole-record population does not assert a participant train/test split.
"""

from __future__ import annotations

import copy
import gzip
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeGuard

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from octosense.datasets.audit.availability import InspectionResult, InspectorSpec
from octosense.datasets.core.member_fields import metadata_int
from octosense.datasets.core.packaged_metadata import read_packaged_parquet
from octosense.datasets.core.schema import DatasetMetadata, builtin_dataset_metadata
from octosense.io.profiles.wifi import build_centered_wifi_subcarrier_indices
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor, build_axis_schema_for_modality

from . import tutorial
from ._decoders import (
    build_octonet_uwb_axis_schema,
    extract_octonet_wifi_payload,
    timestamp_to_seconds,
)
from .labels import activity_label_mapping, activity_labels
from .release_dataset import SourceUnpickler
from .release_index import SCHEMA_VERSION, ManifestEntry, ReleaseManifest, parse_release_file
from .tutorial import REPOSITORY, REVISION

_SOURCES_DIR = Path(__file__).resolve().parents[1] / "sources"
_METADATA_DIR = Path(__file__).resolve().parents[1] / "metadata"
_PACKAGED_FULL_MANIFEST = _SOURCES_DIR / "full_manifest.json.gz"

SENSOR_TOKENS: dict[str, frozenset[str]] = {
    "fmcw": frozenset({"mmWave", "mmwave"}),
    "vayyar": frozenset({"vayyarmmwave"}),
    "wifi": frozenset({"wifi"}),
    "uwb": frozenset({"uwb"}),
}

SENSOR_REPRESENTATIONS: dict[str, str] = {
    "fmcw": "point_cloud",
    "vayyar": "sfcw_complex",
    "wifi": "csi",
    "uwb": "cir",
}


type WaveformRecording = tuple[NDArray[Any], NDArray[np.float64], list[str]]
type RadarRecording = tuple[NDArray[Any], tuple[str, ...], dict[str, object]]


def _are_radar_records(objects: list[object]) -> TypeGuard[list[dict[object, object]]]:
    return bool(objects) and all(isinstance(obj, dict) for obj in objects)


@lru_cache(maxsize=1)
def full_manifest() -> ReleaseManifest:
    """Validate the package-owned complete inventory before selecting any files."""
    with gzip.open(_PACKAGED_FULL_MANIFEST, "rt", encoding="utf-8") as stream:
        payload: ReleaseManifest = json.load(stream)
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("repository") != REPOSITORY
        or payload.get("revision") != REVISION
        or not payload.get("files")
    ):
        raise ValueError("Invalid packaged OctoNet full release manifest")
    paths: set[str] = set()
    sensors: set[str] = set()
    for entry in payload["files"]:
        item = parse_release_file(entry["path"], entry["size_bytes"])
        if item.path in paths or any(entry.get(k) != v for k, v in item.to_dict().items()):
            raise ValueError("OctoNet full manifest contains conflicting source identities")
        paths.add(item.path)
        sensor = next(
            (s for s, tokens in SENSOR_TOKENS.items() if item.source_modality_token in tokens),
            None,
        )
        if sensor is None:
            raise ValueError("OctoNet full manifest contains an unsupported sensor")
        sensors.add(sensor)
        if not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")):
            raise ValueError("OctoNet full manifest requires source SHA-256 digests")
    if sensors != set(SENSOR_TOKENS):
        raise ValueError("OctoNet full manifest must include all four sensors")
    for omission in payload.get("omitted", []):
        if omission.get("sensor") not in SENSOR_TOKENS or omission.get("size_bytes") != 0:
            raise ValueError("OctoNet omitted files must identify zero-byte sensor records")
        parse_release_file(omission["path"], 0)
        if omission["path"] in paths:
            raise ValueError("OctoNet omitted source path is duplicated")
        paths.add(omission["path"])
    return payload


_PACKAGED_SENSOR_POPULATION_COUNTS: dict[str, tuple[int, int]] = {
    "fmcw": (4848, 57),
    "vayyar": (974, 0),
    "wifi": (3895, 0),
    "uwb": (976, 0),
}


def full_root(path: Path | None) -> Path:
    """Resolve an explicit root or the cache directory for OctoNet full."""
    if path is not None:
        return Path(path).expanduser().resolve()
    datasets_root = os.environ.get("OCTOSENSE_DATASETS_ROOT")
    if datasets_root:
        return (Path(datasets_root).expanduser() / "octonet").resolve()
    cache = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser()
    return (cache / "octosense" / "datasets" / "octonet" / "release").resolve()


def sensor_entries(manifest: ReleaseManifest, sensor: str) -> tuple[list[ManifestEntry], int, int]:
    """Return sorted nonempty manifest entries and population counts for one sensor."""
    if sensor not in SENSOR_TOKENS:
        raise ValueError(
            f"Unsupported OctoNet sensor {sensor!r}; expected one of {sorted(SENSOR_TOKENS)}"
        )
    tokens = SENSOR_TOKENS[sensor]
    population = [e for e in manifest["files"] if e["source_modality_token"] in tokens]
    usable = sorted((e for e in population if e["size_bytes"] > 0), key=lambda e: e["path"])
    omitted = sum(e.get("sensor") == sensor for e in manifest.get("omitted", []))
    return usable, len(population) + omitted, (len(population) - len(usable)) + omitted


def full_record_sample_id(path: str) -> str:
    """Identify one whole recording by its immutable release path."""
    identity = json.dumps([REPOSITORY, REVISION, path]).encode()
    return "octonet:recording:" + hashlib.sha256(identity).hexdigest()


def build_full_release_dataset(
    dataset_root: Path,
    *,
    sensor: str,
    task: str = "activity",
    lazy_download: bool = False,
) -> FullReleaseDataset:
    """Load the required packaged sample index for one sensor."""
    if sensor not in SENSOR_TOKENS:
        raise ValueError(
            f"Unsupported OctoNet sensor {sensor!r}; expected one of {sorted(SENSOR_TOKENS)}"
        )
    parquet_path = _METADATA_DIR / f"full_{sensor}.parquet"
    try:
        rows = read_packaged_parquet(parquet_path)
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Missing OctoNet full {sensor} sample index: {parquet_path}. "
            "Prepare it with scripts/build_octonet_packaged_tables.py before loading."
        ) from exc
    total_population, zero_byte_count = _PACKAGED_SENSOR_POPULATION_COUNTS[sensor]
    dataset = FullReleaseDataset(
        dataset_root,
        rows,
        sensor,
        task=task,
        lazy_download=lazy_download,
    )
    dataset._dataset_metadata.extra.update(
        source_population_files=total_population,
        zero_byte_source_files=zero_byte_count,
        acquisition="per_sample_verified_download" if lazy_download else "local_verified_files",
    )
    return dataset


class FullReleaseDataset(Dataset[tuple[RadioTensor, int]]):
    """One source recording per sample, with stable sensor-wide activity IDs."""

    def __init__(
        self,
        root: Path,
        rows: list[dict[str, object]],
        sensor: str,
        *,
        task: str = "activity",
        lazy_download: bool = False,
    ) -> None:
        if sensor not in SENSOR_TOKENS:
            raise ValueError(f"Unsupported OctoNet sensor: {sensor!r}")
        self.root = Path(root).expanduser().resolve()
        self._entries: list[ManifestEntry] | None = None
        self.sensor = sensor
        self.modality = "mmwave" if sensor in {"fmcw", "vayyar"} else sensor
        self.representation = SENSOR_REPRESENTATIONS[sensor]
        self.task = task
        self.lazy_download = bool(lazy_download)
        self.activities = list(activity_labels())
        self.mapping = activity_label_mapping()
        self.rows: list[dict[str, object]] = []
        for raw_row in rows:
            row = dict(raw_row)
            label = metadata_int(row["label"])
            if not 0 <= label < len(self.activities):
                raise ValueError(f"Invalid OctoNet {sensor} Parquet activity label: {label}")
            row["label"] = label
            row["activity"] = self.activities[label]
            self.rows.append(row)
        self._dataset_metadata: DatasetMetadata = builtin_dataset_metadata(
            "octonet",
            name=f"OctoNet full {sensor} recordings",
            sample_count=len(self.rows),
            modalities=(self.modality,),
            gestures=self.activities,
            extra={
                "variant": "full",
                "representation": self.representation,
                "task": task,
                **({"sensor": sensor} if self.modality == "mmwave" else {}),
                "source_revision": REVISION,
                "source_repository": REPOSITORY,
            },
        )

    @property
    def entries(self) -> list[ManifestEntry]:
        """Return ordered manifest entries, loading the packaged manifest on demand."""
        if self._entries is None:
            usable, _, _ = sensor_entries(full_manifest(), self.sensor)
            by_id = {full_record_sample_id(entry["path"]): entry for entry in usable}
            try:
                self._entries = [by_id[str(row["sample_id"])] for row in self.rows]
            except KeyError as exc:
                raise ValueError(
                    f"OctoNet {self.sensor} Parquet sample ID has no pinned manifest entry: {exc}"
                ) from exc
        return self._entries

    def download_all(self) -> None:
        """Verify or acquire every selected recording without decoding signal payloads."""
        self.root.mkdir(parents=True, exist_ok=True)
        for entry in self.entries:
            tutorial._download_file(self.root, entry)

    @property
    def reader_id(self) -> str:
        """Identify the sensor-specific decoding contract."""
        return (
            f"octonet/{self.sensor}"
            if self.modality == "mmwave"
            else f"octonet/{self.modality}_pickle"
        )

    def __len__(self) -> int:
        """Return the number of selected recording files."""
        return len(self.rows)

    def _read_verified_objects(self, index: int, *, acquire: bool) -> list[object]:
        entry = self.entries[index]
        if acquire:
            self.root.mkdir(parents=True, exist_ok=True)
            tutorial._download_file(self.root, entry)
        path = self.root / entry["path"]
        if not path.resolve().is_relative_to(self.root):
            raise ValueError("OctoNet full source path escapes dataset root")
        with path.open("rb") as stream:
            if path.stat().st_size != entry["size_bytes"]:
                raise ValueError("OctoNet full source size mismatch")
            if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                raise ValueError("OctoNet full source SHA-256 mismatch")
            stream.seek(0)
            objects = []
            while stream.peek(1):
                objects.append(SourceUnpickler(stream).load())
        return objects

    def _decode_wifi_uwb(self, index: int, *, acquire: bool) -> WaveformRecording:
        objects = self._read_verified_objects(index, acquire=acquire)
        records = objects[0] if len(objects) == 1 and isinstance(objects[0], list) else objects
        if self.modality == "wifi":
            chunks, timestamps = [], []
            for record in records:
                if not isinstance(record, dict):
                    raise ValueError("OctoNet Wi-Fi records must be mappings")
                if "modality_data" in record:
                    frames, record_times, _ = extract_octonet_wifi_payload(record)
                else:
                    if "data" not in record or "timestamp" not in record:
                        raise ValueError("OctoNet Wi-Fi records require data and timestamp")
                    frames = np.asarray(record["data"])
                    if frames.dtype.kind not in "iufc":
                        raise ValueError("OctoNet Wi-Fi CSI must be numeric")
                    record_times = record["timestamp"]
                    if frames.ndim == 2:
                        frames = frames[None, ...]
                        record_times = [record_times]
                    if frames.ndim != 3 or not isinstance(record_times, (list, tuple, np.ndarray)):
                        raise ValueError("OctoNet Wi-Fi requires CSI shaped (time, rx, subc)")
                    frames = frames.astype(np.complex64)
                if len(record_times) != len(frames):
                    raise ValueError("OctoNet Wi-Fi timestamp count differs from frame count")
                chunks.append(frames)
                timestamps.extend(record_times)
            if not chunks or len({chunk.shape[1:] for chunk in chunks}) != 1:
                raise ValueError("OctoNet Wi-Fi requires nonempty records with constant CSI axes")
            frames = np.concatenate(chunks, axis=0)
            values = frames.transpose(0, 2, 1)[:, :, None, :]
        else:
            uwb_frames, timestamps = [], []
            for record in records:
                if (
                    not isinstance(record, dict)
                    or "frame" not in record
                    or "timestamp" not in record
                ):
                    raise ValueError("OctoNet UWB records require frame and timestamp")
                frame = np.asarray(record["frame"])
                if frame.ndim != 1 or frame.dtype.kind not in "iuf":
                    raise ValueError("OctoNet UWB frame must be a real numeric vector")
                uwb_frames.append(frame)
                timestamps.append(record["timestamp"])
            if not uwb_frames or len({frame.shape for frame in uwb_frames}) != 1:
                raise ValueError("OctoNet UWB requires nonempty frames of equal tap count")
            values = np.stack(uwb_frames).astype(np.float32)
        if not values.size or not np.isfinite(values).all():
            raise ValueError("OctoNet recording contains empty or nonfinite signal values")
        converted = []
        for position, value in enumerate(timestamps):
            try:
                seconds = timestamp_to_seconds(value)
            except (ValueError, TypeError, OverflowError) as exc:
                raise ValueError(
                    f"OctoNet recording timestamp is unparseable at frame {position}: {value!r}"
                ) from exc
            if not np.isfinite(seconds):
                raise ValueError(
                    f"OctoNet recording timestamp is nonfinite at frame {position}: {value!r}"
                )
            converted.append(seconds)
        times = np.asarray(converted, dtype=np.float64)
        if not len(times):
            raise ValueError("OctoNet recording has no source timestamps")
        return np.ascontiguousarray(values), times, [str(value) for value in timestamps]

    def _decode_radar(self, index: int, *, acquire: bool) -> RadarRecording:
        objects = self._read_verified_objects(index, acquire=acquire)
        if len(objects) == 1 and isinstance(objects[0], list):
            objects = objects[0]
        if not _are_radar_records(objects):
            raise ValueError("OctoNet radar requires nonempty source record mappings")
        if self.sensor == "fmcw":
            frames, times = [], []
            for obj in objects:
                data = obj.get("data")
                if not isinstance(data, dict) or not all(
                    k in data for k in ("x", "y", "z", "velocity")
                ):
                    raise ValueError("OctoNet FMCW requires x/y/z/velocity point arrays")
                columns = [np.asarray(data[k]) for k in ("x", "y", "z", "velocity")]
                if (
                    any(c.ndim != 1 or c.dtype.kind not in "iuf" for c in columns)
                    or len({len(c) for c in columns}) != 1
                ):
                    raise ValueError("OctoNet FMCW point fields must be aligned numeric vectors")
                if "numObj" in data and int(data["numObj"]) != len(columns[0]):
                    raise ValueError("OctoNet FMCW numObj differs from point count")
                frames.append(np.stack(columns, axis=-1))
                times.append(
                    str(obj.get("timestamp")) if obj.get("timestamp") is not None else None
                )
            counts = [len(frame) for frame in frames]
            values = np.zeros(
                (len(frames), max(counts), 4), dtype=np.result_type(*[f.dtype for f in frames])
            )
            for i, frame in enumerate(frames):
                values[i, : len(frame)] = frame
            extra = {
                "point_counts": counts,
                "source_timestamps": times,
                "feature_names": ["x", "y", "z", "velocity"],
                "representation": "fmcw_point_cloud",
                "padding": "zero; use point_counts",
                "nonfinite_policy": "preserve_source_values",
                "nonfinite_value_count": int((~np.isfinite(values)).sum()),
            }
            return values, ("time", "point", "feature"), extra
        cubes = []
        timestamps: list[str] = []
        for obj in objects:
            cube = np.asarray(obj.get("data"))
            if cube.ndim != 3 or cube.dtype.kind not in "iufc" or not cube.size:
                raise ValueError("OctoNet Vayyar requires numeric (txrx, adc, time) cubes")
            source_times = obj.get("timestamps")
            if source_times is not None:
                flat = np.asarray(source_times).reshape(-1)
                if len(flat) != cube.shape[2]:
                    raise ValueError("OctoNet Vayyar timestamps must match the time axis")
                timestamps.extend(str(value) for value in flat)
            cubes.append(cube)
        if len({cube.shape[:2] for cube in cubes}) != 1:
            raise ValueError("OctoNet Vayyar channel and frequency axes must remain constant")
        values = np.concatenate(cubes, axis=2)
        return (
            values,
            ("txrx", "adc", "time"),
            {
                "representation": "vayyar_sfcw",
                "source_timestamps": timestamps,
                "adc_axis_meaning": "source_frequency_step_index_not_fmcw_fast_time",
                "nonfinite_policy": "preserve_source_values",
                "nonfinite_value_count": int((~np.isfinite(values)).sum()),
            },
        )

    def _decode(self, index: int, *, acquire: bool = False) -> RadarRecording | WaveformRecording:
        if self.sensor in {"fmcw", "vayyar"}:
            return self._decode_radar(index, acquire=acquire)
        return self._decode_wifi_uwb(index, acquire=acquire)

    def __getitem__(self, index: int) -> tuple[RadioTensor, int]:
        acquire = self.lazy_download
        if self.sensor in {"fmcw", "vayyar"}:
            values, axes, extra = self._decode_radar(index, acquire=acquire)
            metadata = SignalMetadata(
                modality="mmwave",
                reader_id=f"octonet/{self.sensor}",
                capture_device="IWR1843BOOST" if self.sensor == "fmcw" else "Vayyar IMAGEVK-74",
                extra={**self.rows[index], **extra, "source_sha256": self.entries[index]["sha256"]},
            )
            for axis, size in zip(axes, values.shape, strict=True):
                metadata.set_coord(
                    axis, np.arange(size), unit="frame" if axis == "time" else "index"
                )
            return RadioTensor(
                torch.from_numpy(np.ascontiguousarray(values)), AxisSchema(axes), metadata
            ), metadata_int(self.rows[index]["label"])

        values, times, timestamps = self._decode_wifi_uwb(index, acquire=acquire)
        regressions = (np.flatnonzero(np.diff(times) < 0) + 1).tolist()
        metadata = SignalMetadata(
            modality=self.modality,
            timestamp_start=float(times[0]),
            reader_id=f"octonet/{self.modality}_pickle",
            capture_device=(
                "AX200" if self.modality == "wifi" else "OctoNet UWB (device unspecified)"
            ),
            extra={
                **self.rows[index],
                "sample_granularity": "whole_record",
                "label_source": "filename_activity",
                "source_timestamps": timestamps,
                "source_timestamp_seconds": times.tolist(),
                "source_timestamp_unit": "s",
                "source_timestamp_conversion": (
                    "Numeric values are source seconds; datetime values use Python timestamp() "
                    "semantics (naive datetimes use the execution host local timezone). "
                    "The source clock is not independently calibrated."
                ),
                "time_coordinate_reference": "source_timestamp_seconds_minus_first",
                "time_order": "source_packet_order",
                "source_timestamp_status": "nonmonotonic" if regressions else "nondecreasing",
                "source_timestamp_negative_diff_count": len(regressions),
                "source_timestamp_negative_diff_positions": regressions,
                "source_timestamp_position_convention": "zero_based_later_frame",
                "source_sha256": self.entries[index]["sha256"],
            },
        )
        metadata.set_coord("time", times - times[0], unit="s")
        if self.modality == "wifi":
            subcarriers = build_centered_wifi_subcarrier_indices(values.shape[1])
            metadata.set_coord("subc", subcarriers, unit="index")
            metadata.extra["pilot_interpolated"] = False
            metadata.extra["dimension_names"] = ("time", "subc", "tx", "rx")
            metadata.extra["data_format"] = "complex64[time,subc,tx,rx]"
            metadata.extra["num_subc"] = int(values.shape[1])
            metadata.extra["num_tx"] = int(values.shape[2])
            metadata.extra["num_rx"] = int(values.shape[3])
            schema = build_axis_schema_for_modality("wifi")
        else:
            metadata.set_coord("tap", np.arange(values.shape[1]), unit="index")
            schema = build_octonet_uwb_axis_schema()
        signal = RadioTensor(torch.from_numpy(values), schema, metadata)
        signal.validate()
        return signal, metadata_int(self.rows[index]["label"])

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        """Return metadata for the selected whole-record population."""
        return self._dataset_metadata

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return filename-derived labels and stable source identities."""
        return copy.deepcopy(self.rows)

    def get_labels(self) -> list[int]:
        """Return targets in the same order as source records."""
        return [metadata_int(row["label"]) for row in self.rows]

    def get_label_mapping(self) -> dict[str, int]:
        """Return stable activity IDs for this sensor's packaged population."""
        return dict(self.mapping)

    def get_sample_id(self, index: int) -> str:
        """Return the stable sample identifier at dataset position ``index``."""
        return str(self.rows[index]["sample_id"])

    def get_group_id(self, index: int) -> str:
        """Return the group identifier at dataset position ``index``."""
        row = self.rows[index]
        group = [
            str(row["scene_id"]),
            str(row["source_user_id"]),
            str(row["activity"]),
            str(row["trial_id"]),
            str(row["source_filename_timestamp"]),
        ]
        return (
            "octonet:record-group:"
            + hashlib.sha256(json.dumps([REPOSITORY, REVISION, group]).encode()).hexdigest()
        )

    def sample_describe_tree(self) -> dict[str, object]:
        """Return metadata-only sample schema without reading capture files."""
        schema_by_sensor: dict[str, dict[str, object]] = {
            "fmcw": {
                "representation": "point_cloud",
                "sensor": "fmcw",
                "axes": ["time", "point", "feature"],
                "shape": ["variable", "variable", 4],
                "reader_id": "octonet/fmcw",
            },
            "vayyar": {
                "representation": "sfcw_complex",
                "sensor": "vayyar",
                "axes": ["txrx", "adc", "time"],
                "shape": ["variable", "variable", "variable"],
                "reader_id": "octonet/vayyar",
            },
            "wifi": {
                "representation": "csi",
                "axes": ["time", "subc", "tx", "rx"],
                "shape": ["variable", "variable", 1, "variable"],
                "reader_id": "octonet/wifi_pickle",
            },
            "uwb": {
                "representation": "cir",
                "axes": ["time", "tap"],
                "shape": ["variable", "variable"],
                "reader_id": "octonet/uwb_pickle",
            },
        }
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": schema_by_sensor[self.sensor],
        }

    def modality_audit_paths(self, index: int) -> dict[str, Path]:
        """Return the source file belonging to a sample."""
        return {self.modality: self.root / self.entries[index]["path"]}

    def _inspect(self, path: Path) -> InspectionResult:
        index = next(
            (i for i, entry in enumerate(self.entries) if self.root / entry["path"] == path), None
        )
        if index is None:
            return InspectionResult("invalid", "Unknown recording source")
        try:
            self._decode(index, acquire=False)
        except FileNotFoundError:
            return InspectionResult("missing", "Recording source is absent")
        except OSError as exc:
            return InspectionResult("error", str(exc))
        except Exception as exc:
            return InspectionResult("invalid", str(exc))
        return InspectionResult("available", "Verified digest, signal shape and source timestamps")

    def modality_audit_inspectors(self) -> dict[str, InspectorSpec]:
        """Validate the source bytes and decoded signal for each selected sample."""
        return {self.modality: InspectorSpec(self._inspect, "octonet-full-recording", "1")}


__all__ = [
    "FullReleaseDataset",
    "REPOSITORY",
    "REVISION",
    "SCHEMA_VERSION",
    "SENSOR_REPRESENTATIONS",
    "SENSOR_TOKENS",
    "build_full_release_dataset",
    "full_manifest",
    "full_root",
    "parse_release_file",
    "sensor_entries",
]
