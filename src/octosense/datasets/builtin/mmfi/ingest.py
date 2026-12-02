"""Ingest owner for the MM-Fi builtin dataset."""

from __future__ import annotations

import json
import stat
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.io as scio
import torch
from torch.utils.data import Dataset

from octosense.core.describe import DescribeNode
from octosense.datasets.base import resolve_dataset_root
from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import (
    DatasetCard,
    get_dataset_binding_payload,
    get_dataset_card,
    get_dataset_schema,
)
from octosense.datasets.core.schema import DatasetMetadata, builtin_dataset_metadata
from octosense.datasets.core.task_binding import task_vocabulary_labels
from octosense.io.readers._base import ReaderError
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor

_PACKAGED_UPSTREAM_EMPTY_FRAMES = Path(__file__).parent / "sources" / "upstream_empty_frames.json"
_MMWAVE_CENTER_FREQ_HZ = None
_MMWAVE_BANDWIDTH_HZ = None
_MMWAVE_AXIS_SCHEMA = AxisSchema(("time", "point", "feature"))


def _sample_context(sample_root: Path) -> dict[str, str]:
    action_dir = sample_root.parent
    subject_dir = action_dir.parent
    scene_dir = subject_dir.parent
    return {
        "scene": scene_dir.name,
        "subject": subject_dir.name,
        "action": action_dir.name,
        "sample_path": str(sample_root),
    }


def validate_mmfi_point_cloud_dir(sample_root: str | Path) -> tuple[bool, str]:
    """Check that a sample directory exists and contains ``frame*.bin`` files."""
    path = Path(sample_root)
    if not path.exists():
        return False, f"Sample directory not found: {path}"
    if not path.is_dir():
        return False, f"MM-Fi mmWave reader expects a sample directory, got: {path}"
    if not list(path.glob("frame*.bin")):
        return False, f"No frame*.bin files found under {path}"
    return True, ""


def read_mmfi_point_cloud(
    sample_root: str | Path,
    *,
    max_points: int | None = None,
) -> RadioTensor:
    """Load an MM-Fi sample directory as padded float32 point-cloud frames."""
    path = Path(sample_root)
    is_valid, message = validate_mmfi_point_cloud_dir(path)
    if not is_valid:
        raise ReaderError(message)

    resolved_max_points = None if max_points is None else int(max_points)
    frame_arrays: list[np.ndarray] = []
    point_counts: list[int] = []
    for bin_path in sorted(path.glob("frame*.bin")):
        raw = np.fromfile(bin_path, dtype=np.float64)
        if raw.size == 0:
            points = np.zeros((0, 5), dtype=np.float32)
        else:
            points = raw.reshape(-1, 5).astype(np.float32, copy=False)
        if resolved_max_points is not None and points.shape[0] > resolved_max_points:
            points = points[:resolved_max_points]
        point_counts.append(int(points.shape[0]))
        frame_arrays.append(points)
    if not frame_arrays:
        raise ReaderError(f"No MM-Fi mmWave frames found under {path}")

    padded_points = max(point_counts, default=0)
    merged = np.zeros((len(frame_arrays), padded_points, 5), dtype=np.float32)
    for index, frame in enumerate(frame_arrays):
        if frame.size > 0:
            merged[index, : frame.shape[0], :] = frame
    tensor = torch.from_numpy(merged).float().contiguous()

    context = _sample_context(path)
    metadata = SignalMetadata(
        modality="mmwave",
        center_freq=_MMWAVE_CENTER_FREQ_HZ,
        bandwidth=_MMWAVE_BANDWIDTH_HZ,
        reader_id="mmfi/mmwave",
        capture_device="MM-Fi mmWave point cloud",
        extra={
            "dataset": "MMFi",
            "point_counts": point_counts,
            **context,
        },
    )
    metadata.set_coord("time", np.arange(int(tensor.shape[0]), dtype=np.int64), unit="frame")
    metadata.set_coord("point", np.arange(int(tensor.shape[1]), dtype=np.int64), unit="index")
    metadata.set_coord(
        "feature",
        np.arange(int(tensor.shape[2]), dtype=np.int64),
        unit="index",
    )
    rt = RadioTensor(tensor, _MMWAVE_AXIS_SCHEMA, metadata)
    rt.validate()
    return rt


def _mmfi_schema_fields() -> dict[str, object]:
    return dict(get_dataset_schema("mmfi").fields)


@lru_cache(maxsize=1)
def _mmfi_upstream_empty_sequences() -> dict[str, tuple[dict[str, object], ...]]:
    """Index only independently recorded publisher empty-frame declarations."""
    payload = json.loads(_PACKAGED_UPSTREAM_EMPTY_FRAMES.read_text(encoding="utf-8"))
    sequences: dict[str, list[dict[str, object]]] = {}
    for archive in payload["archives"]:
        for identity in archive["empty_frame_paths"]:
            path = Path(identity)
            sequences.setdefault(path.parent.as_posix(), []).append(
                {
                    "source_identity": identity,
                    "source_url": archive["source_url"],
                    "central_directory_sha256": archive["central_directory_sha256"],
                    "evidence_type": "publisher_archive_entry_size",
                    "publisher_declared_bytes": 0,
                }
            )
    return {
        key: tuple(sorted(rows, key=lambda row: str(row["source_identity"])))
        for key, rows in sequences.items()
    }


@dataclass(frozen=True)
class MMFiModalityProfile:
    """Declare reader, axis, and acquisition metadata for an MM-Fi modality."""

    modality: str
    sample_subdir: str
    signal_modality: str
    device_type: str
    reader_id: str
    axis_schema: tuple[str, ...]
    coord_units: dict[str, str]
    time_coord_unit: str
    center_freq_hz: float | None = None
    bandwidth_hz: float | None = None
    nominal_sample_rate_hz: float | None = None


def _normalize_modality(modality: str) -> str:
    normalized = modality.strip().lower().replace("_", "")
    if normalized not in {"wifi", "mmwave"}:
        raise ValueError("MMFiDataset currently supports modality='wifi' or 'mmwave'")
    return normalized


def _mmfi_modality_profile(modality: str) -> MMFiModalityProfile:
    normalized = _normalize_modality(modality)
    profiles = _mmfi_schema_fields().get("rf_profiles", {})
    if not isinstance(profiles, dict):
        raise ValueError("MMFi schema.yaml must define mapping field 'rf_profiles'")
    payload = profiles.get(normalized)
    if not isinstance(payload, dict):
        raise ValueError(f"MMFi schema.yaml is missing rf_profiles.{normalized!r}")

    axis_schema = payload.get("axis_schema")
    if not isinstance(axis_schema, list) or not all(isinstance(axis, str) for axis in axis_schema):
        raise ValueError(
            f"MMFi schema.yaml rf_profiles.{normalized!r}.axis_schema must be a string list"
        )

    coord_units_raw = payload.get("coord_units")
    if not isinstance(coord_units_raw, dict):
        raise ValueError(
            f"MMFi schema.yaml rf_profiles.{normalized!r}.coord_units must be a mapping"
        )
    coord_units = {str(axis): str(unit) for axis, unit in coord_units_raw.items()}

    return MMFiModalityProfile(
        modality=normalized,
        sample_subdir=str(payload.get("sample_subdir", normalized)),
        signal_modality=str(payload.get("signal_modality", normalized)),
        device_type=str(payload.get("device_type", "")),
        reader_id=str(payload.get("reader_id", "")),
        axis_schema=tuple(axis_schema),
        coord_units=coord_units,
        time_coord_unit=str(payload.get("time_coord_unit", "index")),
        center_freq_hz=(
            None if payload.get("center_freq_hz") is None else float(payload["center_freq_hz"])
        ),
        bandwidth_hz=(
            None if payload.get("bandwidth_hz") is None else float(payload["bandwidth_hz"])
        ),
        nominal_sample_rate_hz=(
            None
            if payload.get("nominal_sample_rate_hz") is None
            else float(payload["nominal_sample_rate_hz"])
        ),
    )


def _mmfi_dataset_instance_name(modality: str) -> str:
    normalized = _normalize_modality(modality)
    return "MMFiWiFi" if normalized == "wifi" else "MMFiMmwave"


MMFI_WIFI_CENTER_FREQ = _mmfi_modality_profile("wifi").center_freq_hz
MMFI_WIFI_BANDWIDTH = _mmfi_modality_profile("wifi").bandwidth_hz
MMFI_WIFI_SAMPLE_RATE = _mmfi_modality_profile("wifi").nominal_sample_rate_hz
MMFI_MMWAVE_CENTER_FREQ = _mmfi_modality_profile("mmwave").center_freq_hz


@dataclass(frozen=True)
class MMFiSequenceSample:
    """Identify one subject-action sequence for MM-Fi mmWave point clouds."""

    scene: str
    subject: str
    action: str
    modality: str
    relative_path: str
    num_frames: int = 0
    source_bytes: int = 0
    empty_frame_paths: tuple[str, ...] = ()
    upstream_empty_evidence: tuple[dict[str, object], ...] = ()

    def sample_id(self) -> str:
        """Return the identifier that distinguishes this sample within its dataset."""
        modality_token = Path(self.relative_path).name
        return f"{self.scene}|{self.subject}|{self.action}|modality={modality_token}"

    def group_id(self) -> str:
        """Return the acquisition identity used to group related samples for splitting."""
        return f"{self.scene}|{self.subject}|{self.action}"


@dataclass(frozen=True)
class MMFiWiFiFrameSample:
    """One official MM-Fi Wi-Fi CSIamp frame."""

    scene: str
    subject: str
    action: str
    relative_path: str

    def sample_id(self) -> str:
        """Return the identifier that distinguishes this sample within its dataset."""
        return (
            f"{self.scene}|{self.subject}|{self.action}|modality=wifi-csi|"
            f"frame={Path(self.relative_path).name}"
        )

    def group_id(self) -> str:
        """Return the acquisition identity used to group related samples for splitting."""
        return self.subject


def _scan_mmfi_wifi_frames(
    dataset_root: Path,
    *,
    task_actions: set[str],
    known_actions: set[str],
) -> list[MMFiWiFiFrameSample]:
    samples: list[MMFiWiFiFrameSample] = []
    for frame_path in sorted(dataset_root.glob("E*/S*/A*/wifi-csi/frame*.mat")):
        if not frame_path.is_file():
            continue
        action_dir = frame_path.parent.parent
        subject_dir = action_dir.parent
        scene_dir = subject_dir.parent
        action = action_dir.name
        if action not in task_actions:
            if action in known_actions:
                continue
            raise ValueError(
                f"MM-Fi contains undeclared source action {action!r} at "
                f"{frame_path.relative_to(dataset_root).as_posix()}"
            )
        samples.append(
            MMFiWiFiFrameSample(
                scene=scene_dir.name,
                subject=subject_dir.name,
                action=action,
                relative_path=frame_path.relative_to(dataset_root).as_posix(),
            )
        )
    return samples


def _mmfi_wifi_frame_tensor(path: Path) -> tuple[torch.Tensor, int]:
    payload = scio.loadmat(path)
    if "CSIamp" not in payload:
        raise ValueError(f"MM-Fi WiFi frame is missing CSIamp: {path}")
    source = np.asarray(payload["CSIamp"])
    if source.dtype.kind not in "iuf":
        raise ValueError(
            f"MM-Fi WiFi CSIamp must contain real numeric amplitudes, got {source.dtype}: {path}"
        )
    value = source.astype(np.float32, copy=False)
    if value.ndim != 3 or sorted(value.shape) != [3, 10, 114]:
        raise ValueError(
            "MM-Fi WiFi requires one CSIamp frame with axes sized "
            f"3, 114, 10; got {tuple(value.shape)} at {path}"
        )
    axes = list(value.shape)
    value = np.moveaxis(value, (axes.index(3), axes.index(114), axes.index(10)), (0, 1, 2))
    # The official MM-Fi frame loader fills NaNs independently for every
    # temporal column before frame-level min/max normalization. A single
    # frame-wide mean changes the representation when columns have offsets.
    finite = np.isfinite(value)
    nonfinite_count = int(value.size - np.count_nonzero(finite))
    if not finite.all():
        if not finite.any():
            raise ValueError(f"MM-Fi WiFi CSIamp has no finite observations in frame: {path}")
        for time_index in range(value.shape[2]):
            observed = finite[:, :, time_index]
            if not observed.any():
                raise ValueError(
                    f"MM-Fi WiFi CSIamp has no finite observations in time column "
                    f"{time_index}: {path}"
                )
            if not observed.all():
                column = value[:, :, time_index]
                column[~observed] = column[observed].mean()
    low, high = float(value.min()), float(value.max())
    if high > low:
        value = (value - low) / (high - low)
    else:
        value = np.zeros_like(value)
    return torch.from_numpy(value.copy()).float().contiguous(), nonfinite_count


def _scan_mmfi_sequences(
    dataset_root: Path,
    *,
    profile: MMFiModalityProfile,
    task_actions: set[str],
    known_actions: set[str],
) -> list[MMFiSequenceSample]:
    samples: list[MMFiSequenceSample] = []
    upstream_sequences = _mmfi_upstream_empty_sequences() if profile.modality == "mmwave" else {}
    for scene_dir in sorted(dataset_root.glob("E*")):
        if not scene_dir.is_dir():
            continue
        for subject_dir in sorted(scene_dir.glob("S*")):
            if not subject_dir.is_dir():
                continue
            for action_dir in sorted(subject_dir.glob("A*")):
                if not action_dir.is_dir():
                    continue
                rel_path = action_dir.relative_to(dataset_root) / profile.sample_subdir
                if not (dataset_root / rel_path).is_dir():
                    continue
                action = action_dir.name
                if action not in task_actions:
                    if action in known_actions:
                        continue
                    raise ValueError(
                        f"MM-Fi contains undeclared source action {action!r} at "
                        f"{rel_path.as_posix()}"
                    )
                # Inspect radar file sizes once during discovery so metadata
                # queries need neither decoding nor repeated filesystem stats.
                frame_count = 0
                source_bytes = 0
                empty_frame_paths: list[str] = []
                frame_sizes: dict[str, int] = {}
                for frame_path in sorted((dataset_root / rel_path).glob("frame*.bin")):
                    info = frame_path.stat()
                    if not stat.S_ISREG(info.st_mode):
                        continue
                    frame_count += 1
                    source_bytes += info.st_size
                    rel_frame = frame_path.relative_to(dataset_root).as_posix()
                    frame_sizes[rel_frame] = info.st_size
                    if info.st_size == 0:
                        empty_frame_paths.append(rel_frame)
                samples.append(
                    MMFiSequenceSample(
                        scene=scene_dir.name,
                        subject=subject_dir.name,
                        action=action,
                        modality=profile.modality,
                        relative_path=rel_path.as_posix(),
                        num_frames=frame_count,
                        source_bytes=source_bytes,
                        empty_frame_paths=tuple(empty_frame_paths),
                        upstream_empty_evidence=tuple(
                            {
                                **entry,
                                "local_status": (
                                    "missing"
                                    if entry["source_identity"] not in frame_sizes
                                    else "empty"
                                    if frame_sizes[str(entry["source_identity"])] == 0
                                    else "present"
                                ),
                                "local_matches_recorded_empty": (
                                    frame_sizes.get(str(entry["source_identity"])) == 0
                                ),
                            }
                            for entry in upstream_sequences.get(rel_path.as_posix(), ())
                        ),
                    )
                )
    return samples


class MMFiDataset(Dataset[tuple[RadioTensor, int]]):
    """Index official MM-Fi Wi-Fi CSI frames or mmWave point-cloud sequences."""

    def __init__(
        self,
        dataset_path: str | Path | None = None,
        *,
        modality: str = "wifi",
        variant: str = "full",
        representation: str | None = None,
        task: str = "action27",
        max_points: int | None = None,
    ) -> None:
        card = get_dataset_card("mmfi")
        if card is None:
            raise RuntimeError("MM-Fi card is unavailable")

        self.dataset_path = resolve_dataset_root("mmfi", override=dataset_path)
        self.modality = _normalize_modality(modality)
        self.variant = str(variant).strip()
        mod_spec = card.modalities[self.modality]
        self.representation = (
            next(iter(mod_spec.representations))
            if representation is None
            else str(representation).strip()
        )
        self.task = str(task).strip()
        resolve_sources(
            card,
            variant=self.variant,
            modality=self.modality,
            representation=self.representation,
        )

        if max_points is not None:
            resolved_max_points = int(max_points)
            if resolved_max_points <= 0:
                raise ValueError("MM-Fi dataset max_points must be a positive integer.")
            self.max_points: int | None = resolved_max_points
        else:
            self.max_points = None

        self._profile = _mmfi_modality_profile(self.modality)

        binding = get_dataset_binding_payload(
            "mmfi",
            binding_kind="task",
            binding_id=self.task,
        )
        names = list(task_vocabulary_labels(binding, owner=f"MM-Fi task '{self.task}'"))
        self.label_mapping = {name: index for index, name in enumerate(names)}
        full_binding = (
            binding
            if self.task == "action27"
            else get_dataset_binding_payload(
                "mmfi",
                binding_kind="task",
                binding_id="action27",
            )
        )
        known_actions = set(task_vocabulary_labels(full_binding, owner="MM-Fi task 'action27'"))
        task_actions = set(self.label_mapping)

        if self.modality == "wifi":
            self.samples: list[MMFiWiFiFrameSample | MMFiSequenceSample] = list(
                _scan_mmfi_wifi_frames(
                    self.dataset_path,
                    task_actions=task_actions,
                    known_actions=known_actions,
                )
            )
        else:
            self.samples = list(
                _scan_mmfi_sequences(
                    self.dataset_path,
                    profile=self._profile,
                    task_actions=task_actions,
                    known_actions=known_actions,
                )
            )
        if not self.samples:
            raise FileNotFoundError(
                f"No official MM-Fi {self.modality}/{self.representation} source files found "
                f"under {self.dataset_path} for variant={self.variant!r}, task={self.task!r}"
            )

        environments = sorted({sample.scene for sample in self.samples})
        rooms = [int(env[1:]) for env in environments if env[1:].isdigit()]
        self._dataset_metadata = builtin_dataset_metadata(
            "mmfi",
            modalities=(self.modality,),
            name=_mmfi_dataset_instance_name(self.modality),
            sample_count=len(self.samples),
            users=sorted({sample.subject for sample in self.samples}),
            rooms=rooms,
            device_type=self._profile.device_type,
            center_freq=self._profile.center_freq_hz,
            bandwidth=self._profile.bandwidth_hz,
            nominal_sample_rate=self._profile.nominal_sample_rate_hz,
            variant=self.variant,
            representation=self.representation,
            label_names=list(self.label_mapping),
            task=self.task,
            extra={
                "environments": environments,
                "max_points": self.max_points,
            },
        )
        if self.modality != "wifi" and not str(self._profile.reader_id).strip():
            raise ValueError(
                f"MMFi schema.yaml rf_profiles.{self.modality!r}.reader_id must be non-empty."
            )

    def __len__(self) -> int:
        """Return the number of samples exposed by this dataset."""
        return len(self.samples)

    def _materialize_radiotensor(
        self, sample: MMFiSequenceSample | MMFiWiFiFrameSample
    ) -> RadioTensor:
        if isinstance(sample, MMFiWiFiFrameSample):
            value, nonfinite_count = _mmfi_wifi_frame_tensor(
                self.dataset_path / sample.relative_path
            )
            metadata = SignalMetadata(
                modality="wifi",
                center_freq=self._profile.center_freq_hz,
                bandwidth=self._profile.bandwidth_hz,
                sample_rate=self._profile.nominal_sample_rate_hz,
                reader_id="mmfi/wifi",
                capture_device=self._profile.device_type,
                extra={
                    "dataset": "MMFi",
                    "sample_id": sample.sample_id(),
                    "environment_id": sample.scene,
                    "scene": sample.scene,
                    "subject": sample.subject,
                    "subject_id": sample.subject,
                    "action": sample.action,
                    "variant": self.variant,
                    "representation": self.representation,
                    "task": self.task,
                    "normalization": "frame_minmax_after_nonfinite_mean_fill",
                    "nonfinite_sanitized_count": nonfinite_count,
                },
            )
            metadata.set_coord("rx", np.arange(3, dtype=np.int64), unit="index")
            metadata.set_coord("subc", np.arange(114, dtype=np.int64), unit="index")
            metadata.set_coord(
                "time",
                np.arange(10, dtype=np.int64),
                unit=self._profile.time_coord_unit,
            )
            rt = RadioTensor(value, AxisSchema(("rx", "subc", "time")), metadata)
            rt.validate()
            return rt
        full_root = self.dataset_path / sample.relative_path
        radiotensor = read_mmfi_point_cloud(full_root, max_points=self.max_points)
        radiotensor.metadata.extra.setdefault("dataset", "MMFi")
        radiotensor.metadata.extra.setdefault("sample_id", sample.sample_id())
        radiotensor.metadata.extra.setdefault("environment_id", sample.scene)
        radiotensor.metadata.extra.setdefault("scene", sample.scene)
        radiotensor.metadata.extra.setdefault("subject", sample.subject)
        radiotensor.metadata.extra.setdefault("subject_id", sample.subject)
        radiotensor.metadata.extra.setdefault("action", sample.action)
        radiotensor.metadata.extra.setdefault("variant", self.variant)
        radiotensor.metadata.extra.setdefault("representation", self.representation)
        radiotensor.metadata.extra.setdefault("task", self.task)
        return radiotensor

    def materialize_sample(
        self, sample: MMFiSequenceSample | MMFiWiFiFrameSample
    ) -> tuple[RadioTensor, int]:
        """Decode an MM-Fi sequence or Wi-Fi frame and attach its integer action target."""
        return self._materialize_radiotensor(sample), self.label_mapping[sample.action]

    def __getitem__(self, idx: int) -> tuple[RadioTensor, int]:
        """Materialize one modality sample and return its signal and integer action target."""
        return self.materialize_sample(self.samples[idx])

    def get_labels(self) -> list[int]:
        """Return integer classification targets in dataset order."""
        return [self.label_mapping[sample.action] for sample in self.samples]

    def get_label_mapping(self) -> dict[str, int]:
        """Return a copy of the mapping from class names to integer targets."""
        return self.label_mapping.copy()

    def get_sample(self, idx: int) -> MMFiSequenceSample | MMFiWiFiFrameSample:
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
        rows: list[dict[str, object]] = []
        for sample in self.samples:
            action = str(sample.action)
            row: dict[str, object] = {
                "sample_id": sample.sample_id(),
                "environment_id": str(sample.scene),
                "subject_id": str(sample.subject),
                "action": action,
                "label": int(self.label_mapping[sample.action]),
                "label_name": action,
            }
            if isinstance(sample, MMFiSequenceSample) and self.modality == "mmwave":
                row.update(
                    {
                        "sample_group_id": sample.group_id(),
                        "num_frames": sample.num_frames,
                        "source_status": (
                            "missing"
                            if sample.num_frames == 0
                            else "empty"
                            if len(sample.empty_frame_paths) == sample.num_frames
                            else "partially_empty"
                            if sample.empty_frame_paths
                            else "present"
                        ),
                        "source_bytes": sample.source_bytes,
                        "empty_frame_count": len(sample.empty_frame_paths),
                        "empty_frame_paths": list(sample.empty_frame_paths),
                        "inspection_scope": "indexed_mmwave_frame_file_sizes",
                        "upstream_source_status": (
                            "empty"
                            if sample.num_frames
                            and len(sample.upstream_empty_evidence) == sample.num_frames
                            and all(
                                entry["local_status"] != "missing"
                                for entry in sample.upstream_empty_evidence
                            )
                            else "partially_empty"
                            if sample.upstream_empty_evidence
                            else "not_recorded"
                        ),
                        "upstream_empty_count": len(sample.upstream_empty_evidence),
                        "upstream_empty_frame_paths": [
                            entry["source_identity"] for entry in sample.upstream_empty_evidence
                        ],
                        "upstream_local_match_count": sum(
                            bool(entry["local_matches_recorded_empty"])
                            for entry in sample.upstream_empty_evidence
                        ),
                        "upstream_source_evidence": [
                            dict(entry) for entry in sample.upstream_empty_evidence
                        ],
                    }
                )
            rows.append(row)
        return rows

    def sample_describe_tree(self) -> DescribeNode:
        """Describe the sample representation from metadata without decoding a sample."""
        fields: dict[str, object] = {
            "dataset": "MMFi",
            "modality": self.modality,
            "variant": self.variant,
            "representation": self.representation,
            "sample_count": len(self.samples),
            "reader_id": self._profile.reader_id,
            "axis_schema": list(self._profile.axis_schema),
            "coord_units": dict(self._profile.coord_units),
            "sample_subdir": self._profile.sample_subdir,
            "signal_modality": self._profile.signal_modality,
            "materialization": (
                "lazy frame mat read" if self.modality == "wifi" else "lazy sample directory read"
            ),
        }
        if self.modality == "wifi":
            fields["shape"] = [3, 114, 10]
        return DescribeNode(
            kind="dataset_sample_schema",
            name="sample",
            fields=fields,
        )

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        """Return the dataset-level identity, acquisition, and population metadata."""
        return self._dataset_metadata

    @property
    def dataset_card(self) -> DatasetCard:
        """Return the registered dataset card, including access and license information."""
        return get_dataset_card("mmfi")


__all__ = [
    "MMFI_MMWAVE_CENTER_FREQ",
    "MMFI_WIFI_BANDWIDTH",
    "MMFI_WIFI_CENTER_FREQ",
    "MMFI_WIFI_SAMPLE_RATE",
    "MMFiDataset",
    "MMFiSequenceSample",
    "MMFiWiFiFrameSample",
    "read_mmfi_point_cloud",
    "validate_mmfi_point_cloud_dir",
]
