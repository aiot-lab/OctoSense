"""Official population dataset for XRF55 (preprocessed scene arrays and raw Wi-Fi CSI)."""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import scipy.io
import torch
from torch.utils.data import Dataset

from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import get_dataset_binding_payload, get_dataset_card
from octosense.datasets.core.member_fields import metadata_int
from octosense.datasets.core.schema import DatasetMetadata, builtin_dataset_metadata
from octosense.datasets.core.task_binding import task_vocabulary_labels
from octosense.io.readers.wifi.iwl5300.reader import IWL5300Reader
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor

DATASET_ID = "xrf55"

_SCENE_DIR_RE = re.compile(r"Scene(?:1(?:(?:-|_)part2)?|[2-4])")
_FILENAME_RE = re.compile(r"(\d+)_(\d+)_(\d+)")


def _antenna_count(record: Mapping[str, object], key: str, path: Path) -> int:
    value = np.asarray(record.get(key))
    if value.size != 1 or value.dtype.kind not in "iuf":
        raise ValueError(f"XRF55 MAT requires scalar {key} at {path}")
    number = value.item()
    if not np.isfinite(number) or number != int(number) or not 1 <= int(number) <= 3:
        raise ValueError(f"XRF55 MAT invalid {key}={number!r} at {path}")
    return int(number)


def read_mat_capture(path: Path) -> RadioTensor:
    """Retain the MAT CSI values and receiver-slot order, without a second permutation."""
    payload = scipy.io.loadmat(path, simplify_cells=True)
    if "data" not in payload:
        raise ValueError(f"XRF55 MAT capture requires the data cell array at {path}")
    data = payload["data"]
    if isinstance(data, Mapping):
        records = [data]
    elif isinstance(data, (list, tuple)):
        records = list(data)
    elif isinstance(data, np.ndarray) and data.dtype == object:
        records = list(data.reshape(-1, order="F"))
    else:
        raise ValueError(f"XRF55 MAT data must contain CSI structures at {path}")
    if not records:
        raise ValueError(f"XRF55 MAT capture has no CSI records at {path}")

    packets = []
    timestamps = []
    permutations = []
    dimensions = None
    bandwidths: list[float | None] = []
    rate_decoder = IWL5300Reader(allow_unknown_frequency=True)
    for position, record in enumerate(records):
        if not isinstance(record, Mapping):
            raise ValueError(f"XRF55 MAT record {position} is not a CSI structure at {path}")
        # The stored Intel rate flags, when present, carry the actual packet
        # channel width. Reuse the DAT decoder; never infer it from 30 CSI bins.
        rate = np.asarray(record.get("rate"))
        packet_bandwidth = None
        if rate.size == 1 and rate.dtype.kind in "iu":
            flags = int(rate.item())
            if 0 <= flags <= 65535:
                packet_bandwidth = rate_decoder._decode_bandwidth_hz_from_rate(flags)
        elif rate.size == 1 and rate.dtype.kind == "f":
            flags = rate.item()
            if np.isfinite(flags) and flags == int(flags) and 0 <= flags <= 65535:
                packet_bandwidth = rate_decoder._decode_bandwidth_hz_from_rate(int(flags))
        bandwidths.append(packet_bandwidth)
        n_tx = _antenna_count(record, "Ntx", path)
        n_rx = _antenna_count(record, "Nrx", path)
        if dimensions is None:
            dimensions = (n_tx, n_rx)
        elif dimensions != (n_tx, n_rx):
            raise ValueError(f"XRF55 MAT antenna dimensions change at record {position}: {path}")
        csi = np.asarray(record.get("csi"))
        expected = tuple(length for length in (n_tx, n_rx, 30) if length != 1)
        if csi.shape != expected or not np.iscomplexobj(csi):
            raise ValueError(
                f"XRF55 MAT csi must match declared Ntx/Nrx and 30 subcarriers; "
                f"got {csi.shape}, expected {expected}, at record {position}: {path}"
            )
        if not np.isfinite(csi).all():
            raise ValueError(
                f"XRF55 MAT contains non-finite source CSI at record {position}: {path}"
            )
        packets.append(csi.reshape(n_tx, n_rx, 30).transpose(2, 0, 1))
        timestamp = record.get("timestamp_low")
        if timestamp is not None:
            value = np.asarray(timestamp)
            if value.size != 1 or value.dtype.kind not in "iuf" or not np.isfinite(value.item()):
                raise ValueError(f"XRF55 MAT invalid timestamp_low at record {position}: {path}")
            timestamp = value.item()
        timestamps.append(timestamp)
        permutation = record.get("perm")
        if permutation is not None:
            value = np.asarray(permutation)
            if value.dtype.kind not in "iuf" or not np.isfinite(value).all():
                raise ValueError(f"XRF55 MAT invalid stored perm at record {position}: {path}")
            permutation = value.reshape(-1).tolist()
        permutations.append(permutation)

    if dimensions is None:
        raise ValueError(f"XRF55 MAT contains no CSI packets: {path}")
    array = np.ascontiguousarray(np.stack(packets))
    metadata = SignalMetadata(
        modality="wifi",
        reader_id="xrf55/wifi_mat_capture",
        bandwidth=(bandwidths[0] if len(set(bandwidths)) == 1 else None),
        capture_device="XRF55 stored CSI structure",
        extra={
            "dataset": "xrf55",
            "source_format": "mat_data_csi_struct",
            "amplitude_calibration": "unknown_preserved_source_values",
            "rx_order": "source_struct_storage_unverified_port_order",
            "permutation_applied_by_adapter": False,
            "source_timestamp_low": timestamps,
            "source_timestamp_unit": "unknown",
            "source_perm": permutations,
            "num_tx": dimensions[0],
            "num_rx": dimensions[1],
            "raw_csi_dtype": str(array.dtype),
        },
    )
    axes = ("time", "subc", "tx", "rx")
    for axis, length in zip(axes, array.shape, strict=True):
        metadata.set_coord(axis, np.arange(length), unit="index")
    rt = RadioTensor(torch.from_numpy(array), AxisSchema(axes), metadata=metadata)
    rt.validate()
    return rt


def _parse_xrf55_stem(path: Path, *, kind: str) -> tuple[int, int, int]:
    match = _FILENAME_RE.fullmatch(path.stem)
    if match is None:
        raise ValueError(f"XRF55 {kind} filename must declare subject_action_repeat: {path}")
    subject, action, repeat = map(int, match.groups())
    if subject < 1 or repeat < 1 or not 1 <= action <= 55:
        raise ValueError(f"XRF55 {kind} filename identity outside declared range: {path}")
    return subject, action, repeat


class XRF55Dataset(Dataset[tuple[RadioTensor, int]]):
    """Enumerate official XRF55 preprocessed scene arrays or raw Wi-Fi CSI captures."""

    def __init__(
        self,
        root: str | Path,
        *,
        modality: str = "wifi",
        variant: str = "full",
        representation: str = "preprocessed",
        task: str = "activity55",
        source_format: str | None = None,
    ) -> None:
        card = get_dataset_card(DATASET_ID)
        if card is None:
            raise RuntimeError("XRF55 card is unavailable")
        resolve_sources(
            card,
            variant=variant,
            modality=modality,
            representation=representation,
        )
        if source_format is not None and representation != "raw_csi":
            raise ValueError("XRF55 source_format is only supported for wifi raw_csi")
        if representation == "raw_csi" and source_format not in {None, "dat", "mat"}:
            raise ValueError("XRF55 source_format must be 'dat' or 'mat', or omitted")

        self.root = Path(root)
        self.modality = modality
        self.variant = variant
        self.representation = representation
        self.task = task
        self.source_format = source_format

        binding = get_dataset_binding_payload(
            DATASET_ID,
            binding_kind="task",
            binding_id=task,
        )
        names = list(task_vocabulary_labels(binding, owner=f"XRF55 task '{task}'"))
        self.label_mapping: dict[str, int] = {name: idx for idx, name in enumerate(names)}
        full_binding = (
            binding
            if task == "activity55"
            else get_dataset_binding_payload(
                DATASET_ID,
                binding_kind="task",
                binding_id="activity55",
            )
        )
        self._action_id_to_name: tuple[str, ...] = task_vocabulary_labels(
            full_binding, owner="XRF55 task 'activity55'"
        )
        if len(self._action_id_to_name) != 55:
            raise ValueError(
                "XRF55 activity55 vocabulary must define 55 "
                f"labels; got {len(self._action_id_to_name)}"
            )

        self.rows: list[dict[str, object]] = []
        self._reader: IWL5300Reader | None = None
        if representation == "preprocessed":
            self._index_preprocessed()
        else:
            self._reader = IWL5300Reader(allow_unknown_frequency=True)
            self._index_raw_csi()

        device_type = (
            "XRF55 WiFi capture" if representation == "raw_csi" else f"XRF55 scene {modality} array"
        )
        extra: dict[str, object] = {
            "variant": variant,
            "task": task,
            "representation": representation,
            "rf_profile_source": "unverified_scene_capture"
            if representation == "preprocessed"
            else "unverified_raw_capture",
            "observed_actions": sorted({str(row["label_name"]) for row in self.rows}),
        }
        if representation == "raw_csi":
            extra["format_alignment"] = "DAT antenna ports and MAT stored slots are not equated"
        self._dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            name=(
                f"{card.display_name} raw WiFi captures"
                if representation == "raw_csi"
                else f"{card.display_name} {modality}"
            ),
            modalities=(modality,),
            sample_count=len(self.rows),
            gestures=list(self.label_mapping),
            device_type=device_type,
            center_freq=None,
            bandwidth=None,
            extra=extra,
        )

    def _index_preprocessed(self) -> None:
        folder = {"wifi": "WiFi", "mmwave": "mmWave"}[self.modality]
        volumes = [
            self.root / name for name in ("volume1", "volume2") if (self.root / name).is_dir()
        ]
        roots = volumes if volumes else [self.root]
        roots += [base / "data" for base in list(roots) if (base / "data").is_dir()]
        candidates = {
            scene
            for base in roots
            for pattern in ("Scene*", "Scene*/Scene*")
            for scene in base.glob(pattern)
        }
        seen_resolved: set[Path] = set()
        for scene in sorted(candidates):
            if not scene.is_dir() or _SCENE_DIR_RE.fullmatch(scene.name) is None:
                continue
            modality_dir = scene / folder
            if not modality_dir.is_dir():
                continue
            for path in sorted(modality_dir.glob("*.npy")):
                if not path.is_file():
                    continue
                resolved = path.resolve()
                if resolved in seen_resolved:
                    continue
                seen_resolved.add(resolved)
                subject, action, repeat = _parse_xrf55_stem(path, kind="scene")
                label_name = self._action_id_to_name[action - 1]
                if label_name not in self.label_mapping:
                    continue
                relative = path.relative_to(self.root).as_posix()
                label = self.label_mapping[label_name]
                self.rows.append(
                    {
                        "sample_id": f"{relative}|label={action}|subject={subject}",
                        "relative_path": relative,
                        "action_id": action,
                        "label_name": label_name,
                        "label": label,
                        "subject_id": str(subject),
                        "source_partition": scene.name,
                        "repeat_id": str(repeat),
                    }
                )
        if not self.rows:
            raise FileNotFoundError(
                f"No XRF55 scene arrays found at {self.root}/Scene*/{folder}/*.npy"
            )

    def _index_raw_csi(self) -> None:
        capture_paths = {
            path
            for base in (self.root, self.root / "data", self.root / "raw")
            if (base / "WiFi").is_dir()
            for path in (base / "WiFi").glob("Scene_*/*/*/*")
        }
        seen_resolved: set[Path] = set()
        for path in sorted(capture_paths):
            if not path.is_file() or path.suffix.lower() not in {".dat", ".mat"}:
                continue
            if self.source_format is not None and path.suffix.lower() != f".{self.source_format}":
                continue
            resolved = path.resolve()
            if resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            subject, action, repeat = _parse_xrf55_stem(path, kind="raw")
            if not path.parent.name.isdigit() or int(path.parent.name) != subject:
                raise ValueError(f"XRF55 raw subject directory contradicts filename: {path}")
            label_name = self._action_id_to_name[action - 1]
            if label_name not in self.label_mapping:
                continue
            relative = path.relative_to(self.root).as_posix()
            source_partition = path.parents[2].name
            receiver_position = path.parents[1].name
            label = self.label_mapping[label_name]
            self.rows.append(
                {
                    "sample_id": f"{relative}|label={action}|subject={subject}",
                    "relative_path": relative,
                    "action_id": action,
                    "label_name": label_name,
                    "label": label,
                    "subject_id": str(subject),
                    "source_partition": source_partition,
                    "receiver_position": receiver_position,
                    "repeat_id": str(repeat),
                    "source_format": path.suffix.lower().lstrip("."),
                }
            )
        if not self.rows:
            raise FileNotFoundError(
                f"No XRF55 raw DAT/MAT captures at {self.root}/WiFi/Scene_*/*/*/*"
            )

    def __len__(self) -> int:
        return len(self.rows)

    def _augment_metadata(self, signal: RadioTensor, row: dict[str, object]) -> RadioTensor:
        metadata = signal.metadata.copy()
        metadata_source = (
            "scene_filename_subject_action_repeat"
            if self.representation == "preprocessed"
            else "raw_filename_subject_action_repeat"
        )
        extra_updates: dict[str, object] = {
            "dataset": DATASET_ID,
            "sample_id": row["sample_id"],
            "action_id": row["action_id"],
            "label_name": row["label_name"],
            "relative_path": row["relative_path"],
            "subject_id": row["subject_id"],
            "scene_id": None,
            "source_partition": row["source_partition"],
            "repeat_id": row["repeat_id"],
            "metadata_source": metadata_source,
            "variant": self.variant,
            "representation": self.representation,
            "task": self.task,
        }
        if "receiver_position" in row:
            extra_updates["receiver_position"] = row["receiver_position"]
        metadata.extra.update(extra_updates)
        return signal.with_metadata(metadata)

    def _read_preprocessed(self, row: dict[str, object]) -> RadioTensor:
        path = self.root / str(row["relative_path"])
        raw = np.load(path, allow_pickle=False)
        if raw.dtype.kind not in {"f", "c"}:
            raise ValueError(f"XRF55 scene arrays require floating or complex values at {path}")
        if self.modality == "wifi":
            if raw.shape != (270, 1000):
                raise ValueError(f"XRF55 scene WiFi requires [270,1000], got {raw.shape} at {path}")
            value = raw
            axes: tuple[str, ...] = ("channel", "time")
        else:
            value = raw[0] if raw.ndim == 4 and raw.shape[0] == 1 else raw
            if value.ndim != 3 or value.shape[0] != 17 or min(value.shape[1:]) < 1:
                raise ValueError(
                    f"XRF55 scene mmWave requires [17,H,W] or [1,17,H,W], got {raw.shape} at {path}"
                )
            axes = ("channel", "height", "width")
        if not np.isfinite(value).all():
            raise ValueError(f"XRF55 scene array contains non-finite source values at {path}")
        metadata = SignalMetadata(
            modality=self.modality,
            reader_id=f"xrf55/{self.modality}_preprocessed",
            capture_device=f"XRF55 scene {self.modality} array",
            extra={
                "dataset": DATASET_ID,
                "source_preprocessing": "released_scene_array",
                "raw_shape": list(raw.shape),
                "raw_dtype": str(raw.dtype),
                "dimension_names": axes,
            },
        )
        for axis, length in zip(axes, value.shape, strict=True):
            metadata.set_coord(axis, np.arange(length), unit="index")
        rt = RadioTensor(
            data=torch.from_numpy(np.require(value, requirements=["C", "W"])),
            axis_schema=AxisSchema(axes),
            metadata=metadata,
        )
        rt.validate()
        return rt

    def _read_raw_csi(self, row: dict[str, object]) -> RadioTensor:
        path = self.root / str(row["relative_path"])
        if path.suffix.lower() == ".mat":
            return read_mat_capture(path)
        assert self._reader is not None
        signal = self._reader.read(path)
        metadata = signal.metadata.copy()
        metadata.extra.update(
            source_format="iwl5300_dat",
            amplitude_calibration="iwl5300_unscaled_csi",
        )
        return signal.with_metadata(metadata)

    def __getitem__(self, index: int) -> tuple[RadioTensor, int]:
        row = self.rows[index]
        signal = (
            self._read_preprocessed(row)
            if self.representation == "preprocessed"
            else self._read_raw_csi(row)
        )
        signal = self._augment_metadata(signal, row)
        return signal, metadata_int(row["label"])

    def metadata_rows(self) -> list[dict[str, object]]:
        return [dict(row) for row in self.rows]

    def get_labels(self) -> list[int]:
        return [metadata_int(row["label"]) for row in self.rows]

    def get_label_mapping(self) -> dict[str, int]:
        return dict(self.label_mapping)

    def get_sample_id(self, index: int) -> str:
        return str(self.rows[index]["sample_id"])

    def get_group_id(self, index: int) -> str:
        row = self.rows[index]
        return (
            f"{row['source_partition']}|subject={row['subject_id']}"
            f"|action={row['action_id']}|repeat={row['repeat_id']}"
        )

    def sample_describe_tree(self) -> dict[str, object]:
        """Return metadata-only sample schema without reading capture files."""
        if self.representation == "raw_csi":
            observed_formats = {str(row.get("source_format", "")) for row in self.rows}
            if self.source_format == "mat" or observed_formats == {"mat"}:
                raw_reader_id: str | list[str] = "xrf55/wifi_mat_capture"
            elif self.source_format == "dat" or observed_formats == {"dat"}:
                raw_reader_id = "wifi/iwl5300"
            else:
                raw_reader_id = ["wifi/iwl5300", "xrf55/wifi_mat_capture"]
            return {
                "kind": "dataset_sample_schema",
                "name": "sample",
                "fields": {
                    "representation": "raw_csi",
                    "modality": "wifi",
                    "axes": ["time", "subc", "tx", "rx"],
                    "shape": ["variable", 30, "variable", "variable"],
                    "reader_id": raw_reader_id,
                },
            }
        if self.modality == "mmwave":
            return {
                "kind": "dataset_sample_schema",
                "name": "sample",
                "fields": {
                    "representation": "preprocessed",
                    "modality": "mmwave",
                    "axes": ["channel", "height", "width"],
                    "shape": [17, "variable", "variable"],
                    "reader_id": "xrf55/mmwave_preprocessed",
                },
            }
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": "preprocessed",
                "modality": "wifi",
                "axes": ["channel", "time"],
                "shape": [270, 1000],
                "reader_id": "xrf55/wifi_preprocessed",
            },
        }

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        return self._dataset_metadata


__all__ = [
    "DATASET_ID",
    "XRF55Dataset",
    "read_mat_capture",
]
