"""Official population dataset for XRF V2 Wi-Fi CSI amplitude recordings."""

from __future__ import annotations

import csv
import hashlib
from collections.abc import Mapping
from functools import lru_cache
from numbers import Integral, Real
from pathlib import Path
from typing import Any, Literal

import h5py
import numpy as np
import pyarrow.parquet as pq  # type: ignore[import-untyped]
import torch
from torch.utils.data import Dataset

from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import (
    get_dataset_binding_payload,
    get_dataset_card,
    get_dataset_schema,
)
from octosense.datasets.core.member_fields import metadata_int
from octosense.datasets.core.schema import DatasetMetadata, builtin_dataset_metadata
from octosense.datasets.core.task_binding import task_vocabulary_labels
from octosense.io.profiles.wifi import build_centered_wifi_subcarrier_indices
from octosense.io.readers._base import ReaderError
from octosense.io.tensor import RadioTensor, SignalMetadata, build_axis_schema_for_modality

DATASET_ID = "xrfv2"
_PACKAGED_WIFI_PARQUET = Path(__file__).parent / "metadata" / "wifi.parquet"
_XRFV2_FILE_EXTENSIONS = (".h5", ".hdf5")
_XRFV2_MODALITY: Literal["wifi"] = "wifi"
_XRFV2_READER_ID = "xrfv2/h5"
_XRFV2_CAPTURE_DEVICE = "Wi-Fi"


def _canonicalize_wifi_clip(sample: np.ndarray) -> np.ndarray:
    array = np.asarray(sample, dtype=np.float32)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0, copy=False)
    if array.ndim == 0:
        raise ReaderError("XRFV2 WiFi clip cannot be scalar")
    if array.ndim == 2 and array.shape[1] == 270:
        return array.reshape(int(array.shape[0]), 3, 3, 30).transpose(0, 3, 2, 1)
    if array.ndim == 4 and array.shape[1:] == (3, 3, 30):
        return array.transpose(0, 3, 2, 1)
    if array.ndim == 4 and array.shape[1:] == (30, 3, 3):
        return array
    raise ReaderError(f"Unsupported XRFV2 WiFi clip shape: {array.shape}")


def validate_xrfv2_h5(file_path: str | Path) -> tuple[bool, str]:
    """Check that an existing source has a supported HDF5 filename extension."""
    path = Path(file_path)
    if not path.exists():
        return False, f"File not found: {path}"
    if path.suffix.lower() not in _XRFV2_FILE_EXTENSIONS:
        return False, (
            f"Invalid file extension: {path.suffix}. "
            f"XRFV2 HDF5 decoder expects {', '.join(_XRFV2_FILE_EXTENSIONS)} files."
        )
    return True, ""


def _load_xrfv2_clip_array(
    path: Path,
    *,
    dataset_key: str | None,
    base_index: int | None,
    start: int,
    end: int | None,
) -> tuple[np.ndarray, str, str, tuple[int, int]]:
    preferred_keys = [dataset_key] if dataset_key else ["wifi", "amp"]
    with h5py.File(str(path), "r") as handle:
        resolved_key = next((key for key in preferred_keys if key and key in handle), None)
        if resolved_key is None:
            known = ", ".join(sorted(handle.keys()))
            raise ReaderError(
                f"Unable to resolve XRFV2 payload dataset in {path}. Known keys: {known}"
            )
        dataset = handle[resolved_key]
        if not isinstance(dataset, h5py.Dataset):
            raise ReaderError(f"XRFV2 payload key is not a dataset: {resolved_key}")
        layout = "processed" if resolved_key == "wifi" else "raw"
        time_axis = 0 if base_index is None else 1
        if dataset.ndim <= time_axis:
            raise ReaderError("XRFV2 payload must retain a time axis after base selection")
        clip_end = None if end is None else int(end)
        first, stop, _ = slice(int(start), clip_end).indices(dataset.shape[time_axis])
        # h5py requires nonnegative bounds; normalize Python's clipped and
        # negative slices using only shape metadata before reading payload.
        stop = max(first, stop)
        time_slice = slice(first, stop)
        selection = (time_slice,) if base_index is None else (int(base_index), time_slice)
        clip = np.asarray(dataset[selection])
    return clip, resolved_key, layout, (first, stop)


def _build_xrfv2_clip_metadata(
    path: Path,
    clip: np.ndarray,
    *,
    dataset_key: str,
    source_layout: str,
    base_index: int | None,
    start: int,
    end: int,
    nonfinite_sanitized_count: int = 0,
) -> SignalMetadata:
    num_time, num_subc, num_tx, num_rx = (int(dim) for dim in clip.shape)
    subcarrier_indices = build_centered_wifi_subcarrier_indices(num_subc)
    extra: dict[str, object] = {
        "sample_path": str(path),
        "source_layout": source_layout,
        "source_key": dataset_key,
        "base_index": base_index,
        "clip_start": int(start),
        "clip_end": int(end),
        "raw_shape": [int(dim) for dim in clip.shape],
        "raw_dtype": str(clip.dtype),
        "nonfinite_sanitized_count": int(nonfinite_sanitized_count),
        "dimension_names": ("time", "subc", "tx", "rx"),
        "data_format": "float32[time,subc,tx,rx]",
        "num_subc": num_subc,
        "num_tx": num_tx,
        "num_rx": num_rx,
    }
    if nonfinite_sanitized_count > 0:
        extra["nonfinite_policy"] = "zero_imputed"
    metadata = SignalMetadata(
        modality=_XRFV2_MODALITY,
        reader_id=_XRFV2_READER_ID,
        capture_device=_XRFV2_CAPTURE_DEVICE,
        extra=extra,
    )
    metadata.set_coord("time", np.arange(num_time, dtype=np.float64), unit="frame")
    metadata.set_coord("subc", subcarrier_indices, unit="index")
    metadata.set_coord("tx", np.arange(num_tx, dtype=np.float64), unit="index")
    metadata.set_coord("rx", np.arange(num_rx, dtype=np.float64), unit="index")
    return metadata


def read_xrfv2_wifi_clip(
    file_path: str | Path,
    *,
    dataset_key: str | None = None,
    base_index: int | None = None,
    start: int = 0,
    end: int | None = None,
    strict: bool = False,
) -> RadioTensor:
    """Read a selected XRF V2 HDF5 clip and canonicalize Wi-Fi dimensions."""
    path = Path(file_path)
    is_valid, msg = validate_xrfv2_h5(path)
    if not is_valid:
        raise ReaderError(msg)

    raw_array, resolved_key, source_layout, (clip_start, clip_end) = _load_xrfv2_clip_array(
        path,
        dataset_key=dataset_key,
        base_index=base_index,
        start=start,
        end=end,
    )
    raw_f32 = np.asarray(raw_array, dtype=np.float32)
    nonfinite_count = int(raw_f32.size - np.count_nonzero(np.isfinite(raw_f32)))
    if nonfinite_count > 0 and strict:
        raise ReaderError(
            f"XRFV2 WiFi clip in {path} contains {nonfinite_count} non-finite values"
        )
    canonical = _canonicalize_wifi_clip(raw_f32)
    schema = build_axis_schema_for_modality(_XRFV2_MODALITY)
    data = torch.from_numpy(canonical).float().contiguous()
    metadata = _build_xrfv2_clip_metadata(
        path,
        canonical,
        dataset_key=resolved_key,
        source_layout=source_layout,
        base_index=base_index,
        start=clip_start,
        end=clip_end,
        nonfinite_sanitized_count=nonfinite_count,
    )
    rt = RadioTensor(data, schema, metadata=metadata)
    rt.validate()
    return rt


@lru_cache(maxsize=1)
def _official_action_mapping() -> dict[int, int]:
    """Load the official 34-to-30 action remapping table from schema.yaml."""
    fields = get_dataset_schema(DATASET_ID).fields
    label_mapping = fields.get("label_mapping")
    if not isinstance(label_mapping, Mapping):
        raise ValueError("XRFV2 schema.yaml must define mapping field 'label_mapping'")
    raw_mapping = label_mapping.get("new_mapping")
    if not isinstance(raw_mapping, Mapping):
        raise ValueError("XRFV2 schema.yaml label_mapping must define 'new_mapping'")
    mapping = {int(key): int(value) for key, value in raw_mapping.items()}
    if (
        len(mapping) != 34
        or set(mapping) != set(range(34))
        or set(mapping.values()) != set(range(30))
    ):
        raise ValueError("XRFV2 official action mapping must map raw IDs 0..33 onto 0..29")
    return mapping


def _resolve_raw_root(dataset_path: Path) -> Path:
    candidates = (
        dataset_path,
        dataset_path / "WWADL_open",
        dataset_path / "WWADL",
        dataset_path / "XRFV2_processed" / "WWADL",
    )
    roots = [path for path in candidates if (path / "wifi").is_dir()]
    if not roots:
        raise FileNotFoundError(
            "XRF V2 requires an official release root containing wifi/*.h5 "
            f"(checked {dataset_path})"
        )
    if len(roots) != 1:
        raise ValueError("Expected exactly one XRF V2 release root containing wifi/*.h5")
    return roots[0]


def _parse_nonnegative_int(raw: object) -> int | None:
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text or not text.isascii() or not text.isdecimal():
        return None
    return int(text)


def _local_metadata_csv_files(dataset_path: Path, raw_root: Path) -> tuple[Path, ...]:
    """Return optional local train.csv / test.csv files that may carry file-level metadata."""
    candidate_dirs: list[Path] = []
    for candidate in (raw_root, dataset_path, dataset_path / "XRFV2" / "XRFV2"):
        resolved = candidate.resolve()
        if resolved not in candidate_dirs:
            candidate_dirs.append(resolved)

    for directory in candidate_dirs:
        found = tuple(
            path
            for path in (directory / "train.csv", directory / "test.csv")
            if path.is_file()
        )
        if found:
            return found
    return ()


def _resolve_local_csv_meta(
    dataset_path: Path,
    raw_root: Path,
) -> dict[str, dict[str, int]]:
    meta_by_file: dict[str, dict[str, int]] = {}
    for csv_path in _local_metadata_csv_files(dataset_path, raw_root):
        with csv_path.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None or "file_name" not in reader.fieldnames:
                continue
            for row in reader:
                file_name = (row.get("file_name") or "").strip()
                if not file_name:
                    continue
                vol = _parse_nonnegative_int(row.get("volunteer_id"))
                scene = _parse_nonnegative_int(row.get("scene_id"))
                group = _parse_nonnegative_int(row.get("action_group_id"))
                if vol is not None and scene is not None and group is not None:
                    entry = {
                        "volunteer_id": vol,
                        "scene_id": scene,
                        "action_group_id": group,
                    }
                    existing = meta_by_file.get(file_name)
                    if existing is not None and existing != entry:
                        raise ValueError(
                            f"{csv_path}: conflicting local CSV metadata for {file_name!r}: "
                            f"{existing!r} vs {entry!r}"
                        )
                    meta_by_file[file_name] = entry
    return meta_by_file


@lru_cache(maxsize=4)
def _cached_packaged_file_metadata(
    resolved_path: str,
    content_sha256: str,
) -> dict[str, dict[str, int]]:
    del content_sha256
    meta_by_source_file: dict[str, dict[str, int]] = {}
    for row in pq.read_table(resolved_path).to_pylist():
        source_file = str(row.get("source_file") or "").strip()
        if not source_file or source_file in meta_by_source_file:
            continue
        vol = row.get("volunteer_id")
        scene = row.get("scene_id")
        group = row.get("action_group_id")
        if (
            isinstance(vol, Integral)
            and not isinstance(vol, bool)
            and isinstance(scene, Integral)
            and not isinstance(scene, bool)
            and isinstance(group, Integral)
            and not isinstance(group, bool)
        ):
            meta_by_source_file[source_file] = {
                "volunteer_id": int(vol),
                "scene_id": int(scene),
                "action_group_id": int(group),
            }
    return meta_by_source_file


def _packaged_file_metadata() -> dict[str, dict[str, int]]:
    """Index official file-level (volunteer_id, scene_id, action_group_id) from wifi.parquet."""
    if not _PACKAGED_WIFI_PARQUET.is_file():
        return {}
    resolved = _PACKAGED_WIFI_PARQUET.resolve()
    digest = hashlib.sha256(resolved.read_bytes()).hexdigest()
    return _cached_packaged_file_metadata(str(resolved), digest)


def _parse_raw_segment_row(row: Any) -> tuple[int, int, int, int]:
    values = [int(value) for value in row]
    if len(values) < 4:
        raise ValueError(f"Unsupported XRF V2 raw label row: {row!r}")
    return values[0], values[1], values[2], values[3]


def _make_sample_id(
    *,
    source_file: str,
    volunteer_id: int | None,
    scene_id: int | None,
    segment_index: int,
    start: int,
    end: int,
    mapped_action_id: int,
) -> str:
    parts = [f"file={source_file}"]
    if volunteer_id is not None:
        parts.append(f"volunteer={volunteer_id}")
    if scene_id is not None:
        parts.append(f"scene={scene_id}")
    parts.extend(
        [
            f"segment={segment_index}",
            f"start={start}",
            f"end={end}",
            f"label={mapped_action_id}",
        ]
    )
    return "|".join(parts)


class XRFV2Dataset(Dataset[tuple[RadioTensor, int]]):
    """Enumerate official XRF V2 Wi-Fi CSI amplitude segments with fixed 30-class labels."""

    def __init__(
        self,
        root: str | Path,
        *,
        variant: str = "full",
        representation: str = "csi_amp",
        task: str = "activity30",
    ) -> None:
        card = get_dataset_card(DATASET_ID)
        if card is None:
            raise RuntimeError("XRF V2 card is unavailable")
        resolve_sources(
            card,
            variant=variant,
            modality="wifi",
            representation=representation,
        )

        self.root = Path(root)
        self.variant = variant
        self.representation = representation
        self.task = task

        binding = get_dataset_binding_payload(
            DATASET_ID,
            binding_kind="task",
            binding_id=task,
        )
        names = list(task_vocabulary_labels(binding, owner=f"XRF V2 task '{task}'"))
        self.label_mapping: dict[str, int] = {name: idx for idx, name in enumerate(names)}
        full_binding = (
            binding
            if task == "activity30"
            else get_dataset_binding_payload(
                DATASET_ID,
                binding_kind="task",
                binding_id="activity30",
            )
        )
        self._class_id_to_name: tuple[str, ...] = task_vocabulary_labels(
            full_binding, owner="XRF V2 task 'activity30'"
        )
        if len(self._class_id_to_name) != 30:
            raise ValueError(
                "XRF V2 activity30 vocabulary must define 30 "
                f"labels; got {len(self._class_id_to_name)}"
            )
        self._action_mapping = _official_action_mapping()

        self.raw_root = _resolve_raw_root(self.root)
        csv_meta = _resolve_local_csv_meta(self.root, self.raw_root)

        self.rows: list[dict[str, object]] = []
        self._index_recordings(csv_meta=csv_meta)

        if not self.rows:
            raise FileNotFoundError(
                f"No XRF V2 Wi-Fi segments found under {self.raw_root / 'wifi'}"
            )

        self._dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            modalities=("wifi",),
            name=card.display_name,
            sample_count=len(self.rows),
            gestures=list(self.label_mapping),
            device_type="Wi-Fi",
            center_freq=None,
            bandwidth=None,
            extra={
                "layout": "raw_wwadl_open",
                "variant": variant,
                "task": task,
                "representation": representation,
                "observed_actions": sorted({str(row["action_name"]) for row in self.rows}),
            },
        )

    def _index_recordings(
        self,
        *,
        csv_meta: dict[str, dict[str, int]],
    ) -> None:
        catalog = self.raw_root / "file_records.csv"
        required = {"wifi_path", "file_name", "volunteer_id", "scene_id", "action_group_id"}
        seen_files: set[str] = set()
        entries: list[tuple[Path, str, str, int | None, int | None, int | None]] = []

        packaged_meta = _packaged_file_metadata()
        if catalog.is_file():
            with catalog.open(newline="", encoding="utf-8-sig") as stream:
                reader = csv.DictReader(stream)
                if reader.fieldnames is None or not required.issubset(reader.fieldnames):
                    raise ValueError(f"{catalog} requires fields {sorted(required)}")
                if len(reader.fieldnames) != len(set(reader.fieldnames)):
                    raise ValueError(f"Duplicate columns in {catalog}")
                records = list(reader)
            for row_index, row in enumerate(records, start=2):
                owner = f"{catalog}:{row_index}"
                if None in row or any(
                    not isinstance(row.get(key), str) or not row[key].strip() for key in required
                ):
                    raise ValueError(f"{owner}: missing or malformed catalog fields")
                identities: dict[str, int] = {}
                for key in ("volunteer_id", "scene_id", "action_group_id"):
                    parsed_int = _parse_nonnegative_int(row[key])
                    if parsed_int is None:
                        raise ValueError(f"{owner}: {key} must be a nonnegative integer")
                    identities[key] = parsed_int
                relative = Path(row["wifi_path"].strip())
                if (
                    relative.is_absolute()
                    or ".." in relative.parts
                    or not relative.parts
                    or relative.parts[0] != "wifi"
                ):
                    raise ValueError(
                        f"{owner}: wifi_path must explicitly reference wifi/ below this root"
                    )
                file_name = row["file_name"].strip()
                if Path(file_name).name != file_name or relative.name != file_name:
                    raise ValueError(f"{owner}: file_name must match wifi_path basename")
                path = self.raw_root / relative
                if not path.resolve().is_relative_to((self.raw_root / "wifi").resolve()):
                    raise ValueError(f"{owner}: wifi_path escapes wifi directory")
                resolved_key = str(path.resolve())
                if resolved_key in seen_files:
                    raise ValueError(f"{owner}: duplicate wifi_path")
                seen_files.add(resolved_key)
                relative_posix = relative.as_posix()
                official_meta = packaged_meta.get(relative_posix)
                if official_meta is not None and (
                    identities["volunteer_id"],
                    identities["scene_id"],
                ) != (
                    official_meta["volunteer_id"],
                    official_meta["scene_id"],
                ):
                    raise ValueError(
                        f"{owner}: local identity metadata for official XRF V2 recording "
                        f"{relative_posix!r} conflicts with packaged official metadata: "
                        f"expected {(official_meta['volunteer_id'], official_meta['scene_id'])!r}, "
                        f"got {(identities['volunteer_id'], identities['scene_id'])!r}"
                    )
                local_csv_entry = csv_meta.get(file_name)
                if local_csv_entry is not None and local_csv_entry != identities:
                    raise ValueError(
                        f"{owner}: local train/test CSV metadata for {file_name!r} conflicts with "
                        f"file_records.csv: {local_csv_entry!r} vs {identities!r}"
                    )
                entries.append(
                    (
                        path,
                        relative_posix,
                        file_name,
                        identities["volunteer_id"],
                        identities["scene_id"],
                        identities["action_group_id"],
                    )
                )
            if not entries:
                raise ValueError(f"{catalog}: empty raw catalog")
        else:
            wifi_files = sorted((self.raw_root / "wifi").glob("*.h5"))
            if not wifi_files:
                raise FileNotFoundError(
                    f"No Wi-Fi HDF5 recordings found under {self.raw_root / 'wifi'}"
                )
            for path in wifi_files:
                relative_name = path.relative_to(self.raw_root).as_posix()
                official_meta = packaged_meta.get(relative_name)
                local_meta = csv_meta.get(path.name)
                if official_meta is not None and local_meta is not None:
                    if (
                        local_meta["volunteer_id"],
                        local_meta["scene_id"],
                    ) != (
                        official_meta["volunteer_id"],
                        official_meta["scene_id"],
                    ):
                        raise ValueError(
                            f"Local CSV identity metadata for official XRF V2 recording "
                            f"{relative_name!r} conflicts with packaged official metadata: "
                            f"expected "
                            f"{(official_meta['volunteer_id'], official_meta['scene_id'])!r}, "
                            f"got {(local_meta['volunteer_id'], local_meta['scene_id'])!r}"
                        )
                    meta: dict[str, int] | None = {
                        **official_meta,
                        "action_group_id": local_meta["action_group_id"],
                    }
                else:
                    meta = official_meta if official_meta is not None else local_meta
                entries.append(
                    (
                        path,
                        relative_name,
                        path.name,
                        meta["volunteer_id"] if meta is not None else None,
                        meta["scene_id"] if meta is not None else None,
                        meta["action_group_id"] if meta is not None else None,
                    )
                )

        for path, source_file, _file_name, volunteer_id, scene_id, action_group_id in entries:
            with h5py.File(str(path), "r") as handle:
                amplitude = handle.get("amp")
                if not isinstance(amplitude, h5py.Dataset):
                    raise ValueError(f"{path}: required HDF5 Dataset 'amp' missing")
                label_data = handle.get("label")
                if not isinstance(label_data, h5py.Dataset):
                    raise ValueError(f"{path}: required HDF5 Dataset 'label' missing")
                if amplitude.ndim < 1:
                    raise ValueError(f"{path}: amp requires a time dimension")
                labels = label_data[:]
                if labels.ndim != 2 or labels.shape[1] != 4 or not len(labels):
                    raise ValueError(f"{path}: label must be a nonempty (N, 4) array")
                segment_ids: set[int] = set()
                for raw_row in labels:
                    if any(
                        not isinstance(value, (Integral, Real))
                        or isinstance(value, bool)
                        or not float(value).is_integer()
                        for value in raw_row
                    ):
                        raise ValueError(f"{path}: label entries must be finite integer values")
                    segment_index, action_id, start, end = _parse_raw_segment_row(raw_row)
                    if (
                        segment_index < 0
                        or action_id < 0
                        or start < 0
                        or end <= start
                        or end > amplitude.shape[0]
                    ):
                        raise ValueError(f"{path}: invalid label segment {raw_row!r}")
                    if segment_index in segment_ids:
                        raise ValueError(f"{path}: duplicate segment_index {segment_index}")
                    segment_ids.add(segment_index)
                    if action_id not in self._action_mapping:
                        raise ValueError(
                            f"{path}: unsupported XRF V2 raw action_id {action_id}; "
                            "expected an official class in 0..33"
                        )
                    mapped_action_id = self._action_mapping[action_id]
                    action_name = self._class_id_to_name[mapped_action_id]
                    if action_name not in self.label_mapping:
                        continue
                    label = self.label_mapping[action_name]
                    sample_id = _make_sample_id(
                        source_file=source_file,
                        volunteer_id=volunteer_id,
                        scene_id=scene_id,
                        segment_index=segment_index,
                        start=start,
                        end=end,
                        mapped_action_id=mapped_action_id,
                    )
                    self.rows.append(
                        {
                            "sample_id": sample_id,
                            "source_file": source_file,
                            "scene_id": scene_id,
                            "volunteer_id": volunteer_id,
                            "segment_index": segment_index,
                            "start": start,
                            "end": end,
                            "action_id": action_id,
                            "action_group_id": action_group_id,
                            "action_name": action_name,
                            "label": label,
                        }
                    )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[RadioTensor, int]:
        row = self.rows[index]
        signal = read_xrfv2_wifi_clip(
            self.raw_root / str(row["source_file"]),
            dataset_key="amp",
            start=metadata_int(row["start"]),
            end=metadata_int(row["end"]),
        )
        mapped_action_id = self._action_mapping[metadata_int(row["action_id"])]
        metadata = signal.metadata.copy()
        metadata.extra.update(
            {
                "dataset": DATASET_ID,
                "sample_id": row["sample_id"],
                "segment_index": row["segment_index"],
                "segment_start": row["start"],
                "segment_end": row["end"],
                "action_id": row["action_id"],
                "mapped_action_id": mapped_action_id,
                "action_name": row["action_name"],
                "source_file": row["source_file"],
                "volunteer_id": row["volunteer_id"],
                "subject_id": row["volunteer_id"],
                "scene_id": row["scene_id"],
                "action_group_id": row["action_group_id"],
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
            }
        )
        return signal.with_metadata(metadata), metadata_int(row["label"])

    def metadata_rows(self) -> list[dict[str, object]]:
        return [dict(row) for row in self.rows]

    def get_labels(self) -> list[int]:
        return [metadata_int(row["label"]) for row in self.rows]

    def get_label_mapping(self) -> dict[str, int]:
        return dict(self.label_mapping)

    def get_sample_id(self, index: int) -> str:
        return str(self.rows[index]["sample_id"])

    def get_group_id(self, index: int) -> str:
        return f"file={self.rows[index]['source_file']}"

    def sample_describe_tree(self) -> dict[str, object]:
        """Return metadata-only sample schema without reading HDF5 payloads."""
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": self.representation,
                "modality": "wifi",
                "axes": ["time", "subc", "tx", "rx"],
                "shape": ["variable", 30, 3, 3],
                "reader_id": "xrfv2/h5",
            },
        }

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        return self._dataset_metadata


__all__ = [
    "DATASET_ID",
    "XRFV2Dataset",
    "_canonicalize_wifi_clip",
    "read_xrfv2_wifi_clip",
    "validate_xrfv2_h5",
]
