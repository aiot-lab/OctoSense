"""OPERAnet Wi-Fi CSI decoding, native cache preparation, and activity dataset."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import tempfile
from collections import Counter
from collections.abc import Iterator, Sequence
from functools import lru_cache
from itertools import groupby
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from octosense.datasets.base import resolve_dataset_root
from octosense.datasets.core.member_fields import metadata_int
from octosense.datasets.core.schema import DatasetMetadata, builtin_dataset_metadata
from octosense.io.tensor import RadioTensor, SignalMetadata, build_axis_schema_for_modality

from .common import (
    ACTIVITY_LABELS,
    DATASET_ID,
    WIFI_DEVICE_NAME,
    WIFI_SYSTEMS,
    task_activity_labels,
)
from .mat5 import inspect as inspect_mat5
from .mat5 import read_window as read_mat5_window

WIFI_ACTIVITY_LABELS = ACTIVITY_LABELS

_ANNOTATION_COLUMNS = ("timestamp", "activity", "exp_no", "person_id", "room_no")
_COLUMN = re.compile(r"tx(\d+)rx(\d+)_sub(\d+)")

# exp028 is the source crowd-counting experiment, including its noactivity rows.
# Its aggregate identity cannot participate in a single-subject activity split.
_CROWD_EXPERIMENT = "exp_028"
_CROWD_LABELS = {"noactivity", *(f"{n}_persons_tag_leftarm" for n in range(1, 7))}
# Author paper Table 2 and WiFi Data Records distinguish these tasks and case-
# sensitive source labels. Task membership covers the entire experiment, including
# background/noactivity intervals; none are single-subject activity targets.
_LOCALIZATION_TASKS = {
    "exp_034": "localization_background",
    **{f"exp_{number:03d}": "device_free_static_localization" for number in range(35, 44)},
    **{f"exp_{number:03d}": "device_free_dynamic_localization" for number in range(44, 49)},
    **{f"exp_{number:03d}": "device_to_device_localization" for number in range(49, 55)},
    # Source files exp062/063 explicitly retain these experiment IDs and path labels.
    "exp_044b": "device_free_dynamic_localization",
    "exp_045b": "device_free_dynamic_localization",
}
_LOCALIZATION_LABELS = {
    "localization_background": frozenset(),
    "device_free_static_localization": frozenset(f"Loc{number}" for number in range(1, 10)),
    "device_free_dynamic_localization": frozenset(f"path{number}" for number in range(1, 6)),
    "device_to_device_localization": frozenset(f"loc{number}" for number in range(1, 7)),
}
_EXCLUDED_TASKS = {_CROWD_EXPERIMENT: "crowd_counting", **_LOCALIZATION_TASKS}
_INTERNAL_SAMPLE_KEYS = frozenset(
    {"source_path", "annotation_path", "source_annotation_field_count"}
)


@runtime_checkable
class _HDF5Probe(Protocol):
    def is_hdf5(self, path: str | Path, /) -> bool: ...


def _is_hdf5(path: str | Path) -> bool:
    if not isinstance(h5py, _HDF5Probe):
        raise TypeError("Installed h5py does not provide its HDF5 format probe")
    return h5py.is_hdf5(path)


def _dataset(handle: h5py.File, key: str) -> h5py.Dataset:
    dataset = handle[key]
    if not isinstance(dataset, h5py.Dataset):
        raise ValueError(f"Expected an HDF5 dataset for {key!r}")
    return dataset


def _text(value: Any) -> str:
    array = np.asarray(value)
    if array.dtype.kind in "US":
        return "".join(str(x) for x in array.ravel()).strip()
    if array.dtype.kind in "ui":
        return "".join(chr(int(x)) for x in array.ravel()).strip()
    if array.size == 1:
        return _text(array.item())
    raise ValueError("Unsupported OPERAnet header encoding.")


def column_layout(
    columns: tuple[str, ...],
) -> tuple[list[int], list[int], list[int], list[tuple[int, int, int]]]:
    """Resolve an OPERAnet CSI header into a complete antenna/subcarrier grid."""
    identities = []
    for column in columns:
        match = _COLUMN.fullmatch(column)
        if match is None:
            raise ValueError(f"Invalid CSI header: {column!r}.")
        tx, rx, subc = map(int, match.groups())
        identities.append((subc, tx, rx))
    if len(set(identities)) != len(identities):
        raise ValueError("Duplicate CSI column identity.")
    subcs, txs, rxs = [sorted({item[i] for item in identities}) for i in range(3)]
    if not identities or len(identities) != len(subcs) * len(txs) * len(rxs):
        raise ValueError("CSI headers must describe a complete subcarrier/tx/rx grid.")
    return subcs, txs, rxs, identities


def split_header(header: tuple[str, ...]) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Separate OPERAnet annotation names from CSI column names."""
    if header[:5] != _ANNOTATION_COLUMNS:
        raise ValueError("OPERAnet annotation header does not match the TSV schema.")
    first_csi = next((i for i, name in enumerate(header) if _COLUMN.fullmatch(name)), len(header))
    if first_csi not in {5, 12}:
        raise ValueError(f"OPERAnet requires five or twelve annotation columns, got {first_csi}.")
    columns = header[first_csi:]
    column_layout(columns)
    return header[:first_csi], columns


def recording_row_count(path_text: str) -> int:
    """Return the number of CSI rows without loading the sample matrix."""
    if _is_hdf5(path_text):
        with h5py.File(path_text, "r") as handle:
            return int(_dataset(handle, "csi").shape[1])
    (_, shape), _ = inspect_mat5(path_text)
    return int(shape[0])


def _hdf5_window(path: Path, start: int, stop: int) -> tuple[np.ndarray, tuple[str, ...]]:
    with h5py.File(str(path), "r") as handle:
        raw = np.asarray(_dataset(handle, "csi")[:, start:stop]).T
        if raw.dtype.names and set(raw.dtype.names) == {"real", "imag"}:
            raw = raw["real"] + 1j * raw["imag"]
        header = tuple(
            _text(_dataset(handle, ref)[()])
            for ref in np.asarray(_dataset(handle, "header")[()]).ravel()
        )
    return raw, header


def validate_operanet_wifi_mat(file_path: str | Path) -> tuple[bool, str]:
    """Check that the source is an existing ``.mat`` file."""
    path = Path(file_path)
    if not path.is_file() or path.suffix.lower() != ".mat":
        return False, f"Expected an existing OPERAnet MAT: {path}"
    return True, ""


def decode_operanet_wifi_frame(
    frame: np.ndarray,
    *,
    columns: tuple[str, ...],
    timestamps: np.ndarray | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> RadioTensor:
    """Arrange an OPERAnet CSI table into named tensor axes."""
    subcs, txs, rxs, identities = column_layout(columns)
    frame = np.asarray(frame)
    if (
        frame.ndim != 2
        or frame.shape[1] != len(columns)
        or not np.issubdtype(frame.dtype, np.number)
    ):
        raise ValueError("CSI frame must be a numeric time-by-column matrix matching header.")
    data = np.empty((len(frame), len(subcs), len(txs), len(rxs)), dtype=frame.dtype)
    for index, (subc, tx, rx) in enumerate(identities):
        data[:, subcs.index(subc), txs.index(tx), rxs.index(rx)] = frame[:, index]
    schema = build_axis_schema_for_modality("wifi")
    metadata = SignalMetadata(
        modality="wifi",
        reader_id="operanet/wifi_mat",
        capture_device=WIFI_DEVICE_NAME,
        extra={
            **dict(extra_metadata or {}),
            "dimension_names": tuple(schema.axes),
            "data_format": f"{data.dtype}[time,subc,tx,rx]",
            "num_subc": len(subcs),
            "num_tx": len(txs),
            "num_rx": len(rxs),
        },
    )
    if timestamps is None:
        metadata.set_coord("time", np.arange(len(frame)), "sample")
    else:
        timestamps = np.asarray(timestamps, dtype=np.float64)
        if (
            timestamps.shape != (len(frame),)
            or not np.isfinite(timestamps).all()
            or np.any(np.diff(timestamps) < 0)
        ):
            raise ValueError("Timestamps must be finite, nondecreasing and match CSI rows.")
        metadata.set_coord("time", timestamps - timestamps[0], "s")
        metadata.extra["source_time_seconds_of_day"] = float(timestamps[0])
    for axis, values in [("subc", subcs), ("tx", txs), ("rx", rxs)]:
        metadata.set_coord(axis, np.asarray(values), "index")
    rt = RadioTensor(torch.from_numpy(data), schema, metadata=metadata)
    rt.validate()
    return rt


def read_operanet_wifi_mat_window(
    file_path: str | Path,
    *,
    start: int | None = None,
    stop: int | None = None,
    timestamps: np.ndarray | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> RadioTensor:
    """Read a nonempty CSI row window from an OPERAnet recording."""
    if start is None or stop is None:
        raise TypeError("OPERAnet read requires start and stop")
    path = Path(file_path).resolve()
    if not 0 <= start < stop <= recording_row_count(str(path)):
        raise ValueError("OPERAnet window bounds are outside CSI rows.")
    if _is_hdf5(path):
        frame, header = _hdf5_window(path, start, stop)
    else:
        frame, raw_header = read_mat5_window(str(path), start, stop)
        header = tuple(_text(value) for value in raw_header.ravel())

    annotation_fields, columns = split_header(header)
    expected = (extra_metadata or {}).get("source_annotation_field_count")
    if expected is not None and expected != len(annotation_fields):
        raise ValueError("MAT header and TSV annotation field counts disagree.")
    return decode_operanet_wifi_frame(
        frame,
        columns=columns,
        timestamps=timestamps,
        extra_metadata={
            **(extra_metadata or {}),
            "source_path": str(file_path),
            "source_annotation_fields": annotation_fields,
            "row_start": start,
            "row_stop": stop,
        },
    )


def require_wifi_decoder() -> str:
    """Check the native HDF5 decoder before a large source transfer."""
    from . import native_wifi  # noqa: F401

    return "h5py"


def _wifi_cache_base() -> Path:
    """Return the user cache directory for decoded OPERAnet Wi-Fi intermediates."""
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg).expanduser() if xdg else Path.home() / ".cache"
    return (base / "octosense" / "datasets" / DATASET_ID / "native_wifi").resolve()


def _raw_wifi_sources(root: Path, system_id: str) -> list[Path]:
    """Locate raw publisher MCOS MAT files without scanning converted ``*-py`` folders."""
    pattern = re.compile(rf"{re.escape(system_id)}_exp[0-9]+\.mat")
    candidates: list[Path] = []
    system_dir = root / system_id
    if system_dir.is_dir():
        candidates.extend(
            path
            for path in sorted(system_dir.glob(f"{system_id}_exp*.mat"))
            if path.is_file() and pattern.fullmatch(path.name)
        )
    if not candidates:
        candidates.extend(
            path
            for path in sorted(root.glob(f"{system_id}_exp*.mat"))
            if path.is_file() and pattern.fullmatch(path.name)
        )
    return candidates


def ensure_official_wifi_prepared(root: Path, system_id: str) -> Path:
    """Return the prepared root without writing into an original source directory.

    Existing complete converted layouts remain usable in place. Native conversion
    writes only to ``<XDG_CACHE_HOME|~/.cache>/octosense/datasets/operanet/native_wifi``,
    keyed by source path and file stats; callers must use the returned root.
    Signal values and annotations are preserved.
    """
    from .native_wifi import convert_native

    if system_id not in WIFI_SYSTEMS:
        raise ValueError(
            f"Unsupported OPERAnet Wi-Fi system_id {system_id!r}. "
            f"Expected one of {list(WIFI_SYSTEMS)}."
        )

    root = Path(root).resolve()
    sources = _raw_wifi_sources(root, system_id)
    if not sources:
        return root

    def outputs(base: Path, source: Path) -> tuple[Path, Path]:
        return (
            base / f"{system_id}-py" / source.name,
            base / f"{system_id}-csv" / (source.stem + ".tsv"),
        )

    if all(all(path.is_file() for path in outputs(root, source)) for source in sources):
        return root

    provenance = {
        "source_root": str(root),
        "system_id": system_id,
        "files": [
            {
                "name": source.name,
                "size": source.stat().st_size,
                "mtime_ns": source.stat().st_mtime_ns,
            }
            for source in sources
        ],
    }
    identity = hashlib.sha256(json.dumps(provenance, sort_keys=True).encode()).hexdigest()
    prepared = _wifi_cache_base() / identity
    for source in sources:
        signal, annotation = outputs(prepared, source)
        if signal.is_file() and annotation.is_file():
            continue
        originals = outputs(root, source)
        if all(path.is_file() for path in originals):
            # The release can supply a prepared pair for only some source names.
            # Keep both files together and convert the unmatched recordings below.
            for original, target in zip(originals, (signal, annotation), strict=True):
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.is_file():
                    continue
                try:
                    target.symlink_to(original)
                except FileExistsError:
                    if not target.is_file():
                        raise
                except OSError:
                    # Systems without symlink permissions still support read-only sources.
                    fd, temp = tempfile.mkstemp(dir=target.parent)
                    os.close(fd)
                    try:
                        shutil.copyfile(original, temp)
                        os.replace(temp, target)
                    finally:
                        Path(temp).unlink(missing_ok=True)
        else:
            convert_native(source, signal, annotation)
    prepared.mkdir(parents=True, exist_ok=True)
    origin_path = prepared / "source_origin.json"
    if not origin_path.is_file():
        fd, temp = tempfile.mkstemp(dir=prepared, prefix=".origin-")
        os.close(fd)
        staging = Path(temp)
        try:
            staging.write_text(
                json.dumps(provenance, sort_keys=True, indent=2),
                encoding="utf-8",
            )
            os.replace(staging, origin_path)
        finally:
            staging.unlink(missing_ok=True)
    return prepared


def _seconds(value: str) -> float:
    hours, minutes, seconds = value.split(":")
    return int(hours) * 3600 + int(minutes) * 60 + float(seconds)


def read_annotations(path: Path) -> Iterator[tuple[str, ...]]:
    """Read the five-field prefix and preserve optional source annotation fields."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        for number, row in enumerate(csv.reader(handle, delimiter="|"), 1):
            row = [value.strip() for value in row]
            localization = len(row) >= 3 and row[2] in _LOCALIZATION_TASKS and row[2] != "exp_034"
            if (
                row
                and row[-1] == ""
                and (len(row) in {6, 13, 21} or (localization and len(row) == 12))
            ):
                row.pop()
            allowed_fields = {5, 12, 20, 11} if localization else {5, 12, 20}
            if len(row) not in allowed_fields:
                raise ValueError(
                    f"{path}: annotation row {number} requires five or twelve fields "
                    "(eleven for localization, twenty for crowd counting) "
                    f"(got {len(row)})."
                )
            values = tuple(row)
            _seconds(values[0])
            activity = values[1]
            if values[2] == _CROWD_EXPERIMENT:
                if values[3] != "All Six People" or activity not in _CROWD_LABELS:
                    raise ValueError(f"{path}: invalid crowd-counting annotation at row {number}.")
                yield values
                continue
            task = _LOCALIZATION_TASKS.get(values[2])
            if task is not None:
                if activity not in _LOCALIZATION_LABELS[task] and activity.lower() not in {
                    "background",
                    "noactivity",
                    "",
                    "nan",
                }:
                    raise ValueError(
                        f"{path}: invalid {task} activity {activity!r} at row {number}."
                    )
                yield values
                continue
            if activity not in WIFI_ACTIVITY_LABELS and activity.lower() not in {
                "background",
                "",
                "nan",
            }:
                raise ValueError(f"{path}: unknown activity {activity!r} at row {number}.")
            yield values


@lru_cache(maxsize=1)
def _annotation_times(path: str) -> np.ndarray:
    return np.fromiter((_seconds(row[0]) for row in read_annotations(Path(path))), dtype=np.float64)


def _resolve_wifi_systems(
    system_id: str | None,
    systems: Sequence[str] | None,
) -> tuple[str, ...]:
    if system_id is not None and systems is not None:
        raise ValueError("Pass either system_id or systems, not both.")
    if system_id is not None:
        requested: tuple[str, ...] = (str(system_id).strip(),)
    elif systems is not None:
        requested = tuple(str(item).strip() for item in systems)
    else:
        requested = WIFI_SYSTEMS
    if not requested:
        raise ValueError("OPERAnet Wi-Fi requires at least one system_id.")
    invalid = [name for name in requested if name not in WIFI_SYSTEMS]
    if invalid:
        raise ValueError(
            f"Unsupported OPERAnet Wi-Fi system_id(s): {invalid!r}. "
            f"Expected subset of {list(WIFI_SYSTEMS)}."
        )
    return tuple(dict.fromkeys(requested))


class OperanetWifiDataset(Dataset[tuple[RadioTensor, int]]):
    """Supervised continuous person/room/activity segments; background is excluded."""

    def __init__(
        self,
        dataset_path: str | Path | None = None,
        *,
        system_id: str | None = None,
        systems: Sequence[str] | None = None,
        variant: str = "full",
        representation: str = "raw_csi",
        task: str = "activity",
        labels: Sequence[str] | None = None,
    ) -> None:
        """Resolve official Wi-Fi systems and index source activity intervals.

        Args:
            dataset_path (str | Path | None): Local dataset directory. ``None`` uses the registered
                root resolver.
            system_id (str | None): Optional single Wi-Fi system (``wificsi1`` or ``wificsi2``).
            systems (Sequence[str] | None): Optional subset of Wi-Fi systems to scan.
            variant (str): Release variant identifier (``full``).
            representation (str): Signal representation identifier (``raw_csi``).
            task (str): Declared task binding identifier (``activity``).
            labels (Sequence[str] | None): Optional subset of activity class names to retain.
        """
        self.dataset_path = resolve_dataset_root(DATASET_ID, override=dataset_path)
        self.variant = str(variant)
        self.representation = str(representation)
        self.task = str(task)
        self.modality = "wifi"
        requested_systems = _resolve_wifi_systems(system_id, systems)

        task_labels = task_activity_labels(self.task)
        self.label_mapping = {name: i for i, name in enumerate(task_labels)}
        allowed_labels = set(self.label_mapping) if labels is None else set(labels)
        unknown_labels = allowed_labels - set(self.label_mapping)
        if unknown_labels:
            raise ValueError(f"Unsupported OPERAnet activity selection: {sorted(unknown_labels)}")

        self.samples: list[dict[str, object]] = []
        excluded = 0
        excluded_by_reason: Counter[str] = Counter()
        excluded_by_experiment: Counter[str] = Counter()
        excluded_by_task: Counter[str] = Counter()
        observed_systems: list[str] = []

        for sys_name in requested_systems:
            prepared_root = ensure_official_wifi_prepared(self.dataset_path, sys_name)
            annotation_dir = prepared_root / f"{sys_name}-csv"
            signal_dir = prepared_root / f"{sys_name}-py"
            if not annotation_dir.is_dir():
                continue
            annotation_files = sorted(annotation_dir.glob("*.tsv"))
            if not annotation_files:
                continue
            observed_systems.append(sys_name)
            for annotation in annotation_files:
                source = signal_dir / (annotation.stem + ".mat")
                if not source.is_file():
                    raise FileNotFoundError(f"Annotation has no same-stem CSI recording: {source}")
                for identity, group in groupby(
                    enumerate(read_annotations(annotation)), key=lambda item: item[1][1:5]
                ):
                    start, first = next(group)
                    last_index, last = start, first
                    for item in group:  # noqa: B031 - consume remainder after its first item
                        last_index, last = item
                    stop = last_index + 1
                    activity, experiment, person, room = identity
                    excluded_task = _EXCLUDED_TASKS.get(experiment)
                    if excluded_task is not None:
                        excluded += stop - start
                        excluded_by_reason[f"{excluded_task}_outside_single_subject_activity"] += (
                            stop - start
                        )
                        excluded_by_experiment[experiment] += stop - start
                        excluded_by_task[excluded_task] += stop - start
                        continue
                    valid = (
                        activity in self.label_mapping
                        and person.lower() not in {"", "nan"}
                        and room.lower() not in {"", "nan"}
                    )
                    if valid and activity in allowed_labels:
                        sample_id = (
                            f"operanet|system={sys_name}|source={source.stem}|rows={start}:{stop}"
                        )
                        self.samples.append(
                            {
                                "sample_id": sample_id,
                                "source_path": str(source),
                                "annotation_path": str(annotation),
                                "source_annotation_field_count": len(first),
                                "system_id": sys_name,
                                "room_no": room,
                                "person_id": person,
                                "exp_id": experiment,
                                "activity": activity,
                                "label": self.label_mapping[activity],
                                "act_start_index": start,
                                "act_end_index": stop,
                                "act_start_timestamp": first[0],
                                "act_end_timestamp": last[0],
                                "time_length": stop - start,
                            }
                        )
                    else:
                        excluded += stop - start
                        excluded_by_reason["background_missing_identity_or_label_filter"] += (
                            stop - start
                        )
                        excluded_by_experiment[experiment] += stop - start

        if not observed_systems:
            raise FileNotFoundError(
                f"No official OPERAnet Wi-Fi CSI files found under {self.dataset_path} "
                f"for systems={list(requested_systems)!r}."
            )
        if not self.samples:
            raise ValueError(
                "No supervised OPERAnet Wi-Fi segments with known person/room/activity."
            )

        self.systems = tuple(observed_systems)
        self._dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            name="OPERAnet",
            modalities=("wifi",),
            sample_count=len(self.samples),
            users=sorted({str(row["person_id"]) for row in self.samples}),
            gestures=list(self.label_mapping),
            device_type=WIFI_DEVICE_NAME,
            nominal_sample_rate=None,
            extra={
                "modality": "wifi",
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
                "systems": list(self.systems),
                "excluded_annotation_rows": excluded,
                "excluded_annotation_rows_by_reason": dict(excluded_by_reason),
                "excluded_annotation_rows_by_experiment": dict(excluded_by_experiment),
                "excluded_annotation_rows_by_task": dict(excluded_by_task),
                "excluded_experiment_tasks": {
                    experiment: _EXCLUDED_TASKS[experiment]
                    for experiment in excluded_by_experiment
                    if experiment in _EXCLUDED_TASKS
                },
                "window_policy": "maximal continuous person/room/activity/experiment segments",
                "annotation_policy": (
                    "exclude complete crowd-counting exp_028 and localization exp_034..054, "
                    "exp_044b, exp_045b experiments; exclude background or missing "
                    "activity/subject/room from HAR; reject labels outside each experiment's "
                    "declared task vocabulary"
                ),
            },
        )

    def __len__(self) -> int:
        """Return the number of samples exposed by this dataset."""
        return len(self.samples)

    def __getitem__(self, index: int) -> tuple[RadioTensor, int]:
        """Read an annotated CSI interval after checking CSI and annotation row counts.

        Args:
            index: Zero-based sample position.
        """
        row = self.samples[index]
        source = str(row["source_path"])
        times = _annotation_times(str(row["annotation_path"]))
        if recording_row_count(source) != len(times):
            raise ValueError(f"CSI/annotation row-count mismatch for {source}.")
        start, stop = metadata_int(row["act_start_index"]), metadata_int(row["act_end_index"])
        times = times[start:stop]
        return (
            read_operanet_wifi_mat_window(
                source, start=start, stop=stop, timestamps=times, extra_metadata=dict(row)
            ),
            metadata_int(row["label"]),
        )

    def get_labels(self) -> list[int]:
        """Return integer classification targets in dataset order."""
        return [metadata_int(row["label"]) for row in self.samples]

    def get_label_mapping(self) -> dict[str, int]:
        """Return a copy of the mapping from class names to integer targets."""
        return dict(self.label_mapping)

    def get_sample_id(self, index: int) -> str:
        """Return the stable sample identifier at dataset position ``index``."""
        return str(self.samples[index]["sample_id"])

    def get_group_id(self, index: int) -> str:
        """Return the acquisition-group identifier at dataset position ``index``."""
        row = self.samples[index]
        return f"person={row['person_id']}|room={row['room_no']}|exp={row['exp_id']}"

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return metadata records in dataset order without decoding signal payloads."""
        return [
            {k: v for k, v in row.items() if k not in _INTERNAL_SAMPLE_KEYS} for row in self.samples
        ]

    def sample_describe_tree(self) -> dict[str, object]:
        """Describe the sample representation from metadata without decoding a sample."""
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": self.representation,
                "axes": ["time", "subc", "tx", "rx"],
                "shape": ["variable", 30, 3, 3],
                "reader_id": "operanet/wifi_mat",
                "systems": list(self.systems),
            },
        }

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        """Return the dataset-level identity, acquisition, and population metadata."""
        return self._dataset_metadata


__all__ = [
    "OperanetWifiDataset",
    "WIFI_ACTIVITY_LABELS",
    "column_layout",
    "decode_operanet_wifi_frame",
    "ensure_official_wifi_prepared",
    "read_annotations",
    "read_operanet_wifi_mat_window",
    "recording_row_count",
    "require_wifi_decoder",
    "split_header",
    "validate_operanet_wifi_mat",
]
