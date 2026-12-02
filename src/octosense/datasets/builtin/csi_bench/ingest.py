"""Raw ingest helpers for the CSI-Bench builtin dataset (schema v1)."""

from __future__ import annotations

import csv
import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, SupportsFloat, SupportsIndex, TypeGuard

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset

from octosense.core import DescribeNode
from octosense.datasets.audit.availability import InspectionResult, InspectorSpec
from octosense.datasets.base import resolve_dataset_root
from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import (
    DatasetCard,
    get_dataset_binding_payload,
    get_dataset_card,
    get_dataset_schema,
)
from octosense.datasets.core.schema import builtin_dataset_metadata
from octosense.datasets.views.dataset_view import deferred_sample_describe_node
from octosense.io.readers._base import ReaderError
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor, SignalMetadata

DATASET_ID = "csi_bench"

_FILE_EXTENSIONS = (".h5", ".hdf5")
_COORD_UNITS = {
    "time": "index",
    "feature": "index",
    "channel": "index",
    "axis_0": "index",
    "axis_1": "index",
    "axis_2": "index",
    "axis_3": "index",
    "axis_4": "index",
}
_METADATA_CSV_RELPATH = Path("metadata") / "sample_metadata.csv"
_LABEL_MAPPING_RELPATH = Path("metadata") / "label_mapping.json"
_FORBIDDEN_ROW_SPLIT_KEYS = frozenset(
    {"split", "assigned_split", "partitions", "official_partition", "source_split"}
)
_EXCLUDED_METADATA_ROW_KEYS = _FORBIDDEN_ROW_SPLIT_KEYS | {"id", "record_id", "file_path"}


def _canonical_subject_id(row: dict[str, object], *, owner: str) -> str:
    user = row.get("user")
    if type(user) is not str or not user.strip():
        raise ValueError(f"CSI-Bench user must be a nonempty native string: {owner}")
    if "subject_id" in row and (type(row["subject_id"]) is not str or row["subject_id"] != user):
        raise ValueError(f"CSI-Bench subject_id conflicts with source user: {owner}")
    return user


@dataclass(frozen=True)
class _CSIBenchSample:
    task_name: str
    sample_id: str
    relative_path: str
    label_name: str
    metadata: dict[str, object]
    position: tuple[float, ...] | None = None


def _csi_bench_card() -> DatasetCard:
    return get_dataset_card(DATASET_ID)


def csi_bench_dataset_card() -> DatasetCard:
    """Return the CSI-Bench catalog card with access and license metadata."""
    return _csi_bench_card()


def _csi_bench_schema_fields() -> dict[str, object]:
    return dict(get_dataset_schema(DATASET_ID).fields)


def _csi_bench_rf_profile() -> dict[str, object]:
    payload = _csi_bench_schema_fields().get("rf_profile")
    if not isinstance(payload, dict):
        raise ValueError("CSI-Bench schema.yaml must define mapping field 'rf_profile'")
    return dict(payload)


def _csi_bench_rf_profile_value_contract() -> dict[str, object]:
    payload = _csi_bench_schema_fields().get("rf_profile_value_contract", {})
    if not isinstance(payload, dict):
        raise ValueError(
            "CSI-Bench schema.yaml rf_profile_value_contract must be a mapping when present"
        )
    return dict(payload)


def _csi_bench_signal_profile() -> dict[str, object]:
    payload = _csi_bench_schema_fields().get("signal_profile")
    if not isinstance(payload, dict):
        raise ValueError("CSI-Bench schema.yaml must define mapping field 'signal_profile'")
    return dict(payload)


def _require_string(payload: dict[str, object], key: str, *, owner: str) -> str:
    value = payload.get(key)
    if value in {None, ""}:
        raise ValueError(f"{owner} must define non-empty field '{key}'")
    return str(value)


def _optional_float(value: object | None) -> float | None:
    if value is None:
        return None
    if not isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
        raise TypeError(f"Expected a numeric value, got {type(value).__name__}")
    return float(value)


def _optional_float_field(payload: dict[str, object], key: str) -> float | None:
    value = payload.get(key)
    if value in {None, ""}:
        return None
    if not _is_float_convertible(value):
        raise TypeError(f"Expected numeric value for '{key}', got {type(value)!r}")
    return float(value)


def load_csi_bench_h5_payload(path: str | Path) -> tuple[str, np.ndarray]:
    """Load the declared ``CSI_amps`` dataset; never select another HDF5 object."""

    with h5py.File(str(path), "r") as handle:
        payload = handle.get("CSI_amps")
        if not isinstance(payload, h5py.Dataset):
            raise ValueError(f"CSI-Bench requires HDF5 dataset 'CSI_amps': {path}")
        return "CSI_amps", np.asarray(payload)


def _axes_for_payload(array: np.ndarray) -> tuple[str, ...]:
    if array.ndim == 1:
        return ("time",)
    if array.ndim == 2:
        return ("time", "feature")
    # Publisher H5 arrays are (feature, time, channel); keep storage order.
    if array.ndim == 3:
        return ("feature", "time", "channel")
    return tuple(f"axis_{index}" for index in range(array.ndim))


def _load_validated_csi_bench_h5_payload(path: Path) -> tuple[str, np.ndarray]:
    if not path.exists():
        raise ReaderError(f"File not found: {path}")
    if path.suffix.lower() not in _FILE_EXTENSIONS:
        raise ReaderError(
            f"Invalid file extension: {path.suffix}. "
            f"CSI-Bench H5 loader expects {', '.join(_FILE_EXTENSIONS)} files."
        )
    try:
        return load_csi_bench_h5_payload(path)
    except Exception as exc:
        raise ReaderError(f"Invalid CSI-Bench H5 payload: {exc}") from exc


def validate_csi_bench_h5(file_path: str | Path) -> tuple[bool, str]:
    """Read and validate the ``CSI_amps`` dataset in a candidate HDF5 file."""
    try:
        _load_validated_csi_bench_h5_payload(Path(file_path))
    except ReaderError as exc:
        return False, str(exc)
    return True, ""


def read_csi_bench_h5(
    file_path: str | Path,
    *,
    capture_device: str | None = None,
    center_freq_hz: float | None = None,
    bandwidth_hz: float | None = None,
    sample_rate_hz: float | None = None,
    sample_id: str | None = None,
    label_name: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> RadioTensor:
    """Materialize one CSI-Bench ``CSI_amps`` array with explicit provenance."""
    path = Path(file_path)
    data_key, payload = _load_validated_csi_bench_h5_payload(path)
    tensor = torch.from_numpy(np.asarray(payload))
    if tensor.dtype == torch.float64:
        tensor = tensor.to(torch.float32)
    elif tensor.dtype == torch.complex128:
        tensor = tensor.to(torch.complex64)
    tensor = tensor.contiguous()

    axes = _axes_for_payload(np.asarray(payload))
    resolved_capture_device = capture_device or "WiFi Device"
    center_freq = _optional_float(center_freq_hz)
    bandwidth = _optional_float(bandwidth_hz)
    sample_rate = _optional_float(sample_rate_hz)
    metadata = SignalMetadata(
        modality="wifi",
        center_freq=center_freq,
        bandwidth=bandwidth,
        sample_rate=sample_rate,
        reader_id="csi_bench/h5",
        capture_device=resolved_capture_device,
        extra=dict(extra_metadata or {}),
    )
    metadata.extra.setdefault("h5_key", data_key)
    metadata.extra["dimension_names"] = axes
    metadata.extra["data_format"] = (
        f"{str(tensor.dtype).replace('torch.', '')}[{','.join(axes)}]"
    )
    if sample_id is not None:
        metadata.extra["sample_id"] = sample_id
    if label_name is not None:
        metadata.extra["label_name"] = label_name

    for axis_index, axis_name in enumerate(axes[:3]):
        metadata.set_coord(
            axis_name,
            np.arange(int(tensor.shape[axis_index]), dtype=np.float64),
            _COORD_UNITS.get(axis_name, "index"),
        )

    rt = RadioTensor(tensor, AxisSchema(axes), metadata=metadata)
    rt.validate()
    return rt


def inspect_csi_bench(path: Path) -> InspectionResult:
    """Check the required CSI_amps dataset without assuming physical validity.

    Args:
        path: Complete CSI-Bench HDF5 sample file.

    Returns:
        InspectionResult: Missing, invalid, error, or available with a reason.
            All positive ranks are accepted, matching reader axis handling.
    """
    try:
        with path.open("rb"):
            pass
        if path.suffix.lower() not in _FILE_EXTENSIONS:
            return InspectionResult("invalid", "Expected an HDF5 sample file")
        with h5py.File(str(path), "r") as handle:
            value = handle.get("CSI_amps")
            if not isinstance(value, h5py.Dataset):
                return InspectionResult("invalid", "Required CSI_amps dataset is absent")
            if value.ndim == 0 or not value.size or value.dtype.kind not in "iufc":
                return InspectionResult("invalid", "Expected a nonempty numeric CSI_amps array")
            for start in range(0, value.shape[0], 256):
                if not np.isfinite(value[start : start + 256]).all():
                    return InspectionResult("invalid", "CSI_amps contains nonfinite values")
    except FileNotFoundError:
        return InspectionResult("missing", "File does not exist")
    except PermissionError as exc:
        return InspectionResult("error", f"File access failed: {exc}")
    except OSError as exc:
        return InspectionResult(
            "error" if exc.errno is not None else "invalid", f"HDF5 access or format failure: {exc}"
        )
    except (ValueError, TypeError) as exc:
        return InspectionResult("invalid", f"Invalid HDF5 payload: {exc}")
    return InspectionResult("available", "Nonempty finite numeric CSI_amps array")


def _explicit_nullable_fields() -> set[str]:
    payload = _csi_bench_rf_profile_value_contract().get("nullable_fields", [])
    if not isinstance(payload, list):
        raise ValueError(
            "CSI-Bench schema.yaml rf_profile_value_contract.nullable_fields must be a list"
        )
    return {str(item) for item in payload if item not in {None, ""}}


def _schema_owned_optional_float(
    payload: dict[str, object], key: str, *, owner: str
) -> float | None:
    value = payload.get(key)
    if value not in {None, ""}:
        if not _is_float_convertible(value):
            raise TypeError(f"{owner} field '{key}' must be numeric, got {type(value)!r}")
        return float(value)
    if key not in _explicit_nullable_fields():
        raise ValueError(
            f"{owner} must either define '{key}' or list it in "
            "rf_profile_value_contract.nullable_fields"
        )
    return None


def _is_float_convertible(
    value: object,
) -> TypeGuard[str | bytes | bytearray | SupportsFloat | SupportsIndex]:
    return (
        isinstance(value, (str, bytes, bytearray))
        or hasattr(value, "__float__")
        or hasattr(value, "__index__")
    )


def _csi_bench_storage_layout() -> dict[str, object]:
    payload = _csi_bench_schema_fields().get("storage_layout")
    if not isinstance(payload, dict):
        raise ValueError("CSI-Bench schema.yaml must define mapping field 'storage_layout'")
    return dict(payload)


def _csi_bench_signal_modality() -> str:
    return _require_string(
        _csi_bench_signal_profile(),
        "signal_modality",
        owner="CSI-Bench schema.yaml signal_profile",
    )


def _csi_bench_reader_id_prefix() -> str:
    return _require_string(
        _csi_bench_signal_profile(),
        "reader_id_prefix",
        owner="CSI-Bench schema.yaml signal_profile",
    )


CSI_BENCH_WIFI_CENTER_FREQ = _schema_owned_optional_float(
    _csi_bench_rf_profile(),
    "center_freq_hz",
    owner="CSI-Bench schema.yaml rf_profile",
)
CSI_BENCH_WIFI_BANDWIDTH = _optional_float_field(_csi_bench_rf_profile(), "bandwidth_hz")
CSI_BENCH_WIFI_NOMINAL_SAMPLE_RATE = _schema_owned_optional_float(
    _csi_bench_rf_profile(),
    "nominal_sample_rate_hz",
    owner="CSI-Bench schema.yaml rf_profile",
)


def resolve_csi_bench_storage_root(root: Path) -> Path:
    """Resolve the local CSI-Bench dataset root through the registered storage policy."""
    layout = _csi_bench_storage_layout()
    candidates = [root]
    root_candidates = layout.get("root_candidates", [])
    if not isinstance(root_candidates, list):
        raise ValueError("CSI-Bench schema.yaml storage_layout.root_candidates must be a list")
    for relpath in root_candidates:
        candidate = root / str(relpath)
        if candidate not in candidates:
            candidates.append(candidate)
    probe_subdir = _require_string(
        layout,
        "task_probe_subdir",
        owner="CSI-Bench schema.yaml storage_layout",
    )
    for candidate in candidates:
        if candidate.exists() and (candidate / probe_subdir).exists():
            return candidate
    return root


def _resolve_task_root(root: Path, task_name: str) -> Path:
    """Use the published new, Multitask and legacy directory candidates."""
    candidates = (
        root / task_name,
        root / "Multitask" / task_name,
        root / "tasks" / task_name,
        root / task_name.lower(),
        root / "tasks" / task_name.lower(),
    )
    return next((path for path in candidates if (path / "metadata").is_dir()), candidates[0])


def resolve_csi_bench_sample_path(root: Path, task_root: Path, relative_path: str) -> Path:
    """Resolve CSV references in official candidate order, without basename substitution."""
    source = Path(relative_path)
    if source.is_absolute():
        return source
    candidates = (
        task_root / source,
        task_root / "metadata" / source,
        root / source,
        root / "tasks" / task_root.name / source,
        root / "tasks" / source,
    )
    return next((path.resolve() for path in candidates if path.is_file()), candidates[0].resolve())


def _contiguous_label_mapping(raw_mapping: dict[str, int]) -> dict[str, int]:
    ordered_values = sorted(set(raw_mapping.values()))
    value_to_index = {value: index for index, value in enumerate(ordered_values)}
    return {label: value_to_index[value] for label, value in raw_mapping.items()}


def _label_mapping(mapping_path: Path) -> dict[str, int]:
    if not mapping_path.exists():
        return {}
    payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        label_to_idx = payload.get("label_to_idx")
        if isinstance(label_to_idx, dict):
            return _contiguous_label_mapping(
                {str(key): int(value) for key, value in label_to_idx.items()}
            )
        idx_to_label = payload.get("idx_to_label")
        if isinstance(idx_to_label, dict):
            return _contiguous_label_mapping(
                {str(value): int(key) for key, value in idx_to_label.items()}
            )
        return _contiguous_label_mapping({str(key): int(value) for key, value in payload.items()})
    raise TypeError(f"Expected dict payload in {mapping_path}, got {type(payload)!r}")


def _coordinate_mapping(mapping_path: Path) -> dict[str, tuple[float, ...]]:
    if not mapping_path.exists():
        raise FileNotFoundError(
            "CSI-Bench localization requires metadata/label_mapping.json declaring "
            "categories or explicit coordinates. "
            f"Missing: {mapping_path}"
        )
    payload = json.loads(mapping_path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError(f"Expected dict payload in {mapping_path}, got {type(payload)!r}")
    for field in (
        "label_to_coord",
        "label_to_coords",
        "label_to_coordinate",
        "label_to_coordinates",
        "label_to_position",
        "label_to_positions",
        "coordinates",
    ):
        nested_payload = payload.get(field)
        if isinstance(nested_payload, dict):
            payload = nested_payload
            break
    if any(
        field in payload
        for field in ("label_to_idx", "idx_to_label", "binary_to_decimal", "decimal_to_binary")
    ):
        return {}
    if payload and all(type(value) is int for value in payload.values()):
        return {}
    coordinates: dict[str, tuple[float, ...]] = {}
    for label_name, raw_value in payload.items():
        if hasattr(raw_value, "tolist"):
            raw_value = raw_value.tolist()
        if not isinstance(raw_value, (list, tuple)):
            raise TypeError(
                "CSI-Bench localization label_mapping.json must map label names to "
                "coordinate lists. "
                f"Field {label_name!r} resolved to {type(raw_value)!r}."
            )
        coordinate_values: list[float] = []
        for index, coordinate in enumerate(raw_value):
            if isinstance(coordinate, bool):
                raise TypeError(
                    "CSI-Bench localization coordinate values must be numeric scalars. "
                    f"Field {label_name!r}[{index}] resolved to bool."
                )
            if isinstance(coordinate, (int, float, np.integer, np.floating)):
                if not np.isfinite(coordinate):
                    raise ValueError("CSI-Bench localization coordinates must be finite.")
                coordinate_values.append(float(coordinate))
                continue
            raise TypeError(
                "CSI-Bench localization coordinate values must be numeric scalars. "
                f"Field {label_name!r}[{index}] resolved to {type(coordinate)!r}."
            )
        if not coordinate_values:
            raise ValueError(
                "CSI-Bench localization label_mapping.json must map every label to a non-empty "
                f"coordinate list. Field {label_name!r} resolved to []."
            )
        coordinates[str(label_name)] = tuple(coordinate_values)
    return coordinates


def localization_target_layout(dataset_path: str | Path) -> tuple[str, list[int]]:
    """Resolve task semantics from the source vocabulary without decoding CSI."""
    root = resolve_csi_bench_storage_root(Path(dataset_path))
    mapping_path = _resolve_task_root(root, "Localization") / _LABEL_MAPPING_RELPATH
    coordinates = _coordinate_mapping(mapping_path)
    if not coordinates:
        if not _label_mapping(mapping_path):
            raise ValueError("CSI-Bench localization requires a nonempty location vocabulary.")
        return "classification/location", []
    dimensions = {len(value) for value in coordinates.values()}
    if len(dimensions) != 1:
        raise ValueError(
            "CSI-Bench localization coordinates must have one consistent dimensionality."
        )
    return "localization/position", [dimensions.pop()]


def _resolve_declared_label_name(
    value: object,
    *,
    label_mapping: dict[str, int],
    coordinate_mapping: dict[str, tuple[float, ...]],
) -> str:
    candidate = str(value)
    declared = set(label_mapping) | set(coordinate_mapping)
    if candidate in declared:
        return candidate
    if candidate.isdigit():
        numeric_matches = [key for key in declared if key.isdigit() and int(key) == int(candidate)]
        if len(numeric_matches) == 1:
            return numeric_matches[0]
    return candidate


def _normalize_record_path(value: object) -> str:
    candidate = str(value).strip()
    while candidate.startswith("./"):
        candidate = candidate[2:]
    return candidate


def _load_split_id_list(split_path: Path) -> list[str]:
    raw_split_ids = json.loads(split_path.read_text(encoding="utf-8"))
    if not isinstance(raw_split_ids, list):
        raise TypeError(f"CSI-Bench split JSON must contain an ordered list: {split_path}")
    split_ids = [_normalize_record_path(split_id) for split_id in raw_split_ids]
    if len(set(split_ids)) != len(split_ids):
        raise ValueError(
            "CSI-Bench official split contains duplicate sample IDs after path "
            f"normalization: {split_path}."
        )
    return split_ids


def _capture_device_from_metadata(sample: _CSIBenchSample) -> str:
    explicit = sample.metadata.get("device")
    if explicit not in {None, ""}:
        return str(explicit)
    for part in Path(sample.relative_path).parts:
        if part.startswith("device_") and len(part) > len("device_"):
            return part.removeprefix("device_")
    return _require_string(
        _csi_bench_signal_profile(),
        "device_type",
        owner="CSI-Bench schema.yaml signal_profile",
    )


def _canonical_row_identity(value: object) -> str:
    if hasattr(value, "item"):
        value = value.item()
    if value is None or isinstance(value, (bool, np.bool_)) and not bool(value):
        candidate = ""
    else:
        candidate = _normalize_record_path(value)
    if candidate and candidate.lower() != "nan":
        return candidate
    raise ValueError("CSI-Bench metadata rows must define explicit id as record identity.")


class CSIBenchDataset(Dataset[tuple[RadioTensor, Any]]):
    """Index a CSI-Bench task directory across its full metadata CSV population."""

    def __init__(
        self,
        dataset_path: str | Path | None = None,
        *,
        variant: str = "full",
        representation: str = "csi_amp",
        task: str = "fall-detection",
        task_name: str | None = None,
        max_samples: int | None = None,
        canonical_label_mapping: Mapping[str, int] | None = None,
    ) -> None:
        """Resolve one task directory and index all CSV-declared samples without splitting."""
        card = get_dataset_card(DATASET_ID)
        if card is None:
            raise RuntimeError("CSI-Bench card is unavailable")

        self.variant = str(variant).strip()
        self.representation = str(representation).strip()
        self.task = str(task).strip()
        resolve_sources(
            card,
            variant=self.variant,
            modality="wifi",
            representation=self.representation,
        )

        if task_name is None:
            task_binding = get_dataset_binding_payload(
                DATASET_ID,
                binding_kind="task",
                binding_id=self.task,
            )
            resolved_task_name = str(task_binding.get("task_name") or "").strip()
        else:
            resolved_task_name = str(task_name).strip()
        if not resolved_task_name:
            raise ValueError(f"CSI-Bench task '{self.task}' must define a non-empty task_name.")
        self.task_name = resolved_task_name

        root = resolve_csi_bench_storage_root(
            resolve_dataset_root(DATASET_ID, override=dataset_path)
        )
        self.root = root
        self._structured_target_kind: str | None = None
        self.task_root = _resolve_task_root(self.root, self.task_name)
        metadata_path = self.task_root / _METADATA_CSV_RELPATH
        label_mapping_path = self.task_root / _LABEL_MAPPING_RELPATH
        if not metadata_path.exists():
            raise FileNotFoundError(f"CSI-Bench metadata CSV not found: {metadata_path}")

        coordinate_mapping = (
            _coordinate_mapping(label_mapping_path) if self.task_name == "Localization" else {}
        )
        if coordinate_mapping:
            self._structured_target_kind = "coordinates"
            label_mapping: dict[str, int] = {}
        else:
            label_mapping = _label_mapping(label_mapping_path)

        resolved_max_samples = None if max_samples is None else int(max_samples)
        if resolved_max_samples is not None and resolved_max_samples <= 0:
            raise ValueError("CSI-Bench max_samples must be positive when provided")

        samples_by_id: dict[str, _CSIBenchSample] = {}
        with metadata_path.open(newline="", encoding="utf-8") as handle:
            reader = csv.DictReader(handle)
            if not reader.fieldnames:
                raise ValueError(f"CSI-Bench metadata CSV is empty: {metadata_path}")
            for row in reader:
                relative_path = _normalize_record_path(row["file_path"])
                sample_id = _canonical_row_identity(row["id"])
                if sample_id in samples_by_id:
                    raise ValueError(
                        "CSI-Bench metadata CSV contains duplicate canonical sample ID "
                        f"{sample_id!r}: {metadata_path}."
                    )
                label_name = _resolve_declared_label_name(
                    row["label"],
                    label_mapping=label_mapping,
                    coordinate_mapping=coordinate_mapping,
                )
                metadata: dict[str, object] = {
                    str(key): value
                    for key, value in row.items()
                    if key is not None and str(key) not in _FORBIDDEN_ROW_SPLIT_KEYS
                }
                metadata["subject_id"] = _canonical_subject_id(
                    metadata, owner=f"{metadata_path}: row {reader.line_num} ({sample_id})"
                )
                position = coordinate_mapping.get(label_name)
                if self._structured_target_kind == "coordinates" and position is None:
                    raise ValueError(
                        "CSI-Bench localization metadata rows must reference labels declared in "
                        "metadata/label_mapping.json. Missing coordinate mapping for "
                        f"{label_name!r}."
                    )
                samples_by_id[sample_id] = _CSIBenchSample(
                    task_name=self.task_name,
                    sample_id=sample_id,
                    relative_path=relative_path,
                    label_name=label_name,
                    metadata=metadata,
                    position=position,
                )

        # Keep the declared population even when max_samples limits decoding views.
        self._population_sample_ids = frozenset(samples_by_id)
        ordered_ids = list(samples_by_id)
        if resolved_max_samples is not None:
            ordered_ids = ordered_ids[:resolved_max_samples]
        samples = [samples_by_id[sample_id] for sample_id in ordered_ids]
        if not samples:
            raise ValueError(f"CSI-Bench task '{self.task_name}' resolved no samples")

        if self._structured_target_kind != "coordinates":
            if canonical_label_mapping is not None:
                resolved_mapping = {
                    str(name): int(idx) for name, idx in canonical_label_mapping.items()
                }
                unknown_labels = sorted(
                    {
                        sample.label_name
                        for sample in samples
                        if sample.label_name not in resolved_mapping
                    }
                )
                if unknown_labels:
                    raise ValueError(
                        f"CSI-Bench task '{self.task}' encountered unrecognized class label(s) "
                        f"{unknown_labels!r}; expected subset of {sorted(resolved_mapping)!r}."
                    )
                label_mapping = resolved_mapping
            elif not label_mapping:
                unique_labels = sorted({sample.label_name for sample in samples})
                label_mapping = {label: index for index, label in enumerate(unique_labels)}

        self.samples = samples
        self._label_mapping = label_mapping
        self._target_schema: dict[str, object] = {}
        if self._structured_target_kind == "coordinates":
            coordinate_dims = sorted(
                {len(sample.position) for sample in samples if sample.position is not None}
            )
            if not coordinate_dims:
                raise ValueError(
                    "CSI-Bench localization resolved no coordinate targets after parsing "
                    "metadata/label_mapping.json."
                )
            if len(coordinate_dims) != 1:
                raise ValueError(
                    "CSI-Bench localization requires a consistent coordinate dimensionality. "
                    f"Observed dimensions: {coordinate_dims}."
                )
            self._target_schema = {"label": [coordinate_dims[0]]}

        users = sorted(
            {_canonical_subject_id(sample.metadata, owner=sample.sample_id) for sample in samples}
        )
        self.dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            name=f"CSI-Bench {self.task_name}",
            modalities=("wifi",),
            sample_count=len(samples),
            users=users,
            gestures=sorted(label_mapping.keys()),
            device_type=_require_string(
                _csi_bench_signal_profile(),
                "device_type",
                owner="CSI-Bench schema.yaml signal_profile",
            ),
            center_freq=CSI_BENCH_WIFI_CENTER_FREQ,
            bandwidth=CSI_BENCH_WIFI_BANDWIDTH,
            nominal_sample_rate=CSI_BENCH_WIFI_NOMINAL_SAMPLE_RATE,
            extra={
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
                "task_name": self.task_name,
                "task_root": str(self.task_root),
                "target_kind": self._structured_target_kind,
                "target_schema": dict(self._target_schema),
            },
        )

    def __len__(self) -> int:
        """Return the number of samples exposed by this dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[RadioTensor, Any]:
        """Decode CSI and return an integer class target or a coordinate-target mapping."""
        sample = self.samples[idx]
        sample_path = resolve_csi_bench_sample_path(self.root, self.task_root, sample.relative_path)
        tensor = read_csi_bench_h5(
            sample_path,
            capture_device=_capture_device_from_metadata(sample),
            center_freq_hz=CSI_BENCH_WIFI_CENTER_FREQ,
            bandwidth_hz=CSI_BENCH_WIFI_BANDWIDTH,
            sample_rate_hz=CSI_BENCH_WIFI_NOMINAL_SAMPLE_RATE,
            sample_id=sample.sample_id,
            label_name=sample.label_name,
            extra_metadata={
                "dataset": DATASET_ID,
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
                "task_name": self.task_name,
                **({"position": list(sample.position)} if sample.position is not None else {}),
                **sample.metadata,
            },
        )
        target: Any
        if self._structured_target_kind == "coordinates":
            if sample.position is None:
                raise ValueError(
                    "CSI-Bench localization sample is missing structured coordinates after "
                    "metadata parsing."
                )
            target = {"label": torch.tensor(sample.position, dtype=torch.float32)}
        else:
            target = self._label_mapping[sample.label_name]
        expected_modality = _csi_bench_signal_modality()
        if tensor.metadata.modality != expected_modality:
            raise ValueError(
                "CSI-Bench reader modality does not match dataset signal profile: "
                f"{tensor.metadata.modality!r} != {expected_modality!r}"
            )
        return tensor, target

    def get_labels(self) -> list[int]:
        """Return integer classification targets in dataset order."""
        if self._structured_target_kind == "coordinates":
            raise AttributeError(
                "CSI-Bench localization targets are structured coordinates; scalar labels "
                "are unavailable."
            )
        return [self._label_mapping[sample.label_name] for sample in self.samples]

    def get_label_mapping(self) -> dict[str, int]:
        """Return a copy of the mapping from class names to integer targets."""
        if self._structured_target_kind == "coordinates":
            raise AttributeError(
                "CSI-Bench localization targets are structured coordinates; label mappings "
                "are unavailable."
            )
        return dict(self._label_mapping)

    def get_target_schema(self) -> dict[str, object]:
        """Return the dataset-local target layout as a dictionary."""
        return dict(self._target_schema)

    def modality_audit_content_scopes(self) -> dict[str, str]:
        """Declare that each Wi-Fi file contains the complete sample payload."""
        return {"wifi": "sample_payload_bytes"}

    def modality_audit_paths(self, index: int) -> dict[str, Path]:
        """Return the selected sample's complete-file path without decoding it."""
        root = getattr(self, "root", self.task_root)
        return {
            "wifi": resolve_csi_bench_sample_path(
                root, self.task_root, self.samples[index].relative_path
            )
        }

    def modality_audit_inspectors(self) -> dict[str, InspectorSpec]:
        """Return the versioned CSI_amps finite numeric-array inspection contract."""
        return {
            "wifi": InspectorSpec(
                inspect_csi_bench, "octosense.csi_bench.CSI_amps.finite_numeric", "1"
            )
        }

    def get_sample_id(self, idx: int) -> str:
        """Return the stable sample identifier at dataset position ``idx``."""
        return self.samples[idx].sample_id

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return metadata records in dataset order without decoding signal payloads."""
        rows: list[dict[str, object]] = []
        for sample in self.samples:
            row = {
                str(key): value
                for key, value in sample.metadata.items()
                if str(key) not in _EXCLUDED_METADATA_ROW_KEYS
            }
            row["subject_id"] = _canonical_subject_id(row, owner=sample.sample_id)
            row["sample_id"] = sample.sample_id
            row["label_name"] = sample.label_name
            if self._structured_target_kind == "coordinates":
                if sample.position is None:
                    raise ValueError(
                        "CSI-Bench localization metadata row is missing structured coordinates "
                        "after metadata parsing."
                    )
                row["label"] = list(sample.position)
            else:
                row["label"] = self._label_mapping[sample.label_name]
            rows.append(row)
        return rows

    def sample_describe_tree(self) -> DescribeNode:
        """Describe the sample representation from metadata without decoding a sample."""
        return deferred_sample_describe_node(
            schema_source="csi_bench/schema.yaml",
            fields={
                "dataset": DATASET_ID,
                "variant": self.variant,
                "representation": self.representation,
                "modality": "wifi",
                "reader_id": _csi_bench_reader_id_prefix(),
            },
        )


__all__ = [
    "CSI_BENCH_WIFI_BANDWIDTH",
    "CSI_BENCH_WIFI_CENTER_FREQ",
    "CSI_BENCH_WIFI_NOMINAL_SAMPLE_RATE",
    "CSIBenchDataset",
    "DATASET_ID",
    "csi_bench_dataset_card",
    "inspect_csi_bench",
    "load_csi_bench_h5_payload",
    "localization_target_layout",
    "read_csi_bench_h5",
    "resolve_csi_bench_sample_path",
    "resolve_csi_bench_storage_root",
    "validate_csi_bench_h5",
]
