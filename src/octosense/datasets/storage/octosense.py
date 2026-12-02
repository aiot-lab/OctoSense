"""Strict Metadata v0.1 dataset-view profile, backed exclusively by Zarr v3."""

from __future__ import annotations

import copy
import json
import math
import os
import shutil
import tempfile
import threading
import weakref
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Any, cast

import numpy as np
import torch
from torch.utils.data import Dataset

from octosense.core.errors import MetadataError
from octosense.datasets.storage._value_codec import decode, encode
from octosense.datasets.views.dataset_view import DatasetView
from octosense.io.semantics.metadata import SamplingState, SamplingStep
from octosense.io.semantics.sampling import (
    is_temporal_axis,
    uniform_coordinate_sample_rate,
    validate_sample_rate,
    validate_sampling,
)
from octosense.io.tensor import RadioTensor, SafetyMode

FORMAT = "OctoSense Metadata"
VERSION = "0.1.0-dev.1"
PROFILE = "dataset-view"
_TABLES = ("streams", "arrays", "sample_data", "representations", "annotations", "splits")
_ARRAY_CACHE_SIZE = 256
_DEFAULT_CHUNK_BYTES = 8 * 1024 * 1024
_PACKAGE_CACHE_SIZE = 8
_PACKAGE_CACHE: OrderedDict[tuple[Any, ...], tuple[DatasetView, dict[Path, tuple[int, ...]]]] = (
    OrderedDict()
)
_PACKAGE_CACHE_PID = os.getpid()
_PACKAGE_CACHE_LOCK = threading.RLock()
_PACKAGE_CACHE_GENERATION = 0
_SOURCES: weakref.WeakSet[OctosenseSource] = weakref.WeakSet()


def _fingerprint(path: Path) -> tuple[int, ...]:
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _package_lock() -> Any:
    global _PACKAGE_CACHE_PID, _PACKAGE_CACHE_LOCK, _PACKAGE_CACHE_GENERATION
    if _PACKAGE_CACHE_PID != os.getpid():
        # A fork may inherit a lock held by a vanished thread. Replace it first.
        _PACKAGE_CACHE_LOCK = threading.RLock()
        _PACKAGE_CACHE.clear()
        _PACKAGE_CACHE_GENERATION += 1
        _PACKAGE_CACHE_PID = os.getpid()
    return _PACKAGE_CACHE_LOCK


def clear_cache() -> None:
    """Release parsed package metadata and open array handles, never sample payloads."""
    global _PACKAGE_CACHE_GENERATION
    with _package_lock():
        _PACKAGE_CACHE.clear()
        _PACKAGE_CACHE_GENERATION += 1
        sources = tuple(_SOURCES)
    for source in sources:
        source._ensure_array_cache_process()
        with source._array_cache_lock:
            source._array_cache.clear()
            source._array_cache_generation += 1


def _dependencies() -> tuple[Any, Any, Any]:
    import pyarrow as pa  # type: ignore[import-untyped]
    import pyarrow.parquet as pq  # type: ignore[import-untyped]
    import zarr

    return pa, pq, zarr


def _samples_schema(pa: Any) -> Any:
    return pa.schema(
        [
            pa.field("sample_id", pa.string(), nullable=False),
            pa.field(
                "sample_definition_ref",
                pa.struct(
                    [pa.field(k, pa.string(), nullable=False) for k in ("kind", "id", "revision")]
                ),
                nullable=False,
            ),
            pa.field("subject_ids", pa.list_(pa.string())),
            pa.field("modality", pa.string()),
            pa.field("label_int", pa.int64()),
            pa.field("label_text", pa.string()),
            pa.field("split", pa.string()),
            pa.field("metadata", pa.string(), nullable=False),
        ]
    )


def _json_dump(value: Any, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2) + "\n")


def _json_loads(text: str, owner: str) -> Any:
    def pairs(items: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in items:
            if key in result:
                raise ValueError(f"Duplicate JSON key {key!r} in {owner}")
            result[key] = value
        return result

    def invalid(value: str) -> None:
        raise ValueError(f"Nonstandard JSON number {value!r} in {owner}")

    return json.loads(text, object_pairs_hook=pairs, parse_constant=invalid)


def _json_load(path: Path) -> Any:
    return _json_loads(path.read_text(), str(path))


def _exact_keys(value: Any, keys: set[str], owner: str) -> None:
    if not isinstance(value, dict) or set(value) != keys:
        raise ValueError(f"{owner}: expected exactly fields {sorted(keys)}")


def _text(value: Any, owner: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{owner} must be a nonempty string")
    return value


def _relative(root: Path, uri: str) -> Path:
    _text(uri, "uri")
    path = Path(uri)
    if path.is_absolute() or ".." in path.parts:
        raise ValueError(f"Storage uri must be relative and contained: {uri!r}")
    resolved = (root / path).resolve()
    if not resolved.is_relative_to(root.resolve()):
        raise ValueError(f"Storage uri escapes package: {uri!r}")
    return resolved


def _array_ref(array_id: str) -> dict[str, Any]:
    return {"kind": "array", "id": array_id, "revision": "1"}


def _ref(kind: str, identity: str) -> dict[str, Any]:
    return {"kind": kind, "id": identity, "revision": "1"}


def _objects(dataset_id: str, data_version: str) -> dict[str, Any]:
    return {
        "dataset-view": {
            "kind": "sample_definition",
            "id": "dataset-view",
            "revision": "1",
            "meaning": "one exported adapter-output DatasetView sample",
        },
        "array.numeric": {
            "kind": "profile",
            "id": "array.numeric",
            "revision": "1",
            "meaning": "numeric adapter output; physical quantity is not inferred",
        },
        "local-zarr": {
            "kind": "storage_binding",
            "id": "local-zarr",
            "revision": "1",
            "uri": "data.zarr",
        },
        "export": {
            "kind": "provenance",
            "id": "export",
            "revision": "1",
            "operation": "materialize_dataset_view",
            "input_dataset_id": dataset_id,
            "input_data_version": data_version,
            "source_provenance_status": "unknown",
            "meaning": (
                "adapter output may already be processed; export preserves these values only"
            ),
            "autograd": "detached",
            "device": "not persisted",
        },
    }


def _label_columns(row: dict[str, Any]) -> tuple[int | None, str | None]:
    label = row.get("label")
    if label is None:
        return None, None
    if type(label) is int:
        if not -(2**63) <= label < 2**63:
            raise ValueError("label integer must fit signed int64")
        return label, None
    if type(label) is str:
        return None, label
    if (
        isinstance(label, (list, tuple))
        and label
        and all(type(value) in (int, float) and math.isfinite(value) for value in label)
    ):
        # Coordinate targets remain lossless in the typed metadata and annotations.
        # Scalar lookup columns are intentionally empty for a vector target.
        return None, None
    raise TypeError("label must be null, an int64 integer, a string, or a finite coordinate vector")


def _subject_ids(row: dict[str, Any]) -> list[str] | None:
    """Preserve canonical plural identity; project singular only when plural is absent."""
    singular = row.get("subject_id")
    if singular is not None:
        if type(singular) is str:
            if not singular.strip():
                raise ValueError("subject_id must be a nonempty string or an integer")
        elif type(singular) is not int:
            raise TypeError("subject_id must be null, a nonempty string, or a Python integer")
    projected = None if singular is None else [str(singular)]
    if "subject_ids" not in row:
        return projected
    plural = row["subject_ids"]
    if plural is not None:
        if (
            not isinstance(plural, list)
            or any(not isinstance(subject, str) or not subject.strip() for subject in plural)
            or len(set(plural)) != len(plural)
        ):
            raise ValueError("subject_ids must be null or a list of unique nonempty strings")
    if "subject_id" in row and plural != projected:
        raise ValueError("Conflicting subject_id and subject_ids")
    return None if plural is None else list(plural)


def _partition_assignments(row: dict[str, Any]) -> dict[str, str]:
    assignments: dict[str, str] = {}
    partitions = row.get("partitions", {})
    if not isinstance(partitions, dict):
        raise TypeError("partitions must be a mapping")
    pairs = list(partitions.items())
    pairs.extend(("split", row[k]) for k in ("split", "assigned_split") if row.get(k) is not None)
    pairs.extend((k[6:], v) for k, v in row.items() if k.startswith("split/") and v is not None)
    for name, partition in pairs:
        name = _text(name, "partition scheme")
        partition = _text(partition, "partition")
        if name in assignments and assignments[name] != partition:
            raise ValueError("Conflicting partition assignments in sample metadata")
        assignments[name] = partition
    return assignments


def _validate_manifest_partitions(rows: list[dict[str, Any]], manifest_rows: list[Any]) -> None:
    from octosense.datasets.core.schema import DatasetRecord

    if manifest_rows and len(rows) != len(manifest_rows):
        raise ValueError("Manifest/sample count mismatch")
    for row in rows:
        _partition_assignments(row)
    for row, manifest in zip(rows, manifest_rows, strict=False):
        if isinstance(manifest, DatasetRecord):
            manifest = manifest.to_manifest_row()
        if (
            not isinstance(manifest, dict)
            or manifest.get("sample_id") != row["sample_id"]
            or _partition_assignments(row) != _partition_assignments(manifest)
        ):
            raise ValueError("Manifest partitions disagree with sample metadata")


def _validate_modalities(declared: Any, rows: list[dict[str, Any]], observed: list[Any]) -> None:
    if declared is not None and (
        not isinstance(declared, tuple)
        or any(not isinstance(m, str) or not m for m in declared)
        or len(set(declared)) != len(declared)
    ):
        raise ValueError("Stored modalities must be null or a tuple of unique names")
    for row, modality in zip(rows, observed, strict=True):
        if modality is not None:
            _text(modality, "signal modality")
            if declared is not None and modality not in declared:
                raise ValueError("Signal modality conflicts with declared view modalities")
        if row.get("modality") is not None and row["modality"] != modality:
            raise ValueError("Sample modality conflicts with signal modality")


def _split_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Index all declared assignments without replacing them with a view label."""
    result = []
    for row in rows:
        partitions = row.get("partitions", {})
        if not isinstance(partitions, dict):
            raise TypeError("partitions must be a mapping")
        assignments = {f"partition:{k}": v for k, v in partitions.items()}
        assignments.update(
            {k: row[k] for k in ("split", "assigned_split") if row.get(k) is not None}
        )
        for field, member in assignments.items():
            result.append(
                {
                    "scheme_id": _text(field, "split scheme"),
                    "scheme_version": "1",
                    "sample_id": row["sample_id"],
                    "partition": _text(member, "split partition"),
                }
            )
    return result


def _value_array_refs(value: Any) -> list[dict[str, Any]]:
    """Inspect typed-value references without opening numeric representations."""
    if value is None or type(value) in (str, bool, int, float):
        decode(value)
        return []
    if not isinstance(value, dict) or not isinstance(value.get("type"), str):
        raise ValueError("Malformed typed value")
    kind = value["type"]
    if kind in {"tensor", "ndarray", "numpy_scalar"}:
        _exact_keys(value, {"type", "array"}, "array value")
        return [value["array"]]
    if kind in {"tuple", "list", "dict"}:
        _exact_keys(value, {"type", "items"}, "collection value")
        if not isinstance(value["items"], list):
            raise ValueError("Typed collection items must be a list")
        children = value["items"]
        if kind == "dict":
            if any(not isinstance(pair, list) or len(pair) != 2 for pair in children):
                raise ValueError("Typed mapping requires key/value pairs")
            children = [child for pair in children for child in pair]
        return [ref for child in children for ref in _value_array_refs(child)]
    if kind == "dataclass":
        from octosense.datasets.storage._value_codec import _CLASSES, compatible_dataclass_fields

        _exact_keys(value, {"type", "class", "fields"}, "dataclass value")
        if not isinstance(value["class"], str) or value["class"] not in _CLASSES:
            raise ValueError("Unknown dataclass")
        if not compatible_dataclass_fields(value["class"], value["fields"]):
            raise ValueError("Incompatible dataclass fields")
        return [ref for child in value["fields"].values() for ref in _value_array_refs(child)]
    decode(value)
    return []


def _sampling_validation_value(value: Any) -> Any:
    """Project structural sampling fields without decoding arbitrary step parameters.

    Parameters may contain Zarr-backed arrays. Their typed values and ownership
    are checked by _value_array_refs, while physical validation uses rates and
    origins. This projection never replaces the payload used for materialization.
    """
    if isinstance(value, list):
        return [_sampling_validation_value(item) for item in value]
    if not isinstance(value, dict):
        return value
    if value.get("type") == "dataclass" and value.get("class") in {"SamplingState", "SamplingStep"}:
        return _sampling_validation_value({"type": "dict", "items": list(value["fields"].items())})
    if value.get("type") == "dict":
        items = []
        for key, item in value["items"]:
            if key == "parameters":
                if not isinstance(item, dict) or item.get("type") != "dict":
                    raise ValueError("Sampling provenance parameters must be a mapping")
                items.append([key, {"type": "dict", "items": []}])
            else:
                items.append([_sampling_validation_value(key), _sampling_validation_value(item)])
        return {**value, "items": items}
    return {key: _sampling_validation_value(item) for key, item in value.items()}


_DEFERRED_SAMPLING_SCALAR = object()
_SAMPLING_STATE_FIELDS = frozenset(f.name for f in dataclass_fields(SamplingState))
_SAMPLING_STEP_FIELDS = frozenset(f.name for f in dataclass_fields(SamplingStep))


def _validate_stored_sampling_rate(rate: Any) -> None:
    if rate is _DEFERRED_SAMPLING_SCALAR:
        return
    if rate is not None and (not np.isfinite(rate) or rate <= 0):
        raise ValueError("Sampling rate must be finite and positive")


def _validate_stored_sampling_payload(payload: Any) -> None:
    """Validate previewed sampling state dicts before opening numeric Zarr values."""
    if not isinstance(payload, dict) or set(payload) != _SAMPLING_STATE_FIELDS:
        raise ValueError("Sampling state has incompatible fields")
    if payload["domain"] not in {"time", "fourier"}:
        raise ValueError(f"Invalid sampling domain: {payload['domain']!r}")
    if not isinstance(payload["reason"], str):
        raise TypeError("Sampling reason must be a string")
    rate, origin = payload["rate_hz"], payload["origin_s"]
    _validate_stored_sampling_rate(rate)
    _validate_stored_sampling_rate(payload["acquisition_rate_hz"])
    if rate is None and not payload["reason"]:
        raise ValueError("Unknown sampling requires an explicit reason")
    if origin is not _DEFERRED_SAMPLING_SCALAR and origin is not None and not np.isfinite(origin):
        raise ValueError("Sampling origin must be finite")
    steps = payload["provenance"]
    if not isinstance(steps, tuple | list) or any(
        not isinstance(step, dict) or set(step) != _SAMPLING_STEP_FIELDS for step in steps
    ):
        raise ValueError("Sampling provenance has incompatible fields")
    previous: Any = _DEFERRED_SAMPLING_SCALAR
    for step in steps:
        if not isinstance(step["operation"], str) or not step["operation"]:
            raise ValueError("Sampling operation must be nonempty")
        if not isinstance(step["parameters"], dict):
            raise TypeError("Sampling provenance parameters must be a mapping")
        incoming, outgoing = step["input_rate_hz"], step["output_rate_hz"]
        _validate_stored_sampling_rate(incoming)
        _validate_stored_sampling_rate(outgoing)
        if previous is not _DEFERRED_SAMPLING_SCALAR and incoming is not _DEFERRED_SAMPLING_SCALAR:
            if previous != incoming:
                raise ValueError("Sampling provenance rate chain is discontinuous")
        previous = outgoing
    if (
        steps
        and previous is not _DEFERRED_SAMPLING_SCALAR
        and rate is not _DEFERRED_SAMPLING_SCALAR
        and previous != rate
    ):
        raise ValueError("Sampling provenance output rate disagrees with the current state")


def _validate_stored_retired_sampling_payload(payload: Any) -> None:
    _validate_stored_sampling_payload(payload)
    steps, rate = payload["provenance"], payload["rate_hz"]
    if (
        rate is not None
        and rate is not _DEFERRED_SAMPLING_SCALAR
        or not steps
        or steps[-1]["operation"] != "invalidate"
    ):
        raise ValueError("retired_sampling requires an explicit invalidation record")


def _import_legacy_sampling(sample: RadioTensor) -> None:
    """Record this legacy-package import's evidence without reconstructing lost history."""
    raw = sample.metadata.sample_rate
    acquisition = validate_sample_rate(raw) if raw is not None else None
    for axis in sample.axis_schema.axes:
        temporal = is_temporal_axis(sample, axis)
        if not temporal and axis != "freq":
            continue
        coord = sample.metadata.get_coord(axis)
        rate, origin = None, None
        reason = "Legacy package has no sampling provenance or proven time interval"
        if temporal and coord is not None and coord.dims == (axis,) and coord.unit == "s":
            try:
                rate = uniform_coordinate_sample_rate(coord)
                origin = float(np.asarray(coord.values)[0])
                reason = ""
            except MetadataError as exc:
                reason = f"Legacy package has no proven time interval: {exc}"
        sample.metadata.sampling[axis] = SamplingState(
            rate,
            origin,
            domain="time" if temporal else "fourier",
            provenance=(
                SamplingStep(
                    "legacy_import",
                    None,
                    rate,
                    {
                        "axis": axis,
                        "evidence": "uniform_seconds_coordinate" if rate else "unavailable",
                    },
                ),
            ),
            reason=reason,
            acquisition_rate_hz=acquisition,
        )


def _validate_stored_sampling(metadata_value: dict[str, Any], axes: tuple[str, ...]) -> None:
    """Reject invalid available evidence before opening any numeric Zarr values."""

    def preview(value: Any) -> Any:
        return decode(
            _sampling_validation_value(value),
            lambda ref: np.asarray(_DEFERRED_SAMPLING_SCALAR, dtype=object),
        )

    fields = metadata_value["fields"]
    encoded = fields.get("sampling", {"type": "dict", "items": []})
    if not isinstance(encoded, dict) or encoded.get("type") != "dict":
        raise ValueError("Stored sampling must be an axis mapping")
    states, seen = [], set()
    for key, value in encoded["items"]:
        axis = decode(key)
        if not isinstance(axis, str) or axis not in axes or axis in seen:
            raise ValueError("Stored sampling requires unique current axis names")
        seen.add(axis)
        if (
            not isinstance(value, dict)
            or value.get("type") != "dataclass"
            or value.get("class") != "SamplingState"
        ):
            raise ValueError("Stored sampling requires SamplingState records")
        provenance = value["fields"]["provenance"]
        if (
            not isinstance(provenance, dict)
            or provenance.get("type") != "tuple"
            or any(
                not isinstance(step, dict)
                or step.get("type") != "dataclass"
                or step.get("class") != "SamplingStep"
                for step in provenance["items"]
            )
        ):
            raise ValueError("Sampling provenance must be a tuple of SamplingStep records")
        state = preview(value)
        _validate_stored_sampling_payload(state)
        states.append(state)
    extra = fields["extra"]
    if not isinstance(extra, dict) or extra.get("type") != "dict":
        raise ValueError("Stored signal extra metadata must be a mapping")
    retired = [value for key, value in extra["items"] if key == "retired_sampling"]
    if len(retired) > 1:
        raise ValueError("Duplicate retired_sampling metadata")
    if retired:
        history = preview(retired[0])
        if not isinstance(history, list) or any(
            not isinstance(record, dict)
            or set(record) != {"axis", "sampling"}
            or not isinstance(record["axis"], str)
            or not record["axis"]
            for record in history
        ):
            raise ValueError("retired_sampling must contain named sampling records")
        for record in history:
            _validate_stored_retired_sampling_payload(record["sampling"])
            states.append(record["sampling"])
    acquisition = preview(fields["sample_rate"])
    if states and acquisition is not _DEFERRED_SAMPLING_SCALAR:
        if acquisition is not None:
            acquisition = validate_sample_rate(acquisition)
        if any(
            state["acquisition_rate_hz"] is not _DEFERRED_SAMPLING_SCALAR
            and state["acquisition_rate_hz"] != acquisition
            for state in states
        ):
            raise ValueError("Sampling acquisition rate conflicts with its provenance snapshot")


def _chunk_shape(
    shape: tuple[int, ...], itemsize: int, chunk_length: int | None
) -> tuple[int, ...]:
    """Prefer complete samples; bound default chunks by uncompressed numeric bytes."""
    chunks = [max(1, size) for size in shape]
    if chunk_length is not None:
        if chunks:
            chunks[0] = min(chunks[0], chunk_length)
        return tuple(chunks)
    elements = math.prod(chunks)
    budget = _DEFAULT_CHUNK_BYTES // itemsize
    for axis, length in enumerate(chunks):
        if elements <= budget:
            break
        other_elements = elements // length
        chunks[axis] = max(1, budget // other_elements)
        elements = other_elements * chunks[axis]
    return tuple(chunks)


class _Writer:
    def __init__(self, root: Path, chunk_length: int | None) -> None:
        self.root = root
        self.chunk_length = chunk_length
        self.tables: dict[str, list[Any]] = {name: [] for name in _TABLES}
        self.stream_id: str | None = None
        self.coordinate_dims: dict[str, tuple[str, ...]] = {}
        self.coordinate_units: dict[str, str | None] = {}
        self.parent_ref: dict[str, Any] | None = None
        _, _, zarr = _dependencies()
        self.group = zarr.open_group(
            root / "data.zarr", mode="w", zarr_format=3, use_consolidated=False
        )

    def put_array(
        self, value: np.ndarray[Any, Any], name: str, dims: tuple[str, ...] | None = None
    ) -> dict[str, Any]:
        value = np.asarray(value)
        if value.dtype.kind not in "biufc":
            raise TypeError(f"{name}: unsupported Zarr numeric dtype {value.dtype}")
        if dims is None:
            dims = self.coordinate_dims.get(name)
        if dims is None:
            dims = tuple(f"axis_{i}" for i in range(value.ndim))
        if len(dims) != value.ndim or len(set(dims)) != len(dims):
            raise ValueError(f"{name}: invalid array dims {dims}")
        array_id = f"array-{len(self.tables['arrays']):08d}"
        chunks = _chunk_shape(value.shape, value.dtype.itemsize, self.chunk_length)
        self.group.create_array(
            array_id,
            data=value,
            chunks=chunks,
            dimension_names=dims if dims else None,
            attributes={"dims": list(dims), "logical_revision": "1"},
            config={"write_empty_chunks": True, "read_missing_chunks": False},
        )
        role = (
            "coordinate"
            if name in self.coordinate_dims
            else (
                "annotation"
                if name == "target" or name.startswith("target/")
                else ("signal" if name == "signal" else "parameter")
            )
        )
        self.tables["arrays"].append(
            {
                "array_id": array_id,
                "logical_revision": "1",
                "name": name,
                "stream_ref": None
                if role == "annotation"
                else _ref("stream", _text(self.stream_id, "stream_id")),
                "role": role,
                "parent_array_ref": self.parent_ref if role == "coordinate" else None,
                "dependency_dims": list(dims) if role == "coordinate" else [],
                "shape": list(value.shape),
                "dims": list(dims),
                "dtype": value.dtype.str,
                "quantity_kind": "unknown",
                "value_unit": self.coordinate_units[name] if role == "coordinate" else None,
                "processing_level": "task_derived",
                "provenance_ref": _ref("provenance", "export"),
                "profile_ref": _ref("profile", "array.numeric"),
            }
        )
        self.tables["representations"].append(
            {
                "representation_id": f"zarr-{array_id}",
                "array_ref": _array_ref(array_id),
                "backend": "zarr",
                "equivalence_mode": "lossless",
                "completeness": "complete",
                "store_binding_ref": _ref("storage_binding", "local-zarr"),
                "array_path": array_id,
                "zarr_format": 3,
                "access_provenance_ref": _ref("provenance", "export"),
            }
        )
        return _array_ref(array_id)

    def sample(self, sample_id: str, signal: RadioTensor, target: Any) -> None:
        if not isinstance(signal, RadioTensor):
            raise TypeError(f"{sample_id}: export requires a RadioTensor signal")
        signal.validate()
        validate_sampling(signal)
        self.stream_id = f"stream-{len(self.tables['streams']):08d}"
        self.tables["streams"].append(
            {
                "stream_id": self.stream_id,
                "modality": signal.metadata.modality,
                "identity_basis": "dataset_sample",
                "source_sample_id": sample_id,
                "sensor_id": None,
                "clock_ref": None,
                "calibration_ref": None,
            }
        )
        for name, coord in signal.metadata.coords.items():
            self.coordinate_dims[f"signal/metadata/coords/{name}/values"] = coord.validated_dims()
            self.coordinate_units[f"signal/metadata/coords/{name}/values"] = coord.unit
        tensor = signal.as_tensor()
        array_ref = self.put_array(
            tensor.detach().resolve_conj().resolve_neg().cpu().numpy(),
            "signal",
            signal.axis_schema.axes,
        )
        self.parent_ref = array_ref
        self.tables["sample_data"].append(
            {
                "sample_data_id": f"data-{len(self.tables['sample_data']):08d}",
                "sample_id": sample_id,
                "array_ref": array_ref,
                "variable_name": "signal",
                "selection": [],
                "axis_schema": encode(signal.axis_schema),
                "metadata": encode(signal.metadata, self.put_array, location="signal/metadata"),
            }
        )
        self.tables["annotations"].append(
            {
                "annotation_id": f"target-{len(self.tables['annotations']):08d}",
                "sample_id": sample_id,
                "revision": "1",
                "association_status": "resolved",
                "target_ref": _ref("sample", sample_id),
                "selection": [],
                "source_recording_id": None,
                "label_space_ref": None,
                "provenance_ref": _ref("provenance", "export"),
                "value": encode(target, self.put_array, location="target"),
            }
        )
        self.coordinate_dims.clear()
        self.coordinate_units.clear()
        self.parent_ref = None


def save_view(
    view: DatasetView,
    path: str | Path,
    *,
    data_version: str | None = None,
    metadata_revision: str = "1",
    chunk_length: int | None = None,
) -> Path:
    """Save a complete, portable view. Existing destinations are never updated."""
    if not isinstance(view, DatasetView):
        raise TypeError("save requires a DatasetView")
    dataset_id = _text(view.dataset_id, "dataset_id")
    _text(metadata_revision, "metadata_revision")
    if chunk_length is not None and (type(chunk_length) is not int or chunk_length <= 0):
        raise ValueError("chunk_length must be None or a positive integer")
    rows = view.metadata_rows(naming="source")
    if len(rows) != len(view):
        raise ValueError("Export requires aligned metadata rows for every sample")
    if data_version is None:
        source_rev = getattr(view.dataset_metadata, "source_revision", None)
        if isinstance(source_rev, str) and source_rev.strip():
            data_version = source_rev.strip()
        else:
            from octosense.datasets.fingerprint import dataset_digest

            data_version = f"sha256:{dataset_digest(rows)[:16]}"
    else:
        _text(data_version, "data_version")
    ids = [_text(row.get("sample_id"), "sample_id") for row in rows]
    for row in rows:
        _subject_ids(row)
        _label_columns(row)
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate sample_id in export view; select a unique sample population")
    # Check metadata serialization before decoding any signal.
    encoded_rows = [json.dumps(encode(row), ensure_ascii=False, allow_nan=False) for row in rows]
    label_mapping = view._label_mapping
    if label_mapping is None and view.target_kind not in {
        "coordinates",
        "structured_pose",
        "respiration_signal",
    }:
        getter = getattr(view.dataset, "get_label_mapping", None)
        if callable(getter):
            label_mapping = view.get_label_mapping()
    target_schema = view._target_schema
    if target_schema is None and callable(getattr(view.dataset, "get_target_schema", None)):
        target_schema = view.get_target_schema()
    _validate_manifest_partitions(rows, view.manifest_rows())
    contract_payload: dict[str, Any] = {
        "variant": view.variant,
        "split": view.split_name,
        "task_id": view.task_id,
        "task_kind": view.task_kind,
        "target_kind": view.target_kind,
        "label_mapping": label_mapping,
        "target_schema": target_schema,
        "target_field_bridge": view.get_execution_target_bridge(),
        "leakage_keys": view._leakage_keys,
        "dataset_metadata": view.dataset_metadata,
        "load_request": None
        if view.load_request is None
        else view.load_request.to_dict(include_source_root=True),
        "modalities": view.modalities,
        "manifest_rows": view.manifest_rows(),
    }
    contract = encode(contract_payload)
    destination = Path(path).absolute()
    if destination.exists():
        raise FileExistsError(f"Export destination already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=f".{destination.name}-", dir=destination.parent))
    try:
        writer = _Writer(temporary, chunk_length)
        samples = []
        for index, (sample_id, row, encoded) in enumerate(
            zip(ids, rows, encoded_rows, strict=True)
        ):
            signal, target = view[index]
            _validate_modalities(view.modalities, [row], [signal.metadata.modality])
            writer.sample(sample_id, signal, target)
            split = row.get("split")
            if split is not None and not isinstance(split, str):
                raise TypeError(f"{sample_id}: split must be a string or None")
            samples.append(
                {
                    "sample_id": sample_id,
                    "sample_definition_ref": _ref("sample_definition", PROFILE),
                    "subject_ids": _subject_ids(row),
                    "label_int": _label_columns(row)[0],
                    "label_text": _label_columns(row)[1],
                    "modality": signal.metadata.modality,
                    "split": split,
                    "metadata": encoded,
                }
            )
        writer.tables["splits"] = _split_rows(rows)
        pa, pq, _ = _dependencies()
        (temporary / "meta").mkdir()
        pq.write_table(
            pa.Table.from_pylist(samples, schema=_samples_schema(pa)),
            temporary / "meta/samples.parquet",
        )
        tables = {
            "samples": {
                "encoding": "parquet",
                "schema_id": f"{VERSION}/samples",
                "fragments": [{"uri": "meta/samples.parquet", "row_count": len(samples)}],
            }
        }
        for name, values in writer.tables.items():
            uri = f"meta/{name}.json"
            _json_dump(values, temporary / uri)
            tables[name] = {
                "encoding": "json",
                "schema_id": f"{VERSION}/{name}",
                "fragments": [{"uri": uri, "row_count": len(values)}],
            }
        objects = _objects(dataset_id, data_version)
        _json_dump(objects, temporary / "meta/objects.json")
        _json_dump(
            {
                "format": FORMAT,
                "schema_version": VERSION,
                "profile": PROFILE,
                "dataset_id": dataset_id,
                "data_version": data_version,
                "metadata_revision": metadata_revision,
                "tables": tables,
                "objects": "meta/objects.json",
                "required_extensions": ["typed-values-v1"],
                "view_contract": contract,
            },
            temporary / "octosense.json",
        )
        if destination.exists():
            raise FileExistsError(f"Export destination already exists: {destination}")
        temporary.rename(destination)
    except BaseException:
        shutil.rmtree(temporary)
        raise
    return destination


class OctosenseSource(Dataset[tuple[RadioTensor, Any]]):
    """Metadata eagerly validated; numeric arrays read only when a sample is requested."""

    def __init__(self, root: Path, entry: dict[str, Any], *, device: str) -> None:
        """Read package metadata tables and defer numeric array reads until sample access.

        Args:
            root (Path): Dataset storage root.
            entry (dict[str, Any]): Validated package entry containing table and representation
                descriptors.
            device (str): Target device for reconstructed tensors.
        """
        self.root, self.device = root, device
        self._array_cache: OrderedDict[str, tuple[tuple[int, ...], Any]] = OrderedDict()
        self._array_cache_pid = os.getpid()
        self._array_cache_lock = threading.RLock()
        self._array_cache_generation = 0
        with _package_lock():
            _SOURCES.add(self)
        self._package_fingerprints: dict[Path, tuple[int, ...]] = {
            root / "octosense.json": _fingerprint(root / "octosense.json")
        }
        self.modalities: tuple[str, ...] | None = None
        self.dataset_metadata: Any = None
        self._strip_builtin_legacy_split_extra: bool = False
        pa, pq, _ = _dependencies()
        tables = entry["tables"]
        _exact_keys(tables, {"samples", *_TABLES}, "tables")
        self.tables: dict[str, list[Any]] = {}
        for name, descriptor in tables.items():
            _exact_keys(descriptor, {"encoding", "schema_id", "fragments"}, name)
            expected_encoding = "parquet" if name == "samples" else "json"
            if (
                descriptor["encoding"] != expected_encoding
                or descriptor["schema_id"] != f"{VERSION}/{name}"
            ):
                raise ValueError(f"Incompatible table schema: {name}")
            if len(descriptor["fragments"]) != 1:
                raise ValueError(f"{PROFILE} requires one fragment per table: {name}")
            fragment = descriptor["fragments"][0]
            _exact_keys(fragment, {"uri", "row_count"}, name)
            if type(fragment["row_count"]) is not int or fragment["row_count"] < 0:
                raise ValueError(f"Invalid row_count: {name}")
            path = _relative(root, fragment["uri"])
            self._package_fingerprints[path] = _fingerprint(path)
            if name == "samples":
                table = pq.ParquetFile(path).read()
                if table.schema != _samples_schema(pa):
                    raise ValueError("Incompatible samples Parquet schema")
                values = table.to_pylist()
            else:
                values = _json_load(path)
            if not isinstance(values, list) or len(values) != fragment["row_count"]:
                raise ValueError(f"Table row_count mismatch: {name}")
            self.tables[name] = values
        objects_path = _relative(root, entry["objects"])
        self._package_fingerprints[objects_path] = _fingerprint(objects_path)
        objects = _json_load(objects_path)
        expected_objects = _objects(entry["dataset_id"], entry["data_version"])
        if objects != expected_objects:
            raise ValueError("Invalid objects index or object definition")
        self.objects = objects
        self.store_path = _relative(root, objects["local-zarr"]["uri"])
        if not self.store_path.is_dir():
            raise FileNotFoundError(f"Zarr store is missing: {self.store_path}")
        for path in (self.store_path, self.store_path / "zarr.json"):
            self._package_fingerprints[path] = _fingerprint(path)
        self.arrays = self._unique("arrays", "array_id")
        self.representations = self._unique("representations", "representation_id")
        self.streams = self._unique("streams", "stream_id")
        self.records = self._unique("sample_data", "sample_id")
        self.targets = self._unique("annotations", "sample_id")
        self.samples = self._unique("samples", "sample_id")
        if set(self.samples) != set(self.records) or set(self.samples) != set(self.targets):
            raise ValueError("Sample, signal and target identities must match exactly")
        streams_by_sample: dict[str, dict[str, Any]] = {}
        for stream in self.streams.values():
            _exact_keys(
                stream,
                {
                    "stream_id",
                    "modality",
                    "identity_basis",
                    "source_sample_id",
                    "sensor_id",
                    "clock_ref",
                    "calibration_ref",
                },
                "stream",
            )
            if (
                stream["source_sample_id"] not in self.samples
                or stream["identity_basis"] != "dataset_sample"
                or any(stream[k] is not None for k in ("sensor_id", "clock_ref", "calibration_ref"))
            ):
                raise ValueError("Invalid dataset-view stream")
            sample_id = stream["source_sample_id"]
            if sample_id in streams_by_sample:
                raise ValueError("Exactly one stream is required per exported sample")
            streams_by_sample[sample_id] = stream
        if set(streams_by_sample) != set(self.samples):
            raise ValueError("Exactly one stream is required per exported sample")
        for sample in self.samples.values():
            _exact_keys(
                sample,
                {
                    "sample_id",
                    "sample_definition_ref",
                    "subject_ids",
                    "label_int",
                    "label_text",
                    "modality",
                    "split",
                    "metadata",
                },
                "sample",
            )
            if sample["sample_definition_ref"] != _ref("sample_definition", PROFILE):
                raise ValueError("Invalid sample definition reference")
        for target in self.targets.values():
            _exact_keys(
                target,
                {
                    "annotation_id",
                    "sample_id",
                    "revision",
                    "association_status",
                    "target_ref",
                    "selection",
                    "source_recording_id",
                    "label_space_ref",
                    "provenance_ref",
                    "value",
                },
                "annotation",
            )
            if (
                target["revision"] != "1"
                or target["association_status"] != "resolved"
                or target["target_ref"] != _ref("sample", target["sample_id"])
                or target["selection"] != []
                or target["source_recording_id"] is not None
                or target["label_space_ref"] is not None
                or target["provenance_ref"] != _ref("provenance", "export")
            ):
                raise ValueError("Invalid annotation association/provenance")
        self._unique("annotations", "annotation_id")
        self._unique("sample_data", "sample_data_id")
        self.ids = list(self.samples)
        self.rows = []
        for sample_id in self.ids:
            row = decode(
                _json_loads(self.samples[sample_id]["metadata"], f"sample {sample_id} metadata")
            )
            if not isinstance(row, dict) or row.get("sample_id") != sample_id:
                raise ValueError(f"Sample metadata identity mismatch: {sample_id}")
            sample = self.samples[sample_id]
            if sample["subject_ids"] != _subject_ids(row) or sample["split"] != row.get("split"):
                raise ValueError("Sample index disagrees with encoded metadata")
            if (sample["label_int"], sample["label_text"]) != _label_columns(row):
                raise ValueError("Sample label index disagrees with encoded metadata")
            stream = streams_by_sample[sample_id]
            if sample["modality"] != stream["modality"]:
                raise ValueError("Sample/stream modality mismatch")
            self.rows.append(row)
        if len(self.representations) != len(self.arrays):
            raise ValueError("Every array requires exactly one Zarr representation")
        for array_id, descriptor in self.arrays.items():
            _exact_keys(
                descriptor,
                {
                    "array_id",
                    "logical_revision",
                    "name",
                    "stream_ref",
                    "role",
                    "parent_array_ref",
                    "dependency_dims",
                    "shape",
                    "dims",
                    "dtype",
                    "quantity_kind",
                    "value_unit",
                    "processing_level",
                    "provenance_ref",
                    "profile_ref",
                },
                array_id,
            )
            if descriptor["logical_revision"] != "1" or descriptor["profile_ref"] != _ref(
                "profile", "array.numeric"
            ):
                raise ValueError(f"Incompatible logical array: {array_id}")
            if descriptor["role"] not in {"signal", "parameter", "coordinate", "annotation"}:
                raise ValueError(f"Invalid array role: {array_id}")
            if (
                descriptor["processing_level"] != "task_derived"
                or descriptor["quantity_kind"] != "unknown"
            ):
                raise ValueError(f"Unsupported scientific semantics: {array_id}")
            if descriptor["provenance_ref"] != _ref("provenance", "export"):
                raise ValueError(f"Invalid provenance reference: {array_id}")
            stream_ref = descriptor["stream_ref"]
            if descriptor["role"] == "annotation":
                if stream_ref is not None:
                    raise ValueError("Annotation array must not claim a signal stream")
            else:
                _exact_keys(stream_ref, {"kind", "id", "revision"}, "stream_ref")
                if (
                    stream_ref["kind"] != "stream"
                    or stream_ref["revision"] != "1"
                    or stream_ref["id"] not in self.streams
                ):
                    raise ValueError(f"Missing stream for {array_id}")
            dims, shape = descriptor["dims"], descriptor["shape"]
            if (
                not isinstance(dims, list)
                or not isinstance(shape, list)
                or any(not isinstance(d, str) or not d for d in dims)
                or len(set(dims)) != len(dims)
                or len(dims) != len(shape)
                or any(type(n) is not int or n < 0 for n in shape)
                or np.dtype(descriptor["dtype"]).kind not in "biufc"
            ):
                raise ValueError(f"Invalid array shape/dims/dtype: {array_id}")
            if descriptor["role"] == "coordinate":
                parent = self._descriptor(descriptor["parent_array_ref"])
                if (
                    parent["role"] != "signal"
                    or parent["stream_ref"] != stream_ref
                    or descriptor["dependency_dims"] != dims
                    or any(d not in parent["dims"] for d in dims)
                    or shape != [parent["shape"][parent["dims"].index(d)] for d in dims]
                ):
                    raise ValueError(f"Invalid coordinate parent/dependencies: {array_id}")
            elif descriptor["parent_array_ref"] is not None or descriptor["dependency_dims"] != []:
                raise ValueError(f"Unexpected coordinate dependency: {array_id}")
            rep = self.representations[f"zarr-{array_id}"]
            _exact_keys(
                rep,
                {
                    "representation_id",
                    "array_ref",
                    "backend",
                    "equivalence_mode",
                    "completeness",
                    "store_binding_ref",
                    "array_path",
                    "zarr_format",
                    "access_provenance_ref",
                },
                array_id,
            )
            if (
                rep["array_ref"] != _array_ref(array_id)
                or rep["backend"] != "zarr"
                or rep["completeness"] != "complete"
                or rep["zarr_format"] != 3
                or rep["equivalence_mode"] != "lossless"
                or rep["store_binding_ref"] != _ref("storage_binding", "local-zarr")
                or rep["access_provenance_ref"] != _ref("provenance", "export")
                or rep["array_path"] != array_id
            ):
                raise ValueError(f"Invalid Zarr representation: {array_id}")
            _relative(self.store_path, rep["array_path"])
        for sample_id, record in self.records.items():
            _exact_keys(
                record,
                {
                    "sample_data_id",
                    "sample_id",
                    "array_ref",
                    "variable_name",
                    "selection",
                    "axis_schema",
                    "metadata",
                },
                sample_id,
            )
            if record["selection"] != [] or record["variable_name"] != "signal":
                raise ValueError(f"Unsupported stored selection/variable: {sample_id}")
            signal = self._descriptor(record["array_ref"])
            if signal["role"] != "signal" or signal["name"] != "signal":
                raise ValueError("SampleData must reference its signal array")
            schema = decode(record["axis_schema"])
            from octosense.io.semantics.schema import AxisSchema

            if not isinstance(schema, AxisSchema) or list(schema.axes) != signal["dims"]:
                raise ValueError("Sample axis schema disagrees with signal dimensions")
            metadata_value = record["metadata"]
            if (
                not isinstance(metadata_value, dict)
                or metadata_value.get("type") != "dataclass"
                or metadata_value.get("class") != "SignalMetadata"
            ):
                raise ValueError("Signal metadata must be a SignalMetadata value")
            _value_array_refs(metadata_value)
            _validate_stored_sampling(metadata_value, schema.axes)
            coordinates = metadata_value["fields"]["coords"]
            if not isinstance(coordinates, dict) or coordinates.get("type") != "dict":
                raise ValueError("Signal coordinates must be a mapping")
            for name_value, coordinate in coordinates["items"]:
                name = decode(name_value)
                if (
                    not isinstance(name, str)
                    or not isinstance(coordinate, dict)
                    or coordinate.get("class") != "CoordinateAxis"
                ):
                    raise ValueError("Invalid coordinate mapping")
                fields = coordinate["fields"]
                coordinate_dims = decode(fields["dims"])
                if (
                    not isinstance(coordinate_dims, tuple)
                    or any(d not in signal["dims"] for d in coordinate_dims)
                    or len(set(coordinate_dims)) != len(coordinate_dims)
                ):
                    raise ValueError("Invalid stored coordinate dependencies")
                values = fields["values"]
                if values is None:
                    continue
                if isinstance(values, dict) and values.get("type") == "numpy_string":
                    # String coordinates are safe inline metadata, not numeric
                    # Zarr arrays. Retain the same parent-dimension constraints.
                    string_values = decode(values)
                    expected_shape = tuple(
                        signal["shape"][signal["dims"].index(dim)] for dim in coordinate_dims
                    )
                    unit = decode(fields["unit"])
                    if (
                        type(string_values) is not np.ndarray
                        or string_values.shape != expected_shape
                        or (unit is not None and not isinstance(unit, str))
                    ):
                        raise ValueError(
                            "String coordinate metadata disagrees with signal dimensions/unit"
                        )
                    continue
                if not isinstance(values, dict) or values.get("type") != "ndarray":
                    raise ValueError("Coordinates require ndarray representations")
                descriptor = self._descriptor(values["array"])
                if (
                    descriptor["role"] != "coordinate"
                    or descriptor["dims"] != list(decode(fields["dims"]))
                    or descriptor["value_unit"] != decode(fields["unit"])
                    or descriptor["name"] != f"signal/metadata/coords/{name}/values"
                ):
                    raise ValueError("Coordinate metadata disagrees with array descriptor")
            stream = self.streams[signal["stream_ref"]["id"]]
            if decode(metadata_value["fields"]["modality"]) != stream["modality"]:
                raise ValueError("Signal metadata modality disagrees with stream")
            if stream["source_sample_id"] != sample_id:
                raise ValueError("SampleData signal stream belongs to another sample")
            for payload, is_target in (
                (record["metadata"], False),
                (self.targets[sample_id]["value"], True),
            ):
                for ref in _value_array_refs(payload):
                    descriptor = self._descriptor(ref)
                    if is_target:
                        if descriptor["role"] != "annotation":
                            raise ValueError("Target payload must reference annotation arrays")
                    elif descriptor["stream_ref"] != signal["stream_ref"] or descriptor[
                        "role"
                    ] not in {"coordinate", "parameter"}:
                        raise ValueError("Metadata arrays must belong to the sample stream")
                    if (
                        descriptor["role"] == "coordinate"
                        and descriptor["parent_array_ref"] != record["array_ref"]
                    ):
                        raise ValueError("Coordinate parent must be the sample signal")
        consumed = [record["array_ref"]["id"] for record in self.records.values()]
        for record in self.records.values():
            consumed.extend(ref["id"] for ref in _value_array_refs(record["metadata"]))
        for target in self.targets.values():
            consumed.extend(ref["id"] for ref in _value_array_refs(target["value"]))
        if len(consumed) != len(set(consumed)) or set(consumed) != set(self.arrays):
            raise ValueError("Every array must belong to exactly one exported value")
        if self.tables["splits"] != _split_rows(self.rows):
            raise ValueError("Split table disagrees with sample metadata assignments")

    def _unique(self, table: str, key: str) -> dict[str, dict[str, Any]]:
        result: dict[str, dict[str, Any]] = {}
        for row in self.tables[table]:
            identity = _text(row[key], f"{table}.{key}")
            if identity in result:
                raise ValueError(f"Duplicate {table} identity: {identity}")
            result[identity] = row
        return result

    def _descriptor(self, ref: dict[str, Any]) -> dict[str, Any]:
        _exact_keys(ref, {"kind", "id", "revision"}, "array_ref")
        if ref["kind"] != "array" or ref["revision"] != "1" or ref["id"] not in self.arrays:
            raise ValueError(f"Invalid array reference: {ref}")
        return self.arrays[ref["id"]]

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        del state["_array_cache_lock"]
        state["_array_cache"] = OrderedDict()
        state["_array_cache_pid"] = os.getpid()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._array_cache = OrderedDict()
        self._array_cache_pid = os.getpid()
        self._array_cache_lock = threading.RLock()
        self._array_cache_generation = 0
        with _package_lock():
            _SOURCES.add(self)

    def _ensure_array_cache_process(self) -> None:
        if self._array_cache_pid != os.getpid():
            self._array_cache_lock = threading.RLock()
            self._array_cache = OrderedDict()
            self._array_cache_generation += 1
            self._array_cache_pid = os.getpid()

    def read_array(self, ref: dict[str, Any]) -> np.ndarray[Any, Any]:
        """Validate and materialize a package array using a process-local cache of open Zarr arrays.

        Args:
            ref (dict[str, Any]): Typed reference to a numeric array stored in the package.

        Returns:
            numpy.ndarray: Fully read array values. Cached objects are array handles;
            each call reads the values rather than returning a cached value buffer.

        Raises:
            ValueError: Array shape, dtype, dimensions, or revision differs from the manifest.
            RuntimeError: Array metadata changes while it is being opened.
        """
        descriptor = self._descriptor(ref)
        self._ensure_array_cache_process()
        rep = self.representations[f"zarr-{ref['id']}"]
        identity = ref["id"]
        metadata_path = self.store_path / rep["array_path"] / "zarr.json"
        stamp = _fingerprint(metadata_path)
        with self._array_cache_lock:
            generation = self._array_cache_generation
            cached = self._array_cache.get(identity)
            if cached is not None and cached[0] == stamp:
                self._array_cache.move_to_end(identity)
            else:
                self._array_cache.pop(identity, None)
                cached = None
        if cached is not None:
            return np.asarray(cached[1][...])
        _, _, zarr = _dependencies()
        array = zarr.open_array(
            store=self.store_path,
            path=rep["array_path"],
            mode="r",
            zarr_format=3,
        ).with_config({"read_missing_chunks": False})
        dims = descriptor["dims"]
        if (
            list(array.shape) != descriptor["shape"]
            or np.dtype(array.dtype).str != descriptor["dtype"]
            or list(array.attrs["dims"]) != dims
            or array.attrs["logical_revision"] != "1"
            or array.metadata.dimension_names != (tuple(dims) if dims else None)
        ):
            raise ValueError(f"Zarr array metadata mismatch: {ref['id']}")
        if _fingerprint(metadata_path) != stamp:
            raise RuntimeError(f"Zarr array metadata changed while opening: {metadata_path}")
        with self._array_cache_lock:
            if generation == self._array_cache_generation:
                self._array_cache[identity] = (stamp, array)
                while len(self._array_cache) > _ARRAY_CACHE_SIZE:
                    self._array_cache.popitem(last=False)
        return np.asarray(array[...])

    def __len__(self) -> int:
        """Return the number of samples exposed by this dataset."""
        return len(self.ids)

    def __getitem__(self, index: int) -> tuple[RadioTensor, Any]:
        """Read package arrays and reconstruct a validated RadioTensor and its decoded target.

        Args:
            index (int): Zero-based sample position.
        """
        sample_id = self.ids[index]
        record = self.records[sample_id]
        metadata = decode(record["metadata"], self.read_array, device=self.device)
        if getattr(self, "_strip_builtin_legacy_split_extra", False):
            extra = getattr(metadata, "extra", None)
            if isinstance(extra, dict):
                extra.pop("official_partition", None)
                extra.pop("source_split", None)
        axis_schema = decode(record["axis_schema"])
        with SafetyMode():
            signal = RadioTensor(
                torch.from_numpy(self.read_array(record["array_ref"])).to(self.device),
                axis_schema,
                metadata,
            )
            if "sampling" not in record["metadata"]["fields"]:
                _import_legacy_sampling(signal)
            signal.validate()
            validate_sampling(signal)
        target = decode(self.targets[sample_id]["value"], self.read_array, device=self.device)
        return signal, target


_LEGACY_BUILTIN_SPLIT_KEYS = ("official_partition", "source_split")


def _strip_legacy_split_mapping(mapping: Mapping[str, Any]) -> dict[str, Any]:
    return {k: v for k, v in mapping.items() if k not in _LEGACY_BUILTIN_SPLIT_KEYS}


def _strip_legacy_manifest_row(row: Any) -> Any:
    from octosense.datasets.core.schema import DatasetRecord

    if isinstance(row, DatasetRecord):
        return DatasetRecord(
            sample_id=row.sample_id,
            coordinates=_strip_legacy_split_mapping(row.coordinates),
            columns=_strip_legacy_split_mapping(row.columns),
            payload_refs=dict(row.payload_refs),
            partitions=dict(row.partitions),
            groups=_strip_legacy_split_mapping(row.groups),
            extras=_strip_legacy_split_mapping(row.extras),
        )
    if isinstance(row, dict):
        cleaned = _strip_legacy_split_mapping(row)
        for section in ("coordinates", "columns", "groups", "extras"):
            if isinstance(cleaned.get(section), Mapping):
                cleaned[section] = _strip_legacy_split_mapping(cleaned[section])
        return cleaned
    return row


def _load_view_uncached(
    dataset_id: str | None,
    path: str | Path,
    *,
    modalities: Any = None,
    variant: str | None = None,
    task: str | None = None,
    options: Any = None,
) -> DatasetView:
    root = Path(path)
    entry = _json_load(root / "octosense.json")
    _exact_keys(
        entry,
        {
            "format",
            "schema_version",
            "profile",
            "dataset_id",
            "data_version",
            "metadata_revision",
            "tables",
            "objects",
            "required_extensions",
            "view_contract",
        },
        "octosense.json",
    )
    if (
        entry["format"] != FORMAT
        or entry["schema_version"] != VERSION
        or entry["profile"] != PROFILE
        or entry["required_extensions"] != ["typed-values-v1"]
    ):
        raise ValueError(
            "Unsupported OctoSense format/version/profile/extensions; rebuild explicitly"
        )
    stored_dataset_id = _text(entry["dataset_id"], "dataset_id")
    if dataset_id is not None and stored_dataset_id != dataset_id:
        raise ValueError(
            f"Dataset identity mismatch: expected {dataset_id!r}, got {stored_dataset_id!r}"
        )
    dataset_id = stored_dataset_id
    _text(entry["data_version"], "data_version")
    _text(entry["metadata_revision"], "metadata_revision")
    options = {} if options is None else dict(options)
    if set(options) - {"device"}:
        raise ValueError(
            f"Unsupported octosense backend options: {sorted(set(options) - {'device'})}"
        )
    device = options["device"] if "device" in options else "cpu"
    if not isinstance(device, str) or not device.strip():
        raise TypeError("device must be an explicit torch device string")
    try:
        parsed_device = torch.device(device)
    except (RuntimeError, ValueError) as exc:
        raise ValueError(f"Invalid device: {device!r}") from exc
    if parsed_device.type not in {"cpu", "cuda"}:
        raise ValueError("octosense backend supports explicit cpu or cuda devices")
    if isinstance(modalities, str):
        raise TypeError("modalities must be a sequence of names, not a string")
    if modalities is not None and (
        any(not isinstance(m, str) or not m for m in modalities)
        or len(set(modalities)) != len(modalities)
    ):
        raise ValueError("modalities must contain unique nonempty names")
    source = OctosenseSource(root, entry, device=device)
    contract = decode(entry["view_contract"])
    from octosense.datasets.base import DatasetLoadRequest

    # Only this storage boundary accepts the previous extra-based contract.
    if "load_request" not in contract:
        metadata = contract.get("dataset_metadata")
        extra = getattr(metadata, "extra", None)
        contract["load_request"] = (
            extra.pop("load_request", None) if isinstance(extra, dict) else None
        )
    # Consume legacy split_snapshot key before strict contract validation so
    # older Zarr archives remain readable; splits now resolve from splits/.
    contract.pop("split_snapshot", None)
    from octosense.datasets.catalog import dataset_cards, get_dataset_card
    from octosense.datasets.core.schema import normalize_builtin_dataset_metadata

    is_builtin = dataset_id in dataset_cards()
    if contract.get("dataset_metadata") is not None:
        normalize_builtin_dataset_metadata(contract["dataset_metadata"], dataset_id)
    stored_request = contract["load_request"]
    legacy_split_scheme: str | None = None
    if stored_request is None:
        load_request = None
    elif isinstance(stored_request, Mapping):
        migrated_request = dict(stored_request)
        raw_legacy_split = migrated_request.pop("split_scheme", None)
        if isinstance(raw_legacy_split, str) and raw_legacy_split.strip():
            legacy_split_scheme = raw_legacy_split.strip()
        raw_legacy_task_binding = migrated_request.pop("task_binding", None)
        if (
            migrated_request.get("task") is None
            and isinstance(raw_legacy_task_binding, str)
            and raw_legacy_task_binding.strip()
        ):
            tb = raw_legacy_task_binding.strip()
            if tb == "default" and is_builtin:
                migrated_request["task"] = get_dataset_card(dataset_id).default.task
            else:
                migrated_request["task"] = tb
        load_request = DatasetLoadRequest.from_dict(migrated_request)
    else:
        load_request = DatasetLoadRequest.from_dict(stored_request)
    _exact_keys(
        contract,
        {
            "variant",
            "split",
            "task_id",
            "task_kind",
            "target_kind",
            "label_mapping",
            "target_schema",
            "target_field_bridge",
            "leakage_keys",
            "dataset_metadata",
            "load_request",
            "modalities",
            "manifest_rows",
        },
        "view_contract",
    )
    manifest_rows = contract["manifest_rows"]
    if not isinstance(manifest_rows, list):
        raise ValueError("manifest_rows must be a list")
    if manifest_rows:
        from octosense.datasets.core.schema import DatasetRecord

        manifest_ids = [
            row.sample_id if isinstance(row, DatasetRecord) else row["sample_id"]
            for row in manifest_rows
        ]
        if manifest_ids != source.ids:
            raise ValueError("Manifest sample identities/order disagree with samples index")
    _validate_manifest_partitions(source.rows, manifest_rows)
    _validate_modalities(
        contract["modalities"], source.rows, [source.samples[key]["modality"] for key in source.ids]
    )
    source.modalities = contract["modalities"]
    source.dataset_metadata = contract["dataset_metadata"]

    if is_builtin:
        for row in source.rows:
            for legacy_key in _LEGACY_BUILTIN_SPLIT_KEYS:
                row.pop(legacy_key, None)
        manifest_rows = [_strip_legacy_manifest_row(row) for row in manifest_rows]
        source._strip_builtin_legacy_split_extra = True
    if variant is not None and variant != contract["variant"]:
        raise ValueError("Requested variant does not match stored variant")
    if modalities is not None and tuple(modalities) != contract["modalities"]:
        raise ValueError("Requested modalities do not match stored modalities")
    if task is not None:
        stored_tasks: set[str] = set()
        meta = contract.get("dataset_metadata")
        if meta is not None:
            meta_task = getattr(meta, "task", None)
            if isinstance(meta_task, str) and meta_task.strip():
                stored_tasks.add(meta_task.strip())
            meta_extra = getattr(meta, "extra", None)
            if isinstance(meta_extra, Mapping):
                extra_task = meta_extra.get("task")
                if isinstance(extra_task, str) and extra_task.strip():
                    stored_tasks.add(extra_task.strip())
        if load_request is not None and load_request.task:
            stored_tasks.add(load_request.task.strip())
        if isinstance(contract.get("task_id"), str) and contract["task_id"].strip():
            stored_tasks.add(contract["task_id"].strip())
        if task not in stored_tasks:
            raise ValueError(
                f"Requested task {task!r} does not match stored package contract "
                f"{sorted(stored_tasks)!r}"
            )
    result = DatasetView(
        source,
        range(len(source)),
        dataset_id=dataset_id,
        variant=contract["variant"],
        split=contract["split"],
        task_id=contract["task_id"],
        label_mapping=contract["label_mapping"],
        target_schema=contract["target_schema"],
        target_field_bridge=contract["target_field_bridge"],
        dataset_metadata=contract["dataset_metadata"],
        load_request=load_request,
        metadata_rows=source.rows,
        manifest_rows=manifest_rows if manifest_rows else None,
    )
    result._leakage_keys = contract["leakage_keys"]
    if legacy_split_scheme is not None and contract["split"] not in {None, "all"}:
        result._split_scheme = legacy_split_scheme
    return result


def load_view(
    dataset_id: str | None,
    path: str | Path,
    *,
    modalities: Any = None,
    variant: str | None = None,
    task: str | None = None,
    options: Any = None,
) -> DatasetView:
    """Reuse validated metadata while returning independently mutable views."""
    options = {} if options is None else dict(options)
    if set(options) - {"device"}:
        raise ValueError(
            f"Unsupported octosense backend options: {sorted(set(options) - {'device'})}"
        )
    device = options["device"] if "device" in options else "cpu"
    if not isinstance(device, str) or not device.strip():
        raise TypeError("device must be an explicit torch device string")
    if isinstance(modalities, str):
        raise TypeError("modalities must be a sequence of names, not a string")
    if modalities is not None:
        modalities = tuple(modalities)
        if any(not isinstance(m, str) or not m for m in modalities):
            raise ValueError("modalities must contain unique nonempty names")
    root = Path(path).resolve()
    key = (root, dataset_id, modalities, variant, task, device)
    with _package_lock():
        generation = _PACKAGE_CACHE_GENERATION
        cached = _PACKAGE_CACHE.pop(key, None)
    if cached is not None:
        template, stamps = cached
        # Missing dependencies raise immediately. A changed dependency discards
        # the template before strict validation, so failures cannot reuse it.
        current = {dependency: _fingerprint(dependency) for dependency in stamps}
        if current == stamps:
            with _package_lock():
                if generation == _PACKAGE_CACHE_GENERATION:
                    _PACKAGE_CACHE[key] = cached
                    while len(_PACKAGE_CACHE) > _PACKAGE_CACHE_SIZE:
                        _PACKAGE_CACHE.popitem(last=False)
            return copy.deepcopy(template)
    entry_stamp = _fingerprint(root / "octosense.json")
    template = _load_view_uncached(
        dataset_id,
        root,
        modalities=modalities,
        variant=variant,
        task=task,
        options=options,
    )
    stamps = cast(OctosenseSource, template.dataset)._package_fingerprints
    if stamps[root / "octosense.json"] != entry_stamp or any(
        _fingerprint(dependency) != stamp for dependency, stamp in stamps.items()
    ):
        raise RuntimeError(f"OctoSense package metadata changed while loading: {root}")
    with _package_lock():
        if generation == _PACKAGE_CACHE_GENERATION:
            _PACKAGE_CACHE[key] = (template, stamps)
            while len(_PACKAGE_CACHE) > _PACKAGE_CACHE_SIZE:
                _PACKAGE_CACHE.popitem(last=False)
    return copy.deepcopy(template)
