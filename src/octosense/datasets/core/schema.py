"""Dataset-owned schema objects for metadata-first manifests."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from octosense.core.describe import Describable, DescribeNode
from octosense.datasets.core.metadata_contract import (
    SHARED_DATASET_FIELDS,
    get_metadata_field_contract,
)

_RESERVED_ROW_KEYS = {
    "sample_id",
    "coordinates",
    "columns",
    "payload_refs",
    "partitions",
    "groups",
    "extras",
}


def _merge_metadata_fields(
    row: dict[str, Any], fields: Mapping[str, Any], *, owner: str, owners: dict[str, str]
) -> None:
    """Flatten consistent declarations while retaining field ownership on conflicts."""
    for key, value in fields.items():
        if key in _RESERVED_ROW_KEYS:
            raise ValueError(f"Cannot declare reserved manifest field '{key}' in {owner}")
        if key in row:
            equal = row[key] is value
            if not equal:
                try:
                    comparison = row[key] == value
                    equal = bool(comparison.all() if hasattr(comparison, "all") else comparison)
                except (TypeError, ValueError):
                    equal = False
            if not equal:
                raise ValueError(
                    f"Conflicting manifest field '{key}' from {owners[key]} and {owner}"
                )
        else:
            row[key] = value
            owners[key] = owner


def _sorted_mapping(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {str(key): payload[key] for key in sorted(payload)}


def _normalize_modalities(payload: Sequence[str] | None) -> tuple[str, ...]:
    if payload is None:
        return ()
    normalized: list[str] = []
    for item in payload:
        candidate = str(item).strip()
        if not candidate:
            continue
        if candidate in normalized:
            raise ValueError("DatasetMetadata.modalities must not contain duplicate modality ids.")
        normalized.append(candidate)
    return tuple(normalized)


def validate_user_ids(users: object) -> list[int | str]:
    """Preserve declared integer or named identities without coercion."""
    if not isinstance(users, Sequence) or isinstance(users, (str, bytes, bytearray)):
        raise TypeError("dataset metadata users must be a sequence of integers or nonempty strings")
    validated: list[int | str] = []
    for user in users:
        if type(user) is int:
            validated.append(user)
        elif type(user) is str and user.strip():
            validated.append(user)
        else:
            raise TypeError("dataset metadata users must contain only integers or nonempty strings")
    return validated


_SHARED_METADATA_FIELDS = SHARED_DATASET_FIELDS


def _shared_metadata_value(name: str, value: Any) -> Any:
    if name == "modalities":
        if not isinstance(value, str) or not value.strip():
            raise TypeError("Builtin dataset modality must be a nonempty string")
        return (value,)
    if value is None:
        return None
    if name == "label_names":
        if not isinstance(value, (list, tuple)) or any(not isinstance(v, str) for v in value):
            raise TypeError("DatasetMetadata.label_names must be an ordered sequence of names")
        return list(value)
    if name == "label_count":
        if type(value) is not int or value < 0:
            raise TypeError("DatasetMetadata.label_count must be a nonnegative integer")
        return value
    if name == "target_schema":
        if not isinstance(value, Mapping):
            raise TypeError("DatasetMetadata.target_schema must be a mapping")
        return copy.deepcopy(dict(value))
    if not isinstance(value, str):
        raise TypeError(f"DatasetMetadata.{name} must be a string or None")
    return value


def normalize_builtin_dataset_metadata(
    metadata: DatasetMetadata, dataset_id: str
) -> DatasetMetadata:
    """Migrate only established builtin dataset-level declarations, never member rows.

    Label names retain their declared order; no numeric mapping or label count is
    inferred. Public variant names, owner variant keys and protocols stay distinct.
    Unknown/custom dataset owners are left untouched.
    """
    if not isinstance(metadata, DatasetMetadata):
        return metadata
    contract = get_metadata_field_contract(dataset_id)
    if contract is None:
        return metadata
    aliases = {key: key for key in _SHARED_METADATA_FIELDS}
    aliases.update(contract.dataset_aliases)
    updates: dict[str, object] = {}
    removed = []
    for old, new in aliases.items():
        if old not in metadata.extra:
            continue
        value = _shared_metadata_value(new, metadata.extra[old])
        existing = updates.get(new, getattr(metadata, new))
        declared = bool(existing) if new == "modalities" else existing is not None
        if declared and value is not None and existing != value:
            raise ValueError(f"Conflicting builtin {dataset_id} metadata {old!r} and {new!r}")
        updates[new] = existing if value is None else value
        removed.append(old)
    for name, value in updates.items():
        setattr(metadata, name, value)
    for name in removed:
        del metadata.extra[name]
    return metadata


def builtin_dataset_metadata(dataset_id: str, **kwargs: Any) -> DatasetMetadata:
    """Construct metadata with a known adapter's explicitly scoped legacy mapping."""
    if get_metadata_field_contract(dataset_id) is None:
        raise ValueError(f"Unknown builtin metadata owner: {dataset_id!r}")
    return normalize_builtin_dataset_metadata(DatasetMetadata(**kwargs), dataset_id)


@dataclass(init=False)
class DatasetMetadata(Describable):
    """Dataset-level descriptive metadata attached to one materialized view."""

    name: str
    sample_count: int
    modalities: tuple[str, ...] = ()
    users: list[int | str] = field(default_factory=list)
    rooms: list[int] = field(default_factory=list)
    collection_dates: list[str] = field(default_factory=list)
    device_type: str = ""
    center_freq: float | None = None
    bandwidth: float | None = None
    nominal_sample_rate: float | None = None
    estimated_sample_rate: float | None = None
    variant: str | None = None
    variant_key: str | None = None
    representation: str | None = None
    sample_unit: str | None = None
    source_layout: str | None = None
    source_revision: str | None = None
    source_repository: str | None = None
    source_manifest_sha256: str | None = None
    label_names: list[str] | None = None
    label_count: int | None = None
    target_kind: str | None = None
    target_schema: dict[str, Any] | None = None
    split_scheme: str | None = None
    task: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def __init__(
        self,
        name: str,
        sample_count: int,
        modalities: Sequence[str] | None = None,
        users: Sequence[int | str] | None = None,
        rooms: list[int] | None = None,
        collection_dates: list[str] | None = None,
        device_type: str = "",
        center_freq: float | None = None,
        bandwidth: float | None = None,
        nominal_sample_rate: float | None = None,
        estimated_sample_rate: float | None = None,
        extra: Mapping[str, Any] | None = None,
        *,
        variant: str | None = None,
        variant_key: str | None = None,
        representation: str | None = None,
        sample_unit: str | None = None,
        source_layout: str | None = None,
        source_revision: str | None = None,
        source_repository: str | None = None,
        source_manifest_sha256: str | None = None,
        label_names: list[str] | None = None,
        label_count: int | None = None,
        target_kind: str | None = None,
        target_schema: dict[str, Any] | None = None,
        split_scheme: str | None = None,
        task: str | None = None,
        **owner_metadata: Any,
    ) -> None:
        """Validate dataset identity and merge acquisition metadata with owner-defined fields.

        Args:
            name (str): Human-readable dataset identity.
            sample_count (int): Number of samples represented by these metadata.
            modalities (Sequence[str] | None): Declared signal modalities for the dataset.
            users (Sequence[int | str] | None): Subject identities to retain; ``None`` keeps the
                available subjects.
            rooms (list[int] | None): Room identifiers represented in the dataset.
            collection_dates (list[str] | None): Acquisition dates represented in the dataset.
            device_type (str): Acquisition device or platform identifier.
            center_freq (float | None): Acquisition center frequency in hertz, when known.
            bandwidth (float | None): Acquisition bandwidth in hertz, when known.
            nominal_sample_rate (float | None): Nominal acquisition rate in hertz, when declared.
            estimated_sample_rate (float | None): Measured acquisition rate in hertz, when
                available.
            extra (Mapping[str, Any] | None): Additional metadata fields; duplicate reserved keys
                are rejected.
            owner_metadata (Any): Additional dataset-owned metadata fields merged with ``extra``.
        """
        self.name = name
        self.sample_count = int(sample_count)
        self.modalities = _normalize_modalities(modalities)
        self.users = validate_user_ids([] if users is None else users)
        self.rooms = list(rooms or [])
        self.collection_dates = list(collection_dates or [])
        self.device_type = device_type
        self.center_freq = float(center_freq) if center_freq is not None else None
        self.bandwidth = float(bandwidth) if bandwidth is not None else None
        self.nominal_sample_rate = (
            float(nominal_sample_rate) if nominal_sample_rate is not None else None
        )
        self.estimated_sample_rate = (
            float(estimated_sample_rate) if estimated_sample_rate is not None else None
        )
        self.variant = _shared_metadata_value("variant", variant)
        self.variant_key = _shared_metadata_value("variant_key", variant_key)
        self.representation = _shared_metadata_value("representation", representation)
        self.sample_unit = _shared_metadata_value("sample_unit", sample_unit)
        self.source_layout = _shared_metadata_value("source_layout", source_layout)
        self.source_revision = _shared_metadata_value("source_revision", source_revision)
        self.source_repository = _shared_metadata_value("source_repository", source_repository)
        self.source_manifest_sha256 = _shared_metadata_value(
            "source_manifest_sha256", source_manifest_sha256
        )
        self.label_names = _shared_metadata_value("label_names", label_names)
        self.label_count = _shared_metadata_value("label_count", label_count)
        self.target_kind = _shared_metadata_value("target_kind", target_kind)
        self.target_schema = _shared_metadata_value("target_schema", target_schema)
        self.split_scheme = _shared_metadata_value("split_scheme", split_scheme)
        self.task = _shared_metadata_value("task", task)
        self.extra = dict(extra or {})
        self.extra.update(owner_metadata)

    def __str__(self) -> str:
        return (
            f"DatasetMetadata({self.name}, "
            f"samples={self.sample_count}, "
            f"users={len(self.users)}, "
            f"extra_keys={len(self.extra)})"
        )

    def to_dict(self) -> dict[str, Any]:
        """Return the flattened dataset metadata with optional fields included when defined."""
        return {
            "name": self.name,
            "sample_count": self.sample_count,
            "modalities": list(self.modalities),
            "users": self.users,
            "rooms": self.rooms,
            "collection_dates": self.collection_dates,
            "device_type": self.device_type,
            "center_freq": self.center_freq,
            "bandwidth": self.bandwidth,
            "nominal_sample_rate": self.nominal_sample_rate,
            "estimated_sample_rate": self.estimated_sample_rate,
            "variant": copy.deepcopy(self.variant),
            "variant_key": copy.deepcopy(self.variant_key),
            "representation": copy.deepcopy(self.representation),
            "sample_unit": copy.deepcopy(self.sample_unit),
            "source_layout": copy.deepcopy(self.source_layout),
            "source_revision": copy.deepcopy(self.source_revision),
            "source_repository": copy.deepcopy(self.source_repository),
            "source_manifest_sha256": copy.deepcopy(self.source_manifest_sha256),
            "label_names": copy.deepcopy(self.label_names),
            "label_count": copy.deepcopy(self.label_count),
            "target_kind": copy.deepcopy(self.target_kind),
            "target_schema": copy.deepcopy(self.target_schema),
            "split_scheme": copy.deepcopy(self.split_scheme),
            "task": copy.deepcopy(self.task),
            "extra": self.extra,
        }

    def describe_tree(self) -> DescribeNode:
        """Describe dataset identity, acquisition fields, and additional metadata."""
        return DescribeNode(
            kind="dataset_metadata",
            name="dataset_metadata",
            fields=self.to_dict(),
        )


@dataclass(frozen=True)
class DatasetColumnSpec:
    """Describe one manifest field under a dataset-owned namespace."""

    name: str
    owner: str = "column"
    dtype: str | None = None
    required: bool = False
    description: str | None = None
    extras: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "name": self.name,
            "owner": self.owner,
            "dtype": self.dtype,
            "required": self.required,
            "description": self.description,
            "extras": _sorted_mapping(self.extras),
        }


@dataclass(frozen=True)
class DatasetPayloadRef:
    """Reference payload materialization without owning IO decode."""

    name: str
    locator: str
    storage_kind: str = "file"
    checksum: str | None = None
    extras: Mapping[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "name": self.name,
            "locator": self.locator,
            "storage_kind": self.storage_kind,
            "checksum": self.checksum,
            "extras": _sorted_mapping(self.extras),
        }


@dataclass(frozen=True)
class DatasetRecord:
    """Canonical manifest record used by dataset views and fingerprints."""

    sample_id: str
    coordinates: Mapping[str, Any] = field(default_factory=dict)
    columns: Mapping[str, Any] = field(default_factory=dict)
    payload_refs: Mapping[str, str] = field(default_factory=dict)
    partitions: Mapping[str, str] = field(default_factory=dict)
    groups: Mapping[str, Any] = field(default_factory=dict)
    extras: Mapping[str, Any] = field(default_factory=dict)

    def metadata_row(self) -> dict[str, Any]:
        """Flatten coordinates, columns, groups, and split assignments into one metadata row."""
        row: dict[str, Any] = {"sample_id": self.sample_id}
        owners = {"sample_id": "record"}
        for owner in ("coordinates", "columns", "groups"):
            _merge_metadata_fields(
                row, _sorted_mapping(getattr(self, owner)), owner=owner, owners=owners
            )
        _merge_metadata_fields(
            row,
            {f"split/{name}": value for name, value in sorted(self.partitions.items())},
            owner="partitions",
            owners=owners,
        )
        return row

    def to_manifest_row(self) -> dict[str, Any]:
        """Serialize this record with structured namespaces and payload references."""
        row = self.metadata_row()
        row["coordinates"] = _sorted_mapping(self.coordinates)
        row["columns"] = _sorted_mapping(self.columns)
        row["payload_refs"] = _sorted_mapping(self.payload_refs)
        row["partitions"] = _sorted_mapping(self.partitions)
        row["groups"] = _sorted_mapping(self.groups)
        if self.extras:
            row["extras"] = _sorted_mapping(self.extras)
        return row


@dataclass(frozen=True)
class DatasetSplitScheme:
    """Describe one named split scheme over manifest metadata."""

    name: str
    partitions: tuple[str, ...] = ("train", "val", "test")
    group_fields: tuple[str, ...] = ()
    leakage_fields: tuple[str, ...] = ()
    description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "name": self.name,
            "partitions": list(self.partitions),
            "group_fields": list(self.group_fields),
            "leakage_fields": list(self.leakage_fields),
            "description": self.description,
        }


@dataclass(frozen=True)
class DatasetManifestSchema:
    """Machine-readable summary of manifest field ownership."""

    dataset_id: str | None = None
    variant: str | None = None
    coordinates: tuple[DatasetColumnSpec, ...] = ()
    columns: tuple[DatasetColumnSpec, ...] = ()
    payload_refs: tuple[DatasetColumnSpec, ...] = ()
    split_schemes: tuple[DatasetSplitScheme, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "dataset_id": self.dataset_id,
            "variant": self.variant,
            "coordinates": [item.to_dict() for item in self.coordinates],
            "columns": [item.to_dict() for item in self.columns],
            "payload_refs": [item.to_dict() for item in self.payload_refs],
            "split_schemes": [item.to_dict() for item in self.split_schemes],
        }


__all__ = [
    "DatasetMetadata",
    "DatasetColumnSpec",
    "DatasetManifestSchema",
    "DatasetPayloadRef",
    "DatasetRecord",
    "DatasetSplitScheme",
]
