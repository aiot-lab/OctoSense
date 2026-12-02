"""Dataset-owned manifest normalization and metadata-first indexing."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, is_dataclass, replace
from typing import Any

from octosense.datasets.core.schema import (
    _RESERVED_ROW_KEYS,
    DatasetManifestSchema,
    DatasetRecord,
    _merge_metadata_fields,
)


def _canonical_partition_field_name(field_name: object) -> str:
    return str(field_name).strip()


def _as_mapping(row: object) -> Mapping[str, Any]:
    if isinstance(row, Mapping):
        return row
    to_dict = getattr(row, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if isinstance(payload, Mapping):
            return payload
    if is_dataclass(row):
        if isinstance(row, type):
            raise TypeError("Manifest rows must be dataclass instances, not classes")
        payload = asdict(row)
        if isinstance(payload, Mapping):
            return payload
    if hasattr(row, "__dict__"):
        payload = vars(row)
        if isinstance(payload, Mapping):
            return payload
    raise TypeError(f"Unsupported manifest row type: {type(row)!r}")


def _mapping_of_strings(payload: Any) -> dict[str, Any]:
    if not isinstance(payload, Mapping):
        raise TypeError(f"Manifest namespace must be a Mapping, got {type(payload).__name__}")
    return {str(key): value for key, value in payload.items()}


def _resolved_manifest_schema(
    schema: DatasetManifestSchema | None,
    *,
    dataset_id: str | None,
    variant: str | None,
) -> DatasetManifestSchema:
    if schema is None:
        return DatasetManifestSchema(dataset_id=dataset_id, variant=variant)
    resolved_dataset_id = schema.dataset_id if schema.dataset_id is not None else dataset_id
    resolved_variant = schema.variant if schema.variant is not None else variant
    if resolved_dataset_id == schema.dataset_id and resolved_variant == schema.variant:
        return schema
    return DatasetManifestSchema(
        dataset_id=resolved_dataset_id,
        variant=resolved_variant,
        coordinates=schema.coordinates,
        columns=schema.columns,
        payload_refs=schema.payload_refs,
        split_schemes=schema.split_schemes,
    )


def _coerce_dataset_record(row: object) -> DatasetRecord:
    if isinstance(row, DatasetRecord):
        return copy.deepcopy(row)

    payload = copy.deepcopy(dict(_as_mapping(row)))
    coordinates = _mapping_of_strings(payload.get("coordinates", {}))
    columns = _mapping_of_strings(payload.get("columns", {}))
    payload_refs = {
        str(key): str(value)
        for key, value in _mapping_of_strings(payload.get("payload_refs", {})).items()
        if value is not None
    }
    groups = _mapping_of_strings(payload.get("groups", {}))
    extras = _mapping_of_strings(payload.get("extras", {}))

    partitions = {
        _canonical_partition_field_name(key): str(value)
        for key, value in _mapping_of_strings(payload.get("partitions", {})).items()
        if value is not None and _canonical_partition_field_name(key) != ""
    }

    flat_columns = {
        str(key): value for key, value in payload.items() if key not in _RESERVED_ROW_KEYS
    }
    sample_id = payload.get("sample_id")
    if sample_id in {None, ""}:
        raise ValueError("Manifest rows must define explicit sample_id")

    record = DatasetRecord(
        sample_id=str(sample_id),
        coordinates=coordinates,
        columns=columns,
        payload_refs=payload_refs,
        partitions=partitions,
        groups=groups,
        extras=extras,
    )
    declared = record.metadata_row()
    unowned = {key: value for key, value in flat_columns.items() if key not in declared}
    _merge_metadata_fields(
        declared,
        flat_columns,
        owner="flat fields",
        owners={key: "nested fields" for key in declared},
    )
    return replace(record, columns={**columns, **unowned})


@dataclass(frozen=True)
class DatasetManifest:
    """Collection-level metadata index that powers DatasetView operations."""

    records: tuple[DatasetRecord, ...]
    schema: DatasetManifestSchema
    dataset_id: str | None = None
    variant: str | None = None

    @classmethod
    def from_rows(
        cls,
        rows: Sequence[object],
        *,
        schema: DatasetManifestSchema | None = None,
        dataset_id: str | None = None,
        variant: str | None = None,
    ) -> DatasetManifest:
        """Normalize structured rows and validate sample identities against the schema.

        Args:
            rows (list[object]): Ordered metadata records; sample payloads are not read.
            schema (DatasetManifestSchema | None): Declared manifest schema; omission infers it from
                the rows.
            dataset_id (str | None): Registered dataset identifier.
            variant (str | None): Dataset configuration or representation variant identifier.
        """
        records = tuple(_coerce_dataset_record(row) for row in rows)
        resolved_schema = _resolved_manifest_schema(
            schema,
            dataset_id=dataset_id,
            variant=variant,
        )
        return cls(
            records=records,
            schema=resolved_schema,
            dataset_id=dataset_id,
            variant=variant,
        )

    def metadata_rows(self) -> list[dict[str, Any]]:
        """Return metadata records in dataset order without decoding signal payloads."""
        return [copy.deepcopy(record.metadata_row()) for record in self.records]

    def manifest_rows(self) -> list[dict[str, Any]]:
        """Return independent copies of the structured manifest rows in view order."""
        return [copy.deepcopy(record.to_manifest_row()) for record in self.records]

    def select_positions(self, positions: list[int]) -> DatasetManifest:
        """Create a manifest containing records at the supplied ordered positions.

        Args:
            positions (list[int]): Positions to select from the current record order.
        """
        selected_records = tuple(self.records[position] for position in positions)
        return DatasetManifest(
            records=selected_records,
            schema=_resolved_manifest_schema(
                self.schema,
                dataset_id=self.dataset_id,
                variant=self.variant,
            ),
            dataset_id=self.dataset_id,
            variant=self.variant,
        )

    def split_positions(
        self,
        split_name: str,
        *,
        split_field: str | None = None,
        candidate_fields: tuple[str, ...] = ("split",),
    ) -> list[int]:
        """Return positions whose declared split assignment matches the requested split.

        Args:
            split_name (str): Name of the source partition or declared evaluation list.
            split_field (str | None): Explicit metadata field containing the split assignment.
            candidate_fields (tuple[str, ...]): Split fields to consider when ``split_field`` is
                omitted.
        """
        raw_fields = [split_field] if split_field is not None else list(candidate_fields)
        search_fields = [
            _canonical_partition_field_name(field_name)
            for field_name in raw_fields
            if field_name is not None
        ]
        positions: list[int] = []
        for index, record in enumerate(self.records):
            partition_value = None
            for field_name in search_fields:
                partition_value = record.partitions.get(field_name)
                if partition_value is not None:
                    break
            if partition_value == split_name:
                positions.append(index)
        return positions

    def overlap(
        self,
        other: DatasetManifest,
        *,
        fields: tuple[str, ...],
    ) -> dict[str, list[object]]:
        """Report shared composite metadata keys between two manifests.

        Args:
            other ('DatasetManifest'): Manifest to compare with this manifest.
            fields (tuple[str, ...]): Ordered metadata fields defining each composite comparison
                key.
        """
        left_rows = self.metadata_rows()
        right_rows = other.metadata_rows()
        overlaps: dict[str, list[object]] = {}
        for field in fields:
            left_values = {
                row[field] for row in left_rows if field in row and row[field] is not None
            }
            right_values = {
                row[field] for row in right_rows if field in row and row[field] is not None
            }
            overlaps[field] = sorted(left_values & right_values, key=lambda value: str(value))
        return overlaps


def manifest_from_rows(
    rows: Sequence[object],
    *,
    schema: DatasetManifestSchema | None = None,
    dataset_id: str | None = None,
    variant: str | None = None,
) -> DatasetManifest:
    """Construct a validated manifest from structured sample records.

    Args:
        rows (list[object]): Ordered metadata records; sample payloads are not read.
        schema (DatasetManifestSchema | None): Declared manifest schema; omission infers it from the
            rows.
        dataset_id (str | None): Registered dataset identifier.
        variant (str | None): Dataset configuration or representation variant identifier.
    """
    return DatasetManifest.from_rows(
        rows,
        schema=schema,
        dataset_id=dataset_id,
        variant=variant,
    )


__all__ = ["DatasetManifest", "manifest_from_rows"]
