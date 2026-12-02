"""Metadata-first ``DatasetView`` owner for ``octosense.datasets``."""

from __future__ import annotations

import copy
import os
from collections.abc import Callable, Iterator, Mapping, Sequence, Sized
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol

from torch.utils.data import Dataset

from octosense.core import Describable, DescribeNode, ensure_describe_node
from octosense.datasets.core.manifest import DatasetManifest
from octosense.datasets.core.member_fields import MEMBER_FIELD_ALIASES, project_member_fields
from octosense.datasets.core.schema import _RESERVED_ROW_KEYS, validate_user_ids
from octosense.datasets.views.errors import SplitNotFoundError
from octosense.datasets.views.filter import compile_metadata_filter
from octosense.datasets.views.group_split import GroupSplitPlan, resolve_group_split
from octosense.datasets.views.leakage import (
    OverlapSummary,
    normalize_leakage_fields,
    summarize_metadata_overlap,
)
from octosense.datasets.views.partition import partition_positions
from octosense.io.tensor import RadioTensor

if TYPE_CHECKING:
    from octosense.datasets.audit.availability import AvailabilityReport
    from octosense.datasets.base import DatasetLoadRequest


_SUPPORTED_SPLIT_NAMES = {"all", "train", "val", "indomain_test", "test", "train+val"}
_LABEL_TARGET_KINDS = frozenset({"categorical_label"})
_STRUCTURED_TARGET_KINDS = frozenset({"structured_pose", "coordinates", "respiration_signal"})


def _ensure_named_node(
    value: DescribeNode | dict[str, object],
    *,
    name: str,
    kind: str | None = None,
) -> DescribeNode:
    node = ensure_describe_node(value)
    if kind is not None and node.kind != kind:
        node = node.with_kind(kind)
    if node.name != name:
        node = node.with_name(name)
    return node


def deferred_sample_describe_node(
    *,
    materialization: str = "explicit sample materialization required",
    schema_source: str = "metadata",
    fields: Mapping[str, object] | None = None,
) -> DescribeNode:
    """Describe an unresolved sample schema and its deferred materialization source.

    Args:
        materialization (str): Deferred materialization details included in the description.
        schema_source (str): Source identifier for the deferred sample schema.
        fields (Mapping[str, object] | None): Ordered metadata fields defining each composite
            comparison key.
    """
    payload: dict[str, object] = {
        "status": "deferred",
        "shape": "unknown",
        "dtype": "unknown",
        "schema_source": schema_source,
        "materialization": materialization,
    }
    if fields is not None:
        payload.update(dict(fields))
    return DescribeNode(
        kind="sample",
        name="sample",
        fields=payload,
    )


def _normalize_split_name(split_name: str) -> str:
    normalized = str(split_name).strip().lower()
    # Official datasets can publish several separately-defined held-out test
    # lists.  They are evaluation views, not a replacement for ``test``.
    if normalized.startswith("test_"):
        return normalized
    if normalized not in _SUPPORTED_SPLIT_NAMES:
        supported = ", ".join(sorted(_SUPPORTED_SPLIT_NAMES))
        raise ValueError(f"Unsupported split '{split_name}'. Expected one of: {supported}")
    return normalized


def _dataset_metadata_node(dataset: Any) -> DescribeNode | None:
    metadata = getattr(dataset, "dataset_metadata", None)
    if metadata is None:
        return None
    describe_tree = getattr(metadata, "describe_tree", None)
    if callable(describe_tree):
        return _ensure_named_node(describe_tree(), name="dataset_metadata", kind="dataset_metadata")
    to_dict = getattr(metadata, "to_dict", None)
    if callable(to_dict):
        payload = to_dict()
        if isinstance(payload, dict):
            return DescribeNode(kind="dataset_metadata", name="dataset_metadata", fields=payload)
    return None


def _target_kind_uses_label_mapping(target_kind: str | None) -> bool:
    return str(target_kind or "").strip() in _LABEL_TARGET_KINDS


def _target_kind_uses_structured_schema(target_kind: str | None) -> bool:
    return str(target_kind or "").strip() in _STRUCTURED_TARGET_KINDS


def _canonical_task_semantics(task_id: str | None) -> tuple[str | None, str | None]:
    if task_id in {None, ""}:
        return None, None
    from octosense.datasets.core.task_binding import canonical_task_semantics

    task_kind, target_kind = canonical_task_semantics(str(task_id))
    return task_kind, target_kind


def _normalize_optional_semantic(value: str | None) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _normalize_modalities_payload(
    value: Sequence[str] | str | None,
) -> tuple[str, ...] | None:
    if value is None:
        return None
    raw_items: Sequence[str]
    if isinstance(value, str):
        raw_items = (value,)
    else:
        raw_items = value
    normalized = tuple(str(item).strip() for item in raw_items if str(item).strip())
    return normalized or None


def _validate_explicit_task_semantics(
    *,
    task_id: str | None,
    task_kind: str | None,
    target_kind: str | None,
) -> None:
    if task_id is not None:
        return
    explicit_fields = [
        field_name
        for field_name, field_value in (
            ("task_kind", task_kind),
            ("target_kind", target_kind),
        )
        if field_value is not None
    ]
    if not explicit_fields:
        return
    field_text = ", ".join(explicit_fields)
    raise ValueError(
        f"DatasetView requires canonical task_id when explicit {field_text} is provided."
    )


def _resolve_task_semantics(
    *,
    task_id: str | None,
    task_kind: str | None,
    target_kind: str | None,
) -> tuple[str | None, str | None]:
    canonical_task_kind, canonical_target_kind = _canonical_task_semantics(task_id)
    return canonical_task_kind or task_kind, canonical_target_kind or target_kind


def _schema_declared_field_names(schema: object) -> tuple[str, ...]:
    declared: list[str] = []
    for collection_name in ("coordinates", "columns"):
        collection = getattr(schema, collection_name, None)
        if not isinstance(collection, Sequence):
            continue
        for item in collection:
            field_name = getattr(item, "name", None)
            normalized = _normalize_optional_semantic(field_name)
            if normalized is not None and normalized not in declared:
                declared.append(normalized)
    return tuple(declared)


def _declared_metadata_field_names(
    owner: object,
    *,
    dataset_metadata: Any | None = None,
    manifest: DatasetManifest | None = None,
) -> tuple[str, ...]:
    declared: list[str] = []

    manifest_schema = getattr(manifest, "schema", None)
    if manifest_schema is not None:
        declared.extend(_schema_declared_field_names(manifest_schema))

    owner_manifest = getattr(owner, "manifest", None)
    owner_manifest_schema = getattr(owner_manifest, "schema", None)
    if owner_manifest_schema is not None:
        declared.extend(_schema_declared_field_names(owner_manifest_schema))

    for provider_name in ("manifest_schema", "get_manifest_schema"):
        provider = getattr(owner, provider_name, None)
        payload = provider() if callable(provider) else provider
        if payload is not None:
            declared.extend(_schema_declared_field_names(payload))

    metadata = (
        dataset_metadata
        if dataset_metadata is not None
        else getattr(owner, "dataset_metadata", None)
    )
    metadata_extra = getattr(metadata, "extra", None)
    if isinstance(metadata_extra, Mapping):
        metadata_fields = metadata_extra.get("metadata_fields")
        if isinstance(metadata_fields, Sequence) and not isinstance(metadata_fields, (str, bytes)):
            for field_name in metadata_fields:
                normalized = _normalize_optional_semantic(str(field_name))
                if normalized is not None:
                    declared.append(normalized)

    normalized_declared: list[str] = []
    for field_name in declared:
        normalized = _normalize_optional_semantic(field_name)
        if normalized is not None and normalized not in normalized_declared:
            normalized_declared.append(normalized)
    return tuple(normalized_declared)


def _sanitize_dataset_target_schema(
    target_schema: Mapping[str, object] | None,
) -> dict[str, object] | None:
    if target_schema is None:
        return None
    payload = {str(key): copy.deepcopy(value) for key, value in target_schema.items()}
    slots_payload = payload.get("slots")
    if isinstance(slots_payload, Mapping):
        concrete_layout: dict[str, object] = {}
        for slot_payload in slots_payload.values():
            if not isinstance(slot_payload, Mapping):
                continue
            concrete_field = str(slot_payload.get("concrete_field", "") or "").strip()
            if not concrete_field:
                continue
            if "shape" in slot_payload:
                concrete_layout[concrete_field] = copy.deepcopy(slot_payload["shape"])
                continue
            slot_metadata = {
                str(key): copy.deepcopy(value)
                for key, value in slot_payload.items()
                if str(key) != "concrete_field"
            }
            concrete_layout[concrete_field] = slot_metadata
        if concrete_layout:
            return concrete_layout
    payload.pop("task_id", None)
    payload.pop("task_kind", None)
    payload.pop("target_kind", None)
    return payload


def _extract_leakage_keys(
    target_schema: Mapping[str, object] | None,
) -> tuple[str, ...] | None:
    if target_schema is None:
        return None
    raw_keys = target_schema.get("leakage_keys")
    if raw_keys is None:
        return None
    if isinstance(raw_keys, str) and raw_keys == "":
        return None
    if not isinstance(raw_keys, Sequence) or isinstance(raw_keys, (str, bytes)):
        raise TypeError("DatasetView target_schema.leakage_keys must be a sequence of field names.")
    return normalize_leakage_fields(
        raw_keys,
        owner="DatasetView target_schema.leakage_keys",
    )


def _extract_target_field_bridge(
    target_schema: Mapping[str, object] | None,
) -> dict[str, str] | None:
    if target_schema is None:
        return None
    slots_payload = target_schema.get("slots")
    if not isinstance(slots_payload, Mapping):
        return None
    bridge: dict[str, str] = {}
    for semantic_field, slot_payload in slots_payload.items():
        if not isinstance(slot_payload, Mapping):
            raise TypeError("DatasetView target_schema.slots entries must be mappings.")
        canonical_field = str(semantic_field).strip()
        if not canonical_field:
            raise ValueError("DatasetView target_schema.slots keys must be non-empty field names.")
        concrete_field = str(slot_payload.get("concrete_field", "") or "").strip()
        if not concrete_field:
            raise ValueError(
                "DatasetView target_schema.slots entries must declare non-empty "
                "concrete_field values."
            )
        bridge[canonical_field] = concrete_field
    return bridge or None


def _resolve_dataset_binding_target_field_bridge(
    *,
    dataset_id: str | None,
    task_id: str | None,
    dataset_metadata: Any | None,
    metadata_rows: Sequence[dict[str, object]] | None,
    manifest_rows: Sequence[object] | None,
) -> dict[str, str] | None:
    resolved_dataset_id = str(dataset_id or "").strip()
    resolved_task_id = str(task_id or "").strip()
    if not resolved_dataset_id or not resolved_task_id:
        return None

    binding_candidates: list[str] = []

    def _remember_task(value: object) -> None:
        candidate = str(value or "").strip()
        if candidate and candidate not in binding_candidates:
            binding_candidates.append(candidate)

    for rows in (manifest_rows, metadata_rows):
        if rows is None:
            continue
        for row in rows:
            if isinstance(row, Mapping):
                _remember_task(row.get("task"))

    _remember_task(getattr(dataset_metadata, "task", None))
    metadata_extra = getattr(dataset_metadata, "extra", None)
    if isinstance(metadata_extra, Mapping):
        _remember_task(metadata_extra.get("task"))

    if not binding_candidates:
        return None
    if len(binding_candidates) > 1:
        raise ValueError(
            "DatasetView task metadata is ambiguous; expected exactly one non-empty "
            f"task name, got {binding_candidates}."
        )

    from octosense.datasets.core.task_binding import resolve_target_field_bridge_from_task_binding

    return resolve_target_field_bridge_from_task_binding(
        resolved_dataset_id,
        binding_candidates[0],
        owner=(
            "DatasetView execution target bridge "
            f"(dataset_id={resolved_dataset_id!r}, task_id={resolved_task_id!r})"
        ),
    )


def _resolve_sample_describe_tree(
    dataset: Any,
    sample_describe_tree: DescribeNode | dict[str, object] | None,
) -> DescribeNode:
    if sample_describe_tree is not None:
        return _ensure_named_node(sample_describe_tree, name="sample")

    for provider_name in ("sample_describe_tree", "get_sample_describe_tree"):
        provider = getattr(dataset, provider_name, None)
        if callable(provider):
            payload = provider()
            if isinstance(payload, (dict, DescribeNode)):
                return _ensure_named_node(payload, name="sample")

    return deferred_sample_describe_node(schema_source="dataset_view")


def _target_describe_node(
    *,
    target_kind: str | None,
    metadata_rows: Sequence[dict[str, object]] | None,
    label_mapping: dict[str, int] | None,
    target_schema: dict[str, object] | None,
) -> DescribeNode | None:
    if _target_kind_uses_label_mapping(target_kind):
        fields: dict[str, object] = {
            "kind": str(target_kind),
            "attached_axis": "sample",
        }
        if label_mapping is not None:
            fields["label_mapping"] = dict(label_mapping)
        if metadata_rows:
            fields["metadata_fields"] = sorted(metadata_rows[0].keys())
        return DescribeNode(kind="target", name="target", fields=fields)

    if _target_kind_uses_structured_schema(target_kind):
        schema_payload = dict(target_schema or {})
        return DescribeNode(
            kind="target",
            name="target",
            fields={
                "kind": str(target_kind),
                "attached_axis": "sample",
                "schema": schema_payload,
            },
        )

    return None


def build_dataset_describe_tree(
    *,
    dataset_id: str,
    variant: str | None,
    split: str,
    dataset: Any,
    task_id: str | None,
    task_kind: str | None = None,
    target_kind: str | None = None,
    label_mapping: dict[str, int] | None,
    target_schema: dict[str, object] | None,
    metadata_fields: Sequence[str] | None = None,
    metadata_rows: Sequence[dict[str, object]] | None = None,
    sample_describe_tree: DescribeNode | dict[str, object] | None = None,
) -> DescribeNode:
    """Build a metadata-only dataset description from identity and sample-schema nodes.

    Args:
        dataset_id (str): Registered dataset identifier.
        variant (str | None): Dataset configuration or representation variant identifier.
        split (str): Source partition to expose.
        dataset (Any): Backing dataset that supplies samples by integer position.
        task_id (str | None): Canonical task identifier attached to this view.
        task_kind (str | None): Task family when not resolved from the canonical task identifier.
        target_kind (str | None): Target semantic kind, such as a categorical label or coordinates.
        label_mapping (dict[str, int] | None): Mapping from human-readable class names to integer
            targets.
        target_schema (dict[str, object] | None): Dataset-local target layout and any declared
            binding metadata.
        metadata_fields (Sequence[str] | None): Names of sample metadata columns to describe.
        metadata_rows (Sequence[dict[str, object]] | None): Metadata records aligned with the
            selected sample positions.
        sample_describe_tree (DescribeNode | dict[str, object] | None): Sample description or
            deferred callable that produces one.
    """
    normalized_task_kind = _normalize_optional_semantic(task_kind)
    normalized_target_kind = _normalize_optional_semantic(target_kind)
    _validate_explicit_task_semantics(
        task_id=task_id,
        task_kind=normalized_task_kind,
        target_kind=normalized_target_kind,
    )
    task_kind, target_kind = _resolve_task_semantics(
        task_id=task_id,
        task_kind=normalized_task_kind,
        target_kind=normalized_target_kind,
    )
    fields: dict[str, object] = {
        "dataset_id": dataset_id,
        "variant": variant,
        "split": split,
        "task_id": task_id,
    }
    if task_kind is not None:
        fields["task_kind"] = task_kind
    if target_kind is not None:
        fields["target_kind"] = target_kind
    children: list[DescribeNode] = []
    dataset_metadata_node = _dataset_metadata_node(dataset)
    if dataset_metadata_node is not None:
        children.append(dataset_metadata_node)
    children.append(_resolve_sample_describe_tree(dataset, sample_describe_tree))
    if metadata_fields:
        children.append(
            DescribeNode(
                kind="metadata_fields",
                name="metadata_fields",
                fields={"fields": list(metadata_fields)},
            )
        )
    if _target_kind_uses_structured_schema(target_kind) and target_schema is None:
        target_schema_provider = getattr(dataset, "get_target_schema", None)
        if callable(target_schema_provider):
            target_schema = dict(target_schema_provider())
    target_node = _target_describe_node(
        target_kind=target_kind,
        metadata_rows=metadata_rows,
        label_mapping=label_mapping,
        target_schema=target_schema,
    )
    if target_node is not None:
        children.append(target_node)
    if target_schema is not None:
        children.append(
            DescribeNode(
                kind="target_schema",
                name="target_schema",
                fields={"fields": dict(target_schema)},
            )
        )
    return DescribeNode(
        kind="dataset_split",
        name=f"{dataset_id}[{split}]",
        fields=fields,
        children=tuple(children),
    )


def copy_dataset_metadata(
    dataset: object,
    *,
    sample_count: int | None = None,
    users: object = None,
) -> Any:
    """Deep-copy ``dataset_metadata`` while optionally overriding common fields."""

    metadata = getattr(dataset, "dataset_metadata", None)
    if metadata is None:
        return None
    copied = copy.deepcopy(metadata)
    if sample_count is not None and hasattr(copied, "sample_count"):
        copied.sample_count = int(sample_count)
    if hasattr(copied, "users"):
        copied.users = validate_user_ids(copied.users if users is None else users)
    return copied


def _sorted_unique(values: Sequence[object]) -> list[object]:
    unique_values = {value for value in values if value is not None}
    if not unique_values:
        return []
    if all(isinstance(value, bool) for value in unique_values):
        return list[object](sorted(value for value in unique_values if isinstance(value, bool)))
    if all(isinstance(value, int) for value in unique_values):
        return list[object](sorted(value for value in unique_values if isinstance(value, int)))
    if all(isinstance(value, float) for value in unique_values):
        return list[object](sorted(value for value in unique_values if isinstance(value, float)))
    if all(isinstance(value, str) for value in unique_values):
        return list[object](sorted(value for value in unique_values if isinstance(value, str)))
    return sorted(unique_values, key=lambda value: (type(value).__name__, str(value)))


def _metadata_unique_values(
    rows: Sequence[dict[str, object]],
    keys: Sequence[str],
) -> list[object]:
    values: list[object] = []
    for row in rows:
        for key in keys:
            value = row.get(key)
            if value is not None:
                values.append(value)
                break
    return _sorted_unique(values)


def _maybe_int_list(values: Sequence[object]) -> list[int]:
    coerced: list[int] = []
    for value in values:
        if isinstance(value, bool):
            continue
        if isinstance(value, int):
            coerced.append(int(value))
            continue
        if isinstance(value, str) and value.isdigit():
            coerced.append(int(value))
    return coerced


def _normalize_partition_field_names(fields: Sequence[str]) -> tuple[str, ...]:
    normalized: list[str] = []
    for field in fields:
        candidate = str(field).strip()
        if not candidate:
            continue
        if candidate not in normalized:
            normalized.append(candidate)
    return tuple(normalized or ["split"])


def _subset_dataset_metadata(
    dataset: object,
    *,
    rows: Sequence[dict[str, object]] | None,
    sample_count: int,
) -> Any:
    metadata = copy_dataset_metadata(dataset, sample_count=sample_count)
    if metadata is None:
        return None
    if sample_count == 0 and hasattr(metadata, "users"):
        metadata.users = []
    if not rows:
        return metadata

    metadata_extra = getattr(metadata, "extra", None)
    declared_identity_field = (
        metadata_extra.get("row_identity_field") if isinstance(metadata_extra, dict) else None
    )
    if declared_identity_field is not None:
        if not isinstance(declared_identity_field, str) or declared_identity_field not in {
            "subject_id",
            "user_id",
            "person_id",
        }:
            raise ValueError(f"Unsupported dataset row identity field: {declared_identity_field!r}")

    identity_values: list[int | str] = []
    for row in rows:
        # Bare source fields such as subject/user may denote classes or another
        # namespace. Adapters must explicitly project them to identity fields.
        identity_keys = (
            (str(declared_identity_field),)
            if declared_identity_field is not None
            else ("subject_id", "user_id", "person_id")
        )
        declared = [row[key] for key in identity_keys if key in row and row[key] is not None]
        validated = validate_user_ids(declared)
        if validated:
            first = validated[0]
            if any(type(value) is not type(first) or value != first for value in validated[1:]):
                raise ValueError("Conflicting user identity fields in dataset metadata row")
            identity_values.append(first)
    if identity_values and len(identity_values) != len(rows):
        raise ValueError("Partial user identities in dataset metadata rows")
    users = validate_user_ids(_sorted_unique(identity_values))
    rooms = _maybe_int_list(_metadata_unique_values(rows, ("room", "environment")))
    collection_dates = [
        str(value)
        for value in _metadata_unique_values(rows, ("date", "collection_date", "session_date"))
    ]

    if users and hasattr(metadata, "users"):
        metadata.users = list(users)
    if rooms and hasattr(metadata, "rooms"):
        metadata.rooms = list(rooms)
    if collection_dates and hasattr(metadata, "collection_dates"):
        metadata.collection_dates = list(collection_dates)
    if isinstance(metadata_extra, dict):
        summary_specs = metadata_extra.get("row_summary_fields")
        if isinstance(summary_specs, dict):
            row_summaries: dict[str, list[object]] = {}
            for summary_name, declared_keys in summary_specs.items():
                if not isinstance(summary_name, str):
                    continue
                keys: tuple[str, ...]
                if isinstance(declared_keys, str):
                    keys = (declared_keys,)
                elif isinstance(declared_keys, Sequence):
                    keys = tuple(str(key) for key in declared_keys)
                else:
                    continue
                values = _metadata_unique_values(rows, keys)
                if values:
                    row_summaries[summary_name] = list(values)
            if row_summaries:
                metadata_extra["row_summaries"] = row_summaries
    return metadata


class _SampleSource(Protocol):
    def __getitem__(self, index: int, /) -> tuple[RadioTensor, object]: ...


class DatasetView(Dataset[tuple[RadioTensor, Any]], Describable):
    """Metadata-first dataset view over a concrete sample source."""

    def __init__(
        self,
        dataset: _SampleSource,
        indices: Sequence[int],
        *,
        dataset_id: str | None = None,
        variant: str | None = None,
        split: str | None = None,
        task_id: str | None = None,
        label_mapping: dict[str, int] | None = None,
        target_schema: dict[str, object] | None = None,
        target_field_bridge: dict[str, str] | None = None,
        dataset_metadata: Any | None = None,
        load_request: DatasetLoadRequest | None = None,
        metadata_rows: Sequence[dict[str, object]] | None = None,
        manifest_rows: Sequence[object] | None = None,
        sample_describe_tree: (
            DescribeNode
            | dict[str, object]
            | Callable[[], DescribeNode | dict[str, object] | None]
            | None
        ) = None,
        _manifest: DatasetManifest | None = None,
    ) -> None:
        """Create an indexed view with aligned task, manifest, and population metadata.

        Construction does not decode sample signals. Structured manifest rows are
        deep-copied, as are metadata rows. Internal callers may provide an
        aligned manifest that already owns normalized records.
        """
        self.dataset = dataset
        self.indices = [int(index) for index in indices]
        self.dataset_id = dataset_id
        self.variant = variant
        self.split_name = split
        self._split_scheme: str | None = None
        if task_id is None:
            self.task_id = None
        else:
            normalized_task_id = str(task_id).strip()
            self.task_id = normalized_task_id or None
        self._label_mapping = dict(label_mapping) if label_mapping is not None else None
        self._target_field_bridge = (
            dict(target_field_bridge)
            if target_field_bridge is not None
            else _extract_target_field_bridge(target_schema)
        )
        self._leakage_keys = _extract_leakage_keys(target_schema)
        self._target_schema = _sanitize_dataset_target_schema(target_schema)
        self.load_request = load_request
        self._dataset_metadata = dataset_metadata
        self._metadata_rows = (
            [copy.deepcopy(dict(row)) for row in metadata_rows]
            if metadata_rows is not None
            else None
        )
        self._manifest_rows = (
            [copy.deepcopy(row) for row in manifest_rows] if manifest_rows is not None else None
        )
        if self._metadata_rows is not None and len(self._metadata_rows) != len(self.indices):
            raise ValueError(
                f"DatasetView metadata_rows length mismatch: expected {len(self.indices)}, "
                f"actual {len(self._metadata_rows)}"
            )
        if self._manifest_rows is not None and len(self._manifest_rows) != len(self.indices):
            raise ValueError(
                f"DatasetView manifest_rows length mismatch: expected {len(self.indices)}, "
                f"actual {len(self._manifest_rows)}"
            )
        if _manifest is not None and len(_manifest.records) != len(self.indices):
            raise ValueError(
                f"DatasetView manifest length mismatch: expected {len(self.indices)}, "
                f"actual {len(_manifest.records)}"
            )
        self._manifest = _manifest if _manifest is not None else self._build_manifest()
        self._has_structured_manifest = manifest_rows is not None or _manifest is not None
        self._sample_describe_tree_provider: (
            Callable[[], DescribeNode | dict[str, object] | None] | None
        ) = None
        if callable(sample_describe_tree):
            self._sample_describe_tree = None
            self._sample_describe_tree_provider = sample_describe_tree
        else:
            self._sample_describe_tree = (
                _ensure_named_node(sample_describe_tree, name="sample")
                if sample_describe_tree is not None
                else None
            )
        self._describe_tree_cache: DescribeNode | None = None

    @property
    def task_kind(self) -> str | None:
        """Resolve the task family from the canonical task identifier."""
        canonical_task_kind, _ = _canonical_task_semantics(self.task_id)
        return canonical_task_kind

    @property
    def target_kind(self) -> str | None:
        """Resolve target semantics from the canonical task identifier."""
        _, canonical_target_kind = _canonical_task_semantics(self.task_id)
        return canonical_target_kind

    def _build_manifest(self) -> DatasetManifest | None:
        rows: Sequence[object]
        if self._manifest_rows is not None:
            rows = self._manifest_rows
            source = "manifest_rows"
        else:
            if not self._metadata_rows or all(
                not (_RESERVED_ROW_KEYS & row.keys()) for row in self._metadata_rows
            ):
                return None
            rows = self._metadata_rows
            source = "metadata_rows"
        try:
            return DatasetManifest.from_rows(
                rows,
                dataset_id=self.dataset_id,
                variant=self.variant,
            )
        except (TypeError, ValueError) as exc:
            raise type(exc)(
                f"Invalid DatasetView {source} for "
                f"dataset_id={self.dataset_id!r}, variant={self.variant!r}: {exc}"
            ) from exc

    def __len__(self) -> int:
        """Return the number of samples exposed by this dataset."""
        return len(self.indices)

    def __getitem__(self, idx: int) -> tuple[RadioTensor, Any]:
        """Read the backing sample selected by the view position.

        Args:
            idx (int): Zero-based sample position in this dataset.
        """
        return self.dataset[self.indices[idx]]

    @property
    def load_request(self) -> DatasetLoadRequest | None:
        """Return the source selection independently of acquisition metadata."""
        return copy.deepcopy(self._load_request)

    @load_request.setter
    def load_request(self, request: DatasetLoadRequest | None) -> None:
        if request is not None:
            from octosense.datasets.base import DatasetLoadRequest

            if not isinstance(request, DatasetLoadRequest) or request.dataset_id != self.dataset_id:
                raise ValueError("load_request must be a DatasetLoadRequest for this dataset_id")
        self._load_request = copy.deepcopy(request)

    def save_spec(self, path: str | Path) -> Path:
        """Save the source request and exact ordered selection as dataset-only YAML.

        Rebuilds source metadata without decoding signals. Filtered and repeated
        selections are preserved; memory-only sources are rejected. Restore with
        ``datasets.load_spec(path, path=relocated_data_root)``.
        """
        from octosense.datasets.view_spec import save_view_spec

        return save_view_spec(self, path)

    @property
    def dataset_metadata(self) -> Any:
        """Return the dataset-level identity, acquisition, and population metadata."""
        if self._dataset_metadata is not None:
            return self._dataset_metadata
        return getattr(self.dataset, "dataset_metadata", None)

    @property
    def modalities(self) -> tuple[str, ...] | None:
        """Return declared signal modalities, or ``None`` when unspecified."""
        metadata_modalities = _normalize_modalities_payload(
            getattr(self.dataset_metadata, "modalities", None)
        )
        if metadata_modalities is not None:
            return metadata_modalities
        return _normalize_modalities_payload(getattr(self.dataset, "modalities", None))

    def get_labels(self) -> list[int]:
        """Return integer classification targets in dataset order."""
        if self.target_kind is not None and not _target_kind_uses_label_mapping(self.target_kind):
            raise AttributeError(
                "DatasetView.get_labels() is only available for categorical-label targets."
            )
        get_labels = getattr(self.dataset, "get_labels", None)
        if callable(get_labels):
            source_labels = get_labels()
            return [int(source_labels[index]) for index in self.indices]

        rows = self.metadata_rows()
        if len(rows) != len(self) or any("label" not in row for row in rows):
            raise AttributeError(
                "DatasetView.get_labels() requires underlying get_labels() or aligned "
                "metadata/manifest rows with an explicit 'label' field."
            )
        labels: list[int] = []
        for row in rows:
            label = row["label"]
            if isinstance(label, bool):
                labels.append(int(label))
            elif isinstance(label, int):
                labels.append(label)
            elif isinstance(label, float | str | bytes):
                labels.append(int(label))
            else:
                raise TypeError(
                    "DatasetView metadata label values must be int, float, str, or bytes; "
                    f"got {type(label)!r}."
                )
        return labels

    def with_label_mapping(self, label_mapping: Mapping[str, int]) -> DatasetView:
        """Return an equivalent view bound to an explicit categorical vocabulary.

        Neutral comparison manifests own the full protocol vocabulary even when
        a smoke selection observes only a subset of classes.  This method keeps
        the selected dataset indices and metadata unchanged while preserving
        that declared mapping for artifact materialization.
        """
        normalized: dict[str, int] = {}
        for name, index in label_mapping.items():
            if isinstance(index, bool) or not isinstance(index, int):
                raise TypeError("DatasetView label_mapping values must be integer class indices")
            normalized[str(name)] = int(index)
        clone = self._spawn(range(len(self)), split=self.split_name)
        clone._label_mapping = normalized
        return clone

    def get_label_mapping(self) -> dict[str, int]:
        """Return a copy of the mapping from class names to integer targets."""
        if self._label_mapping is not None:
            return dict(self._label_mapping)
        concat_children = getattr(self.dataset, "datasets", None)
        if isinstance(concat_children, Sequence):
            for child in concat_children:
                child_mapping = getattr(child, "get_label_mapping", None)
                if callable(child_mapping):
                    return dict(child_mapping())
        get_label_mapping = getattr(self.dataset, "get_label_mapping", None)
        if not callable(get_label_mapping):
            raise AttributeError("Underlying dataset does not expose get_label_mapping()")
        return dict(get_label_mapping())

    def get_target_schema(self) -> dict[str, object]:
        """Return the dataset-local target layout as a dictionary."""
        if self._target_schema is not None:
            return dict(self._target_schema)
        get_target_schema = getattr(self.dataset, "get_target_schema", None)
        if not callable(get_target_schema):
            raise AttributeError("Underlying dataset does not expose get_target_schema()")
        target_schema = get_target_schema()
        if not isinstance(target_schema, Mapping):
            raise TypeError(
                "Underlying dataset get_target_schema() must return a mapping describing "
                "dataset-local target layout."
            )
        sanitized = _sanitize_dataset_target_schema(target_schema)
        return dict(sanitized or {})

    def get_execution_target_bridge(self) -> dict[str, str] | None:
        """Resolve and return the dataset-to-task target field mapping, if declared."""
        if self._target_field_bridge is None:
            self._target_field_bridge = _resolve_dataset_binding_target_field_bridge(
                dataset_id=self.dataset_id,
                task_id=self.task_id,
                dataset_metadata=self.dataset_metadata,
                metadata_rows=self._metadata_rows,
                manifest_rows=self._manifest_rows,
            )
        if self._target_field_bridge is None:
            return None
        return dict(self._target_field_bridge)

    def get_leakage_keys(self) -> tuple[str, ...] | None:
        """Return declared metadata fields for leakage checks, or ``None``."""
        if self._leakage_keys is None:
            return None
        return tuple(self._leakage_keys)

    def metadata_rows(
        self, *, naming: Literal["canonical", "source"] = "canonical"
    ) -> list[dict[str, object]]:
        """Return ordered member metadata without decoding signals.

        The default shares names for equivalent adapter fields. Use
        `naming="source"` for original keys, types and provenance. Both sets
        of names are accepted by metadata filters.
        """
        if naming not in ("canonical", "source"):
            raise ValueError("metadata_rows naming must be canonical or source")
        rows = self._metadata_rows
        if rows is None:
            rows = self._manifest.metadata_rows() if self._manifest is not None else []
        else:
            rows = [copy.deepcopy(row) for row in rows]
        aliases = MEMBER_FIELD_ALIASES.get(self.dataset_id) if self.dataset_id else None
        if naming == "source" or not aliases:
            return rows
        return [project_member_fields(row, aliases) for row in rows]

    def _iter_query_rows(self) -> Iterator[dict[str, object]]:
        # Project one row at a time, supporting both source and canonical names in filters/leakage.
        rows = self._metadata_rows
        if rows is None:
            rows = self.metadata_rows(naming="source")
        aliases = MEMBER_FIELD_ALIASES.get(self.dataset_id) if self.dataset_id else None
        if not aliases:
            yield from rows
            return
        for row in rows:
            projected = project_member_fields(row, aliases, keep_source=True)
            for old, canonical in aliases.items():
                if old not in projected and canonical in projected:
                    projected[old] = projected[canonical]
            yield projected

    def audit_modalities(
        self,
        *,
        modalities: Sequence[str] | None = None,
        required_modalities: Sequence[str] | None = None,
    ) -> AvailabilityReport:
        """Inspect this view's modality files using adapter-owned path contracts.

        Args:
            modalities: Modalities to inspect, or the adapter's declared modalities.
            required_modalities: Modalities required for sample eligibility.

        Returns:
            AvailabilityReport: Selected sample verdicts, coverage, and exclusions.
                Unsupported adapter paths remain not inspected.

        Raises:
            ValueError: Identities or modality declarations are ambiguous.
        """
        from octosense.datasets.audit.adapters import audit_dataset_modalities

        return audit_dataset_modalities(
            self, modalities=modalities, required_modalities=required_modalities
        )

    def manifest_rows(self) -> list[object]:
        """Return independent copies of the structured manifest rows in view order."""
        if self._manifest_rows is not None:
            return [copy.deepcopy(row) for row in self._manifest_rows]
        if self._manifest is not None:
            return list(self._manifest.manifest_rows())
        return []

    def sample_describe_tree(self) -> DescribeNode:
        """Describe the sample representation from metadata without decoding a sample."""
        if self._sample_describe_tree is None:
            payload = (
                self._sample_describe_tree_provider()
                if self._sample_describe_tree_provider is not None
                else None
            )
            self._sample_describe_tree = _resolve_sample_describe_tree(self.dataset, payload)
            self._describe_tree_cache = None
        return self._sample_describe_tree

    def _spawn(
        self,
        positions: Sequence[int],
        *,
        split: str | None = None,
    ) -> DatasetView:
        selected_positions = [int(position) for position in positions]
        new_indices = [self.indices[position] for position in selected_positions]
        new_rows = None
        if self._metadata_rows is not None:
            new_rows = [self._metadata_rows[position] for position in selected_positions]
        new_manifest_rows = None
        if self._manifest_rows is not None:
            new_manifest_rows = [self._manifest_rows[position] for position in selected_positions]
        manifest = (
            self._manifest.select_positions(selected_positions)
            if self._manifest is not None
            else None
        )
        new_metadata = _subset_dataset_metadata(
            self,
            rows=new_rows,
            sample_count=len(new_indices),
        )
        spawned = DatasetView(
            self.dataset,
            new_indices,
            dataset_id=self.dataset_id,
            variant=self.variant,
            split=self.split_name if split is None else split,
            task_id=self.task_id,
            label_mapping=self._label_mapping,
            target_schema=self._target_schema,
            target_field_bridge=self._target_field_bridge,
            dataset_metadata=new_metadata,
            load_request=self._load_request,
            _manifest=manifest,
            sample_describe_tree=(
                self._sample_describe_tree
                if self._sample_describe_tree is not None
                else self._sample_describe_tree_provider
            ),
        )
        # These rows are already owned by the parent. Only exports and callbacks need copies.
        spawned._metadata_rows = new_rows
        spawned._manifest_rows = new_manifest_rows
        spawned._has_structured_manifest = self._has_structured_manifest
        if spawned._leakage_keys is None and self._leakage_keys is not None:
            spawned._leakage_keys = self._leakage_keys
        if split is None:
            spawned._split_scheme = self._split_scheme
        return spawned

    def select(self, positions: Sequence[int]) -> DatasetView:
        """Create a view of ordered positions relative to this view, retaining repetitions.

        Args:
            positions (Sequence[int]): Positions to select from the current record order.
        """
        return self._spawn(positions)

    def split_by_sample_ids(
        self,
        sample_ids_by_split: Mapping[str, Sequence[object]],
        *,
        sample_id_field: str = "sample_id",
    ) -> dict[str, DatasetView]:
        """Create ordered split views from a neutral manifest without reading samples.

        IDs must identify every requested member exactly once.  This is deliberately
        metadata-only so a framework pipeline never writes or shares transformed
        features while applying a comparison split.
        """
        rows = self._iter_query_rows()
        positions_by_id: dict[str, int] = {}
        for position, row in enumerate(rows):
            value = row.get(sample_id_field)
            if value is None:
                raise ValueError(
                    f"Dataset metadata is missing {sample_id_field!r} at position {position}"
                )
            sample_id = str(value)
            if sample_id in positions_by_id:
                raise ValueError(f"Dataset metadata contains duplicate sample ID {sample_id!r}")
            positions_by_id[sample_id] = position
        selected: set[str] = set()
        views: dict[str, DatasetView] = {}
        for split_name, raw_ids in sample_ids_by_split.items():
            if not isinstance(split_name, str) or not split_name.strip():
                raise ValueError(f"Split names must be non-empty strings, got {split_name!r}.")
            if not isinstance(raw_ids, Sequence) or isinstance(raw_ids, (str, bytes, bytearray)):
                raise TypeError(
                    f"Split {split_name!r} membership must be a sequence of sample IDs."
                )
            ids = [str(value) for value in raw_ids]
            if len(ids) != len(set(ids)):
                raise ValueError(f"Split {split_name!r} contains duplicate sample IDs")
            overlap = selected.intersection(ids)
            if overlap:
                raise ValueError(
                    f"Neutral split manifest overlaps on sample ID {sorted(overlap)[0]!r}"
                )
            missing = [sample_id for sample_id in ids if sample_id not in positions_by_id]
            if missing:
                raise ValueError(
                    f"Neutral split manifest references missing sample ID {missing[0]!r}"
                )
            selected.update(ids)
            views[split_name] = self._spawn(
                [positions_by_id[sample_id] for sample_id in ids],
                split=split_name,
            )
        return views

    def limit(self, max_samples: int | None) -> DatasetView:
        """Return a sample-limited view without touching dataset internals."""

        if max_samples is None:
            return self
        limit = int(max_samples)
        if limit <= 0:
            raise ValueError("DatasetView.limit(...) expects a positive integer.")
        if len(self) <= limit:
            return self
        return self.select(range(limit))

    def split(
        self,
        scheme: str | os.PathLike[str] | Mapping[str, Any] | None = None,
    ) -> dict[str, DatasetView]:
        """Partition this view using a named or explicitly defined split protocol.

        Args:
            scheme (str | os.PathLike[str] | Mapping[str, Any] | None): Builtin split
                scheme name, ``'all'``, the dataset default (``None``), a ``Path`` to a
                ``.parquet``/``.yaml``/``.json`` split definition, or an inline protocol
                mapping with ``"strategy"``. Assign explicit in-memory members with
                :meth:`split_by_sample_ids`.
        """
        from octosense.datasets.splits import apply_split

        return apply_split(self, scheme)

    def get_split(
        self,
        split_name: str,
        *,
        split_field: str | None = None,
        candidate_fields: Sequence[str] = ("split",),
    ) -> DatasetView:
        """Select rows assigned to the requested normalized split name.

        Args:
            split_name (str): Name of the source partition or declared evaluation list.
            split_field (str | None): Explicit metadata field containing the split assignment.
            candidate_fields (Sequence[str]): Split fields to consider when ``split_field`` is
                omitted.
        """
        normalized_split_name = _normalize_split_name(split_name)
        partition_fields = _normalize_partition_field_names(
            (split_field,) if split_field is not None else candidate_fields
        )
        positions = self._resolve_split_positions(
            normalized_split_name,
            split_field=split_field,
            partition_fields=partition_fields,
        )
        return self._spawn(positions, split=normalized_split_name)

    def available_split_names(
        self,
        *,
        candidate_fields: Sequence[str] = ("split",),
    ) -> tuple[str, ...]:
        """Return declared split values without materializing samples.

        This is intentionally metadata-only so a canonical runner can discover
        official named evaluation views without loading their signal tensors.
        """
        partition_fields = _normalize_partition_field_names(candidate_fields)
        rows = self._metadata_rows if self._metadata_rows is not None else self.metadata_rows()
        names: list[str] = []
        for row in rows:
            partitions = row.get("partitions")
            values: list[object] = []
            if isinstance(partitions, dict):
                values.extend(partitions.get(field) for field in partition_fields)
            if "split" in partition_fields:
                values.extend((row.get("split"), row.get("assigned_split")))
            for value in values:
                if value in {None, ""}:
                    continue
                normalized = _normalize_split_name(str(value))
                if normalized not in names:
                    names.append(normalized)
        return tuple(names)

    def _resolve_split_positions(
        self,
        normalized_split_name: str,
        *,
        split_field: str | None,
        partition_fields: tuple[str, ...],
        max_samples: int | None = None,
    ) -> list[int]:
        limit: int | None = None
        if max_samples is not None:
            limit = int(max_samples)
            if limit <= 0:
                raise ValueError(
                    "DatasetView split materialization expects a positive max_samples."
                )

        if self._manifest is not None:
            manifest_positions = self._manifest.split_positions(
                normalized_split_name,
                split_field=split_field,
                candidate_fields=partition_fields,
            )
            if manifest_positions:
                return manifest_positions if limit is None else manifest_positions[:limit]

        rows = self._metadata_rows if self._metadata_rows is not None else self.metadata_rows()
        if not rows:
            raise ValueError(
                "DatasetView.get_split(...) requires metadata_rows or manifest_rows "
                "with split assignments."
            )

        positions: list[int] = []
        for index, row in enumerate(rows):
            row_partitions = row.get("partitions")
            if isinstance(row_partitions, dict) and any(
                row_partitions.get(field_name) == normalized_split_name
                for field_name in partition_fields
            ):
                positions.append(index)
            elif "split" in partition_fields and (
                row.get("split") == normalized_split_name
                or row.get("assigned_split") == normalized_split_name
            ):
                positions.append(index)
            if limit is not None and len(positions) >= limit:
                break
        if positions:
            return positions

        available_field_names: set[str] = set()
        for row in rows:
            row_partitions = row.get("partitions")
            if isinstance(row_partitions, dict):
                available_field_names.update(str(key) for key in row_partitions)
            available_field_names.update(key for key in ("split", "assigned_split") if key in row)
        available_fields = sorted(available_field_names)
        raise SplitNotFoundError(
            f"Split '{normalized_split_name}' is not available in this DatasetView. "
            f"Available partition fields: {available_fields}"
        )

    def filter(
        self,
        predicate: Callable[[dict[str, object]], bool] | None = None,
        **equals: object,
    ) -> DatasetView:
        """Create a view from metadata rows matching a predicate and equality constraints.

        Args:
            predicate (Callable[[dict[str, object]], bool] | None): Optional row predicate applied
                together with equality conditions.
            equals (object): Metadata field/value equality conditions combined with logical AND.

        Returns:
            DatasetView: A selection preserving the order of matching rows.

        Raises:
            ValueError: This view has no explicit metadata rows for filtering.
        """
        if self._metadata_rows is None and self._manifest is None:
            raise ValueError(
                "DatasetView.filter(...) requires metadata_rows. "
                "Build the view with machine-readable metadata first."
            )
        positions = compile_metadata_filter(predicate=predicate, **equals).select_positions(
            self._iter_query_rows()
        )
        return self.select(positions)

    def select_input(
        self,
        modality: str,
        *,
        node_id: int | None = None,
    ) -> Dataset[tuple[RadioTensor, Any]]:
        """Project a named structured input through the backing dataset projection hook.

        Args:
            modality (str): Signal modality selected from the declared configuration.
            node_id (int | None): Optional sensor-node identifier within the selected modality.
        """
        if not self._has_structured_manifest:
            raise AttributeError("DatasetView.select_input(...) requires structured manifest_rows.")
        projector = getattr(self.dataset, "project_input", None)
        if not callable(projector):
            raise AttributeError(
                "Underlying dataset does not expose project_input(...). "
                "This view is not a session-level multimodal dataset."
            )

        projected_dataset = projector(
            self.manifest_rows(),
            modality=modality,
            node_id=node_id,
        )
        if not isinstance(projected_dataset, Dataset):
            raise TypeError(
                f"project_input(...) must return a Dataset, got {type(projected_dataset)!r}"
            )
        if not isinstance(projected_dataset, Sized):
            raise TypeError("project_input(...) must return a sized Dataset.")

        label_mapping = dict(self._label_mapping) if self._label_mapping is not None else None
        get_label_mapping = getattr(projected_dataset, "get_label_mapping", None)
        if callable(get_label_mapping):
            label_mapping = dict(get_label_mapping())

        metadata_rows_provider = getattr(projected_dataset, "metadata_rows", None)
        manifest_rows_provider = getattr(projected_dataset, "manifest_rows", None)
        sample_describe_tree_provider = getattr(projected_dataset, "sample_describe_tree", None)
        target_schema_provider = getattr(projected_dataset, "get_target_schema", None)
        dataset_metadata = getattr(projected_dataset, "dataset_metadata", None)

        projected_metadata_rows = (
            metadata_rows_provider() if callable(metadata_rows_provider) else None
        )
        projected_manifest_rows = (
            manifest_rows_provider() if callable(manifest_rows_provider) else None
        )
        target_schema = (
            dict(target_schema_provider())
            if callable(target_schema_provider)
            else self._target_schema
        )
        sample_describe_tree = (
            sample_describe_tree_provider
            if callable(sample_describe_tree_provider)
            else self._sample_describe_tree
        )
        return DatasetView(
            projected_dataset,
            list(range(len(projected_dataset))),
            dataset_id=self.dataset_id,
            variant=self.variant,
            split=self.split_name,
            task_id=self.task_id,
            label_mapping=label_mapping,
            target_schema=target_schema,
            target_field_bridge=self._target_field_bridge,
            dataset_metadata=dataset_metadata,
            load_request=getattr(projected_dataset, "load_request", None),
            metadata_rows=projected_metadata_rows,
            manifest_rows=projected_manifest_rows,
            sample_describe_tree=sample_describe_tree,
        )

    def partition(
        self,
        predicate: Callable[[dict[str, object]], bool] | None = None,
        *,
        matched_split_name: str | None = None,
        remainder_split_name: str | None = None,
        **equals: object,
    ) -> tuple[DatasetView, DatasetView]:
        """Return ``(matched, remainder)`` in this view's existing row order.

        The second view contains rows that do not match the predicate/equalities.
        This checks one partition, not an externally assembled split manifest.
        Split names set the returned views' ``split`` attributes; they do not
        rewrite existing ``split`` fields in ``metadata_rows()``. When exporting
        a new split, assign the output split from the corresponding view's role.
        """
        if self._metadata_rows is None and self._manifest is None:
            raise ValueError(
                "DatasetView.partition(...) requires metadata_rows. "
                "Build the view with machine-readable metadata first."
            )
        matched_positions, remainder_positions = partition_positions(
            self._iter_query_rows(),
            predicate=predicate,
            **equals,
        )
        return (
            self._spawn(matched_positions, split=matched_split_name),
            self._spawn(remainder_positions, split=remainder_split_name),
        )

    def group_split(
        self,
        group_by: str,
        *,
        ratio: float = 0.8,
        left_values: Sequence[object] | None = None,
        right_values: Sequence[object] | None = None,
        left_split_name: str | None = None,
        right_split_name: str | None = None,
    ) -> tuple[DatasetView, DatasetView]:
        """Partition this view by disjoint metadata groups while retaining aligned records.

        Args:
            group_by (str): Metadata field whose values define indivisible sample groups.
            ratio (float): Fraction of deterministically ordered groups assigned to the left side.
            left_values (Sequence[object] | None): Explicit groups assigned to the left side;
                omission infers the complement.
            right_values (Sequence[object] | None): Explicit groups assigned to the right side;
                omission infers the complement.
            left_split_name (str | None): Optional name assigned to the left output view.
            right_split_name (str | None): Optional name assigned to the right output view.
        """
        if self._metadata_rows is None:
            raise ValueError(
                "DatasetView.group_split(...) requires metadata_rows. "
                "Build the view with machine-readable metadata first."
            )
        if not group_by:
            raise ValueError("group_by must not be empty")
        normalized_left_values = tuple(left_values) if left_values is not None else None
        normalized_right_values = tuple(right_values) if right_values is not None else None
        result = resolve_group_split(
            list(self._iter_query_rows()),
            plan=GroupSplitPlan(
                fields=(group_by,),
                ratio=ratio,
                left_values=normalized_left_values,
                right_values=normalized_right_values,
            ),
        )
        return (
            self._spawn(result.left_positions, split=left_split_name),
            self._spawn(result.right_positions, split=right_split_name),
        )

    def metadata_overlap(
        self,
        other: DatasetView | object,
        *,
        fields: Sequence[str] | None = None,
    ) -> OverlapSummary:
        """Return shared field values between this view and ``other``.

        Both operands are explicit metadata-backed views; this method does not
        infer a complementary split. Comparing a root view with its own subset
        reports their shared values, not overlap between that subset and the
        remaining samples. For a split audit, compare the two split views.
        The result is an :class:`OverlapSummary` (a ``dict`` subclass) mapping
        each requested field to its shared non-null values, while exposing
        ``.determined`` and ``.undetermined`` so missing (``None``) identities
        on both sides are distinguishable from confirmed disjointness.
        No RF samples are read.
        """
        if self._metadata_rows is None:
            raise ValueError(
                "DatasetView.metadata_overlap(...) requires metadata_rows on the left view."
            )
        other_provider = getattr(other, "metadata_rows", None)
        if not callable(other_provider):
            raise TypeError(
                "metadata_overlap(...) expects another metadata-aware dataset view or "
                "split handle exposing metadata_rows()."
            )
        other_rows = (
            list(other._iter_query_rows()) if isinstance(other, DatasetView) else other_provider()
        )
        resolved_fields = tuple(fields) if fields is not None else self.get_leakage_keys()
        if not resolved_fields:
            raise ValueError(
                "DatasetView.metadata_overlap(...) requires explicit fields or task-binding "
                "leakage_keys in target_schema."
            )
        left_declared_fields = _declared_metadata_field_names(
            self.dataset,
            dataset_metadata=self.dataset_metadata,
            manifest=self._manifest,
        )
        other_declared_fields = _declared_metadata_field_names(other)
        if isinstance(other, DatasetView):
            other_declared_fields = _declared_metadata_field_names(
                other.dataset,
                dataset_metadata=other.dataset_metadata,
                manifest=other._manifest,
            )
        return summarize_metadata_overlap(
            list(self._iter_query_rows()),
            other_rows,
            fields=resolved_fields,
            left_declared_fields=left_declared_fields,
            right_declared_fields=other_declared_fields,
        )

    def _describe_selection(self) -> DescribeNode:
        # len(self) describes the selection even if the source metadata still
        # describes a full recording collection. Never query rows or samples.
        display_split = self.split_name or "all"
        fields: dict[str, object] = {"dataset_id": self.dataset_id, "split": display_split}
        if self.variant is not None:
            fields["variant"] = self.variant
        request = self._load_request
        if request is not None:
            if request.representation is not None:
                fields["representation"] = request.representation
            if request.sensor is not None:
                fields["sensor"] = request.sensor
            # These public selectors distinguish signals or source populations
            # within the same variant. Cache paths and loader options do not.
            for key in (
                "source_format",
                "radar_source",
                "node_id",
                "node_ids",
                "part",
            ):
                if request.options.get(key) is not None:
                    fields[key] = copy.deepcopy(request.options[key])
        fields["sample_count"] = len(self)
        modalities = self.modalities or (request.modalities if request is not None else ())
        if modalities:
            fields["modalities"] = list(modalities)
        if self.task_id is not None:
            fields["task_id"] = self.task_id
        if self.target_kind is not None:
            fields["target_kind"] = self.target_kind

        metadata = self.dataset_metadata
        for field in ("center_freq", "bandwidth", "nominal_sample_rate", "estimated_sample_rate"):
            value = getattr(metadata, field, None)
            if value is not None:
                fields[field] = value
        return DescribeNode(
            kind="dataset_view", name=f"{self.dataset_id}[{display_split}]", fields=fields
        )

    def describe_tree(self, *, detailed: bool = False) -> DescribeNode:
        """Describe this selection without decoding a sample.

        The default tree uses the same field names as the view and its typed
        acquisition metadata. Unknown optional values are omitted. Use
        `metadata_rows()` for members, `get_target_schema()` for targets, or
        `detailed=True` to inspect the full adapter diagnostic tree.
        """
        if self.dataset_id is None:
            raise ValueError("DatasetView.describe_tree() requires dataset_id context.")
        if not detailed:
            return self._describe_selection()
        if self._describe_tree_cache is None:
            resolved_label_mapping = self._label_mapping
            if resolved_label_mapping is None and _target_kind_uses_label_mapping(self.target_kind):
                resolved_label_mapping = self.get_label_mapping()
            self._describe_tree_cache = build_dataset_describe_tree(
                dataset_id=self.dataset_id,
                variant=self.variant,
                split=self.split_name or "all",
                dataset=self,
                task_id=self.task_id,
                task_kind=self.task_kind,
                target_kind=self.target_kind,
                label_mapping=resolved_label_mapping,
                target_schema=self._target_schema,
                metadata_fields=(
                    sorted(self._metadata_rows[0].keys()) if self._metadata_rows else None
                ),
                metadata_rows=self._metadata_rows,
                sample_describe_tree=(
                    self._sample_describe_tree
                    if self._sample_describe_tree is not None
                    else deferred_sample_describe_node(schema_source="dataset_view")
                ),
            ).with_kind("dataset_view")
        return self._describe_tree_cache
