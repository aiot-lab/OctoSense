"""Canonical IO-owned semantic axis schemas."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, TypedDict

from octosense.core.describe import Describable, DescribeNode
from octosense.io.semantics.vocabulary import (
    ensure_lower_snake_identifier,
    resolve_semantic_entry,
)

__all__ = ["AxisMetadata", "AxisSchema"]


def _axis_names(values: object) -> list[str]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Iterable):
        raise TypeError("Expected an iterable of names")
    names = list(values)
    if not all(isinstance(name, str) for name in names):
        raise TypeError("Expected string names")
    if any(not name.strip() for name in names):
        raise ValueError("Names must not be empty or whitespace-only")
    return names


@dataclass(frozen=True)
class AxisMetadata:
    """Metadata describing one tensor axis."""

    name: str
    unit: str | None = None
    description: str = ""
    semantic_id: str | None = None
    axis_role: str | None = None
    code: str | None = None
    kind: str | None = None
    category: str | None = None
    status: str | None = None


@dataclass(frozen=True)
class AxisSchema(Describable):
    """Ordered tensor-axis semantics owned by ``octosense.io``."""

    axes: tuple[str, ...]
    axis_metadata: dict[str, AxisMetadata] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "axes", tuple(_axis_names(self.axes)))
        self.validate()

    def validate(self) -> None:
        """Check stored axis declarations and metadata without changing the schema."""
        _axis_names(self.axes)
        if len(self.axes) != len(set(self.axes)):
            duplicates = [axis for axis in self.axes if self.axes.count(axis) > 1]
            raise ValueError(f"Duplicate axis names: {duplicates}")
        extra_keys = set(self.axis_metadata) - set(self.axes)
        if extra_keys:
            raise ValueError(f"Metadata keys not in axes: {extra_keys}")

    def has_axis(self, name: str) -> bool:
        """Test whether a stored axis name or unambiguous semantic ID exists.

        Raises:
            ValueError: If a semantic ID identifies more than one stored axis.
        """
        return self._resolve_axis_name(name) is not None

    def index(self, name: str) -> int:
        """Return the positional index of an axis name or semantic ID.

        Args:
            name (str): Exact stored name or uniquely matching semantic ID.

        Returns:
            int: Zero-based dimension index in storage order.

        Raises:
            ValueError: If the axis is absent or the semantic ID is ambiguous.
        """
        return self.axes.index(self.resolve_axis_name(name))

    def resolve_axis_name(self, name: str) -> str:
        """Resolve a local name or unique semantic ID to its storage-axis name."""
        resolved_name = self._resolve_axis_name(name)
        if resolved_name is not None:
            return resolved_name
        suggestion = self.suggest_axis_name(name)
        if suggestion is not None:
            raise ValueError(
                f"Axis '{name}' not found in schema. Use canonical axis '{suggestion}' instead. "
                f"Available axes: {self.axes}"
            )
        raise ValueError(f"Axis '{name}' not found in schema. Available axes: {self.axes}")

    def get_metadata(self, name: str) -> AxisMetadata | None:
        """Return metadata for a named axis, or ``None`` if none is available.

        Raises:
            ValueError: If a semantic ID matches multiple axis instances.
        """
        resolved_name = self._resolve_axis_name(name)
        if resolved_name is None:
            return None
        return self.axis_metadata.get(resolved_name)

    def __len__(self) -> int:
        """Return the number of named tensor dimensions."""
        return len(self.axes)

    def to_dict(self) -> dict[str, object]:
        """Serialize axis order and semantic metadata into a plain mapping."""
        return {
            "axes": list(self.axes),
            "axis_metadata": {
                key: {
                    "name": value.name,
                    "unit": value.unit,
                    "description": value.description,
                    "semantic_id": value.semantic_id,
                    "axis_role": value.axis_role,
                    "code": value.code,
                    "kind": value.kind,
                    "category": value.category,
                    "status": value.status,
                }
                for key, value in self.axis_metadata.items()
            },
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> AxisSchema:
        """Restore a schema from its serialized axis and metadata mapping.

        Args:
            payload (dict): Mapping containing ``axes`` and optional ``axis_metadata``.

        Returns:
            AxisSchema: Schema preserving the supplied dimension order.

        Raises:
            KeyError: If required axis or metadata fields are missing.
        """
        axes = tuple(_axis_names(payload["axes"]))
        definitions = payload.get("axis_metadata", {})
        if not isinstance(definitions, Mapping):
            raise TypeError("axis_metadata must be a mapping")
        axis_metadata = {
            key: AxisMetadata(
                name=value["name"],
                unit=value["unit"],
                description=value["description"],
                semantic_id=value.get("semantic_id"),
                axis_role=value.get("axis_role"),
                code=value.get("code"),
                kind=value.get("kind"),
                category=value.get("category"),
                status=value.get("status"),
            )
            for key, value in definitions.items()
        }
        return cls(axes=axes, axis_metadata=axis_metadata)

    def suggest_axis_name(self, typo: str) -> str | None:
        """Suggest a stored axis name for a synonym or sufficiently close spelling.

        Args:
            typo (str): Candidate axis spelling, compared case-insensitively.

        Returns:
            str or None: Recognized synonym or closest name under the edit-distance
            threshold; ``None`` if no candidate is close enough.
        """
        if not self.axes:
            return None

        typo_lower = typo.lower()
        synonyms = {
            "transmit": "tx",
            "transmitter": "tx",
            "receive": "rx",
            "receiver": "rx",
            "subcarrier": "subc",
            "frequency": "freq",
            "antenna": "ant",
        }
        if typo_lower in synonyms and synonyms[typo_lower] in self.axes:
            return synonyms[typo_lower]

        def levenshtein_distance(s1: str, s2: str) -> int:
            if len(s1) < len(s2):
                return levenshtein_distance(s2, s1)
            if len(s2) == 0:
                return len(s1)
            previous_row = list(range(len(s2) + 1))
            for i, c1 in enumerate(s1):
                current_row = [i + 1]
                for j, c2 in enumerate(s2):
                    insertions = previous_row[j + 1] + 1
                    deletions = current_row[j] + 1
                    substitutions = previous_row[j] + (c1 != c2)
                    current_row.append(min(insertions, deletions, substitutions))
                previous_row = current_row
            return previous_row[-1]

        distances = [(axis, levenshtein_distance(typo_lower, axis.lower())) for axis in self.axes]
        distances.sort(key=lambda item: item[1])
        closest_axis, min_distance = distances[0]
        threshold = max(2, max(len(typo), len(closest_axis)) * 0.6)
        if min_distance <= threshold:
            return closest_axis
        return None

    def describe_tree(self) -> DescribeNode:
        """Describe ordered axes and available semantic metadata as a tree."""
        return DescribeNode(
            kind="axis_schema",
            name="axis_schema",
            fields={"axes": list(self.axes)},
            children=tuple(
                DescribeNode(
                    kind="axis",
                    name=axis_name,
                    fields={
                        key: value
                        for key, value in {
                            "unit": metadata.unit,
                            "description": metadata.description or None,
                            "semantic_id": metadata.semantic_id,
                            "axis_role": metadata.axis_role,
                            "code": metadata.code,
                            "category": metadata.category,
                            "status": metadata.status,
                        }.items()
                        if value is not None
                    },
                )
                for axis_name in self.axes
                for metadata in [self.axis_metadata.get(axis_name)]
                if metadata is not None
            ),
        )

    def _resolve_axis_name(self, name: str) -> str | None:
        if name in self.axes:
            return name
        matches = [
            axis_name
            for axis_name in self.axes
            if (metadata := self.axis_metadata.get(axis_name)) is not None
            and metadata.semantic_id == name
        ]
        if len(matches) > 1:
            raise ValueError(
                f"Ambiguous semantic axis '{name}' matches multiple axes: {matches}. "
                "Use an explicit axis instance name."
            )
        return matches[0] if matches else None


class _SchemaDiff(TypedDict):
    added_axes: list[str]
    removed_axes: list[str]
    reordered: bool
    renamed_axes: list[tuple[str, str]]


def _axis_identity(schema: AxisSchema, axis_name: str) -> str:
    metadata = schema.axis_metadata.get(axis_name)
    semantic_id = metadata.semantic_id if metadata is not None else None
    return semantic_id or axis_name


def _axis_identity_sequence(schema: AxisSchema) -> tuple[str, ...]:
    return tuple(_axis_identity(schema, axis_name) for axis_name in schema.axes)


def _axis_names_by_identity(schema: AxisSchema) -> dict[str, str]:
    return {_axis_identity(schema, axis_name): axis_name for axis_name in schema.axes}


def _collect_axes_missing_from(source: AxisSchema, target: AxisSchema) -> list[str]:
    target_identities = set(_axis_identity_sequence(target))
    missing: list[str] = []
    seen: set[str] = set()
    for axis_name in source.axes:
        identity = _axis_identity(source, axis_name)
        if identity in target_identities or identity in seen:
            continue
        missing.append(axis_name)
        seen.add(identity)
    return missing


def _collect_axis_export_renames(a: AxisSchema, b: AxisSchema) -> list[tuple[str, str]]:
    names_a = _axis_names_by_identity(a)
    names_b = _axis_names_by_identity(b)
    renames: list[tuple[str, str]] = []
    seen: set[str] = set()
    for identity in _axis_identity_sequence(a):
        if identity in seen or identity not in names_b:
            continue
        seen.add(identity)
        old_name = names_a[identity]
        new_name = names_b[identity]
        if old_name != new_name:
            renames.append((old_name, new_name))
    return renames


def compare_schema(a: AxisSchema, b: AxisSchema) -> _SchemaDiff:
    """Compare axis identities and exported names between two schemas."""
    identities_a = _axis_identity_sequence(a)
    identities_b = _axis_identity_sequence(b)
    return {
        "added_axes": _collect_axes_missing_from(b, a),
        "removed_axes": _collect_axes_missing_from(a, b),
        "reordered": identities_a != identities_b and set(identities_a) == set(identities_b),
        "renamed_axes": _collect_axis_export_renames(a, b),
    }


def build_axis_schema(
    axes: Sequence[str],
    *,
    semantic_registry: Mapping[str, Any],
) -> AxisSchema:
    """Resolve semantic axis declarations into an ordered axis schema."""
    if isinstance(axes, (str, bytes)):
        raise TypeError("Expected an iterable of axis declarations")
    axis_entries = {
        entry.semantic_id: entry
        for entry in semantic_registry.values()
        if getattr(entry, "kind", None) == "axis"
    }

    resolved_axes: list[tuple[str, Any]] = []
    for axis in axes:
        if not isinstance(axis, str):
            raise TypeError("Axis declarations must be strings")
        raw_axis = axis.strip()
        semantic_entry = axis_entries.get(raw_axis)
        if semantic_entry is None:
            semantic_entry = _resolve_axis_entry(raw_axis, semantic_registry=semantic_registry)
        if semantic_entry is None:
            canonical_name = ensure_lower_snake_identifier(
                raw_axis,
                label="axis schema axis",
            )
            resolved_axes.append((canonical_name, None))
            continue
        resolved_axes.append((semantic_entry.preferred_name, semantic_entry))

    canonical_axes = tuple(axis_name for axis_name, _ in resolved_axes)
    axis_metadata = {
        axis_name: AxisMetadata(
            name=axis_name,
            unit=entry.unit,
            description=entry.description or "",
            semantic_id=entry.semantic_id,
            axis_role=_infer_axis_role(entry),
            code=entry.code,
            kind=entry.kind,
            category=entry.category,
            status=entry.status,
        )
        for axis_name, entry in resolved_axes
        if entry is not None
    }
    return AxisSchema(
        axes=canonical_axes,
        axis_metadata=axis_metadata,
    )


def _resolve_axis_entry(
    value: str,
    *,
    semantic_registry: Mapping[str, Any],
) -> Any | None:
    return resolve_semantic_entry(
        str(value).strip(),
        semantic_registry=semantic_registry,
        kind="axis",
    )


def _infer_axis_role(entry: Any) -> str | None:
    category = getattr(entry, "category", None)
    semantic_id = getattr(entry, "semantic_id", None)
    if semantic_id == "octo.common.axis.time":
        return "temporal"
    if category in {"temporal", "time_sample", "waveform_sample"}:
        return "temporal"
    if category in {"frequency_bin", "delay_bin"}:
        return "spectral"
    if category in {"sensor_index", "source_index"}:
        return "spatial"
    if category == "frame_index":
        return "layout"
    if category == "rf_channel":
        return "channel"
    if category == "radar_pulse":
        return "pulse"
    return category
