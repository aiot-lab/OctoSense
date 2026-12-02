"""Reader-owned declarative field/axis binding and runtime bridge helpers."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema, build_axis_schema
from octosense.io.semantics.vocabulary import (
    SemanticEntry,
    canonicalize_semantic_name,
    ensure_lower_snake_identifier,
    ensure_semantic_id,
    resolve_semantic_entry,
)

if TYPE_CHECKING:
    from octosense.io.readers._sidecars import ReaderDefinitionBundle

_BINDING_STATUS_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")

_CANONICAL_SCALAR_RUNTIME_NAMES = frozenset(
    {
        "modality",
        "center_freq",
        "bandwidth",
        "sample_rate",
        "subcarrier_spacing",
        "chirp_period",
        "timestamp",
        "reader_id",
        "capture_device",
    }
)


@dataclass(frozen=True)
class BindingEntry:
    """Describe how one reader source field or axis binds to canonical semantics."""

    source: str
    target: str | None
    status: str | None
    source_namespace: str | None
    scale: float | None
    unit: str | None
    description: str | None

    @property
    def name(self) -> str:
        """Return the reader-local source field name."""
        return self.source


@dataclass(frozen=True)
class ReaderBinding:
    """Store normalized source tensor dimensions, bindings, and local semantic extensions."""

    signal_source: str
    signal_dims: tuple[str, ...]
    axes: dict[str, BindingEntry]
    fields: dict[str, BindingEntry]
    extensions: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ResolvedBindingTarget:
    """Identify one resolved canonical semantic target."""

    semantic_id: str
    preferred_name: str
    code: str
    kind: str | None

    @property
    def exported_name(self) -> str:
        """Return the target preferred name used in runtime payloads."""
        return self.preferred_name


@dataclass(frozen=True)
class ResolvedBinding:
    """Store a reader binding after semantic targets have been resolved."""

    signal_source: str
    signal_dims: tuple[str, ...]
    axes: dict[str, ResolvedBindingTarget]
    fields: dict[str, ResolvedBindingTarget]


def normalize_binding(binding: Mapping[str, Any]) -> ReaderBinding:
    """Parse source signal, axis, field, and extension declarations into a reader binding."""
    if "common_semantics" in binding:
        raise ValueError(
            "binding.common_semantics is a legacy compat alias and is no longer supported"
        )
    signal = binding.get("signal", {})
    if not isinstance(signal, Mapping):
        raise ValueError("binding.signal must be a mapping")
    source = signal.get("source")
    if not isinstance(source, str) or not source.strip():
        source = "data"
    dims = signal.get("dims", [])
    if not isinstance(dims, list) or not dims:
        axis_payload = binding.get("axes", binding.get("axis", {}))
        if isinstance(axis_payload, Mapping) and axis_payload:
            dims = list(axis_payload.keys())
        else:
            dims = ["time"]
    normalized_dims = tuple(
        ensure_lower_snake_identifier(str(dim), label=f"binding.signal.dims[{idx}]")
        for idx, dim in enumerate(dims)
    )
    raw_extensions = binding.get("extensions", {})
    if raw_extensions in (None, {}):
        extensions: dict[str, Any] = {}
    elif isinstance(raw_extensions, Mapping):
        extensions = dict(raw_extensions)
    else:
        raise ValueError("binding.extensions must be a mapping when provided")
    return ReaderBinding(
        signal_source=source.strip(),
        signal_dims=normalized_dims,
        axes=_normalize_section(binding.get("axes", binding.get("axis", {})), section="axes"),
        fields=_normalize_section(
            binding.get("fields", binding.get("field", {})), section="fields"
        ),
        extensions=extensions,
    )


def validate_binding_against_semantics(
    binding: ReaderBinding,
    *,
    semantic_registry: Mapping[str, SemanticEntry],
    aliases: Mapping[str, str] | None = None,
) -> None:
    """Check that declared binding targets exist and have expected semantic kinds."""
    known_preferred_names = {entry.preferred_name for entry in semantic_registry.values()}
    alias_map = aliases or {}
    for section_name, section in (("axes", binding.axes), ("fields", binding.fields)):
        for entry_name, entry in section.items():
            if entry.target is None:
                raise ValueError(
                    f"binding.{section_name}.{entry_name}.target is required and "
                    "must be a declared semantic id"
                )
            semantic = resolve_semantic_entry(entry.target, semantic_registry=semantic_registry)
            if semantic is None or semantic.semantic_id != entry.target:
                raise ValueError(
                    f"binding.{section_name}.{entry_name}.target={entry.target!r} "
                    "must be a declared semantic id from semantics/defs/core.yaml, "
                    "semantics/defs/<modality>.yaml, or binding.extensions"
                )
            target = canonicalize_semantic_name(
                semantic.preferred_name,
                aliases=alias_map,
                semantic_registry=semantic_registry,
            )
            if target not in known_preferred_names:
                raise ValueError(
                    f"binding.{section_name}.{entry_name}.target={target!r} "
                    "is not a known canonical semantic name"
                )
            allowed_kinds = _binding_section_allowed_kinds(section_name)
            if semantic.kind not in allowed_kinds:
                allowed_kind_list = " | ".join(sorted(allowed_kinds))
                raise ValueError(
                    f"binding.{section_name}.{entry_name}.target={entry.target!r} "
                    f"must resolve to one of [{allowed_kind_list}], got {semantic.kind!r}"
                )


def resolve_binding_entry_target(
    entry: BindingEntry,
    *,
    semantic_registry: Mapping[str, SemanticEntry],
) -> ResolvedBindingTarget | None:
    """Resolve an explicit binding target by its semantic ID."""
    if entry.target is not None:
        semantic = semantic_registry.get(entry.target)
        if semantic is None:
            raise KeyError(entry.target)
        return _make_resolved_binding_target(semantic)
    return None


def resolve_binding(
    binding: ReaderBinding,
    *,
    semantic_registry: Mapping[str, SemanticEntry],
    aliases: Mapping[str, str] | None = None,
) -> ResolvedBinding:
    """Validate source bindings and resolve their declared semantic targets."""
    validate_binding_against_semantics(
        binding,
        semantic_registry=semantic_registry,
        aliases=aliases,
    )
    return ResolvedBinding(
        signal_source=binding.signal_source,
        signal_dims=binding.signal_dims,
        axes=_resolve_binding_section(binding.axes, semantic_registry=semantic_registry),
        fields=_resolve_binding_section(binding.fields, semantic_registry=semantic_registry),
    )


def apply_binding(
    raw_payload: Mapping[str, Any],
    binding_map: Mapping[str, str | ResolvedBindingTarget],
    *,
    binding_entries: Mapping[str, BindingEntry] | None = None,
    known_canonical_names: set[str] | None = None,
    keep_unmapped: bool = False,
) -> dict[str, Any]:
    """Rename and linearly scale source fields into canonical runtime metadata."""
    renamed: dict[str, Any] = {}
    for raw_name, value in raw_payload.items():
        normalized_raw_name = ensure_lower_snake_identifier(
            str(raw_name),
            label=f"binding input field {raw_name!r}",
        )
        binding_entry = (
            binding_entries.get(normalized_raw_name) if binding_entries is not None else None
        )
        bound_value = value
        if binding_entry is not None and binding_entry.scale is not None:
            bound_value = _apply_binding_scale(
                binding_entry=binding_entry,
                raw_name=normalized_raw_name,
                value=value,
            )
        canonical_name = binding_map.get(normalized_raw_name)
        if (
            canonical_name is None
            and known_canonical_names
            and normalized_raw_name in known_canonical_names
        ):
            canonical_name = normalized_raw_name
        if canonical_name is None:
            if keep_unmapped:
                renamed[normalized_raw_name] = value
            continue
        exported_name = _binding_target_export_name(canonical_name)
        _store_bound_value(
            renamed,
            canonical_name=exported_name,
            raw_name=normalized_raw_name,
            value=bound_value,
        )
    return renamed


def build_reader_axis_schema(bundle: ReaderDefinitionBundle) -> AxisSchema:
    """Build an axis schema directly from one reader definition bundle."""
    axis_ids = tuple(target.semantic_id for target in bundle.binding_plan.axes.values())
    return build_axis_schema(
        axis_ids or bundle.canonical_axes,
        semantic_registry=bundle.semantic_registry,
    )


def attach_reader_runtime_bindings(
    metadata: SignalMetadata,
    bundle: ReaderDefinitionBundle,
    *,
    active_export_names: set[str] | None = None,
    signal_semantic_id: str | None = None,
    prefer_bound_signal_sources: bool = False,
) -> None:
    """Attach canonical field and signal bindings to metadata."""
    field_sources = _binding_sources_for_payload(bundle, active_export_names)
    field_statuses = _binding_statuses_for_payload(bundle, active_export_names)
    field_provenance = _binding_provenance_for_payload(bundle, active_export_names)
    resolved_signal_semantic_id = signal_semantic_id or _resolve_reader_signal_semantic_id(
        bundle,
        prefer_bound_signal_sources=prefer_bound_signal_sources,
    )
    signal_representation_id = _resolve_reader_signal_representation_id(bundle)
    signal_sources = _resolve_reader_signal_sources(
        bundle,
        resolved_signal_semantic_id,
        prefer_bound_signal_sources=prefer_bound_signal_sources,
    )
    signal_status = _resolve_reader_signal_status(
        bundle,
        resolved_signal_semantic_id,
        prefer_bound_signal_sources=prefer_bound_signal_sources,
    )
    signal_provenance = _resolve_reader_signal_provenance(
        bundle,
        resolved_signal_semantic_id,
        prefer_bound_signal_sources=prefer_bound_signal_sources,
    ) or {}
    if signal_sources:
        signal_provenance["source_fields"] = signal_sources

    metadata.apply_runtime_bridge(
        bundle.semantic_registry,
        binding_sources=field_sources,
        binding_statuses=field_statuses,
        binding_provenance=field_provenance,
        signal_semantic_id=resolved_signal_semantic_id,
        signal_status=signal_status,
        signal_representation_id=signal_representation_id,
        signal_provenance=signal_provenance,
    )


def apply_reader_runtime_contract(
    metadata: SignalMetadata,
    bundle: ReaderDefinitionBundle,
    *,
    raw_payload: Mapping[str, Any] | None = None,
    canonical_payload: Mapping[str, Any] | None = None,
    keep_unmapped: bool = False,
    signal_semantic_id: str | None = None,
) -> dict[str, Any]:
    """Canonicalize reader metadata and attach runtime semantic bindings."""
    if canonical_payload is not None and raw_payload is not None:
        raise ValueError(
            "apply_reader_runtime_contract accepts either raw_payload or canonical_payload"
        )
    if canonical_payload is None:
        resolved_canonical_payload = apply_binding(
            raw_payload or {},
            bundle.binding_plan.fields,
            binding_entries=bundle.binding.fields,
            known_canonical_names=bundle.canonical_export_names,
            keep_unmapped=keep_unmapped,
        )
    else:
        resolved_canonical_payload = dict(canonical_payload)

    metadata.apply_canonical_scalar_payload(resolved_canonical_payload)
    metadata.modality = bundle.metadata_spec.modality
    metadata.reader_id = bundle.metadata_spec.reader_id
    metadata.extra.update(_runtime_extra_payload(resolved_canonical_payload))

    attach_reader_runtime_bindings(
        metadata,
        bundle,
        active_export_names=set(resolved_canonical_payload),
        signal_semantic_id=signal_semantic_id,
        prefer_bound_signal_sources=False,
    )
    return resolved_canonical_payload


def _normalize_section(payload: Any, *, section: str) -> dict[str, BindingEntry]:
    if payload in (None, {}):
        return {}
    normalized: dict[str, BindingEntry] = {}
    iterator: Iterable[tuple[object, object]]
    if isinstance(payload, Mapping):
        iterator = payload.items()
    elif isinstance(payload, list):
        iterator = ((item.get("source"), item) for item in payload)
    else:
        raise ValueError(f"binding.{section} must be a mapping or a list of entries")
    for raw_name, raw_spec in iterator:
        if raw_name in (None, ""):
            raise ValueError(f"binding.{section} entries must declare a source field name")
        source = ensure_lower_snake_identifier(str(raw_name), label=f"binding.{section}.{raw_name}")
        target: str
        if isinstance(raw_spec, str):
            target = ensure_semantic_id(
                raw_spec,
                label=f"binding.{section}.{source}.target",
            )
            status = None
            source_namespace = None
            scale = None
            unit = None
            description = None
        else:
            if not isinstance(raw_spec, Mapping):
                raise ValueError(f"binding.{section}.{source} must be a string or mapping")
            if "to" in raw_spec:
                raise ValueError(
                    f"binding.{section}.{source}.to is a legacy key; use target with a semantic id"
                )
            if "semantic" in raw_spec:
                raise ValueError(
                    f"binding.{section}.{source}.semantic is a legacy key; "
                    "use target with a semantic id"
                )
            if "converter" in raw_spec:
                raise ValueError(
                    f"binding.{section}.{source}.converter is no longer supported; "
                    "use declarative scale or normalize inside reader.py"
                )
            if "via" in raw_spec:
                raise ValueError(
                    f"binding.{section}.{source}.via is no longer supported; "
                    "use declarative scale or normalize inside reader.py"
                )
            if "keep_raw" in raw_spec:
                raise ValueError(
                    f"binding.{section}.{source}.keep_raw is no longer supported; "
                    "declare an explicit semantic or runtime field instead"
                )
            raw_target = raw_spec.get("target")
            if raw_target is None:
                raise ValueError(
                    f"binding.{section}.{source}.target is required and "
                    "must be a declared semantic id"
                )
            if not isinstance(raw_target, str):
                raise ValueError(f"binding.{section}.{source}.target must be a string")
            target = ensure_semantic_id(
                raw_target,
                label=f"binding.{section}.{source}.target",
            )
            status = raw_spec.get("status")
            if status is not None:
                status = _normalize_binding_status(
                    status, label=f"binding.{section}.{source}.status"
                )
            source_namespace = raw_spec.get("source_namespace")
            if source_namespace is not None and not isinstance(source_namespace, str):
                raise ValueError(f"binding.{section}.{source}.source_namespace must be a string")
            raw_scale = raw_spec.get("scale")
            scale = (
                None
                if raw_scale is None
                else _normalize_binding_scale(raw_scale, label=f"binding.{section}.{source}.scale")
            )
            unit = raw_spec.get("unit")
            if unit is not None and not isinstance(unit, str):
                raise ValueError(f"binding.{section}.{source}.unit must be a string")
            description = raw_spec.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError(f"binding.{section}.{source}.description must be a string")
        normalized[source] = BindingEntry(
            source=source,
            target=target,
            status=status,
            source_namespace=source_namespace,
            scale=scale,
            unit=unit,
            description=description,
        )
    return normalized


def _normalize_binding_scale(value: Any, *, label: str) -> float:
    if isinstance(value, bool):
        raise ValueError(f"{label} must be a finite number, got bool")
    try:
        scale = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"{label} must be a finite number, got {value!r}") from exc
    if not math.isfinite(scale):
        raise ValueError(f"{label} must be a finite number, got {value!r}")
    return scale


def _resolve_binding_section(
    section: Mapping[str, BindingEntry],
    *,
    semantic_registry: Mapping[str, SemanticEntry],
) -> dict[str, ResolvedBindingTarget]:
    resolved: dict[str, ResolvedBindingTarget] = {}
    for entry_name, entry in section.items():
        target = resolve_binding_entry_target(entry, semantic_registry=semantic_registry)
        if target is None:
            continue
        resolved[entry_name] = target
    return resolved


def _apply_binding_scale(
    *,
    binding_entry: BindingEntry,
    raw_name: str,
    value: Any,
) -> Any:
    scale = binding_entry.scale
    if scale is None:
        return value
    validated_scale = _normalize_binding_scale(
        scale,
        label=f"binding.fields.{raw_name}.scale",
    )
    if isinstance(value, bool):
        raise ValueError(
            f"binding field {raw_name!r} declares scale={validated_scale!r}, but boolean values "
            "do not support declarative linear scaling"
        )
    try:
        scaled = value * validated_scale
    except (TypeError, OverflowError) as exc:
        raise ValueError(
            f"binding field {raw_name!r} declares scale={validated_scale!r}, but value "
            f"{value!r} ({type(value).__name__}) cannot be linearly scaled: {exc}"
        ) from exc
    if isinstance(scaled, complex):
        if not (math.isfinite(scaled.real) and math.isfinite(scaled.imag)):
            raise ValueError(
                f"binding field {raw_name!r} declares scale={validated_scale!r}, "
                f"but scaled value {scaled!r} is not finite"
            )
    elif isinstance(scaled, (int, float)):
        if not math.isfinite(float(scaled)):
            raise ValueError(
                f"binding field {raw_name!r} declares scale={validated_scale!r}, "
                f"but scaled value {scaled!r} is not finite"
            )
    return scaled


def _store_bound_value(
    payload: dict[str, Any],
    *,
    canonical_name: str,
    raw_name: str,
    value: Any,
) -> None:
    if canonical_name in payload:
        existing = payload[canonical_name]
        if existing != value:
            raise ValueError(
                f"Conflicting values map to canonical field {canonical_name!r}: "
                f"{existing!r} vs {value!r} from {raw_name!r}"
            )
        return
    payload[canonical_name] = value


def _make_resolved_binding_target(entry: SemanticEntry) -> ResolvedBindingTarget:
    return ResolvedBindingTarget(
        semantic_id=entry.semantic_id,
        preferred_name=entry.preferred_name,
        code=entry.code,
        kind=entry.kind,
    )


def _binding_target_export_name(target: str | ResolvedBindingTarget) -> str:
    if isinstance(target, ResolvedBindingTarget):
        return target.exported_name
    return target


def _normalize_binding_status(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not _BINDING_STATUS_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be lower_snake_case, got {value!r}")
    return value


def _binding_section_allowed_kinds(section: str) -> set[str]:
    if section == "axes":
        return {"axis"}
    if section == "fields":
        return {"field", "tensor", "provenance", "representation"}
    raise ValueError(f"Unsupported binding section: {section}")


def _runtime_extra_payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    return {
        name: value
        for name, value in payload.items()
        if name not in _CANONICAL_SCALAR_RUNTIME_NAMES
    }


def _binding_sources_for_payload(
    bundle: ReaderDefinitionBundle,
    active_export_names: set[str] | None,
) -> dict[str, tuple[str, ...]]:
    field_sources: dict[str, list[str]] = {}
    for raw_name, target in bundle.binding_plan.fields.items():
        if active_export_names is not None and target.exported_name not in active_export_names:
            continue
        field_sources.setdefault(target.exported_name, []).append(raw_name)
    return {
        exported_name: tuple(dict.fromkeys(raw_names))
        for exported_name, raw_names in field_sources.items()
    }


def _binding_statuses_for_payload(
    bundle: ReaderDefinitionBundle,
    active_export_names: set[str] | None,
) -> dict[str, str | list[str]]:
    statuses: dict[str, list[str]] = {}
    for raw_name, target in bundle.binding_plan.fields.items():
        if active_export_names is not None and target.exported_name not in active_export_names:
            continue
        source_entry = bundle.binding.fields.get(raw_name)
        if source_entry is None or not source_entry.status:
            continue
        statuses.setdefault(target.exported_name, []).append(source_entry.status)
    return {
        exported_name: normalized
        for exported_name, normalized in (
            (exported_name, _runtime_status(values)) for exported_name, values in statuses.items()
        )
        if normalized is not None
    }


def _binding_provenance_for_payload(
    bundle: ReaderDefinitionBundle,
    active_export_names: set[str] | None,
) -> dict[str, dict[str, Any]]:
    namespaces: dict[str, list[str]] = {}
    for raw_name, target in bundle.binding_plan.fields.items():
        if active_export_names is not None and target.exported_name not in active_export_names:
            continue
        source_entry = bundle.binding.fields.get(raw_name)
        if source_entry is None or not source_entry.source_namespace:
            continue
        namespaces.setdefault(target.exported_name, []).append(source_entry.source_namespace)
    return {
        exported_name: runtime_provenance
        for exported_name, runtime_provenance in (
            (exported_name, _runtime_provenance(source_namespaces=values))
            for exported_name, values in namespaces.items()
        )
        if runtime_provenance is not None
    }


def _resolve_reader_signal_semantic_id(
    bundle: ReaderDefinitionBundle,
    *,
    prefer_bound_signal_sources: bool = False,
) -> str | None:
    if prefer_bound_signal_sources:
        for target in bundle.binding_plan.fields.values():
            if target.kind == "tensor":
                return target.semantic_id
    signal_source = bundle.binding.signal_source
    if signal_source:
        signal_entry = resolve_semantic_entry(
            signal_source,
            semantic_registry=bundle.semantic_registry,
            kind="tensor",
        )
        if signal_entry is not None:
            return signal_entry.semantic_id
    if not prefer_bound_signal_sources:
        tensor_entries = [
            entry for entry in bundle.semantic_registry.values() if entry.kind == "tensor"
        ]
        if len(tensor_entries) == 1:
            return tensor_entries[0].semantic_id
    return None


def _resolve_reader_signal_representation_id(
    bundle: ReaderDefinitionBundle,
) -> str | None:
    representation_targets = [
        target for target in bundle.binding_plan.fields.values() if target.kind == "representation"
    ]
    if not representation_targets:
        return None
    ranked_targets = sorted(representation_targets, key=_representation_target_priority)
    return ranked_targets[0].semantic_id


def _resolve_reader_signal_sources(
    bundle: ReaderDefinitionBundle,
    signal_semantic_id: str | None,
    *,
    prefer_bound_signal_sources: bool = False,
) -> list[str]:
    signal_sources: list[str] = []
    if prefer_bound_signal_sources:
        for raw_name, target in bundle.binding_plan.fields.items():
            if target.kind == "tensor":
                signal_sources.append(raw_name)
        if not signal_sources and bundle.binding.signal_source:
            signal_sources.append(bundle.binding.signal_source)
        return list(dict.fromkeys(signal_sources))

    signal_source = bundle.binding.signal_source
    if signal_source:
        signal_sources.append(signal_source)
    for raw_name, target in bundle.binding_plan.fields.items():
        if target.kind == "tensor":
            signal_sources.append(raw_name)
        elif signal_semantic_id is not None and target.semantic_id == signal_semantic_id:
            signal_sources.append(raw_name)
    return list(dict.fromkeys(signal_sources))


def _resolve_reader_signal_status(
    bundle: ReaderDefinitionBundle,
    signal_semantic_id: str | None,
    *,
    prefer_bound_signal_sources: bool = False,
) -> str | list[str] | None:
    statuses: list[str] = []
    found_bound_tensor = False
    for raw_name, target in bundle.binding_plan.fields.items():
        if target.kind != "tensor" and (
            prefer_bound_signal_sources
            or signal_semantic_id is None
            or target.semantic_id != signal_semantic_id
        ):
            continue
        if target.kind == "tensor":
            found_bound_tensor = True
        source_entry = bundle.binding.fields.get(raw_name)
        if source_entry is not None and source_entry.status:
            statuses.append(source_entry.status)
    if not prefer_bound_signal_sources or not found_bound_tensor:
        signal_source = bundle.binding.signal_source
        signal_entry = bundle.binding.fields.get(signal_source)
        if signal_entry is not None and signal_entry.status:
            statuses.append(signal_entry.status)
    return _runtime_status(statuses)


def _resolve_reader_signal_provenance(
    bundle: ReaderDefinitionBundle,
    signal_semantic_id: str | None,
    *,
    prefer_bound_signal_sources: bool = False,
) -> dict[str, Any] | None:
    namespaces: list[str] = []
    found_bound_tensor = False
    for raw_name, target in bundle.binding_plan.fields.items():
        if target.kind != "tensor" and (
            prefer_bound_signal_sources
            or signal_semantic_id is None
            or target.semantic_id != signal_semantic_id
        ):
            continue
        if target.kind == "tensor":
            found_bound_tensor = True
        source_entry = bundle.binding.fields.get(raw_name)
        if source_entry is not None and source_entry.source_namespace:
            namespaces.append(source_entry.source_namespace)
    if not prefer_bound_signal_sources or not found_bound_tensor:
        signal_source = bundle.binding.signal_source
        signal_entry = bundle.binding.fields.get(signal_source)
        if signal_entry is not None and signal_entry.source_namespace:
            namespaces.append(signal_entry.source_namespace)
    return _runtime_provenance(source_namespaces=namespaces)


def _runtime_provenance(
    *,
    source_fields: Iterable[str] = (),
    source_namespaces: Iterable[str] = (),
) -> dict[str, Any] | None:
    provenance: dict[str, Any] = {}
    unique_fields = list(dict.fromkeys(str(source) for source in source_fields))
    if unique_fields:
        provenance["source_fields"] = unique_fields
    unique_namespaces = list(dict.fromkeys(str(namespace) for namespace in source_namespaces))
    if unique_namespaces:
        provenance["source_namespace"] = (
            unique_namespaces[0] if len(unique_namespaces) == 1 else unique_namespaces
        )
    return provenance or None


def _runtime_status(statuses: Iterable[str]) -> str | list[str] | None:
    unique_statuses = list(
        dict.fromkeys(str(status) for status in statuses if status not in (None, ""))
    )
    if not unique_statuses:
        return None
    if len(unique_statuses) == 1:
        return unique_statuses[0]
    return unique_statuses


def _representation_target_priority(target: ResolvedBindingTarget) -> tuple[int, str, str]:
    exported_name = target.exported_name or ""
    semantic_id = target.semantic_id or ""
    tokens = {part for part in (*semantic_id.split("."), *exported_name.split("_")) if part}
    if {"format", "layout", "encoding"} & tokens:
        rank = 0
    elif {"dimension", "dimensions", "axis", "axes", "names", "name"} & tokens:
        rank = 2
    else:
        rank = 1
    return (rank, semantic_id, exported_name)


__all__ = [
    "BindingEntry",
    "ReaderBinding",
    "ResolvedBinding",
    "ResolvedBindingTarget",
    "apply_binding",
    "apply_reader_runtime_contract",
    "attach_reader_runtime_bindings",
    "build_reader_axis_schema",
    "normalize_binding",
    "resolve_binding",
    "resolve_binding_entry_target",
    "validate_binding_against_semantics",
]
