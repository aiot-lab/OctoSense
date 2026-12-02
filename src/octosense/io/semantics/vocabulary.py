"""Canonical IO semantic vocabulary loader, validator, and extension merger."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

import yaml

SCHEMA_VERSION = "1.0.0"
SUPPORTED_MODALITIES: tuple[str, ...] = ("wifi", "mmwave", "uwb", "ble", "acoustic")

_UPPER_SNAKE_PATTERN = re.compile(r"^[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)*$")
_LOWER_SNAKE_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:_[a-z0-9]+)*$")
_SEMANTIC_ID_PATTERN = re.compile(r"^[a-z][a-z0-9]*(?:\.[a-z][a-z0-9_]*)+$")
_SECTION_KIND = {
    "axes": "axis",
    "fields": "field",
    "tensors": "tensor",
    "provenance": "provenance",
    "representation": "representation",
}


def get_schema_version() -> str:
    """Return the active IO semantic vocabulary schema version."""
    return SCHEMA_VERSION


def ensure_upper_snake_identifier(value: str, *, label: str) -> str:
    """Validate and return an ``UPPER_SNAKE_CASE`` identifier unchanged."""
    if not isinstance(value, str) or not _UPPER_SNAKE_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be UPPER_SNAKE_CASE, got {value!r}")
    return value


def ensure_lower_snake_identifier(value: str, *, label: str) -> str:
    """Validate and return a ``lower_snake_case`` identifier unchanged."""
    if not isinstance(value, str) or not _LOWER_SNAKE_PATTERN.fullmatch(value):
        raise ValueError(f"{label} must be lower_snake_case, got {value!r}")
    return value


def ensure_semantic_id(value: str, *, label: str) -> str:
    """Validate and return a dotted semantic identifier unchanged."""
    if not isinstance(value, str) or not _SEMANTIC_ID_PATTERN.fullmatch(value):
        raise ValueError(
            f"{label} must be a dotted semantic id such as 'octo.common.axis.time', got {value!r}"
        )
    return value


@dataclass(frozen=True)
class SemanticEntry:
    """Represent one normalized entry in the canonical semantic vocabulary."""

    semantic_id: str
    code: str
    preferred_name: str
    aliases: tuple[str, ...] = ()
    kind: str | None = None
    status: str | None = None
    category: str | None = None
    unit: str | None = None
    dtype: str | None = None
    source_namespace: str | None = None
    description: str | None = None
    axis_semantics: tuple[str, ...] = field(default_factory=tuple)

    @property
    def canonical_name(self) -> str:
        """Return the preferred runtime export name."""
        return self.preferred_name

    @property
    def identifier(self) -> str:
        """Return the uppercase semantic code."""
        return self.code

    @property
    def scope(self) -> str | None:
        """Return the semantic kind represented by this entry."""
        return self.kind


def semantics_defs_root() -> Path:
    """Return the filesystem directory holding canonical semantic YAML files."""
    return Path(__file__).resolve().parent / "defs"


def load_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a UTF-8 YAML document whose root must be a mapping."""
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(payload)!r}")
    return payload


def load_optional_yaml_mapping(path: Path) -> dict[str, Any]:
    """Read a YAML mapping, returning an empty mapping when the path is absent."""
    if not path.exists():
        return {}
    return load_yaml_mapping(path)


def normalize_semantic_registry(
    core_payload: Mapping[str, Any],
    modality_payload: Mapping[str, Any],
) -> dict[str, SemanticEntry]:
    """Combine core and modality declarations into a validated semantic registry."""
    if "attrs" in core_payload:
        raise ValueError(
            "legacy core semantic payloads are no longer supported; "
            "use canonical grouped sections with semantic ids"
        )
    if modality_payload and not any(
        section_name in _SECTION_KIND for section_name in modality_payload
    ):
        raise ValueError(
            "legacy modality semantic payloads are no longer supported; "
            "use canonical grouped sections with semantic ids"
        )
    core_entries = _normalize_registry_payload(core_payload, namespace_label="core")
    modality_entries = _normalize_registry_payload(modality_payload, namespace_label="modality")
    for semantic_id in modality_entries:
        if semantic_id in core_entries:
            raise ValueError(f"modality semantics cannot redefine core semantic id {semantic_id!r}")
    registry: dict[str, SemanticEntry] = dict(core_entries)
    registry.update(modality_entries)
    _validate_registry_uniqueness(registry)
    extract_semantic_aliases(registry)
    return registry


def merge_semantic_extensions(
    base_registry: Mapping[str, SemanticEntry],
    extensions_payload: Mapping[str, Any] | None,
    *,
    namespace_label: str = "extensions",
) -> dict[str, SemanticEntry]:
    """Return a new registry extending ``base_registry`` with reader-local definitions.

    Never mutates ``base_registry`` and rejects any attempt to redefine an existing
    canonical semantic ID, code, preferred name, or alias.
    """
    merged = dict(base_registry)
    if extensions_payload in (None, {}):
        return merged
    if not isinstance(extensions_payload, Mapping):
        raise ValueError(f"{namespace_label} must be a mapping")
    extension_entries = _normalize_registry_payload(
        extensions_payload,
        namespace_label=namespace_label,
    )
    for semantic_id in extension_entries:
        if semantic_id in base_registry:
            raise ValueError(
                f"{namespace_label} cannot redefine canonical semantic id {semantic_id!r}"
            )
    merged.update(extension_entries)
    _validate_registry_uniqueness(merged)
    extract_semantic_aliases(merged)
    return merged


def extract_semantic_aliases(
    semantic_registry: Mapping[str, SemanticEntry],
) -> dict[str, str]:
    """Collect and validate inline aliases declared on semantic entries."""
    aliases: dict[str, str] = {}
    for entry in semantic_registry.values():
        for alias in entry.aliases:
            if alias == entry.preferred_name:
                raise ValueError(
                    f"semantic alias {alias!r} on {entry.semantic_id!r} cannot point to itself"
                )
            existing = aliases.get(alias)
            if existing is not None and existing != entry.preferred_name:
                raise ValueError(
                    f"semantic alias {alias!r} points to both {existing!r} and "
                    f"{entry.preferred_name!r}"
                )
            aliases[alias] = entry.preferred_name
    validate_aliases_against_semantics(aliases, semantic_registry=semantic_registry)
    return aliases


def validate_aliases_against_semantics(
    aliases: Mapping[str, str],
    *,
    semantic_registry: Mapping[str, SemanticEntry],
) -> None:
    """Check that aliases point directly to declared canonical export names."""
    known_preferred_names = {entry.preferred_name for entry in semantic_registry.values()}
    for alias, target in aliases.items():
        if alias in known_preferred_names:
            raise ValueError(
                f"aliases.{alias} must not shadow a canonical semantic name; "
                "use the canonical name directly instead"
            )
        if target not in known_preferred_names:
            raise ValueError(
                f"aliases.{alias}.target={target!r} is not declared in the "
                "canonical semantic registry"
            )
        if target in aliases:
            raise ValueError(
                f"aliases.{alias}.target={target!r} must resolve directly to a canonical name, "
                "not another alias"
            )


def canonicalize_semantic_name(
    value: str,
    *,
    aliases: Mapping[str, str] | None = None,
    semantic_registry: Mapping[str, SemanticEntry] | None = None,
) -> str:
    """Resolve a semantic identity or alias chain to a preferred export name."""
    raw_value = str(value).strip()
    if semantic_registry is not None:
        entry = _lookup_semantic_entry(raw_value, semantic_registry)
        if entry is not None:
            return entry.preferred_name
    canonical = ensure_lower_snake_identifier(raw_value, label="semantic name")
    alias_map = aliases or {}
    seen = {canonical}
    while canonical in alias_map:
        canonical = alias_map[canonical]
        if canonical in seen:
            chain = " -> ".join(sorted(seen | {canonical}))
            raise ValueError(f"Alias cycle detected while canonicalizing semantic name: {chain}")
        seen.add(canonical)
    return canonical


def resolve_semantic_entry(
    value: str,
    *,
    semantic_registry: Mapping[str, SemanticEntry],
    kind: str | None = None,
) -> SemanticEntry | None:
    """Look up a semantic entry by ID, code, preferred name, or inline alias."""
    entry = _lookup_semantic_entry(value, semantic_registry)
    if entry is None:
        return None
    if kind is not None and entry.kind != kind:
        return None
    return entry


_SEMANTIC_CACHE_EPOCH = 0


def _freeze_mapping_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return MappingProxyType({k: _freeze_mapping_value(v) for k, v in value.items()})
    if isinstance(value, list):
        return tuple(_freeze_mapping_value(v) for v in value)
    return value


def semantic_cache_epoch() -> int:
    """Return the monotonic invalidation counter for cached semantic bundles."""
    return _SEMANTIC_CACHE_EPOCH


@cache
def _load_semantic_bundle_cached(defs_root: Path, modality: str) -> Mapping[str, Any]:
    core_payload = load_yaml_mapping(defs_root / "core.yaml")
    modality_payload = load_yaml_mapping(defs_root / f"{modality}.yaml")
    semantic_registry = normalize_semantic_registry(core_payload, modality_payload)
    resolved_aliases = extract_semantic_aliases(semantic_registry)
    return MappingProxyType(
        {
            "core": _freeze_mapping_value(core_payload),
            "modality": _freeze_mapping_value(modality_payload),
            "semantic_registry": MappingProxyType(semantic_registry),
            "resolved_aliases": MappingProxyType(resolved_aliases),
        }
    )


def load_semantic_bundle_for_root(defs_root: Path, modality: str) -> Mapping[str, Any]:
    """Load and cache canonical semantic definitions from an explicit ``defs_root``."""
    return _load_semantic_bundle_cached(defs_root.resolve(), modality)


def load_semantic_bundle(modality: str) -> Mapping[str, Any]:
    """Load and cache the canonical core and modality semantic definitions."""
    return _load_semantic_bundle_cached(semantics_defs_root().resolve(), modality)


def _clear_semantic_bundle_cache() -> None:
    global _SEMANTIC_CACHE_EPOCH
    _load_semantic_bundle_cached.cache_clear()
    _SEMANTIC_CACHE_EPOCH += 1


load_semantic_bundle.cache_clear = _clear_semantic_bundle_cache  # type: ignore[attr-defined]


def _normalize_registry_payload(
    payload: Mapping[str, Any],
    *,
    namespace_label: str,
) -> dict[str, SemanticEntry]:
    registry: dict[str, SemanticEntry] = {}
    for section_name, section in payload.items():
        if section_name not in _SECTION_KIND:
            raise ValueError(
                f"{namespace_label} semantics section {section_name!r} is unsupported; "
                f"expected one of {sorted(_SECTION_KIND)}"
            )
        if section in (None, {}):
            continue
        if not isinstance(section, Mapping):
            raise ValueError(f"{namespace_label}.{section_name} must be a mapping")
        expected_kind = _SECTION_KIND[section_name]
        for raw_semantic_id, raw_spec in section.items():
            semantic_id = ensure_semantic_id(
                str(raw_semantic_id),
                label=f"{namespace_label}.{section_name}.{raw_semantic_id}",
            )
            if not isinstance(raw_spec, Mapping):
                raise ValueError(
                    f"{namespace_label}.{section_name}.{semantic_id} must be a mapping"
                )
            code = ensure_upper_snake_identifier(
                str(raw_spec.get("code", "")),
                label=f"{namespace_label}.{section_name}.{semantic_id}.code",
            )
            preferred_name = ensure_lower_snake_identifier(
                str(raw_spec.get("preferred_name", raw_spec.get("name", ""))),
                label=f"{namespace_label}.{section_name}.{semantic_id}.preferred_name",
            )
            kind = _optional_kind(
                raw_spec.get("kind"),
                label=f"{namespace_label}.{section_name}.{semantic_id}.kind",
            )
            if kind is not None and kind != expected_kind:
                raise ValueError(
                    f"{namespace_label}.{section_name}.{semantic_id}.kind "
                    f"must be {expected_kind!r}, got {kind!r}"
                )
            aliases = _normalize_inline_aliases(
                raw_spec.get("aliases", []),
                label=f"{namespace_label}.{section_name}.{semantic_id}.aliases",
            )
            axis_semantics = _normalize_axis_semantics(
                raw_spec.get("axis_semantics", []),
                label=f"{namespace_label}.{section_name}.{semantic_id}.axis_semantics",
            )
            description = raw_spec.get("description")
            if description is not None and not isinstance(description, str):
                raise ValueError(
                    f"{namespace_label}.{section_name}.{semantic_id}.description must be a string"
                )
            if semantic_id in registry:
                raise ValueError(
                    f"{namespace_label} declares duplicate semantic id {semantic_id!r} "
                    "across sections"
                )
            registry[semantic_id] = SemanticEntry(
                semantic_id=semantic_id,
                code=code,
                preferred_name=preferred_name,
                aliases=aliases,
                kind=expected_kind,
                status=_optional_identifier(
                    raw_spec.get("status"),
                    label=f"{namespace_label}.{section_name}.{semantic_id}.status",
                ),
                category=_optional_identifier(
                    raw_spec.get("category"),
                    label=f"{namespace_label}.{section_name}.{semantic_id}.category",
                ),
                unit=_optional_string(
                    raw_spec.get("unit"),
                    label=f"{namespace_label}.{section_name}.{semantic_id}.unit",
                ),
                dtype=_optional_string(
                    raw_spec.get("dtype"),
                    label=f"{namespace_label}.{section_name}.{semantic_id}.dtype",
                ),
                source_namespace=_optional_string(
                    raw_spec.get("source_namespace"),
                    label=f"{namespace_label}.{section_name}.{semantic_id}.source_namespace",
                ),
                description=description,
                axis_semantics=axis_semantics,
            )
    return registry


def _normalize_inline_aliases(value: Any, *, label: str) -> tuple[str, ...]:
    if value in (None, [], ()):
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list or tuple")
    return tuple(
        ensure_lower_snake_identifier(str(alias), label=f"{label}[{idx}]")
        for idx, alias in enumerate(value)
    )


def _normalize_axis_semantics(value: Any, *, label: str) -> tuple[str, ...]:
    if value in (None, [], ()):
        return ()
    if not isinstance(value, (list, tuple)):
        raise ValueError(f"{label} must be a list or tuple")
    return tuple(
        ensure_semantic_id(str(semantic_id), label=f"{label}[{idx}]")
        for idx, semantic_id in enumerate(value)
    )


def _validate_registry_uniqueness(registry: Mapping[str, SemanticEntry]) -> None:
    codes: dict[str, str] = {}
    preferred_names: dict[str, str] = {}
    for semantic_id, entry in registry.items():
        code_owner = codes.get(entry.code)
        if code_owner is not None and code_owner != semantic_id:
            raise ValueError(
                f"semantic code {entry.code!r} is declared by both {code_owner!r} "
                f"and {semantic_id!r}"
            )
        preferred_owner = preferred_names.get(entry.preferred_name)
        if preferred_owner is not None and preferred_owner != semantic_id:
            raise ValueError(
                f"preferred_name {entry.preferred_name!r} is declared by both "
                f"{preferred_owner!r} and {semantic_id!r}"
            )
        codes[entry.code] = semantic_id
        preferred_names[entry.preferred_name] = semantic_id
    for semantic_id, entry in registry.items():
        for axis_id in entry.axis_semantics:
            axis_entry = registry.get(axis_id)
            if axis_entry is None:
                raise ValueError(
                    f"{semantic_id!r}.axis_semantics references undeclared semantic id {axis_id!r}"
                )
            if axis_entry.kind != "axis":
                raise ValueError(
                    f"{semantic_id!r}.axis_semantics references {axis_id!r} with "
                    f"kind={axis_entry.kind!r}, expected 'axis'"
                )


def _lookup_semantic_entry(
    value: str,
    semantic_registry: Mapping[str, SemanticEntry],
) -> SemanticEntry | None:
    raw_value = str(value).strip()
    if raw_value in semantic_registry:
        return semantic_registry[raw_value]
    by_code: dict[str, SemanticEntry] = {}
    by_preferred_name: dict[str, SemanticEntry] = {}
    for entry in semantic_registry.values():
        by_code[entry.code] = entry
        by_preferred_name[entry.preferred_name] = entry
        for alias in entry.aliases:
            by_preferred_name.setdefault(alias, entry)
    if raw_value in by_code:
        return by_code[raw_value]
    if raw_value in by_preferred_name:
        return by_preferred_name[raw_value]
    return None


def _optional_kind(value: Any, *, label: str) -> str | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _optional_identifier(value: Any, *, label: str) -> str | None:
    if value in (None, ""):
        return None
    return ensure_lower_snake_identifier(str(value), label=label)


def _optional_string(value: Any, *, label: str) -> str | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


__all__ = [
    "SCHEMA_VERSION",
    "SUPPORTED_MODALITIES",
    "SemanticEntry",
    "canonicalize_semantic_name",
    "ensure_lower_snake_identifier",
    "ensure_semantic_id",
    "ensure_upper_snake_identifier",
    "extract_semantic_aliases",
    "get_schema_version",
    "load_optional_yaml_mapping",
    "load_semantic_bundle",
    "load_yaml_mapping",
    "merge_semantic_extensions",
    "normalize_semantic_registry",
    "resolve_semantic_entry",
    "semantics_defs_root",
    "validate_aliases_against_semantics",
]
