"""Reader sidecar loader for device, binding, metadata, and BibTeX definitions."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from pathlib import Path
from types import MappingProxyType
from typing import Any

from octosense.io.readers._base import ReaderError
from octosense.io.readers._binding import (
    ReaderBinding,
    ResolvedBinding,
    normalize_binding,
    resolve_binding,
    validate_binding_against_semantics,
)
from octosense.io.readers._catalog import reader_catalog_by_id, readers_root
from octosense.io.semantics import vocabulary as _vocabulary
from octosense.io.semantics.vocabulary import (
    SemanticEntry,
    extract_semantic_aliases,
    load_optional_yaml_mapping,
    load_yaml_mapping,
    merge_semantic_extensions,
)


def semantics_defs_root() -> Path:
    """Resolve the active semantics YAML definitions root via ``vocabulary``."""
    return _vocabulary.semantics_defs_root()


@dataclass(frozen=True)
class ReaderMetadataSpec:
    """Store validated reader identity, hardware provenance, and citation notes."""

    reader_id: str
    modality: str
    device_family: str
    reader_class: str | None
    hardware_vendor: str | None
    hardware_family: str | None
    source_type: str | None
    notes: tuple[str, ...]


@dataclass(frozen=True)
class ReaderDeviceSpec:
    """Store normalized reader configuration without instantiating a device."""

    modality: str
    device_family: str
    device_name: str
    reader_version: str | None
    validation: dict[Any, Any]
    signal_defaults: dict[Any, Any]
    extras: dict[str, Any]

    def as_mapping(self) -> dict[str, Any]:
        """Return device configuration with shallow copies of validation and defaults."""
        payload: dict[str, Any] = {
            "device_name": self.device_name,
            "validation": dict(self.validation),
            "signal_defaults": dict(self.signal_defaults),
        }
        if self.reader_version is not None:
            payload["reader_version"] = self.reader_version
        payload.update(self.extras)
        return payload


@dataclass(frozen=True)
class ReaderDefinitionBundle:
    """Collect a reader's validated declarative definitions and resolved bindings."""

    modality: str
    device: str
    reader_root: Path
    semantics: Mapping[str, Any]
    semantic_registry: Mapping[str, SemanticEntry]
    aliases: Mapping[str, str]
    device_spec: ReaderDeviceSpec
    device_config: Mapping[str, Any]
    binding: ReaderBinding
    binding_plan: ResolvedBinding
    metadata: Mapping[str, Any]
    metadata_spec: ReaderMetadataSpec
    bibtex: str

    @property
    def config(self) -> Mapping[str, Any]:
        """Return the shared device configuration mapping."""
        return self.device_config

    @property
    def reader_id(self) -> str:
        """Return the canonical ``modality/device_family`` reader identifier."""
        return self.metadata_spec.reader_id

    @property
    def canonical_names(self) -> set[str]:
        """Return a new set of preferred names declared by this reader's semantic view."""
        return {entry.preferred_name for entry in self.semantic_registry.values()}

    @property
    def canonical_export_names(self) -> set[str]:
        """Return a new set of semantic export names, including non-axis entries."""
        return {entry.preferred_name for entry in self.semantic_registry.values()}

    @property
    def canonical_semantic_ids(self) -> set[str]:
        """Return a new set of dotted semantic identifiers visible to this reader."""
        return set(self.semantic_registry)

    @property
    def canonical_axes(self) -> tuple[str, ...]:
        """Return preferred names of axis entries in registry iteration order."""
        return tuple(
            entry.preferred_name
            for entry in self.semantic_registry.values()
            if entry.kind == "axis"
        )


def read_text_file(path: Path) -> str:
    """Return stripped UTF-8 file contents, or an empty string if the path is absent."""
    if not path.exists():
        return ""
    return path.read_text(encoding="utf-8").strip()


def normalize_reader_metadata(
    payload: Mapping[str, Any],
    *,
    modality: str,
    device_family: str,
) -> ReaderMetadataSpec:
    """Validate reader metadata against its owning directory identity."""
    reader_id = str(payload.get("reader_id", f"{modality}/{device_family}")).strip().lower()
    if reader_id != f"{modality}/{device_family}":
        raise ValueError(
            f"metadata.reader_id must match '{modality}/{device_family}', got {reader_id!r}"
        )
    metadata_modality = str(payload.get("modality", modality)).strip().lower()
    metadata_device_family = str(payload.get("device_family", device_family)).strip().lower()
    if metadata_modality != modality:
        raise ValueError(
            f"metadata.modality must match directory modality {modality!r}, "
            f"got {metadata_modality!r}"
        )
    if metadata_device_family != device_family:
        raise ValueError(
            "metadata.device_family must match directory device family "
            f"{device_family!r}, got {metadata_device_family!r}"
        )
    reader_class = payload.get("reader_class")
    if reader_class is not None and not isinstance(reader_class, str):
        raise ValueError("metadata.reader_class must be a string when provided")
    notes_payload = payload.get("notes", [])
    if notes_payload in (None, ""):
        notes: tuple[str, ...] = ()
    elif isinstance(notes_payload, list) and all(isinstance(item, str) for item in notes_payload):
        notes = tuple(notes_payload)
    else:
        raise ValueError("metadata.notes must be a list of strings")
    return ReaderMetadataSpec(
        reader_id=reader_id,
        modality=metadata_modality,
        device_family=metadata_device_family,
        reader_class=reader_class,
        hardware_vendor=_optional_string(
            payload.get("hardware_vendor"), label="metadata.hardware_vendor"
        ),
        hardware_family=_optional_string(
            payload.get("hardware_family"), label="metadata.hardware_family"
        ),
        source_type=_optional_string(payload.get("source_type"), label="metadata.source_type"),
        notes=notes,
    )


def normalize_reader_device_spec(
    payload: Mapping[str, Any],
    *,
    modality: str,
    device_family: str,
    device_identity: str | None = None,
) -> ReaderDeviceSpec:
    """Validate device settings and retain additional YAML-compatible fields."""
    device_name = _optional_string(payload.get("device_name"), label="device.device_name")
    if device_name is None:
        device_name = (device_identity or device_family).strip()
    reader_version = _optional_string(payload.get("reader_version"), label="device.reader_version")
    validation = _normalize_device_mapping(
        payload.get("validation", {}),
        label="device.validation",
    )
    signal_defaults = _normalize_device_mapping(
        payload.get("signal_defaults", {}),
        label="device.signal_defaults",
    )
    extras: dict[str, Any] = {}
    for key, value in payload.items():
        if key in {"device_name", "reader_version", "validation", "signal_defaults"}:
            continue
        normalized_key = _required_string(key, label="device.<key>")
        extras[normalized_key] = _normalize_device_value(
            value,
            label=f"device.{normalized_key}",
        )
    return ReaderDeviceSpec(
        modality=modality,
        device_family=device_family,
        device_name=device_name,
        reader_version=reader_version,
        validation=validation,
        signal_defaults=signal_defaults,
        extras=extras,
    )


@cache
def _load_reader_definition_bundle_cached(
    reader_base: Path,
    defs_root: Path,
    cache_epoch: int,
    modality: str,
    device: str,
) -> ReaderDefinitionBundle:
    del cache_epoch
    reader_root = reader_base / modality / device
    if not reader_root.exists():
        raise ReaderError(f"Unknown reader root: {reader_root}")
    semantic_bundle = _vocabulary.load_semantic_bundle_for_root(defs_root, modality)
    device_spec = normalize_reader_device_spec(
        load_yaml_mapping(reader_root / "device.yaml"),
        modality=modality,
        device_family=device,
        device_identity=reader_root.name,
    )
    binding = normalize_binding(load_yaml_mapping(reader_root / "binding.yaml"))
    semantic_registry = merge_semantic_extensions(
        semantic_bundle["semantic_registry"],
        binding.extensions,
        namespace_label=f"readers.{modality}.{device}.extensions",
    )
    aliases = extract_semantic_aliases(semantic_registry)
    validate_binding_against_semantics(
        binding,
        semantic_registry=semantic_registry,
        aliases=aliases,
    )
    binding_plan = resolve_binding(
        binding,
        semantic_registry=semantic_registry,
        aliases=aliases,
    )
    metadata = load_optional_yaml_mapping(reader_root / "metadata.yaml")
    metadata_spec = normalize_reader_metadata(metadata, modality=modality, device_family=device)
    catalog_entry = reader_catalog_by_id().get(metadata_spec.reader_id)
    if catalog_entry is not None and catalog_entry.metadata.get("reader_class") is not None:
        expected_class = str(catalog_entry.metadata["reader_class"])
        if metadata_spec.reader_class is not None and metadata_spec.reader_class != expected_class:
            raise ReaderError(
                "Reader metadata class does not match reader catalog: "
                f"{metadata_spec.reader_class!r} != {expected_class!r}"
            )
    return ReaderDefinitionBundle(
        modality=modality,
        device=device,
        reader_root=reader_root,
        semantics=semantic_bundle,
        semantic_registry=MappingProxyType(semantic_registry),
        aliases=MappingProxyType(aliases),
        device_spec=device_spec,
        device_config=MappingProxyType(device_spec.as_mapping()),
        binding=binding,
        binding_plan=binding_plan,
        metadata=MappingProxyType(metadata),
        metadata_spec=metadata_spec,
        bibtex=read_text_file(reader_root / "bibtex.bib"),
    )


def load_reader_definition_bundle(modality: str, device: str) -> ReaderDefinitionBundle:
    """Load and cache validated sidecars for a canonical reader directory."""
    return _load_reader_definition_bundle_cached(
        readers_root().resolve(),
        semantics_defs_root().resolve(),
        _vocabulary.semantic_cache_epoch(),
        modality,
        device,
    )


load_reader_definition_bundle.cache_clear = _load_reader_definition_bundle_cached.cache_clear  # type: ignore[attr-defined]


def _optional_string(value: Any, *, label: str) -> str | None:
    if value in (None, ""):
        return None
    if not isinstance(value, str):
        raise ValueError(f"{label} must be a string")
    return value


def _required_string(value: Any, *, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a non-empty string")
    return value


def _normalize_device_mapping(value: Any, *, label: str) -> dict[Any, Any]:
    if value in (None, {}):
        return {}
    if not isinstance(value, Mapping):
        raise ValueError(f"{label} must be a mapping")
    normalized: dict[Any, Any] = {}
    for raw_key, raw_value in value.items():
        key = _normalize_device_key(raw_key, label=f"{label}.<key>")
        normalized[key] = _normalize_device_value(raw_value, label=f"{label}.{key}")
    return normalized


def _normalize_device_value(value: Any, *, label: str) -> Any:
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, list):
        return [
            _normalize_device_value(item, label=f"{label}[{idx}]") for idx, item in enumerate(value)
        ]
    if isinstance(value, Mapping):
        return _normalize_device_mapping(value, label=label)
    raise ValueError(
        f"{label} must contain only YAML scalars, lists, or mappings; got {type(value)!r}"
    )


def _normalize_device_key(value: Any, *, label: str) -> Any:
    if isinstance(value, str):
        return _required_string(value, label=label)
    if isinstance(value, (bool, int, float)):
        return value
    raise ValueError(f"{label} must be a YAML scalar key, got {type(value)!r}")


__all__ = [
    "ReaderDefinitionBundle",
    "ReaderDeviceSpec",
    "ReaderMetadataSpec",
    "load_optional_yaml_mapping",
    "load_reader_definition_bundle",
    "load_yaml_mapping",
    "normalize_reader_device_spec",
    "normalize_reader_metadata",
    "read_text_file",
]
