"""Canonical public reader surface rooted at slash ids and modality namespaces."""

from __future__ import annotations

from functools import lru_cache
from importlib import import_module

from octosense.io.readers._base import CanonicalReader
from octosense.io.readers._catalog import (
    ReaderCatalogEntry,
    canonicalize_reader_id,
    reader_catalog_by_id,
)


@lru_cache(maxsize=1)
def _catalog() -> dict[str, ReaderCatalogEntry]:
    return reader_catalog_by_id()


def _resolve_catalog_entry(reader_id: str) -> ReaderCatalogEntry:
    normalized = canonicalize_reader_id(reader_id)
    entry = _catalog().get(normalized)
    if entry is None:
        known = ", ".join(sorted(_catalog()))
        raise KeyError(
            f"Unknown reader id {reader_id!r}; expected '<modality>/<device_family>' such as "
            f"'wifi/iwl5300'. Known ids: {known}"
        )
    return entry


@lru_cache(maxsize=1)
def _reader_classes_by_modality() -> dict[str, dict[str, str]]:
    grouped: dict[str, dict[str, str]] = {}
    for entry in _catalog().values():
        grouped.setdefault(entry.descriptor.modality, {})[entry.descriptor.reader_class] = (
            entry.import_path
        )
    return {modality: dict(sorted(classes.items())) for modality, classes in grouped.items()}


def _load_symbol(import_path: str) -> object:
    module_name, attr_name = import_path.split(":")
    return getattr(import_module(module_name), attr_name)


def load(reader_id: str, **kwargs: object) -> CanonicalReader:
    """Instantiate a reader from its canonical ``<modality>/<device_family>`` id."""

    reader = _load_symbol(_resolve_catalog_entry(reader_id).import_path)
    if not isinstance(reader, type) or not issubclass(reader, CanonicalReader):
        raise TypeError(f"Catalog entry {reader_id!r} is not a canonical reader")
    return reader(**kwargs)


def _modality_exports(modality: str) -> list[str]:
    """Return the catalog-backed public classes for a modality package."""
    return sorted(_reader_classes_by_modality().get(modality, {}))


def _load_modality_member(modality: str, name: str) -> object:
    """Resolve a class lazily without importing other reader backends."""
    import_path = _reader_classes_by_modality().get(modality, {}).get(name)
    if import_path is None:
        raise AttributeError(f"module 'octosense.io.readers.{modality}' has no attribute {name!r}")
    return _load_symbol(import_path)


def __getattr__(name: str) -> object:
    if name in _reader_classes_by_modality():
        namespace = import_module(f"{__name__}.{name}")
        globals()[name] = namespace
        return namespace
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_reader_classes_by_modality()))


__all__ = ["load", "wifi", "mmwave", "uwb", "ble", "acoustic"]
