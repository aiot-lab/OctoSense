"""Canonical document normalization and digest helpers."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from typing import Any

from octosense.specs.schemas.benchmark import BENCHMARK_SPEC_KIND, BenchmarkSpec
from octosense.specs.schemas.dataset_view import DATASET_VIEW_SPEC_KIND, DatasetViewSpec
from octosense.specs.schemas.run_manifest import RUN_MANIFEST_KIND, RunManifest

SerializableDocument = BenchmarkSpec | RunManifest | DatasetViewSpec


def document_from_mapping(payload: Mapping[str, Any]) -> SerializableDocument:
    """Select a document schema by its kind or benchmark component fields.

    Args:
        payload: Serialized view, benchmark request, or run manifest.

    Returns:
        BenchmarkSpec or RunManifest: A document parsed by its schema.

    Raises:
        ValueError: If neither document kind can be recognized or a schema
            rejects a field value.
        TypeError: If a nested schema field has an unsupported type.
    """
    data = dict(payload)
    if "kind" in data and data["kind"] is not None:
        kind = str(data["kind"]).strip()
        if kind == DATASET_VIEW_SPEC_KIND:
            return DatasetViewSpec.from_dict(data)
        if kind == RUN_MANIFEST_KIND:
            return RunManifest.from_dict(data)
        if kind == BENCHMARK_SPEC_KIND:
            return BenchmarkSpec.from_dict(data)
        raise ValueError(f"Unsupported serialization document kind: {payload['kind']!r}")
    if {"dataset", "transform", "model", "runtime"} <= data.keys():
        return BenchmarkSpec.from_dict(data)
    raise ValueError(
        "Unable to resolve serialization document kind. "
        "Expected BenchmarkSpec, RunManifest or DatasetViewSpec payload."
    )


def normalize_document(document: SerializableDocument) -> dict[str, Any]:
    """Serialize a document and recursively omit null-valued mapping entries.

    Args:
        document: A benchmark spec or run manifest implementing ``to_dict``.

    Returns:
        dict: A new tree of mappings and lists. List order and null list items
        are preserved; scalar values are not coerced.
    """
    return {
        key: _normalize_value(value)
        for key, value in document.to_dict().items()
        if value is not None
    }


def canonical_dump(document: SerializableDocument) -> str:
    """Return compact, key-sorted JSON for a normalized document.

    Args:
        document: Benchmark spec or run manifest to normalize and serialize.

    Returns:
        str: Deterministic JSON with sorted mapping keys, preserved list order,
        ASCII escaping, and no trailing newline.

    Raises:
        TypeError: If a retained value cannot be encoded by ``json.dumps``.
    """
    return json.dumps(normalize_document(document), sort_keys=True, separators=(",", ":"))


def document_digest(document: SerializableDocument) -> str:
    """Return the SHA-256 hex digest of a document's canonical UTF-8 JSON.

    Args:
        document: Benchmark spec or run manifest whose serialized fields to hash.

    Returns:
        str: A 64-character hexadecimal digest. Referenced files are not read;
        this digest identifies document content, not external artifact bytes.
    """
    return hashlib.sha256(canonical_dump(document).encode("utf-8")).hexdigest()


def spec_digest(spec: BenchmarkSpec) -> str:
    """Return the SHA-256 digest of the benchmark spec's canonical document."""
    return document_digest(spec)


def manifest_digest(manifest: RunManifest) -> str:
    """Return the SHA-256 digest of the run manifest's canonical document."""
    return document_digest(manifest)


def _normalize_value(value: Any) -> Any:
    if isinstance(value, dict):
        normalized: dict[str, Any] = {}
        for key, item in value.items():
            if item is None:
                continue
            normalized[key] = _normalize_value(item)
        return normalized
    if isinstance(value, list):
        return [_normalize_value(item) for item in value]
    return value


__all__ = [
    "SerializableDocument",
    "canonical_dump",
    "document_digest",
    "document_from_mapping",
    "manifest_digest",
    "normalize_document",
    "spec_digest",
]
