"""YAML serialization helpers for benchmark documents."""

from __future__ import annotations

from pathlib import Path

import yaml

from octosense.specs.serde.canonical import (
    SerializableDocument,
    document_from_mapping,
    normalize_document,
)


def load_yaml(payload_or_path: str | Path) -> SerializableDocument:
    """Safely parse a benchmark spec or run manifest from YAML text or a file.

    Args:
        payload_or_path: A ``Path`` to read or YAML text. Strings containing a
            newline or colon, or starting with ``---``, are treated as text;
            otherwise an existing filename is read as UTF-8.

    Returns:
        BenchmarkSpec or RunManifest: The document selected by kind or field set.

    Raises:
        OSError: If reading an explicitly selected file fails.
        yaml.YAMLError: If the input is not valid safe-loadable YAML.
        ValueError: If the payload is not a mapping or its schema is unrecognized.
    """
    payload = _read_text(payload_or_path)
    data = yaml.safe_load(payload)
    if not isinstance(data, dict):
        raise ValueError("Spec YAML payload must decode to a mapping")
    return document_from_mapping(data)


def dump_yaml(document: SerializableDocument) -> str:
    """Return safe YAML for a normalized document without sorting its keys.

    Args:
        document: Benchmark spec or run manifest to serialize.

    Returns:
        str: YAML text with null-valued mapping entries omitted. No file is
        written, and mapping insertion order is retained.

    Raises:
        yaml.representer.RepresenterError: If a field lacks a safe representation.
    """
    return yaml.safe_dump(normalize_document(document), sort_keys=False)


def _read_text(payload_or_path: str | Path) -> str:
    if isinstance(payload_or_path, Path):
        return payload_or_path.read_text(encoding="utf-8")
    if _looks_like_yaml_payload(payload_or_path):
        return payload_or_path
    candidate = Path(payload_or_path)
    if candidate.exists():
        return candidate.read_text(encoding="utf-8")
    return payload_or_path


def _looks_like_yaml_payload(value: str) -> bool:
    return "\n" in value or ":" in value or value.lstrip().startswith("---")


__all__ = ["dump_yaml", "load_yaml"]
