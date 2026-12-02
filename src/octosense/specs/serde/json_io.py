"""JSON serialization helpers for benchmark documents."""

from __future__ import annotations

import json
from pathlib import Path

from octosense.specs.serde.canonical import (
    SerializableDocument,
    document_from_mapping,
    normalize_document,
)


def dump_json(document: SerializableDocument) -> str:
    """Return normalized, indented JSON with sorted keys and a trailing newline.

    Args:
        document: Benchmark spec or run manifest to serialize.

    Returns:
        str: JSON text; this function does not write a file.

    Raises:
        TypeError: If a retained field is not JSON-serializable.
    """
    return json.dumps(normalize_document(document), indent=2, sort_keys=True) + "\n"


def load_json(payload_or_path: str | Path) -> SerializableDocument:
    """Parse a benchmark spec or run manifest from JSON text or a UTF-8 file.

    Args:
        payload_or_path: A ``Path`` to read, JSON text beginning with ``{`` or
            ``[``, or an existing filename. Other strings are parsed as JSON.

    Returns:
        BenchmarkSpec or RunManifest: The document selected by kind or field set.

    Raises:
        OSError: If reading an explicitly selected file fails.
        ValueError: If JSON is invalid, does not contain an object, or does not
            identify a supported document. Nested schema errors propagate.
    """
    payload = _read_text(payload_or_path)
    data = json.loads(payload)
    if not isinstance(data, dict):
        raise ValueError("Spec JSON payload must decode to an object")
    return document_from_mapping(data)


def _read_text(payload_or_path: str | Path) -> str:
    if isinstance(payload_or_path, Path):
        return payload_or_path.read_text(encoding="utf-8")
    if _looks_like_json_payload(payload_or_path):
        return payload_or_path
    candidate = Path(payload_or_path)
    if candidate.exists():
        return candidate.read_text(encoding="utf-8")
    return payload_or_path


def _looks_like_json_payload(value: str) -> bool:
    stripped = value.lstrip()
    return stripped.startswith("{") or stripped.startswith("[")


__all__ = ["dump_json", "load_json"]
