"""Manifest-based dataset fingerprint helpers."""

from __future__ import annotations

import hashlib
import json
from typing import Any


def dataset_digest(manifest_rows: list[dict[str, Any]]) -> str:
    """Hash canonical JSON manifest rows with SHA-256, preserving their row order.

    Args:
        manifest_rows (list[dict[str, Any]]): Structured records aligned with the selected sample
            positions.
    """
    payload = json.dumps(manifest_rows, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = ["dataset_digest"]
