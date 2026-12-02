"""Shared transform provenance records."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass
class TransformRecord:
    """One provenance record for a semantic transform application."""

    name: str
    params: dict[str, Any] = field(default_factory=dict)
    consumed_axes: list[str] = field(default_factory=list)
    produced_axes: list[str] = field(default_factory=list)
    derivation: str = ""
    timestamp: float = 0.0


__all__ = ["TransformRecord"]
