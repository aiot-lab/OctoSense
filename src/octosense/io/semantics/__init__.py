"""Canonical sample-level signal semantics owned by ``octosense.io``."""

from __future__ import annotations

from octosense.io.semantics.metadata import (
    CoordinateAxis,
    SamplingState,
    SamplingStep,
    SignalMetadata,
)
from octosense.io.semantics.sampling import resolve_sampling
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.semantics.vocabulary import SCHEMA_VERSION, get_schema_version

__all__ = [
    "SCHEMA_VERSION",
    "AxisMetadata",
    "AxisSchema",
    "CoordinateAxis",
    "SamplingState",
    "SamplingStep",
    "SignalMetadata",
    "get_schema_version",
    "resolve_sampling",
]
