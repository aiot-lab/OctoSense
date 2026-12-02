"""Stable shared abstractions for OctoSense."""

from __future__ import annotations

from octosense.core.contracts import TransformRecord
from octosense.core.describe import Describable, DescribeNode, ensure_describe_node
from octosense.core.errors import (
    ContractError,
    DimensionError,
    MetadataError,
    OctoSenseError,
)

__all__ = [
    "ContractError",
    "Describable",
    "DescribeNode",
    "DimensionError",
    "MetadataError",
    "OctoSenseError",
    "TransformRecord",
    "ensure_describe_node",
]
