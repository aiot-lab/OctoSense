"""Metadata partition helpers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any

from octosense.datasets.views.filter import MetadataFilter, compile_metadata_filter


@dataclass(frozen=True)
class PartitionPlan:
    """Two-way partition over metadata rows."""

    equals: Mapping[str, object] = field(default_factory=dict)
    predicate: Callable[[dict[str, object]], bool] | None = None
    matched_split_name: str | None = None
    remainder_split_name: str | None = None

    def selector(self) -> MetadataFilter:
        """Build the metadata predicate represented by this partition plan."""
        return MetadataFilter(equals=dict(self.equals), predicate=self.predicate)


def partition_positions(
    rows: Iterable[Mapping[str, Any]],
    *,
    predicate: Callable[[dict[str, object]], bool] | None = None,
    **equals: object,
) -> tuple[list[int], list[int]]:
    """Partition row positions into matching and remaining lists without reordering either list.

    Args:
        rows (list[dict[str, Any]]): Ordered metadata records; sample payloads are not read.
        predicate (Callable[[dict[str, object]], bool] | None): Optional row predicate applied
            together with equality conditions.
        equals (object): Metadata field/value equality conditions combined with logical AND.
    """
    selector = compile_metadata_filter(predicate=predicate, **equals)
    selected: list[int] = []
    remainder: list[int] = []
    for index, row in enumerate(rows):
        positions = selected if selector.matches(row) else remainder
        positions.append(index)
    return selected, remainder


def partition_rows(rows: list[dict[str, Any]], key: str) -> dict[Any, list[int]]:
    """Group metadata rows by ``row.get(key)``, including a ``None`` group for missing keys.

    Args:
        rows (list[dict[str, Any]]): Ordered metadata records; sample payloads are not read.
        key (str): Metadata field used as the grouping key; missing values map to ``None``.
    """
    partitions: dict[Any, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        partitions[row.get(key)].append(index)
    return dict(partitions)


__all__ = ["PartitionPlan", "partition_positions", "partition_rows"]
