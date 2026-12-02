"""Metadata filter helpers."""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class MetadataFilter:
    """Declarative metadata filter used by DatasetView."""

    equals: Mapping[str, object] = field(default_factory=dict)
    predicate: Callable[[dict[str, object]], bool] | None = None

    def matches(self, row: Mapping[str, Any]) -> bool:
        """Return whether a row satisfies the predicate and every equality constraint.

        Args:
            row (Mapping[str, Any]): Metadata row to inspect.
        """
        materialized = {str(key): value for key, value in row.items()}
        if self.predicate is not None and not bool(self.predicate(copy.deepcopy(materialized))):
            return False
        return all(materialized.get(key) == value for key, value in self.equals.items())

    def select_positions(self, rows: Iterable[Mapping[str, Any]]) -> list[int]:
        """Return matching row positions in their original order.

        Args:
            rows (list[dict[str, Any]]): Ordered metadata records; sample payloads are not read.
        """
        return [index for index, row in enumerate(rows) if self.matches(row)]


def compile_metadata_filter(
    *,
    predicate: Callable[[dict[str, object]], bool] | None = None,
    **equals: object,
) -> MetadataFilter:
    """Combine an optional predicate with exact metadata-value constraints.

    Args:
        predicate (Callable[[dict[str, object]], bool] | None): Optional row predicate applied
            together with equality conditions.
        equals (object): Metadata field/value equality conditions combined with logical AND.
    """
    return MetadataFilter(equals=dict(equals), predicate=predicate)


def filter_rows(rows: list[dict[str, Any]], **equals: Any) -> list[int]:
    """Return metadata rows satisfying both the predicate and equality constraints.

    Args:
        rows (list[dict[str, Any]]): Ordered metadata records; sample payloads are not read.
        equals (Any): Metadata field/value equality conditions combined with logical AND.
    """
    return compile_metadata_filter(**equals).select_positions(rows)


__all__ = ["MetadataFilter", "compile_metadata_filter", "filter_rows"]
