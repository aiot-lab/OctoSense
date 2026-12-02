"""Metadata overlap helpers."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class LeakageReport:
    """Record confirmed and undetermined composite metadata overlaps between two populations.

    Attributes:
        fields (tuple[str, ...]): Ordered metadata fields forming each composite group key.
        overlapping_keys (tuple[tuple[object, ...], ...]): Unique complete composite identities
            (no ``None`` values) confirmed on both sides.
        undetermined_keys (tuple[tuple[object, ...], ...]): Exact shared incomplete composite
            identities (containing at least one ``None`` value) present on both sides.
    """

    fields: tuple[str, ...]
    overlapping_keys: tuple[tuple[object, ...], ...]
    undetermined_keys: tuple[tuple[object, ...], ...] = ()
    _undetermined_counts: tuple[tuple[str, int], ...] = ()

    @property
    def undetermined_counts(self) -> dict[str, int]:
        """Return per-field counts of compatible key pairs with missing (``None``) values."""
        return dict(getattr(self, "_undetermined_counts", ()))

    @property
    def has_leakage(self) -> bool:
        """Return whether at least one complete composite metadata key occurs on both sides."""
        return bool(self.overlapping_keys)

    @property
    def has_undetermined(self) -> bool:
        """Return whether any compatible key pair across sides has missing (``None``) values."""
        return bool(self.undetermined_keys or getattr(self, "_undetermined_counts", ()))

    def to_dict(self) -> dict[str, object]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "fields": list(self.fields),
            "has_leakage": self.has_leakage,
            "overlapping_keys": [list(item) for item in self.overlapping_keys],
            "has_undetermined": self.has_undetermined,
            "undetermined_keys": [list(item) for item in self.undetermined_keys],
            "undetermined_counts": self.undetermined_counts,
        }


class OverlapSummary(dict[str, list[object]]):
    """Backward-compatible dict mapping fields to confirmed shared values plus undetermined counts.

    Compares equal to a plain ``dict[str, list[object]]`` so existing callers continue working,
    while exposing ``undetermined``, ``determined``, ``has_overlap``, and ``is_disjoint`` to
    distinguish confirmed disjointness from comparisons where either side contains missing
    (``None``) identity values.
    """

    def __init__(
        self,
        overlaps: dict[str, list[object]] | None = None,
        *,
        undetermined: dict[str, int] | None = None,
    ) -> None:
        super().__init__(overlaps or {})
        self.undetermined: dict[str, int] = {
            str(field_name): int(count)
            for field_name, count in (undetermined or {}).items()
            if int(count) > 0
        }

    @property
    def determined(self) -> bool:
        """Return ``True`` when no compatible key pairs had ``None`` field values."""
        return not bool(getattr(self, "undetermined", None))

    @property
    def has_overlap(self) -> bool:
        """Return ``True`` when at least one complete non-null composite identity overlaps."""
        return any(bool(values) for values in self.values())

    @property
    def is_disjoint(self) -> bool:
        """Return ``True`` when splits are fully determined and share zero overlapping keys."""
        return self.determined and not self.has_overlap

    def copy(self) -> OverlapSummary:
        return OverlapSummary(
            {
                key: list(values) if isinstance(values, list) else values
                for key, values in self.items()
            },
            undetermined=dict(getattr(self, "undetermined", None) or {}),
        )


def normalize_leakage_fields(
    fields: Sequence[str],
    *,
    owner: str,
) -> tuple[str, ...]:
    """Strip field names and reject empty or duplicate composite-key components.

    Args:
        fields (Sequence[str]): Ordered metadata fields defining each composite comparison key.
        owner (str): Context label included in validation errors.
    """
    normalized: list[str] = []
    seen: set[str] = set()
    for field_name in fields:
        candidate = str(field_name).strip()
        if not candidate:
            raise ValueError(f"{owner} leakage fields must be non-empty strings.")
        if candidate in seen:
            raise ValueError(
                f"{owner} leakage fields must be unique after normalization; "
                f"got duplicate {candidate!r}."
            )
        seen.add(candidate)
        normalized.append(candidate)
    if not normalized:
        raise ValueError(f"{owner} leakage fields must not be empty.")
    return tuple(normalized)


def _row_overlap_key(
    row: dict[str, Any],
    *,
    fields: tuple[str, ...],
) -> tuple[object, ...]:
    return tuple(row.get(field) for field in fields)


def _available_metadata_fields(rows: list[dict[str, Any]]) -> set[str]:
    return {str(field_name) for row in rows for field_name in row if str(field_name).strip()}


def _normalize_declared_metadata_fields(
    fields: Sequence[str] | None,
) -> tuple[str, ...]:
    if fields is None:
        return ()
    normalized: list[str] = []
    for field_name in fields:
        candidate = str(field_name).strip()
        if candidate and candidate not in normalized:
            normalized.append(candidate)
    return tuple(normalized)


def _validate_overlap_fields_exist(
    rows: list[dict[str, Any]],
    *,
    fields: tuple[str, ...],
    side: str,
    declared_fields: Sequence[str] | None = None,
) -> None:
    available_fields = set(_normalize_declared_metadata_fields(declared_fields))
    if not available_fields:
        available_fields = _available_metadata_fields(rows)
    if not available_fields:
        return
    missing_fields = tuple(field for field in fields if field not in available_fields)
    if not missing_fields:
        return
    missing_text = ", ".join(repr(field) for field in missing_fields)
    available_text = ", ".join(sorted(available_fields))
    raise ValueError(
        f"metadata overlap fields must exist in {side} metadata rows; missing {missing_text}. "
        f"Available fields: {available_text}"
    )


def _accumulate_missing_pair_counts(
    keys_a: Sequence[tuple[object, ...]],
    keys_b: Sequence[tuple[object, ...]],
    *,
    num_fields: int,
    missing_counts: list[int],
) -> None:
    if not keys_a or not keys_b:
        return
    indexed, probed = (keys_a, keys_b) if len(keys_a) <= len(keys_b) else (keys_b, keys_a)
    all_bits = (1 << len(indexed)) - 1
    none_bits = [0] * num_fields
    value_bits: list[dict[object, int]] = [defaultdict(int) for _ in range(num_fields)]
    for bit_pos, key in enumerate(indexed):
        bit = 1 << bit_pos
        for field_idx, value in enumerate(key):
            if value is None:
                none_bits[field_idx] |= bit
            else:
                value_bits[field_idx][value] |= bit

    for key in probed:
        compat = all_bits
        for field_idx, value in enumerate(key):
            if value is not None:
                v_map = value_bits[field_idx]
                compat &= (v_map.get(value, 0) if v_map else 0) | none_bits[field_idx]
                if not compat:
                    break
        if not compat:
            continue
        total_compat = compat.bit_count()
        for field_idx, value in enumerate(key):
            if value is None:
                missing_counts[field_idx] += total_compat
            else:
                missing_in_indexed = compat & none_bits[field_idx]
                if missing_in_indexed:
                    missing_counts[field_idx] += missing_in_indexed.bit_count()


def summarize_metadata_overlap(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    *,
    fields: Sequence[str],
    left_declared_fields: Sequence[str] | None = None,
    right_declared_fields: Sequence[str] | None = None,
) -> OverlapSummary:
    """Return distinct values per field from confirmed complete-key overlaps.

    Returns an :class:`OverlapSummary` (a ``dict`` subclass) so callers that index or compare
    against plain dictionaries remain compatible while inspecting ``.determined`` and
    ``.undetermined`` to detect compatible pairs with missing (``None``) identity values.

    Args:
        left (list[dict[str, Any]]): Metadata records from the first population.
        right (list[dict[str, Any]]): Metadata records from the second population.
        fields (Sequence[str]): Ordered metadata fields defining each composite comparison key.
        left_declared_fields (Sequence[str] | None): Schema-declared fields for the left population,
            including empty inputs.
        right_declared_fields (Sequence[str] | None): Schema-declared fields for the right
            population, including empty inputs.
    """
    report = build_leakage_report(
        left,
        right,
        fields=fields,
        left_declared_fields=left_declared_fields,
        right_declared_fields=right_declared_fields,
    )
    overlaps: dict[str, list[object]] = {}
    for index, field_name in enumerate(report.fields):
        values = {key[index] for key in report.overlapping_keys}
        overlaps[field_name] = sorted(values, key=lambda value: str(value))
    return OverlapSummary(
        overlaps,
        undetermined=report.undetermined_counts,
    )


def build_leakage_report(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    *,
    fields: Sequence[str],
    left_declared_fields: Sequence[str] | None = None,
    right_declared_fields: Sequence[str] | None = None,
) -> LeakageReport:
    """Compare composite metadata identities and return confirmed and undetermined overlaps.

    Confirmed overlaps require complete keys with no ``None`` field values. Keys with missing
    (``None``) values are evaluated via bitset inverted-index projection so both one-sided and
    two-sided missingness are reported in ``undetermined_counts`` without ``O(|L| * |R|)``
    pair materialization or ``O(4^F)`` mask-pair blowup.

    Args:
        left (list[dict[str, Any]]): Metadata records from the first population.
        right (list[dict[str, Any]]): Metadata records from the second population.
        fields (Sequence[str]): Ordered metadata fields defining each composite comparison key.
        left_declared_fields (Sequence[str] | None): Schema-declared fields for the left population,
            including empty inputs.
        right_declared_fields (Sequence[str] | None): Schema-declared fields for the right
            population, including empty inputs.

    Returns:
        LeakageReport: Normalized fields, confirmed complete overlapping keys, exact shared
            incomplete keys, and per-field undetermined pair counts.

    Raises:
        ValueError: Field names are empty or duplicated, or a requested field is
            absent from a side's available or explicitly declared metadata fields.
    """
    normalized_fields = normalize_leakage_fields(
        fields,
        owner="metadata overlap",
    )
    _validate_overlap_fields_exist(
        left,
        fields=normalized_fields,
        side="left",
        declared_fields=left_declared_fields,
    )
    _validate_overlap_fields_exist(
        right,
        fields=normalized_fields,
        side="right",
        declared_fields=right_declared_fields,
    )
    num_fields = len(normalized_fields)
    overlapping_keys: tuple[tuple[object, ...], ...]
    undetermined_keys: tuple[tuple[object, ...], ...]
    undetermined_counts: tuple[tuple[str, int], ...]
    if num_fields == 1:
        field_name = normalized_fields[0]
        left_values = {row.get(field_name) for row in left}
        right_values = {row.get(field_name) for row in right}
        left_has_none = None in left_values
        right_has_none = None in right_values
        left_known = left_values - {None} if left_has_none else left_values
        right_known = right_values - {None} if right_has_none else right_values
        overlapping_keys = tuple((value,) for value in sorted(left_known & right_known, key=str))
        undetermined_keys = ((None,),) if (left_has_none and right_has_none) else ()
        pair_count = (
            (len(right_known) if left_has_none else 0)
            + (len(left_known) if right_has_none else 0)
            + (1 if left_has_none and right_has_none else 0)
        )
        undetermined_counts = ((field_name, pair_count),) if pair_count > 0 else ()
        return LeakageReport(
            fields=normalized_fields,
            overlapping_keys=overlapping_keys,
            undetermined_keys=undetermined_keys,
            _undetermined_counts=undetermined_counts,
        )

    complete_left: set[tuple[object, ...]] = set()
    incomplete_left: set[tuple[object, ...]] = set()
    for row in left:
        key = _row_overlap_key(row, fields=normalized_fields)
        if any(value is None for value in key):
            incomplete_left.add(key)
        else:
            complete_left.add(key)

    complete_right: set[tuple[object, ...]] = set()
    incomplete_right: set[tuple[object, ...]] = set()
    for row in right:
        key = _row_overlap_key(row, fields=normalized_fields)
        if any(value is None for value in key):
            incomplete_right.add(key)
        else:
            complete_right.add(key)

    overlapping_keys = tuple(
        sorted(
            complete_left & complete_right,
            key=lambda item: tuple(str(value) for value in item),
        )
    )
    if not incomplete_left and not incomplete_right:
        return LeakageReport(
            fields=normalized_fields,
            overlapping_keys=overlapping_keys,
        )

    undetermined_keys = tuple(
        sorted(
            incomplete_left & incomplete_right,
            key=lambda item: tuple(str(value) for value in item),
        )
    )
    missing_counts = [0] * num_fields
    incomplete_left_list = list(incomplete_left)
    incomplete_right_list = list(incomplete_right)
    _accumulate_missing_pair_counts(
        incomplete_left_list,
        list(complete_right) + incomplete_right_list,
        num_fields=num_fields,
        missing_counts=missing_counts,
    )
    _accumulate_missing_pair_counts(
        list(complete_left),
        incomplete_right_list,
        num_fields=num_fields,
        missing_counts=missing_counts,
    )
    undetermined_counts = tuple(
        (field_name, missing_counts[index])
        for index, field_name in enumerate(normalized_fields)
        if missing_counts[index] > 0
    )
    return LeakageReport(
        fields=normalized_fields,
        overlapping_keys=overlapping_keys,
        undetermined_keys=undetermined_keys,
        _undetermined_counts=undetermined_counts,
    )


def metadata_overlap(
    left: list[dict[str, Any]],
    right: list[dict[str, Any]],
    fields: Sequence[str],
) -> list[dict[str, Any]]:
    """Copy left-hand rows whose composite metadata key also occurs on the right.

    Args:
        left (list[dict[str, Any]]): Metadata records from the first population.
        right (list[dict[str, Any]]): Metadata records from the second population.
        fields (Sequence[str]): Ordered metadata fields defining each composite comparison key.
    """
    report = build_leakage_report(left, right, fields=fields)
    shared_keys = set(report.overlapping_keys) | set(report.undetermined_keys)
    overlaps: list[dict[str, Any]] = []
    for row in left:
        key = _row_overlap_key(row, fields=report.fields)
        if key in shared_keys:
            overlaps.append(dict(row))
    return overlaps


__all__ = [
    "LeakageReport",
    "OverlapSummary",
    "build_leakage_report",
    "metadata_overlap",
    "normalize_leakage_fields",
    "summarize_metadata_overlap",
]
