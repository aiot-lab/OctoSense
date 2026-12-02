"""Names shared by metadata rows, scoped to the adapter that owns the source."""

from __future__ import annotations

from collections.abc import Buffer, Iterator, Mapping
from typing import SupportsIndex, SupportsInt

from octosense.datasets.core.metadata_contract import get_metadata_field_contract


def metadata_int(value: object) -> int:
    """Read an integer-convertible field from a heterogeneous metadata row."""
    if isinstance(value, int):
        return int(value)
    if isinstance(value, (str, Buffer, SupportsInt, SupportsIndex)):
        return int(value)
    raise TypeError(f"Expected integer-convertible dataset metadata, got {type(value).__name__}")


class _MemberFieldAliases(Mapping[str, Mapping[str, str]]):
    """Read-only compatibility index derived from the adapter-owned schemas."""

    def __getitem__(self, dataset_id: str) -> Mapping[str, str]:
        contract = get_metadata_field_contract(dataset_id)
        if contract is None or not contract.member_aliases:
            raise KeyError(dataset_id)
        return contract.member_aliases

    def __iter__(self) -> Iterator[str]:
        from octosense.datasets.catalog import dataset_schemas

        return (dataset_id for dataset_id in dataset_schemas() if dataset_id in self)

    def __len__(self) -> int:
        return sum(1 for _ in self)


MEMBER_FIELD_ALIASES: Mapping[str, Mapping[str, str]] = _MemberFieldAliases()


def project_member_fields(
    source: Mapping[str, object], aliases: Mapping[str, str], *, keep_source: bool = False
) -> dict[str, object]:
    """Copy a row without parsing or coercing its original identifiers.

    A source spelling is coalesced only when its value and type match the
    canonical field. Older packages can carry distinct source values (e.g.
    './x' and 'x', or a separate split), which remain individually accessible.
    """
    result = dict(source)
    ambiguous: set[str] = set()
    for old, canonical in aliases.items():
        if old not in source or canonical in ambiguous:
            continue
        value = source[old]
        if canonical in result:
            existing = result[canonical]
            if type(existing) is not type(value) or existing != value:
                # Two source fields disagree and neither owns the canonical
                # name. Preserve both; dictionary order cannot decide an ID.
                if canonical not in source:
                    ambiguous.add(canonical)
                    del result[canonical]
                    for alias, target in aliases.items():
                        if target == canonical and alias in source:
                            result[alias] = source[alias]
                continue
        else:
            result[canonical] = value
        if not keep_source:
            del result[old]
    return result
