"""Cached adapter declarations for shared metadata names."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import cache
from types import MappingProxyType

SHARED_DATASET_FIELDS = (
    "variant",
    "variant_key",
    "representation",
    "sample_unit",
    "source_layout",
    "source_revision",
    "source_repository",
    "source_manifest_sha256",
    "label_names",
    "label_count",
    "target_kind",
    "target_schema",
    "split_scheme",
    "task",
)


@dataclass(frozen=True)
class MetadataFieldContract:
    """Source-to-canonical names owned by one adapter's schema.yaml.

    Member aliases preserve values and types. Dataset aliases promote declared
    legacy extra values into shared typed fields, with modality as the only
    scalar-to-sequence conversion. Shared typed names also promote themselves.
    """

    member_aliases: Mapping[str, str]
    dataset_aliases: Mapping[str, str]


def _aliases(value: object, *, owner: str) -> Mapping[str, str]:
    if not isinstance(value, Mapping) or any(
        not isinstance(key, str) or not key or not isinstance(target, str) or not target
        for key, target in value.items()
    ):
        raise TypeError(f"{owner} requires a mapping of nonempty field names")
    aliases = dict(value)
    if set(aliases) & set(aliases.values()):
        raise ValueError(f"{owner} aliases must point directly to canonical field names")
    return MappingProxyType(aliases)


@cache
def get_metadata_field_contract(dataset_id: str) -> MetadataFieldContract | None:
    """Read a catalog-owned declaration once, without importing sample readers.

    Unknown owners and schemas without a declaration have no implicit aliases.
    The catalog already caches its packaged schemas, including for saved views
    that no longer have a live source adapter instance.
    """
    from octosense.datasets.catalog import get_dataset_schema

    try:
        schema = get_dataset_schema(dataset_id)
    except KeyError:
        return None
    declaration = schema.fields.get("metadata_normalization")
    if declaration is None:
        return None
    if not isinstance(declaration, Mapping) or set(declaration) != {
        "member_aliases",
        "dataset_aliases",
    }:
        raise ValueError(f"Dataset {dataset_id!r} requires member_aliases and dataset_aliases")
    members = _aliases(declaration["member_aliases"], owner=f"{dataset_id} member_aliases")
    dataset = _aliases(declaration["dataset_aliases"], owner=f"{dataset_id} dataset_aliases")
    unsupported = set(dataset.values()) - {*SHARED_DATASET_FIELDS, "modalities"}
    if unsupported:
        raise ValueError(
            f"Dataset {dataset_id!r} targets unsupported "
            f"typed metadata fields {sorted(unsupported)}"
        )
    return MetadataFieldContract(members, dataset)
