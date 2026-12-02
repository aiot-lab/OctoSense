"""Shared dataset request and option contracts for the dataset public surface."""

from __future__ import annotations

import copy
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OCTOSENSE_DATASETS_ROOT_ENV = "OCTOSENSE_DATASETS_ROOT"


def resolve_declared_variant(
    variant: str | None,
    *,
    supported_variants: tuple[str, ...] | list[str],
    owner: str,
) -> str:
    """Resolve one declared variant from an explicit request only, never by fallback."""

    available = tuple(str(item) for item in supported_variants if str(item))
    candidate = "" if variant in {None, ""} else str(variant).strip()
    if candidate:
        if candidate not in available:
            supported = ", ".join(sorted(available)) or "<none>"
            raise ValueError(
                f"{owner} variant must be one of: {supported}. Received {candidate!r}."
            )
        return candidate
    supported = ", ".join(sorted(available)) or "<none>"
    raise ValueError(
        f"{owner} requires an explicit variant; "
        f"implicit default/singleton fallback is not supported. "
        f"Supported variants: {supported}."
    )


def get_dataset_storage_subdir(dataset_id: str) -> str:
    """Return the catalog storage directory name for a registered dataset.

    Args:
        dataset_id (str): Registered dataset identifier.
    """
    from octosense.datasets.catalog import get_dataset_card

    return str(get_dataset_card(dataset_id).default_root_subdir)


def resolve_dataset_root(
    dataset_id: str,
    *,
    override: str | Path | None,
) -> Path:
    """Resolve the canonical on-disk root for one builtin dataset."""

    if override is not None:
        return Path(override).expanduser().resolve()

    default_root_subdir = get_dataset_storage_subdir(dataset_id)
    datasets_root = os.environ.get(OCTOSENSE_DATASETS_ROOT_ENV)
    if not datasets_root:
        raise ValueError(
            f"Dataset '{dataset_id}' requires an explicit path or "
            f"{OCTOSENSE_DATASETS_ROOT_ENV}=... so the dataset owner can resolve "
            f"'{default_root_subdir}'."
        )
    return (Path(datasets_root).expanduser().resolve() / default_root_subdir).resolve()


def normalize_public_dataset_options(
    options: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Normalize public dataset options into a plain request-owned mapping."""

    if options is None:
        return {}
    if not isinstance(options, Mapping):
        raise TypeError("datasets.load(..., options=...) expects a mapping when provided.")
    normalized_options = {
        str(key): _normalize_public_dataset_option_value(value) for key, value in options.items()
    }
    if "allow_unsafe_pickle" in normalized_options:
        normalized_options["allow_unsafe_pickle"] = validate_allow_unsafe_pickle(
            normalized_options["allow_unsafe_pickle"]
        )
    return normalized_options


def validate_allow_unsafe_pickle(value: object) -> bool:
    """Validate the explicit pickle-deserialization trust flag."""

    if type(value) is not bool:
        raise TypeError("allow_unsafe_pickle must be a bool; truthy values are not accepted.")
    return value


def require_pickle_trust(path: Path, allow_unsafe_pickle: bool) -> None:
    """Refuse object deserialization unless the caller explicitly opts in."""

    if allow_unsafe_pickle is not True:
        raise PermissionError(
            f"Refusing to deserialize pickle data at {path} without an explicit trust decision. "
            "Pass allow_unsafe_pickle=True only for data you trust. "
            "Pickle deserialization can execute code."
        )


def resolve_allow_unsafe_pickle_option(options: Mapping[str, Any]) -> bool:
    """Resolve the request-owned pickle trust option with a safe default."""

    if "allow_unsafe_pickle" not in options:
        return False
    return validate_allow_unsafe_pickle(options["allow_unsafe_pickle"])


def _normalize_public_dataset_option_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _normalize_public_dataset_option_value(item) for key, item in value.items()
        }
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_normalize_public_dataset_option_value(item) for item in value)
    return value


def freeze_public_dataset_options_for_cache(
    options: Mapping[str, Any],
) -> tuple[tuple[str, object], ...]:
    """Convert normalized public dataset options into a stable hash-safe cache key."""

    return tuple(
        sorted(
            (str(key), _freeze_public_dataset_option_value(value)) for key, value in options.items()
        )
    )


def _freeze_public_dataset_option_value(value: Any) -> object:
    if isinstance(value, Mapping):
        return tuple(
            sorted(
                (str(key), _freeze_public_dataset_option_value(item)) for key, item in value.items()
            )
        )
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes, bytearray)):
        return tuple(_freeze_public_dataset_option_value(item) for item in value)
    try:
        hash(value)
    except TypeError as exc:
        raise TypeError(
            "datasets.load(..., options=...) only accepts hash-safe leaf values plus nested "
            f"mappings/sequences; received unsupported value type {type(value).__name__}."
        ) from exc
    # Equal numeric values can have different validity for a dataset option.
    return (type(value), value)


@dataclass(frozen=True)
class DatasetLoadRequest:
    """Canonical dataset request matching ``datasets.load(...)`` arguments."""

    dataset_id: str
    variant: str | None = None
    modalities: tuple[str, ...] = ()
    task: str | None = None
    sensor: str | None = None
    representation: str | None = None
    download: str | None = None
    dataset_root: Path | None = None
    source_root: Path | None = None
    options: dict[str, Any] = field(default_factory=dict)

    def to_dict(self, *, include_source_root: bool = False) -> dict[str, Any]:
        """Return isolated ``datasets.load(...)`` keyword arguments."""
        payload: dict[str, Any] = {
            "dataset_id": self.dataset_id,
            "modalities": list(self.modalities),
            "variant": self.variant,
            "task": self.task,
            "sensor": self.sensor,
            "representation": self.representation,
            "download": self.download,
            "path": None if self.dataset_root is None else str(self.dataset_root),
            "options": copy.deepcopy(self.options),
        }
        if include_source_root:
            payload["source_root"] = None if self.source_root is None else str(self.source_root)
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> DatasetLoadRequest:
        """Restore explicit loader arguments without acquiring or normalizing data."""
        allowed = {
            "dataset_id",
            "modalities",
            "variant",
            "task",
            "sensor",
            "representation",
            "download",
            "path",
            "options",
            "source_root",
        }
        if not isinstance(payload, Mapping) or set(payload) - allowed:
            raise ValueError("Invalid stored dataset load request fields")
        if not isinstance(payload.get("dataset_id"), str) or not payload["dataset_id"]:
            raise ValueError("Stored dataset load request requires dataset_id")
        modalities = payload.get("modalities", [])
        if not isinstance(modalities, (list, tuple)) or any(
            not isinstance(x, str) or not x for x in modalities
        ):
            raise TypeError("Stored dataset load request modalities must be names")
        for name in (
            "variant",
            "task",
            "sensor",
            "representation",
            "download",
            "path",
            "source_root",
        ):
            if payload.get(name) is not None and not isinstance(payload[name], str):
                raise TypeError(f"Stored dataset load request {name} must be a string or null")
        options = payload.get("options", {})
        if not isinstance(options, Mapping):
            raise TypeError("Stored dataset load request options must be a mapping")
        root = None if payload.get("path") is None else Path(payload["path"])
        return cls(
            dataset_id=payload["dataset_id"],
            modalities=tuple(modalities),
            variant=payload.get("variant"),
            task=payload.get("task"),
            sensor=payload.get("sensor"),
            representation=payload.get("representation"),
            download=payload.get("download"),
            dataset_root=root,
            source_root=(
                None if payload.get("source_root") is None else Path(payload["source_root"])
            ),
            options=copy.deepcopy(dict(options)),
        )

    def selected_modality(self) -> str | None:
        """Return the modality when the request already selects exactly one."""

        if len(self.modalities) != 1:
            return None
        return self.modalities[0]

    def require_single_modality(self, *, owner: str) -> str:
        """Internal helper for dataset owners that can project only one modality."""

        if not self.modalities:
            raise ValueError(f"{owner} requires exactly one modality selection.")
        if len(self.modalities) != 1:
            raise ValueError(
                f"{owner} requires exactly one modality selection; "
                f"received {list(self.modalities)!r}."
            )
        return self.modalities[0]
