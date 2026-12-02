"""Shared constants and schema helpers for the OPERAnet dataset definition."""

from __future__ import annotations

from typing import SupportsFloat, SupportsIndex, TypeGuard

from octosense.datasets.catalog import get_dataset_binding_payload, get_dataset_schema
from octosense.datasets.core.task_binding import task_vocabulary_labels

DATASET_ID = "operanet"
UWB_SYSTEMS = ("uwb1", "uwb2")
WIFI_SYSTEMS = ("wificsi1", "wificsi2")
WIFI_DEVICE_NAME = "OPERAnet Wi-Fi CSI sensor"
ACTIVITY_LABELS = (
    "noactivity",
    "sit",
    "stand",
    "walk",
    "bodyrotate",
    "liedown",
    "standfromlie",
)


def _operanet_schema_fields() -> dict[str, object]:
    return dict(get_dataset_schema(DATASET_ID).fields)


def _operanet_rf_profile(system_id: str) -> dict[str, object]:
    profiles = _operanet_schema_fields().get("rf_profiles")
    if not isinstance(profiles, dict):
        raise ValueError("OPERAnet schema.yaml must define mapping field rf_profiles.")
    profile = profiles.get(system_id)
    if not isinstance(profile, dict):
        raise ValueError(f"OPERAnet schema.yaml is missing rf_profiles.{system_id}.")
    return dict(profile)


def _is_float_convertible(
    value: object,
) -> TypeGuard[str | bytes | bytearray | SupportsFloat | SupportsIndex]:
    return (
        isinstance(value, (str, bytes, bytearray))
        or hasattr(value, "__float__")
        or hasattr(value, "__index__")
    )


def _optional_profile_float(payload: dict[str, object], key: str) -> float | None:
    value = payload.get(key)
    if value in {None, ""}:
        return None
    if not _is_float_convertible(value):
        raise TypeError(f"OPERAnet RF profile field '{key}' must be numeric, got {type(value)!r}")
    return float(value)


def task_activity_labels(task: str = "activity") -> tuple[str, ...]:
    """Return the ordered label vocabulary declared by an OPERAnet task binding."""
    binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    labels = task_vocabulary_labels(binding, owner=f"OPERAnet task '{task}'")
    if labels:
        return labels
    return ACTIVITY_LABELS


__all__ = [
    "ACTIVITY_LABELS",
    "DATASET_ID",
    "UWB_SYSTEMS",
    "WIFI_DEVICE_NAME",
    "WIFI_SYSTEMS",
    "_operanet_rf_profile",
    "_operanet_schema_fields",
    "_optional_profile_float",
    "task_activity_labels",
]
