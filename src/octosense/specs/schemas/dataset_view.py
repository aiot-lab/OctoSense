"""Source-backed dataset view selections, independent of training configuration."""

from __future__ import annotations

import copy
from dataclasses import dataclass

DATASET_VIEW_SPEC_KIND = "octosense.dataset_view"


@dataclass(slots=True)
class DatasetViewSpec:
    """A loader request and a metadata-only ordered selection."""

    request: dict[str, object]
    source: dict[str, object]
    selection: dict[str, object]
    split: str | None = None
    label_mapping: dict[str, int] | None = None

    def to_dict(self) -> dict[str, object]:
        payload = dict(
            kind=DATASET_VIEW_SPEC_KIND,
            schema_version=1,
            request=self.request,
            source=self.source,
            selection=self.selection,
            split=self.split,
        )
        if self.label_mapping is not None:
            payload["label_mapping"] = self.label_mapping
        return copy.deepcopy(payload)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> DatasetViewSpec:
        if payload.get("kind") != DATASET_VIEW_SPEC_KIND or payload.get("schema_version") != 1:
            raise ValueError("Unsupported dataset view spec kind or version")
        if set(payload) - {
            "kind",
            "schema_version",
            "request",
            "source",
            "selection",
            "split",
            "label_mapping",
        }:
            raise ValueError("Unknown dataset view spec fields")

        def mapping_field(key: str) -> dict[str, object]:
            value = payload.get(key)
            if not isinstance(value, dict):
                raise TypeError(f"Dataset view spec {key} must be a mapping")
            return copy.deepcopy(value)

        request, source, selection = (mapping_field(k) for k in ("request", "source", "selection"))
        split = payload.get("split")
        if split is not None and not isinstance(split, str):
            raise TypeError("Dataset view spec split must be a string or null")
        mapping = payload.get("label_mapping")
        if mapping is not None and (
            not isinstance(mapping, dict)
            or any(
                not isinstance(key, str) or type(value) is not int for key, value in mapping.items()
            )
        ):
            raise TypeError(
                "Dataset view spec label_mapping requires string names and integer class indices"
            )
        return cls(
            request,
            source,
            selection,
            split,
            copy.deepcopy(mapping),
        )
