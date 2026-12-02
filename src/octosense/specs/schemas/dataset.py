"""Dataset schema owned by ``octosense.specs``."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from dataclasses import dataclass, field

_DATASET_SPEC_ALLOWED_FIELDS = frozenset(
    {
        "dataset_id",
        "modalities",
        "variant",
        "task",
        "sensor",
        "representation",
        "split_scheme",
        "dataset_root",
        "input_selection",
        "options",
    }
)
_PROMOTED_SELECTOR_OPTIONS = frozenset({"task", "sensor", "representation"})


@dataclass(slots=True)
class DatasetSpec:
    """Declarative dataset selection for a benchmark run."""

    dataset_id: str = ""
    modalities: list[str] = field(default_factory=list)
    variant: str | None = None
    task: str | None = None
    sensor: str | dict[str, object] | None = None
    representation: str | None = None
    split_scheme: str | None = None
    dataset_root: str | None = None
    input_selection: dict[str, object] | None = None
    options: dict[str, object] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.options, dict):
            raise TypeError("DatasetSpec.options must be a mapping when provided")
        forbidden = sorted(_PROMOTED_SELECTOR_OPTIONS.intersection(self.options))
        if forbidden:
            raise ValueError(
                f"DatasetSpec.options does not accept promoted selector(s) {forbidden!r}; "
                "set task/sensor/representation as top-level DatasetSpec fields."
            )

    def to_dict(self) -> dict[str, object]:
        """Return selectors with copied modality-list and mapping containers."""
        return {
            "dataset_id": self.dataset_id,
            "modalities": list(self.modalities),
            "variant": self.variant,
            "task": self.task,
            "sensor": copy.deepcopy(self.sensor),
            "representation": self.representation,
            "split_scheme": self.split_scheme,
            "dataset_root": self.dataset_root,
            "input_selection": (
                None if self.input_selection is None else copy.deepcopy(self.input_selection)
            ),
            "options": copy.deepcopy(self.options),
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, object] | None) -> DatasetSpec:
        """Parse dataset selectors without accessing the selected dataset."""
        if payload is None:
            return cls()
        if not isinstance(payload, Mapping):
            raise TypeError("DatasetSpec payload must be a mapping")
        unknown = sorted({str(key) for key in payload} - _DATASET_SPEC_ALLOWED_FIELDS)
        if unknown:
            raise ValueError(f"Unsupported DatasetSpec field(s): {', '.join(unknown)}")
        modalities = payload.get("modalities", [])
        if isinstance(modalities, str):
            modalities = [modalities]
        if not isinstance(modalities, list):
            raise TypeError("DatasetSpec.modalities must be a list of modality ids")
        sensor = _optional_sensor(payload.get("sensor"))
        input_selection = payload.get("input_selection")
        if input_selection is not None and not isinstance(input_selection, dict):
            raise TypeError("DatasetSpec.input_selection must be a mapping when provided")
        options = payload.get("options", {})
        if options is None:
            options = {}
        if not isinstance(options, dict):
            raise TypeError("DatasetSpec.options must be a mapping when provided")
        return cls(
            dataset_id=str(payload.get("dataset_id", "") or ""),
            modalities=[str(item) for item in modalities],
            variant=_optional_str(payload.get("variant")),
            task=_optional_str(payload.get("task")),
            sensor=sensor,
            representation=_optional_str(payload.get("representation")),
            split_scheme=_optional_str(payload.get("split_scheme")),
            dataset_root=_optional_str(payload.get("dataset_root")),
            input_selection=None if input_selection is None else copy.deepcopy(input_selection),
            options=copy.deepcopy(options),
        )


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value).strip()
    return text if text else None


def _optional_sensor(value: object) -> str | dict[str, object] | None:
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return text if text else None
    if isinstance(value, dict):
        return copy.deepcopy(value)
    raise TypeError(
        f"DatasetSpec.sensor must be a string, mapping, or None; got {type(value).__name__}"
    )


__all__ = ["DatasetSpec"]
