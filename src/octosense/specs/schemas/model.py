"""Model schema owned by ``octosense.specs``."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class ModelSpec:
    """Declarative model selection for a benchmark run."""

    model_id: str = ""
    weights_id: str | None = None
    initial_state_path: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.weights_id is not None and self.initial_state_path is not None:
            raise ValueError("ModelSpec.weights_id and initial_state_path are mutually exclusive")

    def to_dict(self) -> dict[str, object]:
        """Serialize model selection, omitting an unset initial-state path."""
        payload: dict[str, object] = {
            "model_id": self.model_id,
            "weights_id": self.weights_id,
            "overrides": dict(self.overrides),
        }
        if self.initial_state_path is not None:
            payload["initial_state_path"] = self.initial_state_path
        return payload

    @classmethod
    def from_dict(cls, payload: Mapping[str, object] | None) -> ModelSpec:
        """Parse model construction settings without instantiating a model."""
        if payload is None:
            return cls()
        if not isinstance(payload, Mapping):
            raise TypeError("ModelSpec must be a mapping")
        allowed = {"model_id", "weights_id", "initial_state_path", "overrides"}
        unknown = sorted({str(key) for key in payload} - allowed)
        if unknown:
            raise ValueError(f"Unsupported ModelSpec field(s): {', '.join(unknown)}")
        overrides = payload.get("overrides", {})
        if overrides is None:
            overrides = {}
        if not isinstance(overrides, Mapping):
            raise TypeError("ModelSpec.overrides must be a mapping")
        weights_id = _optional_str(payload.get("weights_id"))
        initial_state_path = _optional_str(payload.get("initial_state_path"))
        if weights_id is not None and initial_state_path is not None:
            raise ValueError("ModelSpec.weights_id and initial_state_path are mutually exclusive")
        return cls(
            model_id=str(payload.get("model_id", "") or ""),
            weights_id=weights_id,
            initial_state_path=initial_state_path,
            overrides=dict(overrides),
        )


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    text = str(value)
    return text if text else None


__all__ = ["ModelSpec"]
