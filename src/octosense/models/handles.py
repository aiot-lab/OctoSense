"""Deferred inspection of registered model contracts."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from octosense.core.contracts.model import ModelInputContract, ModelOutputContract
from octosense.models.boundary import ModelBoundarySpec, _resolve_model_boundary
from octosense.models.registry import _get_model_registration
from octosense.models.weights.loaders import normalize_weights_id


@dataclass(frozen=True)
class ModelHandle:
    """Describe the boundary of a registered model without allocating parameters."""

    model_id: str
    weights_id: str | None = None
    overrides: dict[str, Any] = field(default_factory=dict)
    _boundary: ModelBoundarySpec = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        normalized_model_id = _get_model_registration(self.model_id).model_id
        merged_overrides, boundary = _resolve_model_boundary(
            normalized_model_id,
            entry_overrides=self.overrides,
        )
        resolved_weights_id = normalize_weights_id(
            normalized_model_id,
            weights_id=self.weights_id,
        )
        object.__setattr__(self, "model_id", normalized_model_id)
        object.__setattr__(self, "weights_id", resolved_weights_id)
        object.__setattr__(self, "overrides", merged_overrides)
        object.__setattr__(self, "_boundary", boundary)

    @property
    def boundary(self) -> ModelBoundarySpec:
        """Return the resolved input, output, and unresolved-override boundary."""
        return self._boundary

    @property
    def unresolved_overrides(self) -> tuple[str, ...]:
        """Return the override names still required before this handle can be materialized."""
        return self._boundary.unresolved_entry_overrides

    def get_input_contract(self) -> ModelInputContract:
        """Return the declared unbatched input axes, dtype kind, layout, and fixed sizes."""
        return self._boundary.input_contract

    def get_output_contract(self) -> ModelOutputContract:
        """Return the prediction kind and required structured-output keys."""
        return self._boundary.output_contract


__all__ = ["ModelHandle"]
