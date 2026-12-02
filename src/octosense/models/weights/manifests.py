"""Internal weight manifests for model loading."""

from __future__ import annotations

from dataclasses import dataclass

from octosense.models._vision import default_resnet18_weights


@dataclass(frozen=True)
class WeightManifest:
    """Bind a stable weight identifier to its model and factory-specific selector.

    Attributes:
        weights_id (str): Stable public weight identifier.
        model_id (str): Canonical model that owns these weights.
        factory_weights (object): Underlying factory selector, such as a torchvision enum.
    """

    weights_id: str
    model_id: str
    factory_weights: object


WEIGHT_MANIFESTS: dict[str, WeightManifest] = {
    "resnet18/torchvision-default": WeightManifest(
        weights_id="resnet18/torchvision-default",
        model_id="resnet18",
        factory_weights=default_resnet18_weights,
    ),
}

DEFAULT_WEIGHTS_BY_MODEL: dict[str, str] = {
    "resnet18": "resnet18/torchvision-default",
}
