"""Shared target normalization and batch collation helpers for dataloaders and pipelines."""

from __future__ import annotations

from collections.abc import Mapping
from numbers import Integral
from typing import Any, Literal

import numpy as np
import torch

TargetContractKind = Literal["scalar_index", "structured_tensor_mapping"]
SCALAR_TARGET_KINDS = frozenset({"categorical_label"})
STRUCTURED_TARGET_KINDS = frozenset({"structured_pose", "coordinates", "respiration_signal"})


def scalar_class_index(target: object) -> int:
    if isinstance(target, (torch.Tensor, np.ndarray)) and target.ndim == 0:
        target = target.item()
    if isinstance(target, Integral) and not isinstance(target, bool):
        return int(target)
    raise TypeError(f"Classification target must be a scalar integer class index, got {target!r}.")


def as_model_entry_tensor(sample: Any) -> torch.Tensor:
    if torch.is_tensor(sample):
        return sample
    as_tensor = getattr(sample, "as_tensor", None)
    if callable(as_tensor):
        tensor = as_tensor()
        if isinstance(tensor, torch.Tensor):
            return tensor.contiguous()
    raise TypeError(
        "Collate expects torch.Tensor or tensor-like samples exposing "
        f"as_tensor(), got {type(sample)!r}."
    )


def collate_scalar_index_batch(
    batch: list[tuple[Any, object]],
) -> tuple[torch.Tensor, torch.Tensor]:
    """Collate model-entry tensors with scalar-index targets."""

    samples, labels = zip(*batch, strict=True)
    return torch.stack([as_model_entry_tensor(sample) for sample in samples], dim=0), torch.tensor(
        [scalar_class_index(label) for label in labels],
        dtype=torch.long,
    )


def collate_structured_target_batch(
    batch: list[tuple[Any, object]],
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Collate model-entry tensors with structured tensor-mapping targets."""

    samples, targets = zip(*batch, strict=True)
    merged: dict[str, list[torch.Tensor]] = {}
    for index, target in enumerate(targets):
        if not isinstance(target, Mapping):
            raise TypeError("Structured-target batches require mappings of tensor fields.")
        fields: dict[str, torch.Tensor] = {}
        for key, value in target.items():
            if not torch.is_tensor(value):
                raise TypeError(
                    f"Structured target field {key!r} must be a tensor, got {type(value).__name__}."
                )
            name = str(key)
            if name in fields:
                raise ValueError(f"Structured target contains duplicate field {name!r}.")
            fields[name] = value
        if index == 0:
            merged = {key: [] for key in sorted(fields)}
        if fields.keys() != merged.keys():
            raise KeyError(
                "Structured-target batches require consistent target fields across samples, "
                f"expected keys {tuple(merged)!r}, got {tuple(sorted(fields))!r}."
            )
        for key, values in merged.items():
            values.append(fields[key])
    return torch.stack([as_model_entry_tensor(sample) for sample in samples], dim=0), {
        key: torch.stack(values, dim=0) for key, values in merged.items()
    }


__all__ = [
    "SCALAR_TARGET_KINDS",
    "STRUCTURED_TARGET_KINDS",
    "TargetContractKind",
    "as_model_entry_tensor",
    "collate_scalar_index_batch",
    "collate_structured_target_batch",
    "scalar_class_index",
]
