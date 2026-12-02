"""Canonical dictionary-based transform entry."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch.nn as nn

from octosense.io.tensor import RadioTensor

if TYPE_CHECKING:
    from octosense.transforms.core.base import BaseTransform


class KeyedTransform(nn.Module):
    """Apply one ``BaseTransform`` to designated keys of a dictionary payload."""

    def __init__(
        self,
        transform: BaseTransform,
        *,
        keys: Sequence[str],
        output_keys: Sequence[str] | None = None,
    ) -> None:
        """Configure a transform for selected dictionary fields.

        Args:
            transform (BaseTransform): Operator applied independently to each selected tensor.
            keys (Sequence[str]): Nonempty input field names.
            output_keys (Sequence[str], optional): Unique destinations, one per input.
                Defaults to overwriting the corresponding input fields.

        Raises:
            ValueError: If keys are empty, lengths differ, or destinations repeat.
        """
        super().__init__()
        if not keys:
            raise ValueError("KeyedTransform requires at least one input key")
        if output_keys is not None and len(output_keys) != len(keys):
            raise ValueError("output_keys must match keys length when provided")
        self.transform = transform
        self.keys = tuple(str(key) for key in keys)
        self.output_keys = (
            tuple(str(key) for key in output_keys) if output_keys is not None else self.keys
        )
        if len(set(self.output_keys)) != len(self.output_keys):
            raise ValueError("KeyedTransform output_keys must not contain duplicate destinations")

    @property
    def requires(self) -> dict[str, object]:
        """Return required payload keys and the wrapped input contract for each key."""
        return {
            "payload_keys": list(self.keys),
            "per_key": {key: self.transform.requires for key in self.keys},
        }

    @property
    def updates(self) -> dict[str, object]:
        """Return destination keys, per-key output contracts, and any key renaming."""
        update_payload: dict[str, object] = {
            "payload_keys": list(self.output_keys),
            "per_key": {output_key: self.transform.updates for output_key in self.output_keys},
        }
        if self.keys != self.output_keys:
            update_payload["key_mapping"] = {
                src: dst for src, dst in zip(self.keys, self.output_keys, strict=True)
            }
        return update_payload

    def semantic_contract(self) -> dict[str, object]:
        """Return the dictionary containing both required and updated payload semantics."""
        return {
            "requires": self.requires,
            "updates": self.updates,
        }

    def forward(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        """Transform selected fields in a shallow copy of a mapping.

        Args:
            payload (Mapping[str, Any]): Mapping whose selected fields are RadioTensors.

        Returns:
            dict: Copy with transformed destinations. Unselected objects are shared;
                renamed source fields remain present.

        Raises:
            KeyError: If an input key is missing.
            TypeError: If a selected value is not a RadioTensor.
            ValueError: If a renamed destination already exists in the input.
        """
        for input_key, output_key in zip(self.keys, self.output_keys, strict=True):
            if input_key not in payload:
                raise KeyError(
                    f"Dictionary payload is missing required key '{input_key}'. "
                    f"Available keys: {sorted(payload.keys())}"
                )
            value = payload[input_key]
            if not isinstance(value, RadioTensor):
                raise TypeError(
                    f"KeyedTransform expects payload['{input_key}'] to be a RadioTensor, "
                    f"got {type(value)!r}"
                )
            if output_key != input_key and output_key in payload:
                raise ValueError(
                    f"KeyedTransform cannot overwrite existing field '{output_key}' "
                    f"from input '{input_key}'"
                )
        output = dict(payload)
        for input_key, output_key in zip(self.keys, self.output_keys, strict=True):
            value = payload[input_key]
            output[output_key] = self.transform(value)
        return output


__all__ = ["KeyedTransform"]
