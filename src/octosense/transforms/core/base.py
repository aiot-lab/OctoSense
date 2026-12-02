"""Base transform class for RadioTensor processing."""

import inspect
from abc import ABC, abstractmethod
from dataclasses import replace
from typing import overload

import torch.nn as nn

from octosense.core.contracts import AxisContract
from octosense.core.errors import DimensionError
from octosense.io.semantics.sampling import resolve_sampling
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor, is_safety_mode
from octosense.transforms.core.validators import (
    compute_axis_contract_output_schema,
    validate_axis_contract_input,
)


class BaseTransform(nn.Module, ABC):
    """Define the contract-aware base class for RadioTensor operators.

    Subclasses provide input/output contracts and ``forward``. Call module instances
    so execution hooks and contract handling run. Device support, differentiability,
    and coordinate propagation depend on the concrete operator.
    """

    @property
    @abstractmethod
    def input_contract(self) -> AxisContract:
        """Define required input axes, dtype, and metadata.

        Returns:
            AxisContract: Requirements checked before execution.

        Example:
            >>> contract = AxisContract(required_axes=["time"], dtype_constraint="complex")
        """
        pass

    @property
    @abstractmethod
    def output_contract(self) -> AxisContract:
        """Define the output-axis contract for schema inference and validation.

        Returns:
            AxisContract: Declared output axes and structural changes.

        Example:
            >>> contract = AxisContract(output_axes=["freq"])
        """
        pass

    @abstractmethod
    def forward(self, x: RadioTensor) -> RadioTensor:
        """Transform RadioTensor.

        Args:
            x: Input RadioTensor

        Returns:
            Transformed RadioTensor with updated metadata

        Raises:
            DimensionError: If input doesn't satisfy input_contract
            MetadataError: If required metadata missing
        """
        pass

    def _validate_input(self, x: RadioTensor) -> None:
        """Validate input RadioTensor against input_contract.

        Args:
            x: Input RadioTensor to validate

        Raises:
            DimensionError: If validation fails
        """
        contract = self.input_contract
        if is_safety_mode():
            # Full checks in safety mode: axes + dtype + metadata.
            validate_axis_contract_input(
                contract,
                x.axis_schema,
                x.as_tensor(),
                x.metadata,
            )
        else:
            # Keep axis and physical sampling checks in performance mode.
            validate_axis_contract_input(contract, x.axis_schema, None, None)
        for axis, domain in contract.required_sampling.items():
            resolve_sampling(x, axis, domain=domain)

    def _validate_output(self, input_rt: RadioTensor, out: RadioTensor) -> None:
        """Validate transform output against output contract and axis updates."""
        contract = self.output_contract
        if is_safety_mode():
            expected_schema = self.expected_output_schema(input_rt)
            if expected_schema.axes != out.axis_schema.axes:
                raise DimensionError(
                    f"{self.__class__.__name__} produced unexpected axes.\n"
                    f"Expected axes: {expected_schema.axes}\n"
                    f"Got axes: {out.axis_schema.axes}\n"
                    f"Fix: Update the transform output schema or its output_contract."
                )
            output_contract = replace(
                contract,
                required_axes=[],
                forbidden_axes=[],
                output_axes=None,
                add_axes=[],
                remove_axes=[],
            )
            validate_axis_contract_input(
                output_contract,
                out.axis_schema,
                out.as_tensor(),
                out.metadata,
            )

    def expected_output_schema(self, input_rt: RadioTensor) -> AxisSchema:
        """Infer the output schema from the input schema and output contract."""
        contract = self.output_contract
        effective_contract = contract
        if contract.output_axes and not contract.required_axes:
            inferred_replacements = [
                input_rt.axis_schema.resolve_axis_name(axis_name)
                for axis_name in self.input_contract.required_axes
                if input_rt.axis_schema.has_axis(axis_name)
            ]
            if len(inferred_replacements) == len(contract.output_axes):
                effective_contract = replace(
                    contract,
                    required_axes=inferred_replacements,
                )
        return compute_axis_contract_output_schema(effective_contract, input_rt.axis_schema)

    @property
    def requires(self) -> dict[str, object]:
        """Explicit semantic preconditions for this operator."""
        return self.input_contract.to_requires_dict()

    @property
    def updates(self) -> dict[str, object]:
        """Explicit semantic postconditions for this operator."""
        return self.output_contract.to_updates_dict(
            source_axes=self.input_contract.required_axes,
        )

    def semantic_contract(self) -> dict[str, object]:
        """Return the full semantic contract for inspection."""
        return {
            "requires": self.requires,
            "updates": self.updates,
        }

    def on_keys(
        self,
        *keys: str,
        output_keys: tuple[str, ...] | None = None,
    ) -> nn.Module:
        """Adapt a RadioTensor transform into a dictionary-based operator."""
        from octosense.transforms.core.keyed import KeyedTransform

        return KeyedTransform(
            self,
            keys=tuple(keys),
            output_keys=output_keys,
        )

    def _bind_input_radio_tensor(self, *args: object, **kwargs: object) -> RadioTensor | None:
        """Resolve the primary RadioTensor input independent of positional/keyword call syntax."""
        try:
            bound = inspect.signature(self.forward).bind(*args, **kwargs)
        except TypeError:
            bound = None
        if bound is not None:
            bound.apply_defaults()
            for value in bound.args:
                if isinstance(value, RadioTensor):
                    return value
            for value in bound.kwargs.values():
                if isinstance(value, RadioTensor):
                    return value
            return None
        for value in args:
            if isinstance(value, RadioTensor):
                return value
        for value in kwargs.values():
            if isinstance(value, RadioTensor):
                return value
        return None

    @overload
    def __call__(self, x: RadioTensor) -> RadioTensor: ...

    @overload
    def __call__(self, *args: object, **kwargs: object) -> object: ...

    def __call__(self, *args: object, **kwargs: object) -> object:
        """Run the transform and enforce input and output contracts."""
        input_rt = self._bind_input_radio_tensor(*args, **kwargs)
        if input_rt is not None:
            self._validate_input(input_rt)
        out = super().__call__(*args, **kwargs)
        if not isinstance(out, RadioTensor) or input_rt is None:
            return out
        self._validate_output(input_rt, out)
        return out
