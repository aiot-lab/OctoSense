"""Contract-aware model-boundary alignment adapters."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Literal

import torch

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.core.contracts.model import ModelInputContract
from octosense.core.errors import DimensionError
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator
from octosense.transforms.core.validators import (
    resolve_model_input_contract,
    schema_from_model_input_contract,
    validate_aligned_sample,
)

ValueProjection = Literal["identity", "magnitude", "real", "imag"]
AxisGroup = tuple[str, ...]


def _axis_group(value: str | Sequence[str]) -> AxisGroup:
    if not isinstance(value, Sequence):
        raise TypeError("AutoAlign source axis groups must be ordered sequences of names.")
    group = (value,) if isinstance(value, str) else tuple(value)
    if not group or any(not isinstance(axis, str) or not axis for axis in group):
        raise ValueError("Each target axis must map to one or more named source axes.")
    return group


class _GroupedAxisAdapter(BaseTransform):
    """Private helper that permutes and flattens named source-axis groups."""

    def __init__(
        self,
        *,
        target_axes: tuple[str, ...],
        axis_groups: tuple[AxisGroup, ...],
        value_projection: ValueProjection,
        contract: ModelInputContract,
    ) -> None:
        super().__init__()
        self.target_axes = tuple(str(axis) for axis in target_axes)
        self.axis_groups = tuple(tuple(group) for group in axis_groups)
        self.value_projection = value_projection
        self.contract = contract
        flattened = [axis for group in self.axis_groups for axis in group]
        if len(self.target_axes) != len(self.axis_groups):
            raise ValueError("target_axes and axis_groups must have the same length")
        if any(not group for group in self.axis_groups):
            raise ValueError("Each target axis must map to at least one source axis")
        if len(flattened) != len(set(flattened)):
            raise DimensionError(f"axis_groups must not reuse source axes, got {flattened}")

    @property
    def input_contract(self) -> AxisContract:
        required_axes = [axis for group in self.axis_groups for axis in group]
        return AxisContract(required_axes=required_axes)

    @property
    def output_contract(self) -> AxisContract:
        return AxisContract(required_axes=list(self.target_axes))

    def expected_output_schema(self, input_rt: RadioTensor) -> AxisSchema:
        metadata: dict[str, AxisMetadata] = {}
        for target_axis, group in zip(self.target_axes, self.axis_groups, strict=True):
            if len(group) == 1:
                source_meta = input_rt.axis_schema.get_metadata(group[0])
                if source_meta is not None:
                    metadata[target_axis] = replace(source_meta, name=target_axis)
                    continue
            metadata[target_axis] = AxisMetadata(
                name=target_axis,
                description=f"Aligned model-entry axis '{target_axis}'",
            )
        return schema_from_model_input_contract(self.contract, axis_metadata=metadata)

    def _project_value(self, data: torch.Tensor) -> torch.Tensor:
        if self.value_projection == "identity":
            return data
        if self.value_projection == "magnitude":
            return data.abs().float() if data.is_complex() else data.float()
        if self.value_projection == "real":
            return data.real.float() if data.is_complex() else data.float()
        if self.value_projection == "imag":
            if not data.is_complex():
                raise DimensionError("value='imag' requires a complex RadioTensor input")
            return data.imag.float()
        raise ValueError(f"Unsupported value projection '{self.value_projection}'")

    def forward(self, x: RadioTensor) -> RadioTensor:
        grouped_axes = [axis for group in self.axis_groups for axis in group]
        unresolved = [
            axis_name for axis_name in x.axis_schema.axes if axis_name not in grouped_axes
        ]
        if unresolved:
            raise DimensionError(
                "AutoAlign could not resolve all source axes into the model entry contract.\n"
                f"Unresolved axes: {tuple(unresolved)}\n"
                f"Mapped axes: {tuple(grouped_axes)}\n"
                f"Available axes: {x.axis_schema.axes}"
            )

        permutation = [x.get_axis_index(axis_name) for axis_name in grouped_axes]
        data = self._project_value(x.as_tensor().permute(permutation).contiguous())

        group_sizes = []
        for group in self.axis_groups:
            size = 1
            for axis_name in group:
                size *= int(x.shape[x.get_axis_index(axis_name)])
            group_sizes.append(size)
        reshaped = data.reshape(*group_sizes).contiguous()

        metadata = x.metadata.copy()
        merged_axes = [axis for group in self.axis_groups if len(group) != 1 for axis in group]
        if merged_axes:
            metadata.drop_coords_for_axes(merged_axes, reason="AutoAlign: merged axes")
            metadata.retire_sampling_axes(set(merged_axes).intersection(metadata.sampling))
        metadata.rename_coord_dims(
            {
                group[0]: target_axis
                for target_axis, group in zip(self.target_axes, self.axis_groups, strict=True)
                if len(group) == 1
            }
        )
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="AutoAlign",
                    params={
                        "target_axes": list(self.target_axes),
                        "axis_groups": [list(group) for group in self.axis_groups],
                        "value_projection": self.value_projection,
                        "layout": self.contract.layout,
                    },
                    consumed_axes=grouped_axes,
                    produced_axes=list(self.target_axes),
                    timestamp=time.time(),
                )
            )
        return RadioTensor(reshaped, self.expected_output_schema(x), metadata)


@registered_operator(
    description="Align semantic RadioTensor samples to a model input contract.",
)
class AutoAlign(BaseTransform):
    """Align semantic ``RadioTensor`` samples to ``model.get_input_contract()``."""

    def __init__(
        self,
        model_or_contract: object | Mapping[str, object],
        *,
        axis_map: Mapping[str, str | Sequence[str]] | None = None,
        value: ValueProjection = "identity",
    ) -> None:
        """Map target axes to source axes or ordered groups and optionally project values.

        Without ``axis_map`` the source axes must match the target names one-to-one.
        ``identity`` preserves dtype and values. The explicit real-valued projections
        produce float32 and ``imag`` requires a complex input.
        """
        super().__init__()
        if value not in {"identity", "magnitude", "real", "imag"}:
            raise ValueError(f"Unsupported value projection {value!r}.")
        if axis_map is not None and not isinstance(axis_map, Mapping):
            raise TypeError("AutoAlign axis_map must map target axes to named source axes.")
        self.contract = (
            ModelInputContract(**model_or_contract)
            if isinstance(model_or_contract, Mapping)
            else resolve_model_input_contract(model_or_contract)
        )
        self.axis_map = (
            None
            if axis_map is None
            else {axis: _axis_group(group) for axis, group in axis_map.items()}
        )
        self.value = value
        # Cache the structural plan only. The adapter never retains sample data or metadata.
        self._cached_plan: tuple[tuple[object, ...], _GroupedAxisAdapter] | None = None

    @property
    def input_contract(self) -> AxisContract:
        """Defer source-axis validation to the alignment plan."""
        return AxisContract()

    @property
    def output_contract(self) -> AxisContract:
        """Require the axes declared by the model contract."""
        return AxisContract(required_axes=list(self.contract.axes))

    def expected_output_schema(self, input_rt: RadioTensor) -> AxisSchema:
        """Return the target schema without inspecting input values or sizes."""
        return schema_from_model_input_contract(self.contract)

    def _build_adapter(self, x: RadioTensor) -> _GroupedAxisAdapter:
        contract = self.contract
        source_axes = x.axis_schema.axes
        if self.axis_map is None:
            if set(source_axes) != set(contract.axes):
                raise DimensionError(
                    "AutoAlign requires axis_map when axis names differ. "
                    f"Source axes: {source_axes}. Target axes: {contract.axes}."
                )
            groups = tuple((axis,) for axis in contract.axes)
        else:
            missing = sorted(set(contract.axes).difference(self.axis_map))
            unknown = sorted(set(self.axis_map).difference(contract.axes), key=str)
            if missing or unknown:
                raise DimensionError(
                    f"AutoAlign axis_map must cover exactly the target axes {contract.axes}. "
                    f"Missing targets: {missing!r}. Unexpected targets: {unknown!r}."
                )
            try:
                groups = tuple(
                    tuple(
                        x.axis_schema.resolve_axis_name(source) for source in self.axis_map[target]
                    )
                    for target in contract.axes
                )
            except ValueError as exc:
                raise DimensionError(f"AutoAlign could not resolve axis_map: {exc}") from exc
        return _GroupedAxisAdapter(
            target_axes=contract.axes,
            axis_groups=groups,
            value_projection=self.value,
            contract=contract,
        )

    def _plan_key(self, x: RadioTensor) -> tuple[object, ...]:
        contract = self.contract
        return (
            x.axis_schema.axes,
            tuple(sorted(x.axis_schema.axis_metadata.items())),
            id(contract),
            contract.axes,
            contract.dtype_kind,
            tuple(sorted(contract.fixed_sizes.items())),
            contract.layout,
            contract.channel_semantics,
            contract.canonicalization_assumption,
            contract.notes,
            None if self.axis_map is None else tuple(self.axis_map.items()),
            self.value,
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Align an unbatched sample and check the model-entry shape and dtype."""
        key = self._plan_key(x)
        cached = self._cached_plan
        if cached is None or cached[0] != key:
            adapter = self._build_adapter(x)
            self._cached_plan = (key, adapter)
        else:
            adapter = cached[1]
        # Sizes, values, coordinates, metadata and provenance remain sample-local;
        # both the adapter's input checks and the output contract run on every call.
        aligned = adapter(x)
        validate_aligned_sample(aligned, self.contract)
        return aligned

    def to_dict(self) -> dict[str, object]:
        """Serialize the target contract and alignment options, excluding the cached plan."""
        params: dict[str, object] = {
            "model_or_contract": self.contract.to_dict(),
            "value": self.value,
        }
        if self.axis_map is not None:
            params["axis_map"] = {
                axis: group[0] if len(group) == 1 else list(group)
                for axis, group in self.axis_map.items()
            }
        return {
            "operator_id": self.__class__.__name__,
            "params": params,
        }


__all__ = ["AutoAlign"]
