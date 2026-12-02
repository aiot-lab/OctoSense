"""Canonical package-internal owner for transform composition."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import torch.nn as nn

from octosense.transforms.core.compose import Sequential as _Sequential


def compose(transforms: Iterable[nn.Module]) -> _Sequential:
    """Compose modules into an ordered processing pipeline.

    Args:
        transforms: Modules to apply in order. The iterable is consumed when
            constructing the pipeline; the modules are registered without
            copying them. An empty iterable creates an identity pipeline.

    Returns:
        Sequential: Callable module that passes each result to the next step.
        For mapping inputs, signal transforms operate on the ``signal`` field
        and other modules receive the whole payload. Outer mappings are
        copied, while unchanged field values remain shared.

    Note:
        Composition does not infer an operator order or align axes. Each
        operator controls its own shape, metadata and coordinate changes.
        Compatibility is checked by the operators when the pipeline runs.

    Examples:
        >>> import torch
        >>> from octosense import io, transforms
        >>> signal = io.RadioTensor.from_tensor(
        ...     torch.tensor([3 + 4j, 0j]), axes=("time",)
        ... )
        >>> process = transforms.compose([transforms.Magnitude()])
        >>> process(signal).as_tensor().tolist()
        [5.0, 0.0]
    """

    return _Sequential(list(transforms))


def load(
    preset_id: str,
    *,
    variant: str | None = None,
    params: Mapping[str, Any] | None = None,
) -> _Sequential:
    """Build a registered processing preset as an editable sequence of operators.

    Args:
        preset_id (str): Canonical preset identifier, for example
            ``"octonet/mmwave-pointcloud"``.
        variant (str, optional): Named output variant. May be omitted when the
            preset defines exactly one variant.
        params (Mapping[str, Any], optional): Overrides for named preset
            parameters, such as ``target_time`` and ``target_points`` for the
            OctoNet point-cloud preset.

    Returns:
        Sequential: A fresh callable processing chain. Its ``transforms``
        attribute exposes the ordered operators for use with :func:`compose`.

    Raises:
        ValueError: If the preset identifier, variant, or parameter is invalid.
        KeyError: If the preset does not exist or a required parameter is absent.

    Note:
        Loading a preset does not read data or run processing. Presets with
        several output layouts require an explicit ``variant`` here; a
        benchmark spec can select a variant using its model input contract.

    Examples:
        >>> from octosense import transforms
        >>> process = transforms.load(
        ...     "octonet/mmwave-pointcloud", params={"target_time": 32}
        ... )
        >>> process.transforms[0].target_time
        32
    """
    from octosense.specs.compiler.resolver import load_preset_spec, resolved_variant_steps
    from octosense.transforms.core.registry import (
        ensure_operator_registry_bootstrapped,
        get_operator_class,
    )

    preset = load_preset_spec(preset_id)
    if variant is None:
        if len(preset.variants) != 1:
            raise ValueError(
                f"Preset {preset_id!r} requires variant=...; choose from "
                f"{', '.join(sorted(preset.variants))}"
            )
        variant = next(iter(preset.variants))
    if variant not in preset.variants:
        raise ValueError(f"Unknown variant {variant!r} for preset {preset_id!r}")

    parameters = dict(params or {})
    allowed = set(preset.defaults)

    def remember_parameters(value: object) -> None:
        if isinstance(value, str) and value.startswith("$"):
            allowed.add(value[1:].split(".", 1)[0])
        elif isinstance(value, Mapping):
            for item in value.values():
                remember_parameters(item)
        elif isinstance(value, (list, tuple)):
            for item in value:
                remember_parameters(item)

    remember_parameters(preset.variants[variant].steps)
    unknown = parameters.keys() - allowed
    if unknown:
        raise ValueError(f"Unknown preset parameters: {', '.join(sorted(unknown))}")
    steps = resolved_variant_steps(preset, variant, params=parameters)
    ensure_operator_registry_bootstrapped()
    operators = []
    for step in steps:
        operator_type = get_operator_class(step["operator_id"])
        if not issubclass(operator_type, nn.Module):
            raise TypeError(f"Registered operator {step['operator_id']!r} is not a torch module")
        operators.append(operator_type(**step.get("params", {})))
    return compose(operators)


__all__ = ["compose", "load"]
