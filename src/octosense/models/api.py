"""Public constructors for registered models and their contracts."""

from __future__ import annotations

from typing import Any

from torch import nn

from octosense.models.handles import ModelHandle
from octosense.models.registry import _build_model_from_normalized


def _model_handle(
    model_id: str,
    weights_id: str | None,
    model_kwargs: dict[str, Any],
    *,
    function_name: str,
) -> ModelHandle:
    if "entry_overrides" in model_kwargs:
        raise TypeError(
            f"octosense.models.{function_name}(...) no longer accepts 'entry_overrides'; "
            "pass model constructor overrides directly as keyword arguments."
        )
    return ModelHandle(model_id=model_id, weights_id=weights_id, overrides=model_kwargs)


def defer(
    model_id: str,
    *,
    weights_id: str | None = None,
    **model_kwargs: Any,
) -> ModelHandle:
    """Inspect a registered model's input and output contracts without allocating parameters."""
    return _model_handle(model_id, weights_id, model_kwargs, function_name="defer")


def load(
    model_id: str,
    *,
    weights_id: str | None = None,
    **model_kwargs: Any,
) -> nn.Module:
    """Construct a registered model with all required dimensions supplied explicitly.

    Pass a registered ``weights_id`` to load pretrained weights. Omitting it
    initializes the model randomly. Use :func:`defer` to inspect contracts before
    the dimensions are known.
    """
    handle = _model_handle(model_id, weights_id, model_kwargs, function_name="load")
    if handle.unresolved_overrides:
        missing = ", ".join(handle.unresolved_overrides)
        raise ValueError(f"Model {handle.model_id!r} requires constructor arguments: {missing}.")
    return _build_model_from_normalized(
        handle.model_id, handle.overrides, weights_id=handle.weights_id
    )


__all__ = ["defer", "load"]
