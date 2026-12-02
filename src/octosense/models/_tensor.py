"""Typed dispatch for PyTorch layers with a single-tensor forward contract."""

from typing import Protocol

from torch import Tensor


class _TensorLayer(Protocol):
    def forward(self, value: Tensor, /) -> Tensor: ...
    def __call__(self, value: Tensor, /) -> Tensor: ...


def apply_tensor_layer(layer: _TensorLayer, value: Tensor) -> Tensor:
    """Call the layer through PyTorch so registered hooks and tracers remain active."""
    return layer(value)
