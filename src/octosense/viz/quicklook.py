"""Lightweight tensor inspection helpers."""

from __future__ import annotations

from typing import TypedDict

from octosense.io.tensor import RadioTensor
from octosense.viz.axes import get_axis_info


class AxisQuicklook(TypedDict):
    """Describe a plotted axis with its display label and coordinate count.

    Attributes:
        label (str): Capitalized name with coordinate units when available.
        size (int): Number of coordinate values.
    """

    label: str
    size: int


class QuicklookPayload(TypedDict):
    """Describe tensor layout and coordinate labels without rendering a figure.

    Attributes:
        axes (tuple[str, ...]): Storage-axis names.
        shape (tuple[int, ...]): Tensor sizes in storage order.
        axes_info (dict[str, AxisQuicklook]): Display information keyed by axis name.
    """

    axes: tuple[str, ...]
    shape: tuple[int, ...]
    axes_info: dict[str, AxisQuicklook]


def quicklook(tensor: RadioTensor) -> QuicklookPayload:
    """Summarize tensor dimensions and one-dimensional coordinate labels.

    Args:
        tensor (RadioTensor): Signal to inspect without materializing a plot.

    Returns:
        QuicklookPayload: Axis names, storage shape, and per-axis labels/counts.

    Raises:
        TypeError: If input is not a RadioTensor.
        ValueError: If an axis coordinate depends on multiple dimensions.
    """
    if not isinstance(tensor, RadioTensor):
        raise TypeError("quicklook expects a RadioTensor")

    axes = tensor.axis_schema.axes
    payload: QuicklookPayload = {
        "axes": tuple(axes),
        "shape": tuple(int(dim) for dim in tensor.shape),
        "axes_info": {},
    }
    for axis_name in axes:
        values, label = get_axis_info(tensor, axis_name)
        payload["axes_info"][axis_name] = {"label": label, "size": int(len(values))}
    return payload
