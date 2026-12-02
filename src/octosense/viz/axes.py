"""Axis-label helpers for display-only use cases."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from octosense.io.semantics.metadata import CoordinateAxis
    from octosense.io.tensor import RadioTensor


def axis_label_from_metadata(coord: CoordinateAxis | None, axis_name: str) -> str:
    """Capitalize an axis name and append its coordinate unit when available.

    When ``coord`` exists without materialized ``values``, the returned label
    uses ``(index)`` instead of attaching a physical unit to ordinal sample
    indices.

    Args:
        coord (CoordinateAxis, optional): Coordinate whose unit supplies the label suffix.
        axis_name (str): Name to display.

    Returns:
        str: Capitalized name, optionally followed by the unit in parentheses.
    """
    display_name = axis_name.capitalize()
    if coord is None:
        return display_name
    if coord.values is None:
        return f"{display_name} (index)"
    if coord.unit:
        return f"{display_name} ({coord.unit})"
    return display_name


def get_axis_values(tensor: RadioTensor, axis_name: str) -> np.ndarray:
    """Return a named axis coordinate or fallback ordinal indices.

    Args:
        tensor (RadioTensor): Source of axis sizes and coordinate metadata.
        axis_name (str): Exact storage-axis name.

    Returns:
        numpy.ndarray: Existing coordinate values, potentially sharing storage, or
            newly created integer indices when values are unavailable.

    Raises:
        ValueError: If the name is absent or its coordinate is not one-dimensional
            with dependencies exactly matching that axis.
    """
    if axis_name not in tensor.axis_schema.axes:
        available = list(tensor.axis_schema.axes)
        raise ValueError(f"Axis '{axis_name}' not found. Available: {available}")
    coord = tensor.metadata.get_coord(axis_name)
    if coord is not None and coord.values is not None:
        if coord.dims != (axis_name,):
            raise ValueError(
                f"Axis values for {axis_name!r} require a 1-D coordinate; "
                "select the other coordinate dimensions first."
            )
        return np.asarray(coord.values)
    axis_idx = tensor.get_axis_index(axis_name)
    return np.arange(tensor.shape[axis_idx])


def get_axis_label(tensor: RadioTensor, axis_name: str) -> str:
    """Return a validated axis display label including metadata units.

    Args:
        tensor (RadioTensor): Source signal.
        axis_name (str): Exact storage-axis name.

    Returns:
        str: Capitalized axis name, with coordinate units when available.

    Raises:
        ValueError: If the axis name is absent.
    """
    if axis_name not in tensor.axis_schema.axes:
        available = list(tensor.axis_schema.axes)
        raise ValueError(f"Axis '{axis_name}' not found. Available: {available}")
    return axis_label_from_metadata(tensor.metadata.get_coord(axis_name), axis_name)


def get_axis_info(tensor: RadioTensor, axis_name: str) -> tuple[np.ndarray, str]:
    """Return axis values and their display label as a pair.

    Args:
        tensor (RadioTensor): Source signal.
        axis_name (str): Exact storage-axis name.

    Returns:
        tuple[numpy.ndarray, str]: Coordinate or fallback indices, and display label.

    Raises:
        ValueError: If the axis is missing or its coordinate is multidimensional.
    """
    return get_axis_values(tensor, axis_name), get_axis_label(tensor, axis_name)
