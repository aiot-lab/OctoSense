"""Radar visualization helpers backed by ``RadioTensor`` metadata."""

from __future__ import annotations

from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.axes import Axes
from matplotlib.figure import Figure
from numpy.typing import ArrayLike

from octosense.io.tensor import RadioTensor
from octosense.viz.axes import get_axis_info


def _resolve_radar_matrix(
    data: RadioTensor | ArrayLike,
    *,
    x_axis_name: str,
    y_axis_name: str,
    default_xlabel: str,
    default_ylabel: str,
) -> tuple[np.ndarray, str, str, tuple[float, float, float, float] | None]:
    if isinstance(data, RadioTensor):
        axes = tuple(data.axis_schema.axes)
        tensor = data.as_tensor()
        if tensor.is_complex():
            tensor = torch.abs(tensor)
        array = tensor.detach().cpu().numpy()
        if array.ndim != 2:
            raise ValueError(
                f"Radar plotting expects a 2D RadioTensor, got axes={axes} with shape {array.shape}"
            )
        if x_axis_name in axes and y_axis_name in axes:
            y_idx = axes.index(y_axis_name)
            x_idx = axes.index(x_axis_name)
            array = np.moveaxis(array, (y_idx, x_idx), (0, 1))
            x_values, xlabel = get_axis_info(data, x_axis_name)
            y_values, ylabel = get_axis_info(data, y_axis_name)
        else:
            y_values, ylabel = get_axis_info(data, axes[0])
            x_values, xlabel = get_axis_info(data, axes[1])
        extent: tuple[float, float, float, float] | None = None
        x_arr = np.asarray(x_values)
        y_arr = np.asarray(y_values)
        if (
            x_arr.size > 1
            and y_arr.size > 1
            and np.issubdtype(x_arr.dtype, np.number)
            and np.issubdtype(y_arr.dtype, np.number)
        ):
            extent = (
                float(x_arr[0]),
                float(x_arr[-1]),
                float(y_arr[0]),
                float(y_arr[-1]),
            )
        return array, xlabel, ylabel, extent

    array = np.asarray(data)
    if array.ndim != 2:
        raise ValueError(f"Radar plotting expects a 2D matrix, got array with shape {array.shape}")
    if np.iscomplexobj(array):
        array = np.abs(array)
    return array, default_xlabel, default_ylabel, None


def _plot_matrix(
    data: RadioTensor | ArrayLike,
    *,
    x_axis_name: str,
    y_axis_name: str,
    default_xlabel: str,
    default_ylabel: str,
    title: str,
    ax: Any | None,
    cmap: str,
) -> tuple[Figure, Axes]:
    array, xlabel, ylabel, extent = _resolve_radar_matrix(
        data,
        x_axis_name=x_axis_name,
        y_axis_name=y_axis_name,
        default_xlabel=default_xlabel,
        default_ylabel=default_ylabel,
    )
    if ax is None:
        fig, ax = plt.subplots(figsize=(6, 4))
    else:
        fig = ax.figure
    im = ax.imshow(array, aspect="auto", origin="lower", cmap=cmap, extent=extent)
    ax.set_title(title)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    fig.colorbar(im, ax=ax)
    fig.tight_layout()
    return fig, ax


def plot_range_doppler(
    array: RadioTensor | ArrayLike,
    *,
    title: str = "",
    ax: Any | None = None,
    cmap: str = "viridis",
) -> tuple[Figure, Axes]:
    """Plot a Range-Doppler heatmap from a 2D ``RadioTensor`` or matrix."""
    return _plot_matrix(
        array,
        x_axis_name="range",
        y_axis_name="doppler",
        default_xlabel="Range",
        default_ylabel="Doppler",
        title=title,
        ax=ax,
        cmap=cmap,
    )


def plot_range_angle(
    array: RadioTensor | ArrayLike,
    *,
    title: str = "",
    ax: Any | None = None,
    cmap: str = "viridis",
) -> tuple[Figure, Axes]:
    """Plot a Range-Angle heatmap from a 2D ``RadioTensor`` or matrix."""
    return _plot_matrix(
        array,
        x_axis_name="range",
        y_axis_name="angle",
        default_xlabel="Range",
        default_ylabel="Angle",
        title=title,
        ax=ax,
        cmap=cmap,
    )


__all__ = ["plot_range_angle", "plot_range_doppler"]
