"""Generic binary readers shared by RF hardware readers."""

from __future__ import annotations

from pathlib import Path

import numpy as np


def read_int16_array(path: str | Path, *, mmap_threshold_bytes: int | None = None) -> np.ndarray:
    """Read a flat array of native-endian signed 16-bit samples.

    Args:
        path (str or Path): Binary sample file.
        mmap_threshold_bytes (int, optional): Use a read-only memory map when the
            file size strictly exceeds this value. Omission always reads eagerly.

    Returns:
        numpy.ndarray: One-dimensional int16 array, or a read-only ``numpy.memmap``
        for the memory-mapped path. No channel reshaping or endian conversion occurs.

    Raises:
        OSError: If the file cannot be inspected or read.
    """
    resolved = Path(path)
    size = resolved.stat().st_size
    if mmap_threshold_bytes is not None and size > mmap_threshold_bytes:
        return np.memmap(resolved, dtype=np.int16, mode="r")
    return np.fromfile(resolved, dtype=np.int16)


__all__ = ["read_int16_array"]
