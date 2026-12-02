"""Bounded MAT v5 numeric windows, including streaming compressed matrices."""

from __future__ import annotations

import struct
import zlib
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import BinaryIO, Protocol, runtime_checkable

import numpy as np
from scipy.io.matlab._mio5 import MatFile5Reader


@runtime_checkable
class _MatVariable(Protocol):
    @property
    def name(self) -> bytes: ...

    @property
    def dims(self) -> Sequence[int]: ...


@runtime_checkable
class _MatArrayLoader(Protocol):
    def read_var_array(self, header: _MatVariable, /) -> object: ...


@lru_cache(maxsize=4)
def _inspect_cached(
    resolved_path: str, mtime_ns: int, size: int, inode: int
) -> tuple[tuple[int, tuple[int, ...]], np.ndarray]:
    del mtime_ns, size, inode
    with open(resolved_path, "rb") as stream:
        reader = MatFile5Reader(stream)
        reader.initialize_read()
        reader.read_file_header()
        csi = None
        header = None
        while not reader.end_of_stream():
            offset = stream.tell()
            variable, next_offset = reader.read_var_header()
            if not isinstance(variable, _MatVariable):
                raise ValueError("Invalid MATLAB v5 variable header")
            if variable.name == b"csi":
                csi = (offset, tuple(variable.dims))
            elif variable.name == b"header":
                if not isinstance(reader, _MatArrayLoader):
                    raise TypeError("MATLAB v5 backend cannot decode variable arrays")
                header = np.asarray(reader.read_var_array(variable))
            if csi is not None and header is not None:
                break
            stream.seek(next_offset)
    if csi is None or header is None:
        raise ValueError("Converted OPERAnet MAT requires csi and header.")
    return csi, header


def inspect(path: str) -> tuple[tuple[int, tuple[int, ...]], np.ndarray]:
    """Locate CSI storage and decode header metadata in a MATLAB v5 file."""
    resolved = Path(path).resolve()
    stat = resolved.stat()
    return _inspect_cached(
        str(resolved), int(stat.st_mtime_ns), int(stat.st_size), int(stat.st_ino)
    )


class _Inflated:
    """Forward-only bounded decompression; never retain the complete matrix."""

    def __init__(self, stream: BinaryIO, length: int) -> None:
        self.stream, self.remaining = stream, length
        self.decoder = zlib.decompressobj()
        self.pending = b""
        self.buffer = b""

    def read(self, size: int) -> bytes:
        result = bytearray()
        while len(result) < size:
            if self.buffer:
                take = min(size - len(result), len(self.buffer))
                result.extend(self.buffer[:take])
                self.buffer = self.buffer[take:]
                continue
            if not self.pending and self.remaining:
                self.pending = self.stream.read(min(65536, self.remaining))
                if not self.pending:
                    raise ValueError("Truncated MAT v5 compressed stream.")
                self.remaining -= len(self.pending)
            self.buffer = self.decoder.decompress(self.pending, 65536)
            self.pending = self.decoder.unconsumed_tail
            if not self.buffer and not self.pending and not self.remaining:
                break
        return bytes(result)


def _exact(stream: BinaryIO | _Inflated, length: int) -> bytes:
    value = stream.read(length)
    if len(value) != length:
        raise ValueError("Truncated MAT v5 data element.")
    return value


def _skip(stream: BinaryIO | _Inflated, length: int) -> None:
    if length < 0:
        raise ValueError("Invalid MAT v5 element length.")
    if not isinstance(stream, _Inflated):
        stream.seek(length, 1)
        return
    while length:
        length -= len(_exact(stream, min(length, 65536)))


def _tag(stream: BinaryIO | _Inflated, endian: str) -> tuple[int, int, bytes | None]:
    first, second = struct.unpack(endian + "II", _exact(stream, 8))
    if first >> 16:
        length = first >> 16
        return first & 65535, length, struct.pack(endian + "I", second)[:length]
    return first, second, None


def _small_element(stream: BinaryIO | _Inflated, endian: str) -> tuple[int, bytes]:
    kind, length, inline = _tag(stream, endian)
    if inline is not None:
        return kind, inline
    value = _exact(stream, length)
    _skip(stream, (-length) % 8)
    return kind, value


def read_window(path: str, start: int, stop: int) -> tuple[np.ndarray, np.ndarray]:
    """Read a contiguous row window from an OPERAnet MATLAB v5 CSI matrix."""
    (offset, shape), header = inspect(path)
    if len(shape) != 2 or not 0 <= start < stop <= shape[0]:
        raise ValueError("Invalid MAT CSI dimensions or window bounds.")
    with Path(path).open("rb") as file:
        file.seek(126)
        endian = "<" if file.read(2) == b"IM" else ">"
        file.seek(offset)
        kind, length, _ = _tag(file, endian)
        stream: BinaryIO | _Inflated = file
        if kind == 15:
            stream = _Inflated(file, length)
            kind, length, _ = _tag(stream, endian)
        if kind != 14:
            raise ValueError("CSI must be a MAT v5 matrix.")
        flags_kind, flags = _small_element(stream, endian)
        complex_data = bool(struct.unpack(endian + "I", flags[:4])[0] & 0x800)
        _small_element(stream, endian)  # dimensions
        _small_element(stream, endian)  # name
        parts = []
        for _part in range(2 if complex_data else 1):
            numeric_kind, size, inline = _tag(stream, endian)
            if numeric_kind not in {7, 9}:
                raise ValueError("CSI must contain single or double floating-point values.")
            dtype = np.dtype(endian + ("f4" if numeric_kind == 7 else "f8"))
            if size != shape[0] * shape[1] * dtype.itemsize:
                raise ValueError("MAT numeric payload does not match CSI dimensions.")
            if inline is not None:
                data = (
                    np.frombuffer(inline, dtype=dtype).reshape(shape, order="F")[start:stop].copy()
                )
            elif isinstance(stream, _Inflated):
                data = np.empty((stop - start, shape[1]), dtype=dtype)
                for column in range(shape[1]):
                    _skip(stream, start * dtype.itemsize)
                    data[:, column] = np.frombuffer(
                        _exact(stream, (stop - start) * dtype.itemsize), dtype=dtype
                    )
                    _skip(stream, (shape[0] - stop) * dtype.itemsize)
                _skip(stream, (-size) % 8)
            else:
                mapped = np.memmap(
                    path, mode="r", offset=file.tell(), dtype=dtype, shape=shape, order="F"
                )
                data = np.array(mapped[start:stop])
                del mapped
                _skip(stream, size + (-size) % 8)
            parts.append(data)
    values = parts[0] + 1j * parts[1] if complex_data else parts[0]
    return values, header
