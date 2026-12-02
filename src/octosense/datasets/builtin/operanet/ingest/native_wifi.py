"""Read the publisher's MATLAB v7.3 table without executing MATLAB code.

MCOS metadata and packed-string layout are documented by the matio project:
https://github.com/tbeu/matio/blob/master/src/mcos.c
https://github.com/tbeu/matio/blob/master/tools/matdump.c
This bounded reader only handles scalar tables and their string columns.
"""

from __future__ import annotations

import csv
import os
import re
import struct
import tempfile
from pathlib import Path

import h5py
import numpy as np


def _dataset(node: object) -> h5py.Dataset:
    if not isinstance(node, h5py.Dataset):
        raise ValueError("OPERAnet MATLAB table reference must identify an HDF5 dataset")
    return node


def _object_id(dataset: h5py.Dataset) -> int:
    values = np.asarray(dataset[()]).ravel()
    if values.dtype.kind != "u" or values.size != 6 or list(values[:4]) != [0xDD000000, 2, 1, 1]:
        raise ValueError("Unsupported OPERAnet MCOS object reference")
    return int(values[4])


class _Objects:
    def __init__(self, handle: h5py.File) -> None:
        self.handle = handle
        self.refs = np.asarray(_dataset(handle["#subsystem#/MCOS"])[()]).ravel()
        raw = np.asarray(_dataset(handle[self.refs[0]])[()]).tobytes()
        if len(raw) < 40:
            raise ValueError("Truncated MCOS linking metadata")
        version, count, *offsets = struct.unpack_from("<10I", raw)
        if version not in (2, 3, 4) or count > len(raw) - 40:
            raise ValueError("Unsupported MCOS linking metadata")
        self.names = [""]
        pos = 40
        for _ in range(count):
            end = raw.index(b"\0", pos)
            self.names.append(raw[pos:end].decode("utf-8"))
            pos = end + 1
        if any(x > len(raw) for x in offsets[:5]) or offsets[:5] != sorted(offsets[:5]):
            raise ValueError("Invalid MCOS region bounds")
        self.objects: list[tuple[int, ...] | None] = [None]
        for pos in range(offsets[2] + 24, offsets[3], 24):
            if pos + 24 > offsets[3]:
                raise ValueError("Truncated MCOS object")
            self.objects.append(struct.unpack_from("<6I", raw, pos))
        self.properties = []
        for start, end in [(offsets[1], offsets[2]), (offsets[3], offsets[4])]:
            entries: list[dict[str, tuple[int, int]] | None] = [None]
            pos = start + 8
            while pos < end:
                if pos + 4 > end:
                    raise ValueError("Truncated MCOS properties")
                (n,) = struct.unpack_from("<I", raw, pos)
                pos += 4
                if n > (end - pos) // 12:
                    raise ValueError("Invalid MCOS property count")
                properties = {}
                for _ in range(n):
                    name, kind, value = struct.unpack_from("<3I", raw, pos)
                    pos += 12
                    properties[self.names[name]] = (kind, value)
                entries.append(properties)
                pos = (pos + 7) // 8 * 8
            self.properties.append(entries)

    def property(self, dataset: h5py.Dataset, name: str) -> h5py.Dataset:
        obj = self.objects[_object_id(dataset)]
        if obj is None:
            raise ValueError("Missing MCOS object")
        properties = self.properties[0][obj[3]] if obj[3] else self.properties[1][obj[4]]
        if properties is None:
            raise ValueError(f"Missing MCOS properties for {name}")
        kind, value = properties[name]
        if kind != 1 or value + 2 >= len(self.refs):
            raise ValueError(f"Unsupported MCOS property {name}")
        return _dataset(self.handle[self.refs[value + 2]])


def _strings(dataset: h5py.Dataset, rows: int) -> list[str]:
    words = np.asarray(dataset[()], dtype="<u8").ravel()
    if words.size < 4 or int(words[2]) != rows or words.size < 4 + rows:
        raise ValueError("MCOS string row count does not match CSI")
    lengths = words[4 : 4 + rows]
    payload = words[4 + rows :].tobytes()
    offset = 0
    result = []
    for n in lengths:
        # MATLAB missing strings use an all-ones length and occupy no UTF-16 units.
        length = int(n)
        if length == 0xFFFFFFFFFFFFFFFF:
            result.append("NaN")
            continue
        stop = offset + length * 2
        if stop > len(payload):
            raise ValueError("Truncated MCOS string payload")
        result.append(payload[offset:stop].decode("utf-16-le"))
        offset = stop
    return result


def _annotation_column(objects: _Objects, dataset: h5py.Dataset, rows: int) -> list[str]:
    """Decode source string objects or Wi-Fi2's mixed char/scalar cell columns."""
    dtype_metadata = dataset.dtype.metadata
    if dtype_metadata is None or "ref" not in dtype_metadata or dtype_metadata["ref"] is None:
        return _strings(objects.property(dataset, "any"), rows)
    if dataset.shape not in {(1, rows), (rows, 1)}:
        raise ValueError("OPERAnet annotation cell row count does not match CSI")
    result = []
    for reference in dataset[()].ravel():
        item = _dataset(objects.handle[reference])
        attribute = item.attrs.get("MATLAB_class", b"")
        matlab_class = attribute.decode("ascii") if isinstance(attribute, bytes) else attribute
        value = np.asarray(item[()])
        if matlab_class == "char" and value.dtype.kind == "u":
            if value.ndim > 2 or (value.ndim == 2 and min(value.shape) > 1):
                raise ValueError("Unsupported multi-row OPERAnet annotation character array")
            result.append(value.astype("<u2").tobytes().decode("utf-16-le"))
        elif value.size == 1 and value.dtype.kind in "biuf":
            result.append(str(value.item()))
        else:
            raise ValueError("Unsupported OPERAnet annotation cell; expected text or scalar")
    return result


def convert_native(source: Path, signal: Path, annotation: Path) -> None:
    """Convert one verified original table, preserving values and column order."""
    with h5py.File(str(source), "r") as handle:
        objects = _Objects(handle)
        roots = [value for name, value in handle.items() if not name.startswith("#")]
        if len(roots) != 1:
            raise ValueError("Expected one OPERAnet source table")
        table = _dataset(roots[0])
        columns = objects.property(table, "data")[()].ravel()
        names = objects.property(table, "varnames")[()].ravel()
        header = tuple(
            np.asarray(_dataset(handle[ref])[()], dtype="<u2").tobytes().decode("utf-16-le")
            for ref in names
        )
        first = next(
            (i for i, name in enumerate(header) if re.fullmatch(r"tx\d+rx\d+_sub\d+", name)),
            len(header),
        )
        if header[:5] != (
            "timestamp",
            "activity",
            "exp_no",
            "person_id",
            "room_no",
        ) or first not in (5, 11, 12, 20):
            raise ValueError("Unexpected OPERAnet annotation columns")
        expected = {
            f"tx{tx}rx{rx}_sub{sub}"
            for tx in range(1, 4)
            for rx in range(1, 4)
            for sub in range(1, 31)
        }
        if (
            len(columns) != len(header)
            or len(header[first:]) != 270
            or set(header[first:]) != expected
        ):
            raise ValueError("Expected the complete named 30 x 3 x 3 CSI grid")
        csi = [_dataset(handle[ref]) for ref in columns[first:]]
        rows = csi[0].shape[1]
        if not rows or any(item.shape != (1, rows) or item.dtype != csi[0].dtype for item in csi):
            raise ValueError("Inconsistent OPERAnet CSI columns")
        annotations = [
            _annotation_column(objects, _dataset(handle[ref]), rows) for ref in columns[:first]
        ]
        signal.parent.mkdir(parents=True, exist_ok=True)
        annotation.parent.mkdir(parents=True, exist_ok=True)
        fd, signal_temp = tempfile.mkstemp(dir=signal.parent, suffix=".mat")
        os.close(fd)
        fd, annotation_temp = tempfile.mkstemp(dir=annotation.parent, suffix=".tsv")
        os.close(fd)
        try:
            with h5py.File(signal_temp, "w") as output:
                result = output.create_dataset(
                    "csi",
                    (270, rows),
                    dtype=csi[0].dtype,
                    chunks=(1, min(rows, 65536)),
                    compression="gzip",
                )
                for i, column in enumerate(csi):
                    for start in range(0, rows, 65536):
                        result[i, start : start + 65536] = column[0, start : start + 65536]
                refs = output.create_dataset("header", (len(header), 1), dtype=names.dtype)
                reference_type = type(names[0])
                for i, name in enumerate(header):
                    name_dataset = output.create_dataset(
                        f"names/{i}", data=np.frombuffer(name.encode("utf-16-le"), dtype="<u2")
                    )
                    reference = getattr(name_dataset, "ref", None)
                    if not isinstance(reference, reference_type):
                        raise ValueError("Created HDF5 dataset has no compatible object reference")
                    refs[i, 0] = np.asarray(reference, dtype=names.dtype)
            with open(annotation_temp, "w", newline="", encoding="utf-8") as annotation_stream:
                csv.writer(annotation_stream, delimiter="|").writerows(
                    zip(*annotations, strict=True)
                )
            os.replace(signal_temp, signal)
            os.replace(annotation_temp, annotation)
        finally:
            for temporary in (signal_temp, annotation_temp):
                Path(temporary).unlink(missing_ok=True)
