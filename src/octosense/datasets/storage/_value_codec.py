"""Explicit, non-executable values used by the OctoSense storage profile.

No pickle, dynamic imports, lossy stringification, or unknown-type fallback.
Numeric arrays are external values owned by the Zarr representation writer.
Fixed-width NumPy strings use an explicit, byte-exact JSON metadata value;
object arrays and executable serialization remain unsupported. Older numeric
packages retain their existing tags and Zarr representations.
"""

from __future__ import annotations

import base64
import datetime as dt
import math
from collections.abc import Callable
from dataclasses import fields, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from octosense.core import TransformRecord
from octosense.datasets.core.schema import DatasetMetadata, DatasetRecord
from octosense.io.semantics.metadata import (
    CoordinateAxis,
    RuntimeBindingRecord,
    SamplingState,
    SamplingStep,
    SignalMetadata,
)
from octosense.io.semantics.schema import AxisMetadata, AxisSchema

_CLASSES: dict[str, Any] = {
    cls.__name__: cls
    for cls in (
        DatasetMetadata,
        DatasetRecord,
        CoordinateAxis,
        RuntimeBindingRecord,
        SamplingState,
        SamplingStep,
        SignalMetadata,
        TransformRecord,
        AxisMetadata,
        AxisSchema,
    )
}

_LEGACY_DATASET_METADATA_FIELDS = frozenset(
    {
        "name",
        "sample_count",
        "modalities",
        "users",
        "rooms",
        "collection_dates",
        "device_type",
        "center_freq",
        "bandwidth",
        "nominal_sample_rate",
        "estimated_sample_rate",
        "extra",
    }
)


def compatible_dataclass_fields(class_name: str, stored_fields: object) -> bool:
    """Validate stored dataclass fields against current or pinned legacy schemas.

    Only two exact legacy schemas are accepted alongside the full current field set:
    - ``SignalMetadata`` without the additive ``sampling`` field.
    - ``DatasetMetadata`` with the exact pre-shared-fields v0 field set
      (``_LEGACY_DATASET_METADATA_FIELDS``).
    Partial omissions and undeclared extra fields are always rejected.
    """
    cls = _CLASSES.get(class_name)
    if cls is None or not isinstance(stored_fields, dict):
        return False
    expected = {f.name for f in fields(cls)}
    actual = set(stored_fields)
    return (
        actual == expected
        or (cls is DatasetMetadata and actual == _LEGACY_DATASET_METADATA_FIELDS)
        or (cls is SignalMetadata and actual == expected - {"sampling"})
    )


def encode(
    value: Any, put_array: Callable[..., Any] | None = None, *, location: str = "value"
) -> Any:
    """Encode a supported value into typed JSON metadata and external numeric-array references.

    Dense, unquantized tensors are detached, moved to CPU, and passed to the
    numeric-array writer. Python scalar and container types retain explicit type
    tags so decoding can distinguish tuples, lists, mappings, and metadata objects.

    Args:
        value (Any): Python value to encode, or a typed payload to decode.
        put_array (Callable[..., Any] | None): Callback that persists numeric arrays and returns an
            array reference.
        location (str): Value path included in encoding validation errors.

    Returns:
        object: JSON-compatible typed value description.

    Raises:
        TypeError: A value, tensor subclass, layout, or numeric representation is unsupported.
    """
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        if math.isfinite(value):
            return value
        return {"type": "float", "value": value.hex()}
    if isinstance(value, torch.Tensor):
        if type(value) is not torch.Tensor:
            raise TypeError(f"{location}: unsupported Tensor subclass {type(value)!r}")
        if put_array is None:
            raise TypeError(f"{location}: tensor requires a numeric array representation")
        if value.layout != torch.strided or value.is_quantized:
            raise TypeError(f"{location}: only dense, unquantized tensors are supported")
        array = value.detach().resolve_conj().resolve_neg().cpu().numpy()
        return {"type": "tensor", "array": put_array(array, location)}
    if isinstance(value, np.ndarray | np.generic):
        if isinstance(value, np.ndarray) and type(value) is not np.ndarray:
            raise TypeError(f"{location}: unsupported ndarray subclass {type(value)!r}")
        array = np.asarray(value)
        if array.dtype.kind in "US":
            return {
                "type": "numpy_string",
                "dtype": array.dtype.str,
                "shape": list(array.shape),
                "scalar": isinstance(value, np.generic),
                "data": base64.b64encode(array.tobytes(order="C")).decode("ascii"),
            }
        if put_array is None:
            raise TypeError(f"{location}: ndarray requires a numeric array representation")
        return {
            "type": "numpy_scalar" if isinstance(value, np.generic) else "ndarray",
            "array": put_array(np.asarray(value), location),
        }
    if isinstance(value, complex):
        return {"type": "complex", "real": encode(value.real), "imag": encode(value.imag)}
    if isinstance(value, Path):
        return {"type": "path", "value": str(value)}
    if isinstance(value, dt.datetime):
        return {"type": "datetime", "value": value.isoformat(), "fold": value.fold}
    if isinstance(value, dt.date):
        return {"type": "date", "value": value.isoformat()}
    if isinstance(value, tuple | list):
        return {
            "type": "tuple" if isinstance(value, tuple) else "list",
            "items": [
                encode(v, put_array, location=f"{location}/{i}") for i, v in enumerate(value)
            ],
        }
    if isinstance(value, dict):
        return {
            "type": "dict",
            "items": [
                [
                    encode(k, put_array, location=location),
                    encode(v, put_array, location=f"{location}/{k}"),
                ]
                for k, v in value.items()
            ],
        }
    if is_dataclass(value) and type(value).__name__ in _CLASSES:
        if _CLASSES[type(value).__name__] is not type(value):
            raise TypeError(f"{location}: unregistered dataclass {type(value)!r}")
        declared = {f.name for f in fields(value)}
        if set(vars(value)) != declared:
            raise TypeError(f"{location}: undeclared fields on {type(value).__name__}")
        return {
            "type": "dataclass",
            "class": type(value).__name__,
            "fields": {
                f.name: encode(getattr(value, f.name), put_array, location=f"{location}/{f.name}")
                for f in fields(value)
            },
        }
    raise TypeError(f"{location}: unsupported storage value type {type(value)!r}")


def decode(value: Any, get_array: Callable[..., Any] | None = None, *, device: str = "cpu") -> Any:
    """Reconstruct typed values and referenced tensors from package metadata.

    Args:
        value (Any): Python value to encode, or a typed payload to decode.
        get_array (Callable[..., Any] | None): Callback that resolves a stored numeric array
            reference.
        device (str): Target device for reconstructed tensors.
    """
    if value is None or type(value) in (str, bool, int, float):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("Non-finite JSON numbers require an explicit typed value")
        return value
    if not isinstance(value, dict) or "type" not in value:
        raise ValueError("Invalid typed metadata value")
    kind = value["type"]
    expected = {
        "float": {"type", "value"},
        "complex": {"type", "real", "imag"},
        "path": {"type", "value"},
        "datetime": {"type", "value", "fold"},
        "date": {"type", "value"},
        "tuple": {"type", "items"},
        "list": {"type", "items"},
        "dict": {"type", "items"},
        "tensor": {"type", "array"},
        "ndarray": {"type", "array"},
        "numpy_scalar": {"type", "array"},
        "numpy_string": {"type", "dtype", "shape", "scalar", "data"},
        "dataclass": {"type", "class", "fields"},
    }
    if kind not in expected or set(value) != expected[kind]:
        raise ValueError(f"Unknown or malformed typed metadata value: {kind!r}")
    if kind == "numpy_string":
        shape = value["shape"]
        if (
            not isinstance(value["dtype"], str)
            or not isinstance(shape, list)
            or any(type(size) is not int or size < 0 for size in shape)
            or type(value["scalar"]) is not bool
            or (value["scalar"] and shape != [])
            or not isinstance(value["data"], str)
        ):
            raise ValueError("Malformed fixed-width NumPy string value")
        try:
            dtype = np.dtype(value["dtype"])
        except (TypeError, ValueError) as error:
            raise ValueError("Invalid fixed-width NumPy string dtype") from error
        if dtype.kind not in "US" or dtype.str != value["dtype"]:
            raise ValueError("NumPy string dtype must be canonical fixed-width Unicode or bytes")
        try:
            raw = base64.b64decode(value["data"], validate=True)
        except ValueError as error:
            raise ValueError("Invalid NumPy string base64 payload") from error
        if len(raw) != math.prod(shape) * dtype.itemsize:
            raise ValueError("NumPy string payload size does not match dtype and shape")
        if value["scalar"]:
            # Indexing an ndarray with [()] trims trailing NULs from a string
            # scalar's dtype; construct from the complete stored scalar instead.
            if dtype.kind == "S":
                return np.bytes_(raw)
            encoding = "utf-32-be" if dtype.str.startswith(">") else "utf-32-le"
            return np.str_(raw.decode(encoding, errors="surrogatepass"))
        if dtype.itemsize == 0:
            return np.ndarray(tuple(shape), dtype=dtype)
        return np.frombuffer(raw, dtype=dtype).reshape(tuple(shape)).copy()
    if kind == "float":
        return float.fromhex(value["value"])
    if kind == "complex":
        return complex(decode(value["real"]), decode(value["imag"]))
    if kind == "path":
        return Path(value["value"])
    if kind == "datetime":
        return dt.datetime.fromisoformat(value["value"]).replace(fold=value["fold"])
    if kind == "date":
        return dt.date.fromisoformat(value["value"])
    if kind in {"tensor", "ndarray", "numpy_scalar"}:
        if get_array is None:
            raise ValueError("Array references are not allowed in metadata-only index values")
        array = get_array(value["array"])
        if kind == "tensor":
            return torch.from_numpy(array).to(device)
        return array[()] if kind == "numpy_scalar" else array
    if kind in {"tuple", "list"}:
        items = [decode(v, get_array, device=device) for v in value["items"]]
        return tuple(items) if kind == "tuple" else items
    if kind == "dict":
        result = {}
        for k, v in value["items"]:
            key = decode(k, get_array, device=device)
            if key in result:
                raise ValueError(f"Duplicate stored metadata key: {key!r}")
            result[key] = decode(v, get_array, device=device)
        return result
    cls = _CLASSES.get(value["class"])
    if cls is None or not compatible_dataclass_fields(value["class"], value["fields"]):
        raise ValueError(f"Unknown class or incompatible fields: {value['class']!r}")
    result = {k: decode(v, get_array, device=device) for k, v in value["fields"].items()}
    if cls is CoordinateAxis and not isinstance(result["dims"], tuple):
        raise ValueError("Stored CoordinateAxis requires explicit tuple dims")
    return cls(**result)
