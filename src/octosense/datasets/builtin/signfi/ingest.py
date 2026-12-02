"""Ingest owner for the SignFi builtin dataset."""

from __future__ import annotations

import json
import struct
import zlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, BinaryIO, Literal, SupportsFloat, SupportsIndex, SupportsInt

import numpy as np
import scipy.io as scio
import torch
from torch.utils.data import Dataset

from octosense.core import DescribeNode
from octosense.datasets.base import resolve_dataset_root
from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import (
    DatasetCard,
    get_dataset_binding_payload,
    get_dataset_card,
    get_dataset_label_metadata,
    get_dataset_schema,
    list_dataset_binding_ids,
)
from octosense.datasets.core.schema import builtin_dataset_metadata
from octosense.datasets.views.dataset_view import deferred_sample_describe_node
from octosense.io.readers._base import ReaderError
from octosense.io.tensor import RadioTensor, SignalMetadata, build_axis_schema_for_modality

DATASET_ID = "signfi"
_SIGNFI_MAT_MODALITY: Literal["wifi"] = "wifi"
_SIGNFI_MAT_READER_ID = "signfi/mat"
_SIGNFI_MAT_CAPTURE_DEVICE = "Intel 5300"
_SIGNFI_MAT_READER_VERSION = "1.0"
_SIGNFI_MAT_FILE_EXTENSIONS = (".mat",)
_SIGNFI_MAT_COORD_UNITS = {
    "time": "index",
    "subc": "index",
    "tx": "index",
    "rx": "index",
}


@lru_cache(maxsize=16)
def _cached_whosmat(
    path_text: str, source_signature: tuple[int, int]
) -> tuple[tuple[str, tuple[int, ...], str], ...]:
    return tuple(scio.whosmat(Path(path_text)))


@lru_cache(maxsize=4)
def _cached_mat_variable(
    path_text: str, data_key: str, source_signature: tuple[int, int]
) -> np.ndarray:
    payload = scio.loadmat(Path(path_text), variable_names=[data_key])
    if data_key not in payload:
        raise ReaderError(
            "Requested SignFi MAT key is missing.",
            context={"file_path": path_text, "data_key": data_key},
        )
    return np.asarray(payload[data_key])


def _source_signature(path: Path) -> tuple[int, int]:
    stat = path.stat()
    return stat.st_size, stat.st_mtime_ns


def validate_signfi_mat(file_path: str | Path) -> tuple[bool, str]:
    """Check the path and inspect a MAT variable directory without loading samples."""
    path = Path(file_path)
    if not path.exists():
        return False, f"File not found: {path}"
    if path.suffix.lower() not in _SIGNFI_MAT_FILE_EXTENSIONS:
        return False, (
            f"Invalid file extension: {path.suffix}. "
            f"SignFi MAT decoder expects {', '.join(_SIGNFI_MAT_FILE_EXTENSIONS)} files."
        )
    try:
        _cached_whosmat(str(path), _source_signature(path))
    except Exception as exc:
        return False, f"Invalid SignFi MAT payload: {exc}"
    return True, ""


def decode_signfi_mat_frame(
    frame: np.ndarray,
    *,
    data_key: str,
    sample_index: int,
    sample_id: str | None = None,
    label_name: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> RadioTensor:
    """Materialize one SignFi sample frame into a canonical RadioTensor."""
    frame = np.asarray(frame)
    if frame.ndim != 3:
        raise ReaderError(
            "Expected SignFi sample frame with shape (time, subc, rx).",
            context={
                "data_key": data_key,
                "sample_index": sample_index,
            },
        )
    tensor = torch.from_numpy(frame)
    if tensor.dtype == torch.float64:
        tensor = tensor.to(torch.float32)
    elif tensor.dtype == torch.complex128:
        tensor = tensor.to(torch.complex64)
    tensor = tensor.unsqueeze(2).contiguous()

    schema = build_axis_schema_for_modality(_SIGNFI_MAT_MODALITY)
    metadata = SignalMetadata(
        modality=_SIGNFI_MAT_MODALITY,
        reader_id=_SIGNFI_MAT_READER_ID,
        capture_device=_SIGNFI_MAT_CAPTURE_DEVICE,
        extra=dict(extra_metadata or {}),
    )
    metadata.extra.setdefault("source_key", data_key)
    metadata.extra.setdefault("sample_index", int(sample_index))
    metadata.extra["dimension_names"] = tuple(schema.axes)
    metadata.extra["data_format"] = (
        f"{str(tensor.dtype).replace('torch.', '')}[time,subc,tx,rx]"
    )
    metadata.extra["num_subc"] = int(tensor.shape[1])
    metadata.extra["num_tx"] = int(tensor.shape[2])
    metadata.extra["num_rx"] = int(tensor.shape[3])
    if sample_id is not None:
        metadata.extra["sample_id"] = sample_id
    if label_name is not None:
        metadata.extra["label_name"] = label_name
    metadata.set_coord(
        "time",
        np.arange(int(tensor.shape[0]), dtype=np.float64),
        _SIGNFI_MAT_COORD_UNITS["time"],
    )
    metadata.set_coord(
        "subc",
        np.arange(int(tensor.shape[1]), dtype=np.float64),
        _SIGNFI_MAT_COORD_UNITS["subc"],
    )
    metadata.set_coord(
        "tx",
        np.arange(int(tensor.shape[2]), dtype=np.float64),
        _SIGNFI_MAT_COORD_UNITS["tx"],
    )
    metadata.set_coord(
        "rx",
        np.arange(int(tensor.shape[3]), dtype=np.float64),
        _SIGNFI_MAT_COORD_UNITS["rx"],
    )
    rt = RadioTensor(tensor, schema, metadata=metadata)
    rt.validate()
    return rt


def read_signfi_mat_sample(
    file_path: str | Path,
    *,
    data_key: str | None = None,
    sample_index: int | None = None,
    sample_id: str | None = None,
    label_name: str | None = None,
    extra_metadata: dict[str, Any] | None = None,
) -> RadioTensor:
    """Select one SignFi sample from a cached MAT variable."""
    if data_key is None or sample_index is None:
        raise TypeError("SignFi read requires data_key and sample_index")
    path = Path(file_path)
    is_valid, message = validate_signfi_mat(path)
    if not is_valid:
        raise ReaderError(message)

    raw_tensor = _cached_mat_variable(str(path), data_key, _source_signature(path))
    if raw_tensor.ndim != 4:
        raise ReaderError(
            "Expected SignFi tensor with shape (time, subc, rx, sample).",
            context={
                "file_path": str(path),
                "data_key": data_key,
                "shape": tuple(raw_tensor.shape),
            },
        )
    if sample_index < 0 or sample_index >= int(raw_tensor.shape[-1]):
        raise ReaderError(
            "SignFi sample_index out of range.",
            context={
                "file_path": str(path),
                "data_key": data_key,
                "sample_index": sample_index,
                "sample_count": int(raw_tensor.shape[-1]),
            },
        )

    frame = np.asarray(raw_tensor[..., sample_index])
    return decode_signfi_mat_frame(
        frame,
        data_key=data_key,
        sample_index=sample_index,
        sample_id=sample_id,
        label_name=label_name,
        extra_metadata=extra_metadata,
    )


@dataclass(frozen=True)
class _SignFiStreamSpec:
    environment: str
    direction: str
    class_count: int
    preferred_key: str | None = None
    data_keys: tuple[str, ...] | None = None


_STREAM_SPECS: dict[tuple[str, str], _SignFiStreamSpec] = {
    ("home", "downlink_csi"): _SignFiStreamSpec(
        environment="home",
        direction="downlink",
        preferred_key="csid_",
        class_count=276,
    ),
    ("home", "uplink_csi"): _SignFiStreamSpec(
        environment="home",
        direction="uplink",
        preferred_key="csiu_",
        class_count=276,
    ),
    ("lab", "downlink_csi"): _SignFiStreamSpec(
        environment="lab",
        direction="downlink",
        preferred_key="csid_",
        class_count=276,
    ),
    ("lab", "uplink_csi"): _SignFiStreamSpec(
        environment="lab",
        direction="uplink",
        preferred_key="csiu_",
        class_count=276,
    ),
    ("lab150", "downlink_csi"): _SignFiStreamSpec(
        environment="lab",
        direction="downlink",
        data_keys=("csi1", "csi2", "csi3", "csi4", "csi5"),
        class_count=150,
    ),
}


def _signfi_schema_fields() -> dict[str, object]:
    return dict(get_dataset_schema(DATASET_ID).fields)


def _signfi_signal_profile() -> dict[str, object]:
    payload = _signfi_schema_fields().get("signal_profile")
    if not isinstance(payload, dict):
        raise ValueError("SignFi schema.yaml must define mapping field 'signal_profile'")
    return dict(payload)


def _signfi_rf_profile() -> dict[str, object]:
    profile = _signfi_schema_fields().get("rf_profile")
    if not isinstance(profile, dict):
        raise ValueError("SignFi schema.yaml must define mapping field 'rf_profile'")
    return dict(profile)


def _require_string(payload: dict[str, object], key: str, *, owner: str) -> str:
    value = payload.get(key)
    if value in {None, ""}:
        raise ValueError(f"{owner} must define non-empty field '{key}'")
    return str(value)


def _require_float(payload: dict[str, object], key: str, *, owner: str) -> float:
    value = payload.get(key)
    if value in {None, ""}:
        raise ValueError(f"{owner} must define numeric field '{key}'")
    if not isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
        raise ValueError(f"{owner} must define numeric field '{key}'")
    return float(value)


def _require_int(payload: dict[str, object], key: str, *, owner: str) -> int:
    value = payload.get(key)
    if value in {None, ""}:
        raise ValueError(f"{owner} must define integer field '{key}'")
    if not isinstance(value, (str, bytes, bytearray, SupportsInt, SupportsIndex)):
        raise ValueError(f"{owner} must define integer field '{key}'")
    return int(value)


def _signfi_label_metadata(
    binding: dict[str, Any], variant: str, class_count: int
) -> dict[str, Any]:
    metadata = get_dataset_label_metadata(DATASET_ID, binding["label_files"][variant])
    if len(metadata.get("labels", [])) != class_count:
        raise ValueError(f"SignFi {variant} label metadata must declare {class_count} names.")
    return metadata


def _signfi_signal_modality() -> str:
    return _require_string(
        _signfi_signal_profile(),
        "signal_modality",
        owner="SignFi schema.yaml signal_profile",
    )


def _signfi_capture_device() -> str:
    return _require_string(
        _signfi_signal_profile(),
        "capture_device",
        owner="SignFi schema.yaml signal_profile",
    )


def _signfi_reader_id_prefix() -> str:
    return _require_string(
        _signfi_signal_profile(),
        "reader_id_prefix",
        owner="SignFi schema.yaml signal_profile",
    )


SIGNFI_CENTER_FREQ = (
    None
    if _signfi_rf_profile().get("center_freq_hz") is None
    else _require_float(
        _signfi_rf_profile(), "center_freq_hz", owner="SignFi schema.yaml rf_profile"
    )
)
SIGNFI_BANDWIDTH = _require_float(
    _signfi_rf_profile(),
    "bandwidth_hz",
    owner="SignFi schema.yaml rf_profile",
)
SIGNFI_NOMINAL_SAMPLE_RATE = _require_float(
    _signfi_rf_profile(),
    "nominal_sample_rate_hz",
    owner="SignFi schema.yaml rf_profile",
)
_SIGNFI_TENSOR_CACHE_VERSION = "signfi_sample_tensor_v2"
_SIGNFI_TENSOR_CACHE_AXES = ("time", "subc", "tx", "rx")
_MAT_V5_HEADER_BYTES = 128
_MAT_MI_COMPRESSED = 15
_MAT_MI_MATRIX = 14
_MAT_NUMERIC_DTYPES: dict[int, np.dtype[np.generic]] = {
    1: np.dtype("i1"),
    2: np.dtype("u1"),
    3: np.dtype("<i2"),
    4: np.dtype("<u2"),
    5: np.dtype("<i4"),
    6: np.dtype("<u4"),
    7: np.dtype("<f4"),
    9: np.dtype("<f8"),
    12: np.dtype("<i8"),
    13: np.dtype("<u8"),
}


def _cache_component(value: object) -> str:
    text = str(value).strip().replace("/", "_").replace("\\", "_")
    return text or "unknown"


def _mat_padding(size: int) -> int:
    return (8 - (int(size) % 8)) % 8


@dataclass(frozen=True)
class _MatTag:
    data_type: int
    size: int
    small_payload: bytes | None = None


class _CompressedMatBlockStream:
    def __init__(self, handle: BinaryIO, compressed_size: int) -> None:
        self._handle = handle
        self._remaining_compressed = int(compressed_size)
        self._decompressor = zlib.decompressobj()
        self._buffer = bytearray()

    def _fill(self, size: int) -> None:
        while len(self._buffer) < size:
            if self._remaining_compressed <= 0:
                flushed = self._decompressor.flush()
                if flushed:
                    self._buffer.extend(flushed)
                    continue
                break
            chunk = self._handle.read(min(1024 * 1024, self._remaining_compressed))
            if not chunk:
                break
            self._remaining_compressed -= len(chunk)
            self._buffer.extend(self._decompressor.decompress(chunk))

    def read(self, size: int) -> bytes:
        requested = int(size)
        self._fill(requested)
        if len(self._buffer) < requested:
            raise EOFError("Unexpected end of compressed MAT v5 block.")
        data = bytes(self._buffer[:requested])
        del self._buffer[:requested]
        return data

    def skip(self, size: int) -> None:
        remaining = int(size)
        while remaining > 0:
            step = min(remaining, 1024 * 1024)
            self.read(step)
            remaining -= step

    def skip_compressed_remainder(self) -> None:
        if self._remaining_compressed > 0:
            self._handle.seek(self._remaining_compressed, 1)
            self._remaining_compressed = 0


def _read_mat_tag(reader: _CompressedMatBlockStream) -> _MatTag:
    first_word = struct.unpack("<I", reader.read(4))[0]
    small_size = first_word >> 16
    small_type = first_word & 0xFFFF
    if small_size:
        payload = reader.read(4)[:small_size]
        return _MatTag(data_type=small_type, size=small_size, small_payload=payload)
    size = struct.unpack("<I", reader.read(4))[0]
    return _MatTag(data_type=first_word, size=size)


def _read_mat_payload(reader: _CompressedMatBlockStream, tag: _MatTag) -> bytes:
    if tag.small_payload is not None:
        return tag.small_payload
    payload = reader.read(tag.size)
    reader.skip(_mat_padding(tag.size))
    return payload


def _skip_mat_payload(reader: _CompressedMatBlockStream, tag: _MatTag) -> None:
    if tag.small_payload is not None:
        return
    reader.skip(tag.size + _mat_padding(tag.size))


def _read_compressed_mat_numeric_matrix(
    reader: _CompressedMatBlockStream,
    *,
    variable_name: str,
    max_bytes: int,
) -> np.ndarray | None:
    matrix_tag = _read_mat_tag(reader)
    if matrix_tag.data_type != _MAT_MI_MATRIX:
        _skip_mat_payload(reader, matrix_tag)
        return None

    flags_tag = _read_mat_tag(reader)
    flags = np.frombuffer(_read_mat_payload(reader, flags_tag), dtype="<u4")
    if int(flags[0]) & 0x0800:
        return None

    dims_tag = _read_mat_tag(reader)
    dims_payload = _read_mat_payload(reader, dims_tag)
    dims = tuple(int(value) for value in np.frombuffer(dims_payload, dtype="<i4"))

    name_tag = _read_mat_tag(reader)
    name = _read_mat_payload(reader, name_tag).decode("utf-8")
    if name != variable_name:
        return None

    data_tag = _read_mat_tag(reader)
    dtype = _MAT_NUMERIC_DTYPES.get(data_tag.data_type)
    if dtype is None:
        raise ValueError(
            f"Unsupported SignFi MAT numeric data type {data_tag.data_type} "
            f"for variable {variable_name!r}."
        )
    if data_tag.size > max_bytes:
        raise ValueError(
            f"Refusing to materialize SignFi MAT variable {variable_name!r} "
            f"with {data_tag.size} bytes into memory."
        )
    payload = _read_mat_payload(reader, data_tag)
    return np.frombuffer(payload, dtype=dtype).reshape(dims, order="F").copy()


def _read_mat_v5_numeric_variable(
    path: Path,
    *,
    variable_name: str,
    max_bytes: int = 64 * 1024 * 1024,
) -> np.ndarray | None:
    with path.open("rb") as handle:
        header = handle.read(_MAT_V5_HEADER_BYTES)
        if len(header) != _MAT_V5_HEADER_BYTES or header[126:128] != b"IM":
            return None
        while True:
            raw_tag = handle.read(8)
            if not raw_tag:
                return None
            if len(raw_tag) != 8:
                raise EOFError(f"Truncated MAT v5 element while reading {path}.")
            data_type, size = struct.unpack("<II", raw_tag)
            if data_type != _MAT_MI_COMPRESSED:
                handle.seek(size + _mat_padding(size), 1)
                continue
            reader = _CompressedMatBlockStream(handle, size)
            try:
                payload = _read_compressed_mat_numeric_matrix(
                    reader,
                    variable_name=variable_name,
                    max_bytes=max_bytes,
                )
            finally:
                reader.skip_compressed_remainder()
            if payload is not None:
                return payload


@dataclass(frozen=True)
class SignFiSample:
    """Identify a SignFi sign sample in a source environment and link direction."""

    variant: str
    environment: str
    direction: str
    sample_index: int
    label_index: int
    label_name: str
    source_array_key: str
    source_sample_index: int
    raw_label: int

    def sample_id(self) -> str:
        """Return the identifier that distinguishes this sample within its dataset."""
        return (
            f"{self.variant}|env={self.environment}|dir={self.direction}"
            f"|sample={self.sample_index:06d}|label={self.label_index}"
        )

    def group_id(self) -> str:
        """Return the acquisition identity used to group related samples for splitting."""
        return f"{self.variant}|label={self.label_index}"


def _mat_variables(mat_path: Path) -> dict[str, tuple[int, ...]]:
    meta = scio.whosmat(mat_path)
    return {str(name): tuple(int(dim) for dim in shape) for name, shape, _dtype in meta}


def _mat_keys(variables: dict[str, tuple[int, ...]]) -> tuple[list[str], list[str]]:
    data_keys: list[str] = []
    label_keys: list[str] = []
    for name in variables:
        if name.startswith("label"):
            label_keys.append(name)
        else:
            data_keys.append(name)
    return data_keys, label_keys


def _choose_data_key(keys: list[str], preferred_prefix: str) -> str:
    for key in keys:
        if key.lower().startswith(preferred_prefix.lower()):
            return key
    if not keys:
        raise ValueError("SignFi MAT file does not expose any CSI payload keys")
    return keys[0]


def _normalize_labels(raw_labels: np.ndarray) -> np.ndarray:
    labels = np.asarray(raw_labels).reshape(-1)
    if labels.size == 0:
        raise ValueError("SignFi labels cannot be empty")
    if np.issubdtype(labels.dtype, np.floating):
        labels = labels.astype(np.int64)
    if int(labels.min()) >= 1:
        labels = labels - 1
    return labels.astype(np.int64, copy=False)


class SignFiDataset(Dataset[tuple[RadioTensor, int]]):
    """SignFi segmented MAT adapter with semantic sample conversion."""

    def __init__(
        self,
        dataset_path: str | Path | None = None,
        *,
        variant: str | None = None,
        representation: str | None = None,
        task: str | None = None,
        tensor_cache_root: str | Path | None = None,
        allow_tensor_cache_write: bool = False,
        preload_tensor_cache: bool = False,
    ) -> None:
        """Index one SignFi (variant, representation, task) stream from official MAT files."""
        card = get_dataset_card(DATASET_ID)
        if card is None:
            raise RuntimeError("SignFi card is unavailable")

        self.root = resolve_dataset_root(DATASET_ID, override=dataset_path)
        self.variant = card.default.variant if variant is None else str(variant).strip()
        self.representation = (
            card.default.representation if representation is None else str(representation).strip()
        )
        self.task = card.default.task if task is None else str(task).strip()

        sources = resolve_sources(
            card,
            variant=self.variant,
            modality="wifi",
            representation=self.representation,
        )
        supported_tasks = list_dataset_binding_ids(DATASET_ID, binding_kind="task")
        if self.task not in supported_tasks:
            raise ValueError(
                f"Unsupported SignFi task {self.task!r}. Supported tasks: {list(supported_tasks)}"
            )
        spec = _STREAM_SPECS.get((self.variant, self.representation))
        if spec is None:
            raise ValueError(
                f"Unsupported SignFi stream ({self.variant!r}, {self.representation!r})."
            )

        self.tensor_cache_root = (
            None
            if tensor_cache_root is None or tensor_cache_root == ""
            else Path(tensor_cache_root).expanduser()
        )
        self.allow_tensor_cache_write = bool(allow_tensor_cache_write)
        self.environment = spec.environment
        self.direction = spec.direction
        self._mat_path = self.root / "csi" / sources[0].filename
        if not self._mat_path.exists():
            raise FileNotFoundError(
                f"SignFi variant '{self.variant}' ({self.representation}) is missing file: "
                f"{self._mat_path}"
            )

        variables = _mat_variables(self._mat_path)
        data_keys, label_keys = _mat_keys(variables)
        self._data_keys: tuple[str, ...]
        if spec.data_keys is None:
            assert spec.preferred_key is not None
            self._data_keys = (_choose_data_key(data_keys, spec.preferred_key),)
        else:
            self._data_keys = spec.data_keys
        self._data_key = self._data_keys[0] if len(self._data_keys) == 1 else None
        self.assembly_policy = (
            "ordered_arrays_with_consecutive_label_blocks"
            if len(self._data_keys) > 1
            else "single_array"
        )
        if not label_keys:
            raise ValueError(f"SignFi MAT file '{self._mat_path}' is missing label_* payloads")
        self._label_key = label_keys[0]
        source_positions: list[tuple[str, int]] = []
        frame_shape = None
        for key in self._data_keys:
            shape = variables.get(key)
            if shape is None:
                raise ValueError(f"SignFi MAT file '{self._mat_path}' is missing data key '{key}'")
            if len(shape) != 4:
                raise ValueError(
                    f"Expected SignFi CSI tensor with 4 dims (time, subc, rx, sample), got {shape}"
                )
            if frame_shape is not None and shape[:-1] != frame_shape:
                raise ValueError("SignFi ordered CSI arrays must have matching frame shapes")
            frame_shape = shape[:-1]
            source_positions.extend((key, index) for index in range(shape[-1]))

        label_payload = _read_mat_v5_numeric_variable(
            self._mat_path,
            variable_name=self._label_key,
        )
        if label_payload is None:
            payload = scio.loadmat(
                self._mat_path,
                variable_names=[self._label_key],
            )
            label_payload = payload[self._label_key]
        raw_labels = np.asarray(label_payload).reshape(-1)
        if (
            raw_labels.size == 0
            or not np.issubdtype(raw_labels.dtype, np.number)
            or np.iscomplexobj(raw_labels)
            or not np.isfinite(raw_labels).all()
            or np.any(raw_labels != np.floor(raw_labels))
        ):
            raise ValueError("SignFi source labels must be finite integers")
        self._raw_labels = raw_labels.astype(np.int64)
        self._labels = _normalize_labels(self._raw_labels)
        if len(source_positions) != self._labels.shape[0]:
            raise ValueError(
                f"SignFi sample count mismatch: data has {len(source_positions)} samples but "
                f"labels has {self._labels.shape[0]}"
            )
        self._reader_id = _SIGNFI_MAT_READER_ID
        self._reader_version = _SIGNFI_MAT_READER_VERSION

        binding = get_dataset_binding_payload(DATASET_ID, binding_kind="task", binding_id=self.task)
        label_metadata = _signfi_label_metadata(binding, self.variant, spec.class_count)
        encoding = label_metadata.get("local_encoding", "one_based")
        if encoding == "observed_source_values":
            vocabulary = sorted(set(self._raw_labels.tolist()))
            if vocabulary[0] < 1 or len(vocabulary) > spec.class_count:
                raise ValueError("SignFi source vocabulary exceeds its configured class range")
            name_template = _require_string(
                label_metadata, "source_label_name_template", owner="SignFi label metadata"
            )
            self._label_names = [name_template.format(raw_label=value) for value in vocabulary]
            source_to_target = {value: index for index, value in enumerate(vocabulary)}
            self._labels = np.array([source_to_target[int(value)] for value in self._raw_labels])
        elif encoding == "one_based":
            self._label_names = label_metadata["labels"]
        else:
            raise ValueError(f"Unknown SignFi local_encoding {encoding!r} for {self.variant}.")
        if np.any(self._labels < 0):
            raise ValueError(
                "SignFi labels must be non-negative after normalization, "
                f"got min={int(self._labels.min())}"
            )
        max_label = int(self._labels.max(initial=-1))
        if max_label >= len(self._label_names):
            raise ValueError(
                f"SignFi labels for variant '{self.variant}' reference class index {max_label}, "
                f"but schema declares only {len(self._label_names)} label names"
            )
        self._label_mapping = {name: index for index, name in enumerate(self._label_names)}
        self.samples = [
            SignFiSample(
                variant=self.variant,
                environment=self.environment,
                direction=self.direction,
                sample_index=index,
                label_index=int(label),
                label_name=self._label_names[int(label)],
                source_array_key=source_positions[index][0],
                source_sample_index=source_positions[index][1],
                raw_label=int(self._raw_labels[index]),
            )
            for index, label in enumerate(self._labels.tolist())
        ]
        self.dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            name="SignFi",
            modalities=("wifi",),
            sample_count=len(self.samples),
            gestures=sorted({sample.label_name for sample in self.samples}),
            device_type=_require_string(
                _signfi_signal_profile(),
                "device_type",
                owner="SignFi schema.yaml signal_profile",
            ),
            center_freq=SIGNFI_CENTER_FREQ,
            bandwidth=SIGNFI_BANDWIDTH,
            nominal_sample_rate=SIGNFI_NOMINAL_SAMPLE_RATE,
            extra={
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
                "environment": self.environment,
                "direction": self.direction,
                "mat_path": str(self._mat_path),
                "data_key": self._data_key,
                "data_keys": list(self._data_keys),
                "assembly_policy": self.assembly_policy,
                "label_key": self._label_key,
                "tensor_cache_root": None
                if self.tensor_cache_root is None
                else str(self.tensor_cache_root),
                "tensor_cache_version": _SIGNFI_TENSOR_CACHE_VERSION,
            },
        )
        if preload_tensor_cache:
            self.materialize_tensor_cache()

    def __len__(self) -> int:
        """Return the number of samples exposed by this dataset."""
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[RadioTensor, int]:
        """Read a SignFi sample from the tensor cache or source MAT file and return its target."""
        sample = self.samples[idx]
        cached_frame, cached_path = self._load_tensor_cache(sample)
        extra_metadata = {
            "dataset": DATASET_ID,
            "variant": self.variant,
            "representation": self.representation,
            "task": self.task,
            "environment": self.environment,
            "direction": self.direction,
            "source_array_key": sample.source_array_key,
            "source_sample_index": sample.source_sample_index,
            "raw_label": sample.raw_label,
            "assembly_policy": self.assembly_policy,
            "subject_id": None,
        }
        if cached_frame is None:
            if self.tensor_cache_root is not None and not self.allow_tensor_cache_write:
                raise FileNotFoundError(
                    "materialization_required: SignFi tensor cache is missing or stale for "
                    f"sample_id={sample.sample_id()}; run scripts/build_signfi_tensor_cache.py "
                    "before launching paired training."
                )
            tensor = read_signfi_mat_sample(
                self._mat_path,
                data_key=sample.source_array_key,
                sample_index=sample.source_sample_index,
                sample_id=sample.sample_id(),
                label_name=sample.label_name,
                extra_metadata=extra_metadata,
            )
            frame = tensor.as_tensor().detach().cpu().squeeze(2).numpy()
            self._write_tensor_cache(sample, frame)
        else:
            extra_metadata["materialized_cache"] = str(cached_path)
            tensor = decode_signfi_mat_frame(
                cached_frame,
                data_key=sample.source_array_key,
                sample_index=sample.source_sample_index,
                sample_id=sample.sample_id(),
                label_name=sample.label_name,
                extra_metadata=extra_metadata,
            )
        metadata = tensor.metadata.copy()
        metadata.modality = _signfi_signal_modality()
        metadata.capture_device = _signfi_capture_device()
        metadata.center_freq = SIGNFI_CENTER_FREQ
        metadata.bandwidth = SIGNFI_BANDWIDTH
        return tensor.with_metadata(metadata), int(sample.label_index)

    def _tensor_cache_path(
        self, sample: SignFiSample, *, reader_id: str | None = None
    ) -> Path | None:
        if self.tensor_cache_root is None:
            return None
        resolved_reader_id = self._reader_id if reader_id is None else reader_id
        return (
            self.tensor_cache_root
            / self.variant
            / _cache_component(resolved_reader_id)
            / _cache_component(self._reader_version)
            / _cache_component(sample.source_array_key)
            / f"{sample.source_sample_index:06d}.npz"
        )

    def _tensor_cache_metadata(self, sample: SignFiSample, frame: np.ndarray) -> dict[str, Any]:
        stat = self._mat_path.stat()
        return {
            "dataset": DATASET_ID,
            "variant": self.variant,
            "representation": self.representation,
            "environment": self.environment,
            "direction": self.direction,
            "materializer_version": _SIGNFI_TENSOR_CACHE_VERSION,
            "source_path": str(self._mat_path),
            "source_size": int(stat.st_size),
            "source_mtime_ns": int(stat.st_mtime_ns),
            "reader_id": self._reader_id,
            "reader_version": self._reader_version,
            "axis_schema": list(_SIGNFI_TENSOR_CACHE_AXES),
            "data_key": sample.source_array_key,
            "label_key": self._label_key,
            "sample_index": int(sample.sample_index),
            "source_sample_index": int(sample.source_sample_index),
            "raw_label": int(sample.raw_label),
            "assembly_policy": self.assembly_policy,
            "sample_id": sample.sample_id(),
            "label": int(sample.label_index),
            "label_name": sample.label_name,
            "shape": [int(dim) for dim in frame.shape],
            "dtype": str(frame.dtype),
        }

    def _cache_metadata_is_current(
        self,
        metadata: dict[str, Any],
        *,
        sample: SignFiSample,
        accepted_reader_ids: tuple[str, ...] | None = None,
    ) -> bool:
        stat = self._mat_path.stat()
        expected = {
            "dataset": DATASET_ID,
            "variant": self.variant,
            "representation": self.representation,
            "materializer_version": _SIGNFI_TENSOR_CACHE_VERSION,
            "source_path": str(self._mat_path),
            "source_size": int(stat.st_size),
            "source_mtime_ns": int(stat.st_mtime_ns),
            "reader_version": self._reader_version,
            "axis_schema": list(_SIGNFI_TENSOR_CACHE_AXES),
            "data_key": sample.source_array_key,
            "sample_index": int(sample.sample_index),
            "source_sample_index": int(sample.source_sample_index),
            "raw_label": int(sample.raw_label),
            "assembly_policy": self.assembly_policy,
            "sample_id": sample.sample_id(),
        }
        valid_reader_ids = (
            (self._reader_id, "wifi/signfi_mat")
            if accepted_reader_ids is None
            else accepted_reader_ids
        )
        return metadata.get("reader_id") in valid_reader_ids and all(
            metadata.get(key) == value for key, value in expected.items()
        )

    def _load_tensor_cache(self, sample: SignFiSample) -> tuple[np.ndarray | None, Path | None]:
        for candidate_reader_id in (self._reader_id, "wifi/signfi_mat"):
            cache_path = self._tensor_cache_path(sample, reader_id=candidate_reader_id)
            if cache_path is None or not cache_path.exists():
                continue
            with np.load(cache_path, allow_pickle=False) as payload:
                raw_metadata = payload.get("metadata")
                if raw_metadata is None:
                    continue
                metadata = json.loads(str(raw_metadata.item()))
                if not self._cache_metadata_is_current(
                    metadata,
                    sample=sample,
                    accepted_reader_ids=(candidate_reader_id,),
                ):
                    continue
                frame = np.asarray(payload["frame"])
            if frame.ndim != 3:
                raise ValueError(f"SignFi tensor cache must store a 3-D frame: {cache_path}")
            return frame, cache_path
        return None, None

    def _write_tensor_cache(self, sample: SignFiSample, frame: np.ndarray) -> bool:
        if not self.allow_tensor_cache_write:
            return False
        cache_path = self._tensor_cache_path(sample)
        if cache_path is None:
            return False
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        normalized_frame = np.asarray(frame)
        metadata = self._tensor_cache_metadata(sample, normalized_frame)
        tmp_path = cache_path.with_suffix(cache_path.suffix + ".tmp")
        with tmp_path.open("wb") as handle:
            np.savez_compressed(
                handle,
                frame=normalized_frame,
                metadata=json.dumps(metadata, sort_keys=True),
            )
        tmp_path.replace(cache_path)
        return True

    def _stream_tensor_cache_from_mat_v5(
        self,
        positions: list[int],
        *,
        data_key: str,
    ) -> int | None:
        sample_by_mat_index = {
            int(self.samples[position].source_sample_index): self.samples[position]
            for position in positions
        }
        if not sample_by_mat_index:
            return 0
        with self._mat_path.open("rb") as handle:
            header = handle.read(_MAT_V5_HEADER_BYTES)
            if len(header) != _MAT_V5_HEADER_BYTES or header[126:128] != b"IM":
                return None
            while True:
                element_offset = handle.tell()
                raw_tag = handle.read(8)
                if not raw_tag:
                    return None
                if len(raw_tag) != 8:
                    raise EOFError(f"Truncated MAT v5 element at byte offset {element_offset}.")
                data_type, size = struct.unpack("<II", raw_tag)
                if data_type != _MAT_MI_COMPRESSED:
                    handle.seek(size + _mat_padding(size), 1)
                    continue
                reader = _CompressedMatBlockStream(handle, size)
                try:
                    written = self._stream_tensor_cache_from_compressed_matrix(
                        reader,
                        sample_by_mat_index=sample_by_mat_index,
                        data_key=data_key,
                    )
                finally:
                    reader.skip_compressed_remainder()
                if written is not None:
                    return written

    def _stream_tensor_cache_from_compressed_matrix(
        self,
        reader: _CompressedMatBlockStream,
        *,
        sample_by_mat_index: dict[int, SignFiSample],
        data_key: str,
    ) -> int | None:
        matrix_tag = _read_mat_tag(reader)
        if matrix_tag.data_type != _MAT_MI_MATRIX:
            _skip_mat_payload(reader, matrix_tag)
            return None

        flags_tag = _read_mat_tag(reader)
        flags = np.frombuffer(_read_mat_payload(reader, flags_tag), dtype="<u4")
        is_complex = bool(int(flags[0]) & 0x0800)

        dims_tag = _read_mat_tag(reader)
        dims_payload = _read_mat_payload(reader, dims_tag)
        dims = tuple(int(value) for value in np.frombuffer(dims_payload, dtype="<i4"))
        if len(dims) != 4:
            return None

        name_tag = _read_mat_tag(reader)
        name = _read_mat_payload(reader, name_tag).decode("utf-8")
        if name != data_key:
            return None

        if is_complex:
            # MATLAB stores real and imaginary planes separately. Use scipy's
            # complete decoder instead of caching only the first plane.
            return None
        data_tag = _read_mat_tag(reader)
        dtype = _MAT_NUMERIC_DTYPES.get(data_tag.data_type)
        if dtype is None:
            raise ValueError(
                f"Unsupported SignFi MAT numeric data type {data_tag.data_type} "
                f"for variable {data_key!r}."
            )
        frame_shape = tuple(int(dim) for dim in dims[:-1])
        frame_values = int(np.prod(frame_shape, dtype=np.int64))
        frame_bytes = frame_values * dtype.itemsize
        sample_count = int(dims[-1])
        expected_bytes = frame_bytes * sample_count
        if data_tag.size < expected_bytes:
            raise EOFError(
                f"SignFi MAT variable {data_key!r} is truncated: "
                f"expected at least {expected_bytes} bytes, got {data_tag.size}."
            )

        written = 0
        for sample_index in range(sample_count):
            sample = sample_by_mat_index.get(sample_index)
            if sample is None:
                reader.skip(frame_bytes)
                continue
            payload = reader.read(frame_bytes)
            frame = np.frombuffer(payload, dtype=dtype).reshape(frame_shape, order="F").copy()
            if self._write_tensor_cache(sample, frame):
                written += 1
            if written == len(sample_by_mat_index):
                return written
        return written

    def materialize_tensor_cache(self, indices: list[int] | None = None) -> int:
        """Decode selected source samples and write missing or stale tensor-cache entries."""
        if self.tensor_cache_root is None:
            raise ValueError("SignFi tensor cache materialization requires tensor_cache_root.")
        if not self.allow_tensor_cache_write:
            raise ValueError(
                "SignFi tensor cache materialization requires allow_tensor_cache_write=True."
            )
        positions = (
            list(range(len(self.samples))) if indices is None else [int(index) for index in indices]
        )
        written = 0
        for key in self._data_keys:
            selected = [
                position for position in positions if self.samples[position].source_array_key == key
            ]
            if not selected:
                continue
            streamed = self._stream_tensor_cache_from_mat_v5(selected, data_key=key)
            if streamed is not None:
                written += streamed
                continue
            raw_payload = scio.loadmat(self._mat_path, variable_names=[key])
            raw_tensor = np.asarray(raw_payload[key])
            for position in selected:
                sample = self.samples[position]
                frame = np.asarray(raw_tensor[..., sample.source_sample_index])
                if self._write_tensor_cache(sample, frame):
                    written += 1
        return written

    def get_labels(self) -> list[int]:
        """Return integer classification targets in dataset order."""
        return [int(sample.label_index) for sample in self.samples]

    def get_label_mapping(self) -> dict[str, int]:
        """Return a copy of the mapping from class names to integer targets."""
        return dict(self._label_mapping)

    def get_sample_id(self, idx: int) -> str:
        """Return the stable sample identifier at dataset position ``idx``."""
        return self.samples[idx].sample_id()

    def get_group_id(self, idx: int) -> str:
        """Return the group identifier at dataset position ``idx``."""
        return self.samples[idx].group_id()

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return metadata records in dataset order without decoding signal payloads."""
        include_array_key = self.variant == "lab150" or len(self._data_keys) > 1
        rows: list[dict[str, object]] = []
        for sample in self.samples:
            row: dict[str, object] = {
                "sample_id": sample.sample_id(),
                "environment": sample.environment,
                "direction": sample.direction,
                "label": sample.label_index,
                "label_name": sample.label_name,
                "raw_label": sample.raw_label,
                "source_sample_index": sample.source_sample_index,
            }
            if include_array_key:
                row["source_array_key"] = sample.source_array_key
            rows.append(row)
        return rows

    def sample_describe_tree(self) -> DescribeNode:
        """Describe the sample representation from metadata without decoding a sample."""
        return deferred_sample_describe_node(
            schema_source="signfi/schema.yaml",
            fields={
                "dataset": DATASET_ID,
                "variant": self.variant,
                "representation": self.representation,
                "modality": "wifi",
                "reader_id": self._reader_id,
            },
        )


def signfi_dataset_card() -> DatasetCard:
    """Return the SignFi catalog card with access and license metadata."""
    return get_dataset_card(DATASET_ID)


def load_signfi_dataset(
    dataset_path: str | Path | None = None,
    *,
    variant: str | None = None,
    representation: str | None = None,
    task: str | None = None,
    tensor_cache_root: str | Path | None = None,
    allow_tensor_cache_write: bool = False,
    preload_tensor_cache: bool = False,
) -> SignFiDataset:
    """Construct a SignFi source owner for one (variant, representation, task) stream."""
    return SignFiDataset(
        dataset_path,
        variant=variant,
        representation=representation,
        task=task,
        tensor_cache_root=tensor_cache_root,
        allow_tensor_cache_write=allow_tensor_cache_write,
        preload_tensor_cache=preload_tensor_cache,
    )


__all__ = [
    "DATASET_ID",
    "SIGNFI_BANDWIDTH",
    "SIGNFI_CENTER_FREQ",
    "SIGNFI_NOMINAL_SAMPLE_RATE",
    "SignFiDataset",
    "SignFiSample",
    "decode_signfi_mat_frame",
    "load_signfi_dataset",
    "read_signfi_mat_sample",
    "signfi_dataset_card",
    "validate_signfi_mat",
]
