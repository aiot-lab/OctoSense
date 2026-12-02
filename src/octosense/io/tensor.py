"""Canonical IO sample tensor owner and modality schema builders."""

import contextvars
import os
from collections.abc import Callable, Iterable, Sequence
from dataclasses import asdict
from functools import lru_cache
from numbers import Integral
from types import TracebackType
from typing import Any, Literal, cast

import numpy as np
import torch

from octosense.core.describe import Describable, DescribeNode
from octosense.core.errors import DimensionError, MetadataError
from octosense.io.semantics.metadata import (
    CoordinateAxis,
    SamplingState,
    SignalMetadata,
)
from octosense.io.semantics.sampling import (
    capture_sampling,
    derive_sampling,
    resolve_sampling,
)
from octosense.io.semantics.schema import AxisMetadata, AxisSchema, build_axis_schema
from octosense.io.semantics.vocabulary import load_semantic_bundle

_MODE: contextvars.ContextVar[Literal["safety", "performance"]] = contextvars.ContextVar(
    "_MODE",
    default="safety",
)
_TRACK_META: contextvars.ContextVar[bool] = contextvars.ContextVar("_TRACK_META", default=True)
_PERF_SAMPLE_EVERY: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_PERF_SAMPLE_EVERY",
    default=0,
)
_PERF_SAMPLE_COUNTER: contextvars.ContextVar[int] = contextvars.ContextVar(
    "_PERF_SAMPLE_COUNTER",
    default=0,
)


class SafetyMode:
    """Context manager for full semantic-boundary validation."""

    def __init__(self) -> None:
        """Create a context manager that enables full semantic validation."""
        self._token: contextvars.Token[Literal["safety", "performance"]] | None = None

    def __enter__(self) -> "SafetyMode":
        """Enable safety mode in the current context and return this manager."""
        self._token = _MODE.set("safety")
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Restore the previous mode without suppressing an exception."""
        if self._token is not None:
            _MODE.reset(self._token)


class PerformanceMode:
    """Context manager for semantic-boundary fast paths."""

    def __init__(self, sample_every: int | None = None) -> None:
        """Configure reduced validation with optional periodic full checks.

        Args:
            sample_every (int, optional): Validate every N sampled operations. Zero
                disables periodic checks. If omitted, read
                ``OCTOSENSE_PERF_SAMPLE_EVERY``, defaulting to zero.

        Raises:
            ValueError: If the interval is negative or the environment value cannot
                be parsed as an integer.
        """
        if sample_every is None:
            env_value = os.getenv("OCTOSENSE_PERF_SAMPLE_EVERY", "0").strip() or "0"
            sample_every = int(env_value)
        if sample_every < 0:
            raise ValueError("sample_every must be >= 0")
        self._sample_every = sample_every
        self._token: contextvars.Token[Literal["safety", "performance"]] | None = None
        self._sample_every_token: contextvars.Token[int] | None = None
        self._sample_counter_token: contextvars.Token[int] | None = None

    def __enter__(self) -> "PerformanceMode":
        """Enable performance mode, reset its sample counter, and return this manager."""
        self._token = _MODE.set("performance")
        self._sample_every_token = _PERF_SAMPLE_EVERY.set(self._sample_every)
        self._sample_counter_token = _PERF_SAMPLE_COUNTER.set(0)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Restore the previous mode, validation interval, and sample counter."""
        if self._token is not None:
            _MODE.reset(self._token)
        if self._sample_every_token is not None:
            _PERF_SAMPLE_EVERY.reset(self._sample_every_token)
        if self._sample_counter_token is not None:
            _PERF_SAMPLE_COUNTER.reset(self._sample_counter_token)


class TrackMeta:
    """Context manager controlling metadata propagation."""

    def __init__(self, enabled: bool = True) -> None:
        """Configure context-local transform provenance tracking.

        Args:
            enabled (bool): Whether operations should record transform metadata.
                Default: ``True``.
        """
        self._enabled = enabled
        self._token: contextvars.Token[bool] | None = None

    def __enter__(self) -> "TrackMeta":
        """Apply the requested tracking flag and return this context manager."""
        self._token = _TRACK_META.set(self._enabled)
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        """Restore the previous metadata tracking flag without suppressing exceptions."""
        if self._token is not None:
            _TRACK_META.reset(self._token)


def get_mode() -> Literal["safety", "performance"]:
    """Return the current context-local validation mode."""
    return _MODE.get()


def is_safety_mode() -> bool:
    """Return whether the current context uses full semantic validation."""
    return _MODE.get() == "safety"


def is_performance_mode() -> bool:
    """Return whether the current context uses performance-mode validation."""
    return _MODE.get() == "performance"


def get_perf_validation_sample_every() -> int:
    """Return the configured interval between sampled full validation checks."""
    return _PERF_SAMPLE_EVERY.get()


def should_sample_full_validation() -> bool:
    """Advance the performance-mode counter and report whether a full check is due.

    Returns:
        bool: ``True`` on every configured Nth call in performance mode.
        Safety mode and disabled sampling return ``False`` without advancing
        the counter.
    """
    if not is_performance_mode():
        return False
    every = _PERF_SAMPLE_EVERY.get()
    if every <= 0:
        return False
    next_count = _PERF_SAMPLE_COUNTER.get() + 1
    _PERF_SAMPLE_COUNTER.set(next_count)
    return (next_count % every) == 0


def is_tracking_meta() -> bool:
    """Return whether transform provenance tracking is enabled in this context."""
    return _TRACK_META.get()


class RadioTensor(Describable):
    """Canonical sample-level tensor wrapper that carries axis semantics and metadata.

    RadioTensor wraps a PyTorch tensor with:
    - AxisSchema: Dimension semantics (axis names, units)
    - SignalMetadata: Three-layer metadata (physical, coordinates, provenance)

    Key features:
    - Zero-copy unwrap via as_tensor() for performance path
    - Automatic metadata updates during slicing/permutation
    - Human-readable introspection via describe()
    - Full pickle support for DataLoader multiprocessing

    Examples:
        >>> import torch
        >>> from octosense.io import RadioTensor
        >>> from octosense.io.semantics.schema import AxisSchema
        >>> from octosense.io.semantics.metadata import SignalMetadata
        >>> data = torch.zeros(10, 128, 3, dtype=torch.complex64)
        >>> schema = AxisSchema(axes=("time", "subc", "rx"))
        >>> metadata = SignalMetadata(center_freq=2.4e9, bandwidth=20e6)
        >>> signal = RadioTensor(data, schema, metadata)
        >>> signal.axis_schema.axes
        ('time', 'subc', 'rx')
    """

    def __init__(
        self,
        data: torch.Tensor,
        axis_schema: AxisSchema | Sequence[str],
        metadata: SignalMetadata | None = None,
    ) -> None:
        """Initialize RadioTensor.

        Args:
            data: PyTorch tensor (shape must match axis_schema)
            axis_schema: ``AxisSchema`` or sequence of axis names
            metadata: Signal metadata (default: empty SignalMetadata)
        Raises:
            DimensionError: If data.ndim != len(axis_schema)
        """
        if not isinstance(axis_schema, AxisSchema):
            if isinstance(axis_schema, (str, bytes)):
                raise TypeError("axis_schema must be an AxisSchema or sequence of axis names")
            axis_schema = AxisSchema(axes=tuple(axis_schema))
        if data.ndim != len(axis_schema):
            raise DimensionError(
                f"Tensor dimensions ({data.ndim}) don't match schema length ({len(axis_schema)}). "
                f"Tensor shape: {data.shape}, Schema axes: {axis_schema.axes}"
            )

        # Enforce named tensor contract: names must be None
        names = getattr(data, "names", None)
        if names is not None and any(name is not None for name in names):
            drop_names: Callable[[None], torch.Tensor] = data.rename
            data = drop_names(None)

        self._data = data
        self._axis_schema = axis_schema
        self._metadata = metadata or SignalMetadata()

        missing_sampling_axes = set(self._metadata.sampling) - set(axis_schema.axes)
        if missing_sampling_axes:
            for axis in missing_sampling_axes:
                state = self._metadata.sampling[axis]
                if not (
                    isinstance(state, SamplingState)
                    and state.rate_hz is None
                    and state.provenance
                    and state.provenance[-1].operation == "invalidate"
                ):
                    raise MetadataError(f"Sampling state references absent axis '{axis}'")
            self._metadata = self._metadata.copy()
            self._metadata.retire_sampling_axes(missing_sampling_axes)

        # Validate in safety mode
        if is_safety_mode():
            self._validate_coords_consistency()

    @classmethod
    def from_tensor(
        cls,
        data: Any,
        *,
        axes: Iterable[str],
        metadata: SignalMetadata | None = None,
        sample_rate: float | None = None,
    ) -> "RadioTensor":
        """Wrap tensor-like data with explicit named axes and signal metadata.

        Args:
            data: PyTorch tensor or input accepted by ``torch.as_tensor``.
                Existing tensors retain their device, storage, and autograd
                history. Other inputs follow PyTorch's conversion rules.
            axes: Unique axis names in the same order as the tensor dimensions.
            metadata: Optional signal metadata. Mutually exclusive with
                ``sample_rate``; physical values are not inferred from data.
            sample_rate: Acquisition sample rate in Hz, stored in newly created
                metadata. Omit when the acquisition rate is unknown.

        Returns:
            RadioTensor: A wrapper around the tensor and named-axis schema.
                Construction preserves noncontiguous storage; ``as_tensor()``
                may subsequently make a contiguous copy.

        Raises:
            ValueError: If both ``metadata`` and ``sample_rate`` are supplied,
                or axis names are duplicated.
            DimensionError: If the number of axes does not match tensor rank.
            MetadataError: If sampling metadata references an absent axis, or
                coordinate validation fails when safety mode is enabled.

        Examples:
            >>> import torch
            >>> from octosense.io import RadioTensor
            >>> signal = RadioTensor.from_tensor(
            ...     torch.zeros(8, 3), axes=("time", "rx"), sample_rate=100.0)
            >>> signal.as_tensor().shape
            torch.Size([8, 3])
        """
        if metadata is not None and sample_rate is not None:
            raise ValueError("Provide metadata or sample_rate, not both")
        if metadata is None:
            metadata = SignalMetadata(sample_rate=sample_rate)
        if isinstance(axes, (str, bytes)):
            raise TypeError("axes must be an iterable of names, not a string")
        tensor = data if isinstance(data, torch.Tensor) else torch.as_tensor(data)
        return cls(tensor, AxisSchema(axes=tuple(axes)), metadata)

    def _validate_coords_consistency(self) -> None:
        """Validate coordinates and active sampling against the parent schema."""
        for axis, state in self._metadata.sampling.items():
            if not isinstance(state, SamplingState):
                raise MetadataError(f"Invalid sampling state on '{axis}'")
            state.__post_init__()
            if axis not in self._axis_schema.axes:
                raise MetadataError(f"Sampling state references absent axis '{axis}'")
        for name, coord in self._metadata.coords.items():
            if coord.axis_name != name:
                raise MetadataError(f"Coordinate key '{name}' must match CoordinateAxis.axis_name")
            dims = coord.validated_dims()
            if len(set(dims)) != len(dims):
                raise MetadataError(f"Coordinate '{name}' dims must be unique")
            unknown = set(dims) - set(self._axis_schema.axes)
            if unknown:
                raise MetadataError(
                    f"Coordinate '{name}' dims absent from schema: {sorted(unknown)}"
                )
            if coord.values is not None:
                values = np.asarray(coord.values)
                expected = tuple(self._data.shape[self._axis_schema.index(dim)] for dim in dims)
                if values.ndim != len(dims) or values.shape != expected:
                    raise MetadataError(
                        f"Coordinate '{name}' shape {values.shape} "
                        f"doesn't match dims {dims}: {expected}"
                    )

    def as_tensor(self) -> torch.Tensor:
        """Unwrap to plain PyTorch tensor, making a contiguous copy if needed.

        When the underlying tensor is contiguous this is a zero-copy view.
        When the tensor is non-contiguous a contiguous copy is returned silently
        so that validation code (e.g. _validate_input in SafetyMode) does not
        crash with RuntimeError.

        Returns:
            torch.Tensor that is guaranteed to be contiguous

        Examples:
            >>> import torch
            >>> from octosense.io import RadioTensor
            >>> data = torch.zeros(8, 3)
            >>> signal = RadioTensor.from_tensor(data, axes=("time", "rx"))
            >>> tensor = signal.as_tensor()
            >>> tensor.data_ptr() == data.data_ptr()
            True

        Note:
            For explicit device transfer or dtype casting use to_tensor() instead.
            The returned plain tensor does not carry AxisSchema. Perform named
            layout operations with permute_axes(), ToImage, or AutoAlign before
            unwrapping; subsequent plain tensor operations have no axis-semantic
            validation.
        """
        if not self._data.is_contiguous():
            return self._data.contiguous()
        return self._data

    def validate(self) -> bool:
        """Validate tensor/schema/metadata consistency at semantic boundaries."""
        self._axis_schema.validate()
        if self._data.ndim != len(self._axis_schema):
            raise DimensionError(
                f"Tensor dimensions ({self._data.ndim}) don't match "
                f"schema length ({len(self._axis_schema)}). "
                f"Tensor shape: {self._data.shape}, Schema axes: {self._axis_schema.axes}"
            )
        self._validate_coords_consistency()
        return True

    def describe_tree(self) -> DescribeNode:
        """Structured description of schema and metadata."""
        children: list[DescribeNode] = [
            self._axis_schema.describe_tree(),
            self._metadata.describe_tree(include_coords=False),
            DescribeNode(
                kind="coords",
                name="coords",
                children=tuple(
                    coord.describe_tree()
                    for _, coord in sorted(self._metadata.coords.items(), key=lambda item: item[0])
                ),
            ),
        ]
        return DescribeNode(
            kind="radiotensor",
            name="RadioTensor",
            fields={
                "shape": tuple(int(dim) for dim in self._data.shape),
                "dtype": str(self._data.dtype),
                "device": str(self._data.device),
                "modality": self._metadata.modality or None,
            },
            children=tuple(children),
        )

    def with_metadata(
        self,
        metadata: SignalMetadata,
    ) -> "RadioTensor":
        """Return a metadata-updated view that keeps reader-owned tensor storage."""

        return RadioTensor(
            self._data,
            self._axis_schema,
            metadata,
        )

    def to(
        self,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> "RadioTensor":
        """Transfer to target device and/or cast dtype while preserving metadata."""
        new_data = self._data
        if device is not None or dtype is not None:
            new_data = new_data.to(device=device, dtype=dtype)
        return RadioTensor(
            new_data,
            self._axis_schema,
            self._metadata.copy(),
        )

    def __getitem__(self, key: Any) -> Any:
        """Slicing with automatic metadata update or semantic axis lookup.

        Args:
            key: Slice key (int, slice, tuple of slices) or axis name

        Returns:
            New RadioTensor with updated metadata, or a ``CoordinateAxis`` when
            ``key`` is a semantic axis name.

        Examples:
            >>> rt = RadioTensor(data, schema, metadata)
            >>> rt_slice = rt[:5, :, 0]  # First 5 time steps, first RX antenna
            >>> time_axis = rt["time"]
            >>> time_axis.unit
            's'
        """
        if isinstance(key, str):
            coord = self._metadata.get_coord(key)
            if coord is not None:
                return coord
            if not self._axis_schema.has_axis(key):
                suggestion = self._axis_schema.suggest_axis_name(key)
                available = ", ".join(self._axis_schema.axes)
                if suggestion is not None:
                    raise KeyError(
                        f"Axis '{key}' not found. Available axes: {available}. "
                        f"Did you mean '{suggestion}'?"
                    )
                raise KeyError(f"Axis '{key}' not found. Available axes: {available}.")

            key = self._axis_schema.resolve_axis_name(key)
            coord = self._metadata.get_coord(key)
            if coord is not None:
                return coord

            axis_idx = self._axis_schema.index(key)
            axis_size = int(self._data.shape[axis_idx])
            return CoordinateAxis(
                axis_name=key,
                values=np.arange(axis_size, dtype=np.int64),
                unit="index",
            )

        # Normalize key to full tuple
        if not isinstance(key, tuple):
            key = (key,)

        if sum(item is Ellipsis for item in key) > 1:
            raise IndexError("Only one ellipsis is supported")
        if any(item is Ellipsis for item in key):
            ellipsis_index = next(i for i, item in enumerate(key) if item is Ellipsis)
            num_missing = self._data.ndim - (len(key) - 1)
            key = (
                key[:ellipsis_index]
                + (slice(None),) * max(0, num_missing)
                + key[ellipsis_index + 1 :]
            )

        if any(k is None for k in key):
            raise ValueError("None/newaxis indexing is not supported for RadioTensor")

        if len(key) < self._data.ndim:
            key = key + (slice(None),) * (self._data.ndim - len(key))
        if len(key) > self._data.ndim:
            raise IndexError(f"Too many indices for RadioTensor: {len(key)} > {self._data.ndim}")

        if any(
            isinstance(item, (bool, np.bool_)) or not isinstance(item, (Integral, slice))
            for item in key
        ):
            raise TypeError("Only integer and slice indexing is supported for RadioTensor")
        key = tuple(int(item) if isinstance(item, Integral) else item for item in key)
        new_data = self._data[key]
        new_metadata = self._metadata.copy()
        for axis in self._axis_schema.axes:
            state = capture_sampling(self, axis)
            if state is not None:
                new_metadata.sampling[axis] = state

        # Build new schema (drop axes for integer indexing)
        new_axes: list[str] = []
        for axis_name, slice_key in zip(self._axis_schema.axes, key, strict=False):
            if isinstance(slice_key, int):
                continue
            if isinstance(slice_key, slice):
                new_axes.append(axis_name)
            else:
                raise TypeError(f"Unsupported index type for axis '{axis_name}': {type(slice_key)}")

        new_axis_metadata = {
            k: v for k, v in self._axis_schema.axis_metadata.items() if k in new_axes
        }
        new_schema = AxisSchema(axes=tuple(new_axes), axis_metadata=new_axis_metadata)

        new_metadata.slice_coords(
            dict(zip(self._axis_schema.axes, key, strict=True)),
            axis_sizes=dict(zip(self._axis_schema.axes, self.shape, strict=True)),
        )

        return RadioTensor(
            new_data,
            new_schema,
            new_metadata,
        )

    @staticmethod
    def concat(tensors: list["RadioTensor"], axis: str) -> "RadioTensor":
        """Concatenate RadioTensors along specified axis with compatibility validation.

        This implements constitution principle 3: metadata propagation invariants
        with compatibility validation (units, monotonicity, mapping consistency).
        Explicit axis units, semantic IDs and roles must agree in every execution
        mode. Only axis annotations shared by every input are retained.

        Args:
            tensors: List of RadioTensors to concatenate
            axis: Axis name to concatenate along

        Returns:
            Concatenated RadioTensor

        Raises:
            DimensionError: If schemas don't match
            MetadataError: If metadata is incompatible

        Examples:
            >>> import torch
            >>> from octosense.io import RadioTensor
            >>> first = RadioTensor.from_tensor(torch.zeros(4, 3), axes=("time", "rx"))
            >>> second = RadioTensor.from_tensor(torch.ones(6, 3), axes=("time", "rx"))
            >>> joined = RadioTensor.concat([first, second], axis="time")
            >>> tuple(joined.shape)
            (10, 3)
        """
        if not tensors:
            raise ValueError("Cannot concatenate empty list of tensors")

        first = tensors[0]

        # Validate all have same schema
        for i, rt in enumerate(tensors[1:], 1):
            if rt.axis_schema.axes != first.axis_schema.axes:
                raise DimensionError(
                    f"Cannot concatenate: tensor {i} has different axes.\n"
                    f"Expected: {list(first.axis_schema.axes)}\n"
                    f"Got: {list(rt.axis_schema.axes)}\n"
                    f"Fix: Ensure all tensors have the same axis schema."
                )

        # Validate axis exists
        if not first.axis_schema.has_axis(axis):
            suggestion = first.axis_schema.suggest_axis_name(axis)
            raise DimensionError(
                f"Concatenation axis '{axis}' not in schema.",
                available_axes=first.axis_schema.axes,
                suggestion=suggestion,
            )
        axis = first.axis_schema.resolve_axis_name(axis)

        merged_axis_metadata: dict[str, AxisMetadata] = {}
        for axis_name in first.axis_schema.axes:
            if not any(axis_name in rt.axis_schema.axis_metadata for rt in tensors):
                continue
            unspecified = AxisMetadata(axis_name)
            axis_annotations = [
                rt.axis_schema.axis_metadata.get(axis_name, unspecified) for rt in tensors
            ]
            shared_fields = asdict(unspecified)
            for field_name in shared_fields:
                field_values = [getattr(peer, field_name) for peer in axis_annotations]
                if field_name in ("unit", "semantic_id", "axis_role"):
                    declared = {value for value in field_values if value is not None}
                    if len(declared) > 1:
                        raise MetadataError(
                            f"Cannot concatenate: incompatible {field_name} for axis "
                            f"'{axis_name}': {sorted(declared)!r}"
                        )
                if all(value == field_values[0] for value in field_values):
                    shared_fields[field_name] = field_values[0]
            merged_axis_metadata[axis_name] = AxisMetadata(**shared_fields)
        merged_schema = AxisSchema(first.axis_schema.axes, merged_axis_metadata)

        # Validate metadata compatibility (SafetyMode)
        if is_safety_mode() and is_tracking_meta():
            # Layer A: Physical constants must match
            for rt in tensors[1:]:
                if (
                    rt.metadata.center_freq is not None
                    and first.metadata.center_freq is not None
                    and abs(rt.metadata.center_freq - first.metadata.center_freq) > 1e6
                ):  # 1 MHz tolerance
                    raise MetadataError(
                        f"Cannot concatenate: incompatible center_freq.\n"
                        f"Expected: {first.metadata.center_freq / 1e9:.3f} GHz\n"
                        f"Got: {rt.metadata.center_freq / 1e9:.3f} GHz\n"
                        f"Fix: Ensure all signals are from same frequency band."
                    )

                if (
                    rt.metadata.bandwidth is not None
                    and first.metadata.bandwidth is not None
                    and abs(rt.metadata.bandwidth - first.metadata.bandwidth) > 1e6
                ):  # 1 MHz tolerance
                    raise MetadataError(
                        f"Cannot concatenate: incompatible bandwidth.\n"
                        f"Expected: {first.metadata.bandwidth / 1e6:.1f} MHz\n"
                        f"Got: {rt.metadata.bandwidth / 1e6:.1f} MHz\n"
                        f"Fix: Ensure all signals have same bandwidth."
                    )

            # Layer B: Coordinate units must match
            for axis_name in first.axis_schema.axes:
                ref_coord = next(
                    (
                        coord
                        for rt_item in tensors
                        if (coord := rt_item.metadata.get_coord(axis_name)) is not None
                    ),
                    None,
                )
                if ref_coord is not None:
                    for rt in tensors:
                        rt_coord = rt.metadata.get_coord(axis_name)
                        if rt_coord is not None and rt_coord.unit != ref_coord.unit:
                            raise MetadataError(
                                f"Cannot concatenate: incompatible units for axis '{axis_name}'.\n"
                                f"Expected unit: {ref_coord.unit}\n"
                                f"Got unit: {rt_coord.unit}\n"
                                f"Fix: Convert coordinates to same unit before concatenation."
                            )

        # Concatenate tensors
        axis_idx = first.axis_schema.index(axis)
        concat_data = torch.cat([rt._data for rt in tensors], dim=axis_idx)

        # Merge metadata
        merged_metadata = first.metadata.copy()

        names = set(first.metadata.coords)
        for rt in tensors:
            rt._validate_coords_consistency()
            if set(rt.metadata.coords) != names:
                raise MetadataError(
                    "Cannot concatenate: coordinate sets differ (missing coordinates)"
                )
        for name, coord in first.metadata.coords.items():
            peers = [rt.metadata.coords[name] for rt in tensors]
            if any(peer.dims != coord.dims or peer.unit != coord.unit for peer in peers):
                raise MetadataError(
                    f"Cannot concatenate: incompatible dims/units for coordinate '{name}'"
                )
            if any((peer.values is None) != (coord.values is None) for peer in peers):
                raise MetadataError(f"Cannot concatenate: missing values for coordinate '{name}'")
            if coord.values is None:
                continue
            # The presence check above proves every peer has values in this branch.
            peer_values = [cast(np.ndarray, peer.values) for peer in peers]
            dims = coord.validated_dims()
            if any(values.dtype != coord.values.dtype for values in peer_values):
                raise MetadataError(
                    f"Cannot concatenate: incompatible dtype for coordinate '{name}'"
                )
            if axis in dims:
                values = np.concatenate(peer_values, axis=dims.index(axis))
                merged_metadata.set_coord(name, values, coord.unit, dims=dims)
            elif any(
                not np.array_equal(coord.values, values, equal_nan=coord.values.dtype.kind in "fc")
                for values in peer_values
            ):
                raise MetadataError(f"Cannot concatenate: independent coordinate '{name}' differs")

        for sampling_axis in first.axis_schema.axes:
            captured = [capture_sampling(rt, sampling_axis) for rt in tensors]
            states = [state for state in captured if state is not None]
            if not states:
                continue
            state = states[0]
            if len(states) != len(tensors):
                raise MetadataError("Cannot concatenate: missing sampling provenance")
            if any(
                rt.metadata.timestamp_start != first.metadata.timestamp_start for rt in tensors[1:]
            ):
                raise MetadataError("Cannot concatenate: acquisition timestamp references differ")
            if any(
                peer.domain != state.domain
                or peer.rate_hz != state.rate_hz
                or peer.acquisition_rate_hz != state.acquisition_rate_hz
                for peer in states[1:]
            ):
                raise MetadataError("Cannot concatenate: incompatible sampling rates or domains")
            continuous = state.rate_hz is not None and state.origin_s is not None
            if sampling_axis == axis:
                continuous = continuous and state.domain == "time"
                for i, peer in enumerate(states[1:], 1):
                    previous = states[i - 1]
                    continuous = (
                        continuous
                        and state.rate_hz is not None
                        and previous.origin_s is not None
                        and (
                            peer.origin_s is not None
                            and bool(
                                np.isclose(
                                    peer.origin_s,
                                    previous.origin_s
                                    + tensors[i - 1].shape[axis_idx] / state.rate_hz,
                                    rtol=0,
                                    atol=1e-8,
                                )
                            )
                        )
                    )
            else:
                continuous = continuous and all(peer.origin_s == state.origin_s for peer in states)
            merged_metadata.sampling[sampling_axis] = derive_sampling(
                state,
                "concat",
                rate_hz=state.rate_hz if continuous else None,
                origin_s=state.origin_s,
                parameters={
                    "axis": axis,
                    "parts": len(tensors),
                    "continuous": bool(continuous),
                    "parents": [
                        {
                            "length": rt.shape[rt.get_axis_index(sampling_axis)],
                            "timestamp_start": rt.metadata.timestamp_start,
                            "sampling": asdict(peer),
                        }
                        for rt, peer in zip(tensors, states, strict=True)
                    ],
                },
                reason=(
                    ""
                    if continuous
                    else "Concatenation does not establish a continuous sampling grid"
                ),
            )

        return RadioTensor(
            concat_data,
            merged_schema,
            merged_metadata,
        )

    def permute_axes(self, *axes: str) -> "RadioTensor":
        """Permute dimensions by axis names.

        Args:
            *axes: Target axis order, containing every current axis exactly once
                (e.g., 'batch', 'subc', 'time', 'rx').

        Returns:
            New RadioTensor with permuted dimensions

        Raises:
            DimensionError: If axes are duplicated, missing, or unknown, with
                the available schema axes included in the error message.

        Examples:
            >>> import torch
            >>> from octosense.io import RadioTensor
            >>> signal = RadioTensor.from_tensor(torch.zeros(8, 30, 3), axes=("time", "subc", "rx"))
            >>> reordered = signal.permute_axes("subc", "time", "rx")
            >>> reordered.axis_schema.axes, tuple(reordered.shape)
            (('subc', 'time', 'rx'), (30, 8, 3))
        """
        # Validate axes
        if len(axes) != len(self._axis_schema.axes) or set(axes) != set(self._axis_schema.axes):
            duplicates = sorted({axis for axis in axes if axes.count(axis) > 1})
            missing = set(self._axis_schema.axes) - set(axes)
            extra = set(axes) - set(self._axis_schema.axes)
            msg = f"Permute axes {axes} don't match schema."
            if duplicates:
                msg += f"\n  Duplicate axes: {duplicates}"
            if len(axes) != len(self._axis_schema.axes):
                msg += f"\n  Expected {len(self._axis_schema.axes)} axes, got {len(axes)}."
            if missing:
                msg += f"\n  Missing axes: {list(missing)}"
            if extra:
                msg += f"\n  Extra axes: {list(extra)}"
            raise DimensionError(msg, available_axes=self._axis_schema.axes)

        # Compute permutation indices
        perm_indices = [self._axis_schema.index(ax) for ax in axes]

        # Permute data
        new_data = self._data.permute(perm_indices)
        new_schema = AxisSchema(axes=axes, axis_metadata=self._axis_schema.axis_metadata)

        return RadioTensor(
            new_data,
            new_schema,
            self._metadata.copy(),
        )

    def get_axis_index(self, name: str) -> int:
        """Get dimension index for named axis.

        Args:
            name: Axis name

        Returns:
            Zero-based dimension index

        Raises:
            DimensionError: If axis not found
        """
        if not self._axis_schema.has_axis(name):
            suggestion = self._axis_schema.suggest_axis_name(name)
            raise DimensionError(
                f"Axis '{name}' not found in schema.",
                available_axes=self._axis_schema.axes,
                suggestion=suggestion,
            )
        return self._axis_schema.index(name)

    def sel(self, **kwargs: int | slice) -> "RadioTensor":
        """Select data by axis names (semantic slicing).

        This method provides intuitive slicing using axis names instead of
        positional indices, following constitution principle 2 (semantic axis contract).

        Args:
            **kwargs: Axis name to index/slice mappings
                     e.g., time=slice(0, 100), subc=0, tx=0

        Returns:
            New RadioTensor with selected data

        Raises:
            DimensionError: If axis name not found in schema

        Examples:
            >>> import torch
            >>> from octosense.io import RadioTensor
            >>> signal = RadioTensor.from_tensor(torch.zeros(8, 30, 3), axes=("time", "subc", "rx"))
            >>> selected = signal.sel(time=slice(0, 4), subc=0)
            >>> selected.axis_schema.axes, tuple(selected.shape)
            (('time', 'rx'), (4, 3))

        Note:
            - Supports both int indices and slice objects
            - Automatically updates metadata (coordinates, timestamps)
            - Unspecified axes are kept intact (equivalent to ':')
        """
        # Validate all axis names exist
        for axis_name in kwargs.keys():
            if not self._axis_schema.has_axis(axis_name):
                suggestion = self._axis_schema.suggest_axis_name(axis_name)
                raise DimensionError(
                    f"Axis '{axis_name}' not found in schema.",
                    available_axes=self._axis_schema.axes,
                    suggestion=suggestion,
                )

        resolved = {}
        for axis_name, value in kwargs.items():
            axis_name = self._axis_schema.resolve_axis_name(axis_name)
            if axis_name in resolved:
                raise ValueError(f"Duplicate references to axis '{axis_name}'")
            resolved[axis_name] = value
            if isinstance(value, Integral) and not isinstance(value, (bool, np.bool_)):
                size = self._data.shape[self._axis_schema.index(axis_name)]
                if value < -size or value >= size:
                    raise DimensionError(
                        f"Index {value} out of bounds for axis '{axis_name}' with size {size}.",
                        available_axes=self._axis_schema.axes,
                    )
        return cast(
            "RadioTensor",
            self[tuple(resolved.get(axis, slice(None)) for axis in self._axis_schema.axes)],
        )

    # Pickle support
    def __getstate__(self) -> dict[str, Any]:
        """Get state for pickling."""
        return {
            "_data": self._data,
            "_axis_schema": self._axis_schema,
            "_metadata": self._metadata,
        }

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Set state from unpickling."""
        self._data = state["_data"]
        self._axis_schema = state["_axis_schema"]
        self._metadata = state["_metadata"]
        if is_safety_mode():
            self.validate()

    # Property delegations
    @property
    def shape(self) -> torch.Size:
        """Tensor shape."""
        return self._data.shape

    @property
    def dtype(self) -> torch.dtype:
        """Tensor dtype."""
        return self._data.dtype

    @property
    def device(self) -> torch.device:
        """Tensor device."""
        return self._data.device

    @property
    def axis_schema(self) -> AxisSchema:
        """Access axis schema."""
        return self._axis_schema

    @property
    def metadata(self) -> SignalMetadata:
        """Access metadata."""
        return self._metadata

    def __repr__(self) -> str:
        """String representation."""
        return (
            f"RadioTensor(shape={tuple(self.shape)}, dtype={self.dtype}, "
            f"axes={self._axis_schema.axes}, device={self.device})"
        )


def resolved_sample_rate(sample: RadioTensor, axis_name: str = "time") -> float:
    """Return the current time-grid rate; preserve the original acquisition field."""
    return cast(float, resolve_sampling(sample, axis_name).rate_hz)


def resize_axis(
    sample: RadioTensor,
    *,
    axis_name: str,
    target_length: int,
    crop: Literal["left", "center"] = "left",
) -> RadioTensor:
    """Crop or zero-pad one named axis while updating coordinate metadata.

    Args:
        sample (RadioTensor): Signal to resize.
        axis_name (str): Stored axis name. An absent axis returns ``sample``
            unchanged, without validating the other arguments.
        target_length (int): Positive number of elements along the resized axis.
        crop (str): ``"left"`` keeps the initial elements; ``"center"`` keeps a
            centered slice. Padding always appends zeros. Default: ``"left"``.

    Returns:
        RadioTensor: Resized signal with copied metadata, or the original object
        if the axis is absent or already has the requested length. Other axis
        lengths, device, and tensor dtype are preserved.

    Raises:
        ValueError: If a present axis receives an invalid length or crop mode,
            or time padding cannot establish a valid sampling grid in seconds.

    Note:
        Cropping slices dependent coordinates. Padding drops coordinates that
        cannot be extrapolated, and reconstructs only the established 1-D
        ``time`` coordinate. Acquisition ``sample_rate`` is not overwritten;
        derived sampling state records the resize operation.
    """
    if axis_name not in sample.axis_schema.axes:
        return sample
    if int(target_length) <= 0:
        raise ValueError(f"target_length must be positive, got {target_length}")
    if crop not in {"left", "center"}:
        raise ValueError(f"Unsupported crop mode: {crop}")

    axis_idx = sample.get_axis_index(axis_name)
    tensor = sample.as_tensor()
    current_length = int(tensor.shape[axis_idx])
    target_length = int(target_length)
    if current_length == target_length:
        return sample

    metadata = sample.metadata.copy()
    sampling = capture_sampling(sample, axis_name)
    if sampling is not None:
        metadata.sampling[axis_name] = sampling
    coord = metadata.get_coord(axis_name)
    if current_length > target_length:
        start_idx = (current_length - target_length) // 2 if crop == "center" else 0
        indices = [slice(None)] * tensor.ndim
        indices[axis_idx] = slice(start_idx, start_idx + target_length)
        resized = tensor[tuple(indices)].contiguous()
        metadata.slice_coords(
            {axis_name: slice(start_idx, start_idx + target_length)},
            axis_sizes={axis_name: current_length},
        )
        return RadioTensor(resized, sample.axis_schema, metadata)

    pad_length = target_length - current_length
    pad_shape = list(tensor.shape)
    pad_shape[axis_idx] = pad_length
    padding = torch.zeros(pad_shape, dtype=tensor.dtype, device=tensor.device)
    resized = torch.cat([tensor, padding], dim=axis_idx).contiguous()

    metadata.drop_coords_for_axes(
        [axis_name], "resize padding has no coordinate extrapolation rule"
    )
    # Only the established one-dimensional time coordinate has a defined extrapolation.
    if axis_name == "time" and (coord is None or coord.dims == ("time",)):
        if coord is not None and coord.values is not None and coord.unit != "s":
            raise ValueError(
                "Cannot pad time coordinates using sample_rate in Hz: "
                f"coordinate unit must be 's', got {coord.unit!r}"
            )
        sampling = resolve_sampling(sample, axis_name)
        sample_rate = sampling.require_rate_hz()
        if coord is not None and coord.values is not None and len(coord.values):
            original = np.asarray(coord.values, dtype=np.float64)
            extra = float(original[-1]) + np.arange(1, pad_length + 1) / sample_rate
            new_axis = np.concatenate([original, extra])
        else:
            new_axis = (sampling.origin_s or 0.0) + (
                np.arange(target_length, dtype=np.float64) / sample_rate
            )
        metadata.set_coord(axis_name, new_axis, unit="s")
    if sampling is not None:
        temporal = sampling.domain == "time"
        metadata.sampling[axis_name] = derive_sampling(
            sampling,
            "pad",
            rate_hz=sampling.rate_hz if temporal else None,
            origin_s=sampling.origin_s,
            parameters={"source_length": current_length, "target_length": target_length},
            reason=(
                sampling.reason if temporal else "Padding Fourier bins changes the sampling grid"
            ),
        )

    return RadioTensor(resized, sample.axis_schema, metadata)


def _build_semantic_axis_schema(
    modality: str,
    axis_semantic_ids: tuple[str, ...],
) -> AxisSchema:
    semantic_bundle = load_semantic_bundle(modality)
    return build_axis_schema(
        axis_semantic_ids,
        semantic_registry=semantic_bundle["semantic_registry"],
    )


@lru_cache(maxsize=1)
def _build_wifi_csi_axis_schema() -> AxisSchema:
    return _build_semantic_axis_schema(
        "wifi",
        (
            "octo.common.axis.time",
            "octo.wifi.axis.subc",
            "octo.common.axis.tx",
            "octo.common.axis.rx",
        ),
    )


@lru_cache(maxsize=1)
def _build_radar_axis_schema() -> AxisSchema:
    return _build_semantic_axis_schema(
        "mmwave",
        (
            "octo.common.axis.frame",
            "octo.common.axis.chirp",
            "octo.common.axis.adc",
            "octo.common.axis.ant",
        ),
    )


@lru_cache(maxsize=1)
def _build_ble_rssi_axis_schema() -> AxisSchema:
    return _build_semantic_axis_schema(
        "ble",
        (
            "octo.common.axis.time",
            "octo.ble.axis.channel",
        ),
    )


@lru_cache(maxsize=1)
def _build_uwb_cir_axis_schema() -> AxisSchema:
    return _build_semantic_axis_schema(
        "uwb",
        (
            "octo.common.axis.time",
            "octo.common.axis.tap",
            "octo.common.axis.ant",
        ),
    )


@lru_cache(maxsize=1)
def _build_acoustic_waveform_axis_schema() -> AxisSchema:
    return _build_semantic_axis_schema(
        "acoustic",
        (
            "octo.common.axis.time",
            "octo.common.axis.sample",
            "octo.common.axis.mic",
        ),
    )


_CANONICAL_AXIS_SCHEMA_BUILDERS = {
    "wifi": _build_wifi_csi_axis_schema,
    "mmwave": _build_radar_axis_schema,
    "ble": _build_ble_rssi_axis_schema,
    "uwb": _build_uwb_cir_axis_schema,
    "acoustic": _build_acoustic_waveform_axis_schema,
}


def build_axis_schema_for_modality(
    modality: Literal["wifi", "mmwave", "ble", "uwb", "acoustic"],
) -> AxisSchema:
    """Resolve the canonical sample schema builder for one IO modality."""

    return _CANONICAL_AXIS_SCHEMA_BUILDERS[modality]()


__all__ = [
    "AxisMetadata",
    "AxisSchema",
    "CoordinateAxis",
    "PerformanceMode",
    "RadioTensor",
    "SafetyMode",
    "SignalMetadata",
    "TrackMeta",
    "build_axis_schema_for_modality",
    "get_mode",
    "is_performance_mode",
    "is_safety_mode",
    "is_tracking_meta",
    "resize_axis",
    "resolved_sample_rate",
]
