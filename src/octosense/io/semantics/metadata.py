"""Canonical IO-owned semantic metadata objects."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, replace
from numbers import Integral
from typing import Any

import numpy as np

from octosense.core.contracts.transform import TransformRecord
from octosense.core.describe import Describable, DescribeNode
from octosense.core.errors import MetadataError

__all__ = [
    "CoordinateAxis",
    "SignalMetadata",
    "SamplingStep",
    "SamplingState",
]


def _validate_sampling_rate(rate: Any) -> None:
    if rate is not None and (not np.isfinite(rate) or rate <= 0):
        raise ValueError("Sampling rate must be finite and positive")


@dataclass(frozen=True)
class SamplingStep:
    """Structural derivation retained even when optional transform logging is off."""

    operation: str
    input_rate_hz: float | None
    output_rate_hz: float | None
    parameters: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.operation, str) or not self.operation:
            raise ValueError("Sampling operation must be nonempty")
        if not isinstance(self.parameters, dict):
            raise TypeError("Sampling provenance parameters must be a mapping")
        _validate_sampling_rate(self.input_rate_hz)
        _validate_sampling_rate(self.output_rate_hz)


@dataclass(frozen=True)
class SamplingState:
    """An axis's current grid, separate from acquisition metadata.

    ``rate_hz=None`` is an explicit unknown state, never permission to fall back
    to the acquisition rate. Fourier states carry their source time-grid rate.
    ``origin_s`` is a coordinate offset relative to ``timestamp_start``; the
    absolute acquisition epoch stays separate from fine-grained time coordinates.
    """

    rate_hz: float | None
    origin_s: float | None
    domain: str = "time"
    provenance: tuple[SamplingStep, ...] = ()
    reason: str = ""
    acquisition_rate_hz: float | None = None

    def require_rate_hz(self) -> float:
        """Return the established rate or report its recorded reason for being unknown."""
        if self.rate_hz is None:
            raise MetadataError(f"Unknown sampling rate: {self.reason}")
        return self.rate_hz

    def __post_init__(self) -> None:
        if not isinstance(self.provenance, tuple) or any(
            not isinstance(step, SamplingStep) for step in self.provenance
        ):
            raise TypeError("Sampling provenance must be a tuple of SamplingStep records")
        _validate_sampling_payload(
            {
                **vars(self),
                "provenance": tuple(vars(step) for step in self.provenance),
            }
        )


def _validate_sampling_payload(payload: Any) -> None:
    """Validate materialized SamplingState payloads."""
    if not isinstance(payload, dict) or set(payload) != {f.name for f in fields(SamplingState)}:
        raise ValueError("Sampling state has incompatible fields")
    if payload["domain"] not in {"time", "fourier"}:
        raise ValueError(f"Invalid sampling domain: {payload['domain']!r}")
    if not isinstance(payload["reason"], str):
        raise TypeError("Sampling reason must be a string")
    rate, origin = payload["rate_hz"], payload["origin_s"]
    _validate_sampling_rate(rate)
    _validate_sampling_rate(payload["acquisition_rate_hz"])
    if rate is None and not payload["reason"]:
        raise ValueError("Unknown sampling requires an explicit reason")
    if origin is not None and not np.isfinite(origin):
        raise ValueError("Sampling origin must be finite")
    steps = payload["provenance"]
    if not isinstance(steps, tuple | list) or any(
        not isinstance(step, dict) or set(step) != {f.name for f in fields(SamplingStep)}
        for step in steps
    ):
        raise ValueError("Sampling provenance has incompatible fields")
    has_previous = False
    previous: float | None = None
    for step in steps:
        if not isinstance(step["operation"], str) or not step["operation"]:
            raise ValueError("Sampling operation must be nonempty")
        if not isinstance(step["parameters"], dict):
            raise TypeError("Sampling provenance parameters must be a mapping")
        incoming, outgoing = step["input_rate_hz"], step["output_rate_hz"]
        _validate_sampling_rate(incoming)
        _validate_sampling_rate(outgoing)
        if has_previous and previous != incoming:
            raise ValueError("Sampling provenance rate chain is discontinuous")
        has_previous = True
        previous = outgoing
    if steps and previous != rate:
        raise ValueError("Sampling provenance output rate disagrees with the current state")


def _validate_retired_sampling_payload(payload: Any) -> None:
    _validate_sampling_payload(payload)
    steps, rate = payload["provenance"], payload["rate_hz"]
    if rate is not None or not steps or steps[-1]["operation"] != "invalidate":
        raise ValueError("retired_sampling requires an explicit invalidation record")


def _retired_sampling_state(payload: dict[str, Any]) -> SamplingState:
    """Validate the plain-dict history produced by dataclasses.asdict."""
    _validate_retired_sampling_payload(payload)
    steps = payload["provenance"]
    state = SamplingState(
        **{
            **payload,
            "provenance": tuple(SamplingStep(**step) for step in steps),
        }
    )
    return state


@dataclass
class CoordinateAxis(Describable):
    """Named coordinate with explicit dependencies on parent tensor dimensions."""

    axis_name: str
    values: np.ndarray | None = None
    unit: str | None = ""
    dims: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.dims is None:
            self.dims = (self.axis_name,)
        elif not isinstance(self.dims, tuple):
            raise TypeError(f"Coordinate '{self.axis_name}' dims must be a tuple")
        if self.values is not None:
            self.values = np.asarray(self.values)
        self.validated_dims()

    def validated_dims(self) -> tuple[str, ...]:
        """Reject malformed runtime state instead of inferring dependencies."""
        if not isinstance(self.dims, tuple):
            raise ValueError(
                f"Coordinate '{self.axis_name}' dims must be an explicit tuple; "
                "rebuild the coordinate explicitly"
            )
        if any(not isinstance(dim, str) or not dim for dim in self.dims):
            raise ValueError(f"Coordinate '{self.axis_name}' dims must contain nonempty names")
        if len(set(self.dims)) != len(self.dims):
            raise ValueError(f"Coordinate '{self.axis_name}' dims must be unique")
        if self.values is not None and np.ndim(self.values) != len(self.dims):
            raise ValueError(
                f"Coordinate '{self.axis_name}' values.ndim must match len(dims): "
                f"shape={np.shape(self.values)}, dims={self.dims}"
            )
        return self.dims

    def __setstate__(self, state: dict[str, Any]) -> None:
        """Restore declared coordinates; legacy states require explicit reconstruction."""
        if not isinstance(state.get("dims"), tuple):
            raise ValueError(
                "Stored coordinate dims must be an explicit tuple; "
                "rebuild the coordinate explicitly"
            )
        self.__dict__.update(state)
        self.__post_init__()

    def describe_tree(self) -> DescribeNode:
        """Describe coordinate availability, dimensions, shape, and unit after validation."""
        self.validated_dims()
        return DescribeNode(
            kind="coord_axis",
            name=self.axis_name,
            fields={
                "available": self.values is not None,
                "length": int(self.values.shape[0])
                if self.values is not None and self.values.ndim
                else None,
                "dims": self.dims,
                "shape": tuple(self.values.shape) if self.values is not None else None,
                "unit": self.unit or None,
            },
        )


@dataclass
class RuntimeBindingRecord:
    """Runtime-facing semantic identity for one emitted artifact field."""

    exported_name: str
    semantic_id: str
    status: str | list[str] | None = None
    kind: str | None = None
    representation_id: str | None = None
    provenance: dict[str, Any] = field(default_factory=dict)


def _extract_subcarrier_index_values(coord: CoordinateAxis | None) -> list[int] | None:
    """Return integer subcarrier indices when ``coord`` holds 1-D index values."""
    if coord is None or coord.values is None or coord.dims != ("subc",):
        return None
    unit = (coord.unit or "").strip().lower()
    if unit not in ("", "index"):
        return None
    values = np.asarray(coord.values)
    if values.ndim != 1:
        return None
    if values.dtype.kind in ("i", "u"):
        return [int(v) for v in values]
    if (
        values.dtype.kind == "f"
        and np.all(np.isfinite(values))
        and np.all(values == np.trunc(values))
    ):
        return [int(v) for v in values]
    return None


@dataclass
class SignalMetadata(Describable):
    """Semantic sample metadata owned by ``octosense.io``."""

    center_freq: float | None = None
    bandwidth: float | None = None
    sample_rate: float | None = None
    subcarrier_spacing: float | None = None
    chirp_period: float | None = None

    timestamp_start: float | None = None
    coords: dict[str, CoordinateAxis] = field(default_factory=dict)
    extra: dict[str, Any] = field(default_factory=dict)

    modality: str = ""
    reader_id: str = ""
    data_version: str = ""
    capture_device: str = ""
    transforms: list[TransformRecord] = field(default_factory=list)
    runtime_bindings: dict[str, RuntimeBindingRecord] = field(default_factory=dict, repr=False)
    signal_runtime: RuntimeBindingRecord | None = field(default=None, repr=False)
    sampling: dict[str, SamplingState] = field(default_factory=dict)

    @property
    def subcarrier_indices(self) -> list[int]:
        """Return integer subcarrier indices derived from ``coords['subc']``."""
        return _extract_subcarrier_index_values(self.coords.get("subc")) or []

    def __post_init__(self) -> None:
        for axis, state in self.sampling.items():
            if not isinstance(axis, str) or not axis or not isinstance(state, SamplingState):
                raise TypeError("metadata.sampling must map axis names to SamplingState")
        for key, value in self.coords.items():
            if not isinstance(value, CoordinateAxis):
                raise TypeError(
                    f"metadata.coords['{key}'] must be CoordinateAxis, got {type(value)}. "
                    f"Use metadata.set_coord('{key}', values, unit) or move scalar values to "
                    f"metadata.extra['{key}'] instead."
                )

    def copy(self) -> SignalMetadata:
        """Return a deep copy, including coordinates, sampling state, and provenance."""
        import copy

        return copy.deepcopy(self)

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        # Legacy metadata has no derivation evidence; do not invent a history.
        if "sampling" not in state:
            self.sampling = {}
        self.__post_init__()

    def sampling_payload(self) -> dict[str, Any]:
        """Serialize sampling states as dictionaries ordered by axis name."""
        return {axis: asdict(state) for axis, state in sorted(self.sampling.items())}

    def validate_sampling(self) -> None:
        """Validate materialized sampling evidence against its acquisition snapshot."""
        states = []
        for axis, state in self.sampling.items():
            if not isinstance(axis, str) or not axis or not isinstance(state, SamplingState):
                raise TypeError("metadata.sampling must map axis names to SamplingState")
            state.__post_init__()
            states.append(state)
        for record in self.retired_sampling_payload():
            states.append(_retired_sampling_state(record["sampling"]))
        if states:
            from octosense.io.semantics.sampling import validate_sample_rate

            acquisition = (
                validate_sample_rate(self.sample_rate) if self.sample_rate is not None else None
            )
            if any(state.acquisition_rate_hz != acquisition for state in states):
                raise ValueError("Sampling acquisition rate conflicts with its provenance snapshot")

    def retire_sampling_axes(self, axes: Iterable[str]) -> None:
        """Archive already invalidated axes when binding a new output schema."""
        self.retired_sampling_payload()
        for axis in sorted(axes):
            state = self.sampling[axis]
            self.extra.setdefault("retired_sampling", []).append(
                {"axis": axis, "sampling": asdict(state)}
            )
            del self.sampling[axis]

    def retired_sampling_payload(self) -> list[dict[str, Any]]:
        """Export structural history without mixing unrelated values into a reserved key."""
        from copy import deepcopy

        records = self.extra.get("retired_sampling", [])
        if not isinstance(records, list) or any(
            not isinstance(record, dict)
            or set(record) != {"axis", "sampling"}
            or not isinstance(record["axis"], str)
            or not record["axis"]
            or not isinstance(record["sampling"], dict)
            for record in records
        ):
            raise ValueError("extra['retired_sampling'] is reserved for sampling history")
        for record in records:
            _retired_sampling_state(record["sampling"])
        return deepcopy(records)

    def apply_canonical_scalar_payload(self, payload: Mapping[str, Any]) -> None:
        """Update populated canonical scalar fields from a mapping in place.

        Args:
            payload (Mapping): Canonical fields including frequencies and acquisition
                ``sample_rate`` in Hz, ``timestamp`` in seconds, and reader identity.
                Unknown keys and missing values are ignored.

        Note:
            Numeric fields are converted with ``float`` and identity fields with
            ``str``. Existing fields remain unchanged when no usable replacement is
            supplied. This does not derive an effective sampling rate.
        """
        if "modality" in payload and payload["modality"] not in (None, ""):
            self.modality = str(payload["modality"])
        if "center_freq" in payload and payload["center_freq"] is not None:
            self.center_freq = float(payload["center_freq"])
        if "bandwidth" in payload and payload["bandwidth"] is not None:
            self.bandwidth = float(payload["bandwidth"])
        if "sample_rate" in payload and payload["sample_rate"] is not None:
            self.sample_rate = float(payload["sample_rate"])
        if "subcarrier_spacing" in payload and payload["subcarrier_spacing"] is not None:
            self.subcarrier_spacing = float(payload["subcarrier_spacing"])
        if "chirp_period" in payload and payload["chirp_period"] is not None:
            self.chirp_period = float(payload["chirp_period"])
        if "timestamp" in payload and payload["timestamp"] is not None:
            self.timestamp_start = float(payload["timestamp"])
        if "reader_id" in payload and payload["reader_id"] not in (None, ""):
            self.reader_id = str(payload["reader_id"])
        if "capture_device" in payload and payload["capture_device"] not in (None, ""):
            self.capture_device = str(payload["capture_device"])

    def add_transform(
        self,
        name: str,
        params: dict[str, Any] | None = None,
        timestamp: float | None = None,
        *,
        consumed_axes: list[str] | None = None,
        produced_axes: list[str] | None = None,
        derivation: str = "",
    ) -> None:
        """Append a transform provenance record in place.

        Args:
            name (str): Transform identifier.
            params (dict, optional): Recorded parameter values.
            timestamp (float, optional): Unix time in seconds. ``None`` and ``0.0``
                use the current time.
            consumed_axes (list[str], optional): Axes consumed by the transformation.
            produced_axes (list[str], optional): Axes produced by the transformation.
            derivation (str): Explanation of the semantic derivation. Default: ``""``.
        """
        import time

        self.transforms.append(
            TransformRecord(
                name=name,
                params=params or {},
                consumed_axes=consumed_axes or [],
                produced_axes=produced_axes or [],
                derivation=derivation,
                timestamp=timestamp or time.time(),
            )
        )

    def register_runtime_binding(
        self,
        exported_name: str,
        semantic_id: str,
        *,
        status: str | list[str] | None = None,
        kind: str | None = None,
        representation_id: str | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        """Register or merge a semantic binding for one exported metadata field.

        Args:
            exported_name (str): Runtime metadata field name.
            semantic_id (str): Stable semantic identifier for the field.
            status (str or list[str], optional): Status tags merged with an existing
                record.
            kind (str, optional): Semantic kind; omitted values preserve the old kind.
            representation_id (str, optional): Associated representation identity.
            provenance (Mapping, optional): Evidence merged into existing provenance.

        Raises:
            ValueError: If the field is already bound to a different semantic ID.
        """
        record = self.runtime_bindings.get(exported_name)
        if record is not None and record.semantic_id != semantic_id:
            raise ValueError(
                f"runtime binding for {exported_name!r} already targets {record.semantic_id!r}, "
                f"cannot replace with {semantic_id!r}"
            )
        self.runtime_bindings[exported_name] = RuntimeBindingRecord(
            exported_name=exported_name,
            semantic_id=semantic_id,
            status=_merge_runtime_status(
                record.status if record is not None else None,
                status,
            ),
            kind=kind if kind is not None else (record.kind if record is not None else None),
            representation_id=(
                representation_id
                if representation_id is not None
                else (record.representation_id if record is not None else None)
            ),
            provenance=_merge_provenance(
                record.provenance if record is not None else {},
                provenance or {},
            ),
        )

    def set_signal_runtime_binding(
        self,
        semantic_id: str,
        *,
        exported_name: str | None = None,
        status: str | list[str] | None = None,
        representation_id: str | None = None,
        provenance: Mapping[str, Any] | None = None,
    ) -> None:
        """Register or merge the semantic identity of the signal tensor in place.

        Args:
            semantic_id (str): Signal tensor's semantic identity.
            exported_name (str, optional): Exported tensor name; defaults to the prior
                name or ``"signal"`` for a new binding.
            status (str or list[str], optional): Status tags to merge.
            representation_id (str, optional): Signal representation identifier.
            provenance (Mapping, optional): Additional binding provenance.

        Raises:
            ValueError: If an existing signal binding targets another semantic ID.
        """
        record = self.signal_runtime
        if record is not None and record.semantic_id != semantic_id:
            raise ValueError(
                f"signal runtime already targets {record.semantic_id!r}, "
                f"cannot replace with {semantic_id!r}"
            )
        self.signal_runtime = RuntimeBindingRecord(
            exported_name=(
                exported_name
                if exported_name is not None
                else (record.exported_name if record is not None else "signal")
            ),
            semantic_id=semantic_id,
            status=_merge_runtime_status(
                record.status if record is not None else None,
                status,
            ),
            kind="tensor",
            representation_id=(
                representation_id
                if representation_id is not None
                else (record.representation_id if record is not None else None)
            ),
            provenance=_merge_provenance(
                record.provenance if record is not None else {},
                provenance or {},
            ),
        )

    def apply_runtime_bridge(
        self,
        semantic_registry: Mapping[str, Any],
        *,
        binding_sources: Mapping[str, tuple[str, ...] | list[str]] | None = None,
        binding_statuses: Mapping[str, str | tuple[str, ...] | list[str]] | None = None,
        binding_provenance: Mapping[str, Mapping[str, Any]] | None = None,
        signal_semantic_id: str | None = None,
        signal_status: str | list[str] | None = None,
        signal_representation_id: str | None = None,
        signal_provenance: Mapping[str, Any] | None = None,
    ) -> None:
        """Attach semantic bindings to metadata values present at runtime.

        Args:
            semantic_registry (Mapping): Semantic entries with preferred export names.
            binding_sources (Mapping, optional): Export name to original source fields.
            binding_statuses (Mapping, optional): Export name to status tags.
            binding_provenance (Mapping, optional): Export name to provenance mappings.
            signal_semantic_id (str, optional): Tensor semantic ID to bind separately.
            signal_status (str or list[str], optional): Tensor binding status tags.
            signal_representation_id (str, optional): Tensor representation identifier.
            signal_provenance (Mapping, optional): Tensor binding provenance.

        Raises:
            ValueError: If merging would replace an existing semantic identity.

        Note:
            Only populated non-tensor fields receive field bindings. The operation
            mutates binding records but does not synthesize missing physical values.
        """
        signal_exported_name: str | None = None
        for entry in semantic_registry.values():
            kind = getattr(entry, "kind", None)
            if kind == "tensor":
                if signal_semantic_id and getattr(entry, "semantic_id", None) == signal_semantic_id:
                    signal_exported_name = getattr(entry, "preferred_name", None)
                continue
            preferred_name = getattr(entry, "preferred_name", None)
            semantic_id = getattr(entry, "semantic_id", None)
            if not preferred_name or not semantic_id:
                continue
            value = self._value_for_runtime_name(preferred_name)
            if not _has_runtime_value(value):
                continue
            provenance = (
                dict(binding_provenance.get(preferred_name, {})) if binding_provenance else {}
            )
            raw_sources = tuple(binding_sources.get(preferred_name, ())) if binding_sources else ()
            if raw_sources:
                provenance["source_fields"] = list(
                    dict.fromkeys(str(source) for source in raw_sources)
                )
            self.register_runtime_binding(
                preferred_name,
                semantic_id,
                status=_normalize_runtime_status(
                    binding_statuses.get(preferred_name) if binding_statuses else None
                ),
                kind=kind,
                representation_id=semantic_id if kind == "representation" else None,
                provenance=provenance,
            )

        if signal_semantic_id:
            self.set_signal_runtime_binding(
                signal_semantic_id,
                exported_name=signal_exported_name,
                status=signal_status,
                representation_id=signal_representation_id,
                provenance=signal_provenance,
            )

    def get_coord(self, axis_name: str) -> CoordinateAxis | None:
        """Return the stored coordinate object by name, or ``None`` when absent."""
        return self.coords.get(axis_name)

    def set_coord(
        self,
        axis_name: str,
        values: np.ndarray | None,
        unit: str | None = "",
        *,
        dims: tuple[str, ...] | None = None,
    ) -> None:
        """Store or replace a coordinate with explicit dimension dependencies.

        Args:
            axis_name (str): Name used to store the coordinate.
            values (numpy.ndarray or None): Coordinate values, or ``None`` when absent.
            unit (str): Physical unit string. Default: ``""``.
            dims (tuple[str, ...], optional): Parent axes indexed by the coordinate.
                Omission uses the same-name one-dimensional construction shorthand.
                Use an empty tuple for a scalar coordinate.

        Note:
            This stores a ``CoordinateAxis`` in place. Shape compatibility with a
            parent signal is checked when the metadata is validated against that
            signal; this method does not transpose or broadcast coordinate values.
        """
        coord = CoordinateAxis(axis_name, values, unit, dims)
        self.coords[axis_name] = coord

    def slice_coords(
        self,
        indexers: Mapping[str, int | np.integer | slice | Sequence[int] | np.ndarray],
        *,
        axis_sizes: Mapping[str, int] | None = None,
    ) -> None:
        """Select independently along each dependency, never NumPy paired indexing.

        One-dimensional integer sequences preserve their axis (including empty
        selections); scalar integers remove it. Boolean masks are not supported.
        This metadata helper also serves adapters with explicit gather operations.
        """
        normalized: dict[str, int | slice | np.ndarray] = {}
        for dim, key in indexers.items():
            if isinstance(key, (bool, np.bool_)):
                raise TypeError("Boolean coordinate indices are not supported")
            if isinstance(key, Integral):
                normalized[dim] = int(key)
            elif isinstance(key, slice):
                normalized[dim] = key
            else:
                indices = np.asarray(key)
                if indices.ndim != 1 or (indices.size and indices.dtype.kind not in "iu"):
                    raise TypeError("Coordinate index sequences must be 1-D integers")
                if indices.dtype.kind == "b":
                    raise TypeError("Boolean coordinate indices are not supported")
                normalized[dim] = indices.astype(np.intp)
        selected = {}
        for name, coord in self.coords.items():
            dims = coord.validated_dims()
            keys = tuple(normalized.get(dim, slice(None)) for dim in dims)
            remaining = tuple(
                dim for dim, key in zip(dims, keys, strict=True) if not isinstance(key, int)
            )
            values = coord.values
            if values is not None:
                values = np.asarray(values)
                # Descending axes keep original axis positions after scalar removal.
                for axis in reversed(range(len(dims))):
                    key = keys[axis]
                    if isinstance(key, slice):
                        positional = [slice(None)] * values.ndim
                        positional[axis] = key
                        values = values[tuple(positional)]
                    else:
                        values = np.take(values, key, axis=axis)
            selected[name] = CoordinateAxis(name, values, coord.unit, remaining)
        self.coords = selected
        from octosense.io.semantics.sampling import slice_sampling_states

        slice_sampling_states(self, normalized, axis_sizes=axis_sizes)

    def drop_coords_for_axes(self, axes: Iterable[str], reason: str) -> None:
        """Invalidate coordinates whose dependencies intersect changed axes."""
        changed = set(axes)
        for axis in changed.intersection(self.sampling):
            state = self.sampling[axis]
            self.sampling[axis] = replace(
                state,
                rate_hz=None,
                reason=reason,
                provenance=state.provenance
                + (SamplingStep("invalidate", state.rate_hz, None, {"reason": reason}),),
            )
        removed = []
        for name, coord in tuple(self.coords.items()):
            dims = coord.validated_dims()
            if changed.intersection(dims):
                removed.append({"name": name, "dims": list(dims), "reason": reason})
                del self.coords[name]
        if removed:
            self.extra.setdefault("coordinate_invalidations", []).extend(removed)

    def rename_coord_dims(self, mapping: Mapping[str, str]) -> None:
        """Rename dependencies and conventional dimension-coordinate names atomically."""
        renamed = {}
        for name, coord in self.coords.items():
            dims = coord.validated_dims()
            new_name = mapping.get(name, name) if dims == (name,) else name
            if new_name in renamed:
                raise ValueError(f"Coordinate rename collision: {new_name}")
            renamed[new_name] = CoordinateAxis(
                new_name, coord.values, coord.unit, tuple(mapping.get(dim, dim) for dim in dims)
            )
        renamed_sampling = {}
        for axis, state in self.sampling.items():
            target = mapping.get(axis, axis)
            if target in renamed_sampling:
                raise ValueError(f"Sampling rename collision: {target}")
            renamed_sampling[target] = state
        self.coords = renamed
        self.sampling = renamed_sampling

    def describe_tree(self, *, include_coords: bool = True) -> DescribeNode:
        """Describe physical metadata, sampling, coordinates, and provenance as a tree.

        Args:
            include_coords (bool): Include coordinate descriptions. Default: ``True``.

        Returns:
            DescribeNode: Structured inspection data without reading signal samples.
        """
        children: list[DescribeNode] = []
        if include_coords and self.coords:
            children.append(
                DescribeNode(
                    kind="coords",
                    name="coords",
                    children=tuple(
                        coord.describe_tree()
                        for _, coord in sorted(self.coords.items(), key=lambda item: item[0])
                    ),
                )
            )
        if self.transforms:
            children.append(
                DescribeNode(
                    kind="transform_provenance",
                    name="transforms",
                    fields={"count": len(self.transforms)},
                    children=tuple(
                        DescribeNode(
                            kind="transform_record",
                            name=record.name,
                            fields={
                                "params": dict(record.params),
                                "consumed_axes": list(record.consumed_axes),
                                "produced_axes": list(record.produced_axes),
                                "derivation": record.derivation or None,
                                "timestamp": float(record.timestamp),
                            },
                        )
                        for record in self.transforms
                    ),
                )
            )
        if self.runtime_bindings or self.signal_runtime is not None:
            runtime_children = []
            if self.signal_runtime is not None:
                runtime_children.append(
                    DescribeNode(
                        kind="runtime_signal_binding",
                        name="signal",
                        fields={
                            "exported_name": self.signal_runtime.exported_name,
                            "semantic_id": self.signal_runtime.semantic_id,
                            "status": self.signal_runtime.status,
                            "representation_id": self.signal_runtime.representation_id,
                            "provenance": dict(self.signal_runtime.provenance),
                        },
                    )
                )
            runtime_children.extend(
                DescribeNode(
                    kind="runtime_field_binding",
                    name=exported_name,
                    fields={
                        "semantic_id": record.semantic_id,
                        "status": record.status,
                        "kind": record.kind,
                        "representation_id": record.representation_id,
                        "provenance": dict(record.provenance),
                    },
                )
                for exported_name, record in sorted(
                    self.runtime_bindings.items(), key=lambda item: item[0]
                )
            )
            children.append(
                DescribeNode(
                    kind="runtime_semantics",
                    name="runtime_semantics",
                    fields={"count": len(self.runtime_bindings)},
                    children=tuple(runtime_children),
                )
            )
        fields = {
            "modality": self.modality or None,
            "reader_id": self.reader_id or None,
            "capture_device": self.capture_device or None,
            "data_version": self.data_version or None,
            "center_freq": float(self.center_freq) if self.center_freq is not None else None,
            "bandwidth": float(self.bandwidth) if self.bandwidth is not None else None,
            "sample_rate": float(self.sample_rate) if self.sample_rate is not None else None,
            "subcarrier_spacing": (
                float(self.subcarrier_spacing) if self.subcarrier_spacing is not None else None
            ),
            "chirp_period": float(self.chirp_period) if self.chirp_period is not None else None,
            "timestamp_start": (
                float(self.timestamp_start) if self.timestamp_start is not None else None
            ),
            "subcarrier_indices": list(self.subcarrier_indices)
            if self.subcarrier_indices
            else None,
            "extra": dict(self.extra) if self.extra else None,
            "sampling": self.sampling_payload() or None,
        }
        return DescribeNode(
            kind="signal_metadata",
            name="metadata",
            fields={key: value for key, value in fields.items() if value is not None},
            children=tuple(children),
        )

    def _value_for_runtime_name(self, name: str) -> Any:
        scalar_map = {
            "modality": self.modality,
            "center_freq": self.center_freq,
            "bandwidth": self.bandwidth,
            "sample_rate": self.sample_rate,
            "subcarrier_spacing": self.subcarrier_spacing,
            "chirp_period": self.chirp_period,
            "timestamp": self.timestamp_start,
            "reader_id": self.reader_id,
            "capture_device": self.capture_device,
        }
        if name in scalar_map:
            return scalar_map[name]
        return self.extra.get(name)


def _has_runtime_value(value: Any) -> bool:
    return value is not None and not (isinstance(value, str) and value == "")


def _merge_provenance(base: Mapping[str, Any], new: Mapping[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in new.items():
        if key not in merged:
            merged[key] = value
            continue
        existing = merged[key]
        if existing == value:
            continue
        if key == "source_namespace":
            merged[key] = _merge_source_namespace(existing, value)
            continue
        if isinstance(existing, list):
            existing_values = list(existing)
        elif isinstance(existing, tuple):
            existing_values = list(existing)
        else:
            existing_values = [existing]
        if isinstance(value, list):
            new_values = list(value)
        elif isinstance(value, tuple):
            new_values = list(value)
        else:
            new_values = [value]
        merged[key] = list(dict.fromkeys(existing_values + new_values))
    return merged


def _normalize_runtime_status(
    value: str | tuple[str, ...] | list[str] | None,
) -> str | list[str] | None:
    if value is None or value == "":
        return None
    if isinstance(value, str):
        return value
    unique_statuses = list(dict.fromkeys(str(item) for item in value if item not in (None, "")))
    if not unique_statuses:
        return None
    if len(unique_statuses) == 1:
        return unique_statuses[0]
    return unique_statuses


def _merge_runtime_status(
    base: str | list[str] | None,
    extra: str | list[str] | None,
) -> str | list[str] | None:
    return _normalize_runtime_status(
        [
            *(_status_items(base)),
            *(_status_items(extra)),
        ]
    )


def _status_items(value: str | list[str] | None) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value if item not in (None, "")]


def _merge_source_namespace(existing: Any, value: Any) -> str | list[str] | None:
    existing_values = _namespace_items(existing)
    new_values = _namespace_items(value)
    merged = list(dict.fromkeys(existing_values + new_values))
    if not merged:
        return None
    if len(merged) == 1:
        return merged[0]
    return merged


def _namespace_items(value: Any) -> list[str]:
    if value is None or value == "":
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, (list, tuple)):
        return [str(item) for item in value if item not in (None, "")]
    return [str(value)]
