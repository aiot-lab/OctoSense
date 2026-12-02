"""Sampling preconditions shared by IO and physical-coordinate consumers."""

from collections.abc import Mapping
from dataclasses import replace
from typing import TYPE_CHECKING, Any, SupportsFloat, SupportsIndex

import numpy as np

from octosense.core.errors import MetadataError
from octosense.io.semantics.metadata import (
    CoordinateAxis,
    SamplingState,
    SamplingStep,
    SignalMetadata,
)

if TYPE_CHECKING:
    from octosense.io.tensor import RadioTensor


def validate_sample_rate(value: object) -> float:
    """Return an explicit finite positive rate in Hz; never infer a missing rate."""
    try:
        if not isinstance(value, (str, bytes, bytearray, SupportsFloat, SupportsIndex)):
            raise TypeError("Expected a numeric sample rate")
        rate = float(value)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MetadataError("metadata.sample_rate must be a finite positive number in Hz") from exc
    if not np.isfinite(rate) or rate <= 0:
        raise MetadataError(f"metadata.sample_rate must be finite and positive in Hz, got {rate!r}")
    return rate


def uniform_coordinate_sample_rate(coord: CoordinateAxis) -> float:
    """Resolve Hz only from explicit, uniformly spaced one-dimensional seconds."""
    if coord.unit != "s":
        raise MetadataError(
            f"Cannot infer sample rate in Hz from coordinate '{coord.axis_name}': "
            f"unit must be 's', got {coord.unit!r}"
        )
    values = np.asarray(coord.values, dtype=np.float64)
    if coord.dims is None or len(coord.dims) != 1 or values.ndim != 1 or values.size < 2:
        raise MetadataError("Sample rate requires at least two one-dimensional time coordinates")
    deltas = np.diff(values)
    if not np.all(np.isfinite(deltas) & (deltas > 0)):
        raise MetadataError(
            f"Cannot infer sample rate from coordinate '{coord.axis_name}': "
            "all intervals must be finite and strictly positive"
        )
    interval = float(np.median(deltas))
    if not np.allclose(deltas, interval, rtol=1e-5, atol=1e-12):
        dt_min = float(np.min(deltas))
        dt_max = float(np.max(deltas))
        median_rate = 1.0 / interval
        raise MetadataError(
            f"Cannot infer a uniform sample rate from coordinate '{coord.axis_name}': "
            f"irregular time intervals require explicit resampling "
            f"(observed dt in [{dt_min:.6g}, {dt_max:.6g}] s, median ~{median_rate:.2f} Hz). "
            "Prepend octo.transforms.ResampleTime(rate_hz=...) for physical interpolation, "
            "or octo.transforms.AssumeNominalRate(rate_hz=...) to treat samples at a nominal "
            "packet rate."
        )
    return validate_sample_rate(1.0 / interval)


def validate_time_sample_rate(value: object, coord: CoordinateAxis | None) -> float:
    """Check an acquisition rate against any explicit one-dimensional seconds."""
    rate = validate_sample_rate(value)
    if (
        coord is not None
        and coord.dims == (coord.axis_name,)
        and coord.unit == "s"
        and coord.values is not None
        and len(coord.values) >= 2
    ):
        measured_rate = uniform_coordinate_sample_rate(coord)
        if not np.isclose(rate, measured_rate, rtol=1e-5, atol=0):
            raise MetadataError(
                f"metadata.sample_rate ({rate} Hz) conflicts with time intervals "
                f"on axis '{coord.axis_name}' ({measured_rate} Hz). "
                "Declare an explicit resampling contract before consuming the sample rate."
            )
    return rate


def derive_sampling(
    state: SamplingState,
    operation: str,
    *,
    rate_hz: float | None,
    origin_s: float | None,
    domain: str | None = None,
    parameters: dict[str, Any] | None = None,
    reason: str = "",
) -> SamplingState:
    """Create a sampling state with one additional derivation step.

    Args:
        state (SamplingState): Source state, which is not modified.
        operation (str): Name recorded in the provenance step.
        rate_hz (float or None): Effective uniform sampling rate, or ``None``
            when the resulting rate is unknown.
        origin_s (float or None): Resulting time origin in seconds.
        domain (str, optional): Replacement domain; a false value keeps the
            source domain.
        parameters (dict, optional): Operation parameters copied into the step.
        reason (str): Explanation for the resulting state. Default: ``""``.

    Returns:
        SamplingState: Replaced state retaining earlier provenance and appending
        the source and destination rates for this operation.
    """
    return replace(
        state,
        rate_hz=rate_hz,
        origin_s=origin_s,
        domain=domain or state.domain,
        reason=reason,
        provenance=state.provenance
        + (SamplingStep(operation, state.rate_hz, rate_hz, dict(parameters or {})),),
    )


def is_temporal_axis(sample: "RadioTensor", axis_name: str) -> bool:
    """Use one ownership rule for acquisition fallback and geometry tracking."""
    coord = sample.metadata.get_coord(axis_name)
    meta = sample.axis_schema.get_metadata(axis_name)
    return (
        axis_name in {"time", "sample"}
        or (
            meta is not None
            and (meta.axis_role == "temporal" or meta.semantic_id == "octo.common.axis.time")
        )
        or (coord is not None and coord.dims == (axis_name,) and coord.unit == "s")
    )


def resolve_sampling(
    sample: "RadioTensor", axis_name: str = "time", *, domain: str = "time"
) -> SamplingState:
    """Resolve the effective sampling grid for a declared axis without mutating it.

    Args:
        sample: RadioTensor whose schema, coordinates, and sampling provenance agree.
        axis_name: Stored axis name or unambiguous semantic identifier. Default: ``"time"``.
        domain: Required sampling domain. Default: ``"time"``. Other domains require
            explicit per-axis sampling provenance.

    Returns:
        SamplingState: Existing explicit state after validation, or a new state
            derived from an unambiguously owned acquisition rate or uniform seconds
            coordinates. Acquisition ``sample_rate`` remains unchanged.

    Raises:
        ValueError: If the axis name cannot be resolved unambiguously.
        MetadataError: If metadata is inconsistent, the effective rate is unknown,
            the domain conflicts, or no supported sampling evidence is available.

    Note:
        An explicitly unknown or invalid derived rate never falls back to the
        acquisition rate. Without explicit state, a ``sample`` axis takes acquisition
        ownership in chunked waveforms; otherwise the temporal axis must be unique.
        Coordinate origins remain relative to acquisition, not absolute Unix time.
    """
    axis_name = sample.axis_schema.resolve_axis_name(axis_name)
    sample._validate_coords_consistency()
    metadata = sample.metadata
    raw = metadata.sample_rate
    acquisition = validate_sample_rate(raw) if raw is not None else None
    coord = metadata.get_coord(axis_name)
    state = metadata.sampling.get(axis_name)
    if state is not None:
        if state.domain != domain:
            raise MetadataError(f"Sampling domain on '{axis_name}' is {state.domain}, not {domain}")
        if state.rate_hz is None:
            raise MetadataError(f"Unknown sampling rate on '{axis_name}': {state.reason}")
        if acquisition != state.acquisition_rate_hz:
            raise MetadataError(
                "Acquisition sample rate changed after sampling provenance was recorded"
            )
        rate = validate_sample_rate(state.rate_hz)
        if domain == "time":
            validate_time_sample_rate(rate, coord)
            if (
                coord is not None
                and coord.dims == (axis_name,)
                and coord.unit == "s"
                and coord.values is not None
                and len(coord.values)
                and state.origin_s is not None
                and not np.isclose(float(coord.values[0]), state.origin_s, rtol=0, atol=1e-8)
            ):
                raise MetadataError("Time coordinate origin conflicts with sampling provenance")
        return state
    if domain != "time":
        raise MetadataError(f"Explicit {domain} sampling provenance is required on '{axis_name}'")
    if not is_temporal_axis(sample, axis_name):
        raise MetadataError(f"Sampling requires a declared temporal axis, got '{axis_name}'")
    temporal_axes = [axis for axis in sample.axis_schema.axes if is_temporal_axis(sample, axis)]
    # Chunked waveforms use time for chunks and sample for intra-chunk samples.
    acquisition_axis = (
        "sample"
        if "sample" in temporal_axes
        else (temporal_axes[0] if len(temporal_axes) == 1 else None)
    )
    if acquisition is not None and acquisition_axis == axis_name:
        rate = validate_time_sample_rate(acquisition, coord)
        source = "acquisition"
    elif (
        domain == "time"
        and coord is not None
        and coord.dims == (axis_name,)
        and coord.values is not None
        and np.size(coord.values) >= 2
    ):
        rate = uniform_coordinate_sample_rate(coord)
        source = "coordinate"
    else:
        raise MetadataError(
            "sample_rate with unambiguous axis ownership, explicit sampling provenance, "
            "or a uniform seconds coordinate is required for sampling"
        )
    # Readers store seconds relative to acquisition; never add an absolute epoch here.
    origin = 0.0
    if (
        domain == "time"
        and coord is not None
        and coord.dims == (axis_name,)
        and coord.unit == "s"
        and coord.values is not None
        and len(coord.values)
    ):
        origin = float(np.asarray(coord.values)[0])
    return SamplingState(
        rate,
        origin,
        domain,
        (
            SamplingStep(
                source,
                None,
                rate,
                {
                    "axis": axis_name,
                    "size": int(sample.shape[sample.get_axis_index(axis_name)]),
                    "origin_s": origin,
                },
            ),
        ),
        acquisition_rate_hz=acquisition,
    )


def capture_sampling(sample: "RadioTensor", axis_name: str) -> SamplingState | None:
    """Capture a temporal axis before changing its geometry, without inventing a rate."""
    axis_name = sample.axis_schema.resolve_axis_name(axis_name)
    state = sample.metadata.sampling.get(axis_name)
    if state is None and not is_temporal_axis(sample, axis_name):
        return None
    acquisition = (
        validate_sample_rate(sample.metadata.sample_rate)
        if sample.metadata.sample_rate is not None
        else None
    )
    try:
        return resolve_sampling(sample, axis_name, domain=state.domain if state else "time")
    except MetadataError as exc:
        if state is not None:
            return derive_sampling(
                state, "invalidate", rate_hz=None, origin_s=state.origin_s, reason=str(exc)
            )
        return SamplingState(None, None, reason=str(exc), acquisition_rate_hz=acquisition)


def validate_sampling(sample: "RadioTensor") -> None:
    """Check physical consistency without rejecting a legitimate unknown grid."""
    sample.metadata.validate_sampling()
    for axis, state in sample.metadata.sampling.items():
        if state.rate_hz is not None:
            resolve_sampling(sample, axis, domain=state.domain)


def slice_sampling_states(
    metadata: SignalMetadata,
    indexers: Mapping[str, object],
    *,
    axis_sizes: Mapping[str, int] | None = None,
) -> None:
    """Update effective sampling states after positional indexing in place.

    Args:
        metadata (SignalMetadata): Metadata whose sampling mapping is modified.
        indexers (dict): Axis-to-index mappings with integer, slice, or positional
            array values. Untracked axes are ignored.
        axis_sizes (Mapping, optional): Original axis lengths used to normalize
            slice bounds, including negative positions.

    Note:
        Integer selection removes the axis state. Positive regular selections
        divide a known time-domain rate by the stride. Irregular, reversed, or
        non-time selections produce an unknown rate instead of falling back to
        acquisition metadata. A full slice leaves the state unchanged.
    """
    for axis, key in indexers.items():
        state = metadata.sampling.get(axis)
        if state is None:
            continue
        if isinstance(key, int):
            del metadata.sampling[axis]
            continue
        if isinstance(key, slice) and key == slice(None):
            continue
        size = None if axis_sizes is None else axis_sizes.get(axis)
        if isinstance(key, slice) and size is not None:
            start, stop, step = key.indices(size)
            params = {"start": start, "stop": stop, "step": step}
            regular = step > 0
        elif isinstance(key, slice):
            start, step = key.start or 0, key.step or 1
            params = {"start": key.start, "stop": key.stop, "step": step}
            regular = start >= 0 and step > 0
        else:
            positions = np.asarray(key)
            start = int(positions[0]) if positions.size else 0
            deltas = np.diff(positions)
            regular = bool(deltas.size and np.all(deltas == deltas[0]) and deltas[0] > 0)
            step = int(deltas[0]) if regular else 1
            params = {"indices": positions.tolist()}
        rate = (
            state.rate_hz / step if state.rate_hz and regular and state.domain == "time" else None
        )
        origin = (
            state.origin_s + start / state.rate_hz
            if state.origin_s is not None and state.rate_hz and state.domain == "time"
            else None
        )
        metadata.sampling[axis] = derive_sampling(
            state,
            "slice",
            rate_hz=rate,
            origin_s=origin,
            parameters=params,
            reason="" if rate else "Selection has no known uniform time sampling grid",
        )
