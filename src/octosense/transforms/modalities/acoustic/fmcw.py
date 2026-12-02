"""Acoustic FMCW demodulation transforms."""

from __future__ import annotations

import math
import time

import numpy as np
import torch

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract, MetadataRequirement
from octosense.core.errors import MetadataError
from octosense.io.semantics.metadata import CoordinateAxis
from octosense.io.semantics.sampling import resolve_sampling
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


def _validate_positive_finite_hz(value: object, name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise MetadataError(f"{name} must be positive and finite for FMCWDemod")
    resolved = float(value)
    if not math.isfinite(resolved) or resolved <= 0.0:
        raise MetadataError(f"{name} must be positive and finite for FMCWDemod")
    return resolved


@registered_operator(
    required_axes=["sample"],
    required_meta=["center_freq", "bandwidth"],
    description="Acoustic FMCW demodulation: mix + FFT for range estimation.",
)
class FMCWDemod(BaseTransform):
    """Demodulate acoustic FMCW signals into a range profile."""

    def __init__(
        self,
        n_fft: int | None = None,
        window: str = "hann",
    ) -> None:
        """Configure reference-chirp mixing and range FFT.

        Args:
            n_fft (int, optional): Range FFT length. ``None`` uses source sample count.
            window (str, optional): ``"hann"`` or ``"hamming"``; other values select a
                rectangular window. Default: ``"hann"``.
        """
        super().__init__()
        self.n_fft = n_fft
        self.window = window

    @property
    def input_contract(self) -> AxisContract:
        """Require sample-grid provenance plus center frequency and bandwidth in Hz."""
        return AxisContract(
            required_axes=["sample"],
            required_sampling={"sample": "time"},
            required_metadata=[
                MetadataRequirement("center_freq", "physical", required=True),
                MetadataRequirement("bandwidth", "physical", required=True),
            ],
        )

    @property
    def output_contract(self) -> AxisContract:
        """Replace ``sample`` by ``range``."""
        return AxisContract(
            remove_axes=["sample"],
            add_axes=["range"],
        )

    def expected_output_schema(self, x: RadioTensor) -> AxisSchema:
        """Replace the sample axis in place with a range axis measured in meters."""
        old_axes = list(x.axis_schema.axes)
        new_axes = ["range" if ax == "sample" else ax for ax in old_axes]
        axis_metadata = {
            key: value for key, value in x.axis_schema.axis_metadata.items() if key != "sample"
        }
        axis_metadata["range"] = AxisMetadata("range", "m", "Range bins")
        return AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Mix against the source sweep and FFT the beat signal into range bins.

        Args:
            x (RadioTensor): Waveform with positive center frequency and bandwidth in Hz,
                and effective sampling provenance from a complete zero-origin sweep.

        Returns:
            RadioTensor: Complex64 data with sample length replaced by ``n_fft`` and
                axis renamed ``range``. Copied metadata includes meter-valued range
                coordinates, resolution, and the periodic range span using 343 m/s
                sound speed. Positive delays occupy increasing range bins, while
                the received complex phase is preserved.
                Source sample coordinates are invalidated.

        Raises:
            MetadataError: If physical parameters are nonpositive, sampling is unknown,
                or complete zero-origin sweep provenance is unavailable.
        """

        sampling = resolve_sampling(x, "sample")
        sample_rate = sampling.require_rate_hz()
        center_freq = _validate_positive_finite_hz(x.metadata.center_freq, "center_freq")
        bandwidth = _validate_positive_finite_hz(x.metadata.bandwidth, "bandwidth")

        sample_dim = x.get_axis_index("sample")
        data = x.as_tensor()
        n_samples = data.shape[sample_dim]
        n_fft = self.n_fft or n_samples

        source = sampling.provenance[0] if sampling.provenance else None
        if (
            source is None
            or source.operation not in {"acquisition", "coordinate"}
            or source.parameters.get("origin_s") != 0
            or not isinstance(source.parameters.get("size"), int)
            or source.parameters["size"] <= 0
            or source.output_rate_hz is None
            or sampling.origin_s is None
        ):
            raise MetadataError("FMCWDemod requires provenance from a complete zero-origin sweep")
        sweep_duration = source.parameters["size"] / source.output_rate_hz
        t = sampling.origin_s + (
            torch.arange(n_samples, device=data.device, dtype=torch.float64) / sample_rate
        )
        chirp_rate = bandwidth / sweep_duration
        phase = 2.0 * math.pi * (center_freq * t + 0.5 * chirp_rate * t**2)
        ref_chirp = torch.exp(1j * phase).to(torch.complex64)

        ref_shape = [1] * data.ndim
        ref_shape[sample_dim] = n_samples
        ref_chirp = ref_chirp.reshape(ref_shape)

        beat_signal = data.to(torch.complex64) * ref_chirp.conj()

        if self.window == "hann":
            window = torch.hann_window(n_samples, device=data.device)
        elif self.window == "hamming":
            window = torch.hamming_window(n_samples, device=data.device)
        else:
            window = torch.ones(n_samples, device=data.device)

        window_shape = [1] * data.ndim
        window_shape[sample_dim] = n_samples
        beat_signal = beat_signal * window.reshape(window_shape)

        range_profile = torch.fft.fft(beat_signal, n=n_fft, dim=sample_dim)
        # A delayed up-chirp has negative beat frequency under rx * conj(ref).
        # Reorder frequency bins without conjugating the received phase.
        range_indices = (-torch.arange(n_fft, device=data.device)) % n_fft
        range_profile = range_profile.index_select(sample_dim, range_indices)
        new_schema = self.expected_output_schema(x)

        speed_of_sound = 343.0
        range_resolution = speed_of_sound * sample_rate / (2 * chirp_rate * n_fft)
        max_range = range_resolution * n_fft

        metadata = x.metadata.copy()
        metadata.sampling["sample"] = sampling
        metadata.drop_coords_for_axes(["sample"], "FMCWDemod replaces samples with range")
        metadata.coords["range"] = CoordinateAxis(
            "range",
            values=np.arange(n_fft) * range_resolution,
            unit="m",
        )
        metadata.extra["range_resolution"] = range_resolution
        metadata.extra["max_range"] = max_range
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="FMCWDemod",
                    params={"n_fft": n_fft, "window": self.window},
                    timestamp=time.time(),
                )
            )

        return RadioTensor(range_profile, new_schema, metadata)


__all__ = ["FMCWDemod"]
