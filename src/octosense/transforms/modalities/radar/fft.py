"""Radar FFT transforms: RangeFFT, DopplerFFT, AngleFFT.

Three GPU-native, differentiable nn.Module transforms implementing the
FMCW radar processing chain.  All transforms are modality-agnostic
(axis-driven, no ``if modality`` branches).
"""

from __future__ import annotations

import math

import numpy as np
import torch

from octosense.core.contracts import AxisContract, MetadataRequirement
from octosense.core.errors import DimensionError, MetadataError
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator

# Speed of light (m/s)
_C = 299_792_458.0

# Supported window functions
_WINDOWS = {
    "hann": torch.hann_window,
    "hamming": torch.hamming_window,
    "blackman": torch.blackman_window,
    "none": None,
}


def _get_window(
    name: str, size: int, *, device: torch.device, dtype: torch.dtype
) -> torch.Tensor | None:
    """Return a 1-D window tensor or None for rectangular."""
    if name == "none":
        return None
    fn = _WINDOWS.get(name)
    if fn is None:
        raise ValueError(f"Unknown window '{name}'. Choose from {list(_WINDOWS)}")
    return fn(size, device=device).to(dtype=dtype.to_real() if dtype.is_complex else dtype)


# ---------------------------------------------------------------------------
# RangeFFT
# ---------------------------------------------------------------------------


@registered_operator(
    required_axes=[],
    required_meta=["bandwidth"],
    description="FFT along fast-time (ADC) to compute range profile.",
)
class RangeFFT(BaseTransform):
    """FFT along fast-time dimension to compute range profile.

    Transforms the ``adc`` axis to ``range`` axis.

    Physical relationship::

        nominal_resolution = c / (2 * bandwidth)       (metres)
        range_resolution   = nominal_resolution * N_adc / min(N_adc, N_fft)
        range_bin_spacing  = nominal_resolution * N_adc / N_fft
        range_bins[k]     = k * range_bin_spacing     (metres)

    ``bandwidth`` covers the full input ADC interval. ``range_resolution`` is the
    bandwidth-limited resolution of the retained interval, before window-function
    broadening. Truncating the FFT discards trailing samples and reduces the observed
    bandwidth; zero padding only refines the bin spacing.

    Args:
        axis: Input axis name to transform (default ``"adc"``).
        window: Window function (``"hann"``, ``"hamming"``, ``"blackman"``, ``"none"``).
        n_fft: FFT size. ``None`` uses input size.
    """

    def __init__(self, axis: str = "adc", window: str = "hann", n_fft: int | None = None) -> None:
        """Configure orthonormal FFT over fast-time ADC samples.

        Args:
            axis (str, optional): Fast-time axis. Default: ``"adc"``.
            window (str, optional): ``"hann"``, ``"hamming"``, ``"blackman"``, or ``"none"``.
                Default: ``"hann"``.
            n_fft (int, optional): Output FFT length; defaults to input length.
        """
        super().__init__()
        self.axis = axis
        self.window = window
        self.n_fft = n_fft

    @property
    def input_contract(self) -> AxisContract:
        """Require the selected axis plus complex data and bandwidth in Hz."""
        return AxisContract(
            required_axes=[self.axis],
            output_axes=["range"],
            dtype_constraint="complex",
            required_metadata=[
                MetadataRequirement("bandwidth", "physical", required=True),
            ],
        )

    @property
    def output_contract(self) -> AxisContract:
        """Declare a ``range`` replacement axis."""
        return AxisContract(output_axes=["range"])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Compute the radar FFT and replace the selected axis by ``range``.

        Args:
            x (RadioTensor): Radar data satisfying the operator's physical contract.

        Returns:
            RadioTensor: Complex FFT data preserving other dimensions. Metadata is
                copied; dependent source coordinates are removed and output bins added.
                Range coordinates scale by the input-to-FFT length ratio. Zero padding
                refines bin spacing without changing bandwidth-limited resolution;
                truncation reduces the observation bandwidth and worsens that resolution.

        Raises:
            DimensionError: If required axes or physical metadata are absent.
            ValueError: If the window name is unsupported.
        """
        bandwidth = x.metadata.bandwidth
        if (
            bandwidth is None
            or isinstance(bandwidth, (bool, np.bool_))
            or not math.isfinite(bandwidth)
            or bandwidth <= 0
        ):
            raise MetadataError("RangeFFT requires finite positive bandwidth in Hz")
        dim = x.axis_schema.index(self.axis)
        data = x.as_tensor()
        n = self.n_fft or data.shape[dim]

        # Window
        win = _get_window(self.window, data.shape[dim], device=data.device, dtype=data.dtype)
        if win is not None:
            shape = [1] * data.ndim
            shape[dim] = -1
            data = data * win.reshape(shape)

        # FFT
        out = torch.fft.fft(data, n=n, dim=dim, norm="ortho")

        # New schema
        new_axes = list(x.axis_schema.axes)
        new_axes[dim] = "range"
        meta_dict = dict(x.axis_schema.axis_metadata)
        meta_dict.pop(self.axis, None)
        meta_dict["range"] = AxisMetadata("range", "m", "Range bins")
        new_schema = AxisSchema(axes=tuple(new_axes), axis_metadata=meta_dict)

        # Metadata update
        track_meta = is_tracking_meta()
        meta = x.metadata.copy()
        meta.drop_coords_for_axes([self.axis], "FFT replaces source axis")
        nominal_resolution = _C / (2.0 * bandwidth)
        input_length = data.shape[dim]
        range_res = nominal_resolution * input_length / min(input_length, n)
        range_bin_spacing = nominal_resolution * input_length / n
        range_coords = np.arange(n, dtype=np.float64) * range_bin_spacing
        meta.set_coord("range", range_coords, "m")
        meta.extra["range_resolution"] = range_res
        meta.extra["range_bin_spacing"] = range_bin_spacing
        if track_meta:
            meta.add_transform(
                "RangeFFT", {"axis": self.axis, "window": self.window, "n_fft": self.n_fft}
            )

        return RadioTensor(out, new_schema, meta)


# ---------------------------------------------------------------------------
# DopplerFFT
# ---------------------------------------------------------------------------


@registered_operator(
    required_axes=[],
    required_meta=["chirp_period", "center_freq"],
    description="FFT along slow-time (chirp) to compute Doppler profile.",
)
class DopplerFFT(BaseTransform):
    """FFT along slow-time dimension to compute Doppler profile.

    Transforms the ``chirp`` axis to ``doppler`` axis with ``fftshift``
    to centre zero-velocity.

    Physical relationship::

        wavelength         = c / center_freq
        doppler_resolution = wavelength / (2 * N_chirps * chirp_period)  (m/s)

    Args:
        axis: Input axis name (default ``"chirp"``).
        window: Window function name.
        fft_shift: Apply fftshift to centre zero-velocity (default ``True``).
    """

    def __init__(self, axis: str = "chirp", window: str = "hann", fft_shift: bool = True) -> None:
        """Configure orthonormal FFT over slow-time chirps.

        Args:
            axis (str, optional): Slow-time axis. Default: ``"chirp"``.
            window (str, optional): Hann, Hamming, Blackman, or ``"none"`` window.
                Default: ``"hann"``.
            fft_shift (bool, optional): Center the data spectrum. Default: ``True``.
        """
        super().__init__()
        self.axis = axis
        self.window = window
        self.fft_shift = fft_shift

    @property
    def input_contract(self) -> AxisContract:
        """Require the selected axis plus chirp period in seconds and center frequency in Hz."""
        return AxisContract(
            required_axes=[self.axis],
            output_axes=["doppler"],
            required_metadata=[
                MetadataRequirement("chirp_period", "physical", required=True),
                MetadataRequirement("center_freq", "physical", required=True),
            ],
        )

    @property
    def output_contract(self) -> AxisContract:
        """Declare a ``doppler`` replacement axis."""
        return AxisContract(output_axes=["doppler"])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Compute the radar FFT and replace the selected axis by ``doppler``.

        Args:
            x (RadioTensor): Radar data satisfying the operator's physical contract.

        Returns:
            RadioTensor: Complex FFT data preserving other dimensions. Metadata is
                copied; dependent source coordinates are removed and output bins added.
                Doppler spacing is ``c / (2 * center_freq * N * chirp_period)`` m/s.
                Coordinates follow the data's FFT order, including for odd lengths and
                when ``fft_shift=False``.

        Raises:
            DimensionError: If required axes or physical metadata are absent.
            ValueError: If the window name is unsupported.
        """

        # Always validate chirp_period regardless of TrackMeta/PerformanceMode
        chirp_period = x.metadata.chirp_period
        if chirp_period is None:
            raise DimensionError(
                "DopplerFFT requires chirp_period in metadata but got None. "
                "Fix: Set metadata.chirp_period to the chirp repetition interval in seconds."
            )
        if isinstance(chirp_period, float) and math.isnan(chirp_period):
            raise DimensionError(
                "DopplerFFT requires valid chirp_period but got NaN. "
                "Fix: Set metadata.chirp_period to a finite positive value."
            )

        dim = x.axis_schema.index(self.axis)
        data = x.as_tensor()
        n = data.shape[dim]

        # Window
        win = _get_window(self.window, n, device=data.device, dtype=data.dtype)
        if win is not None:
            shape = [1] * data.ndim
            shape[dim] = -1
            data = data * win.reshape(shape)

        # FFT + optional shift
        out = torch.fft.fft(data, dim=dim, norm="ortho")
        if self.fft_shift:
            out = torch.fft.fftshift(out, dim=dim)

        # Schema
        new_axes = list(x.axis_schema.axes)
        new_axes[dim] = "doppler"
        meta_dict = dict(x.axis_schema.axis_metadata)
        meta_dict.pop(self.axis, None)
        meta_dict["doppler"] = AxisMetadata("doppler", "m/s", "Doppler velocity bins")
        new_schema = AxisSchema(axes=tuple(new_axes), axis_metadata=meta_dict)

        # Metadata
        track_meta = is_tracking_meta()
        meta = x.metadata.copy()
        meta.drop_coords_for_axes([self.axis], "FFT replaces source axis")
        if meta.center_freq is None:
            raise MetadataError("DopplerFFT requires center_freq in Hz")
        wavelength = _C / meta.center_freq
        doppler_res = wavelength / (2.0 * n * chirp_period)
        doppler_coords = np.fft.fftfreq(n, d=chirp_period) * wavelength / 2.0
        if self.fft_shift:
            doppler_coords = np.fft.fftshift(doppler_coords)
        meta.set_coord("doppler", doppler_coords, "m/s")
        meta.extra["doppler_resolution"] = doppler_res
        if track_meta:
            meta.add_transform(
                "DopplerFFT",
                {"axis": self.axis, "window": self.window, "fft_shift": self.fft_shift},
            )

        return RadioTensor(out, new_schema, meta)


# ---------------------------------------------------------------------------
# AngleFFT
# ---------------------------------------------------------------------------


@registered_operator(
    required_axes=[],
    required_meta=["center_freq"],
    description="FFT-based angle estimation along virtual antenna dimension.",
)
class AngleFFT(BaseTransform):
    """FFT-based angle estimation along virtual antenna dimension.

    Transforms the ``ant`` axis to ``angle`` axis using zero-padded FFT
    for a half-wavelength uniform linear array. Positions are Cartesian metres in
    antenna-axis order; signed angles are relative to broadside along that order.
    At least two elements and ``center_freq`` are required to verify the spacing.
    Other geometries must use a geometry-aware estimator.

    Physical relationship::

        angle_bins = arcsin(2 * fftfreq(num_angle_bins))      (radians)
        angle_resolution ≈ 2 / num_angle_bins                  (radians)

    The coordinate grid is shifted exactly when the FFT data is shifted.
    ``angle_resolution`` is the approximate broadside bin spacing, not the array's
    physical angular resolution. Half-wavelength spacing permits 0.1% relative
    rounding error, including legacy profiles using ``c = 3e8``.

    Args:
        axis: Input axis name (default ``"ant"``).
        num_angle_bins: FFT size for angle dimension (default 64).
        fft_shift: Apply fftshift to centre broadside (default ``True``).
    """

    def __init__(self, axis: str = "ant", num_angle_bins: int = 64, fft_shift: bool = True) -> None:
        """Configure antenna-axis FFT with an angular output grid.

        Args:
            axis (str, optional): Antenna axis. Default: ``"ant"``.
            num_angle_bins (int, optional): FFT output length. Default: ``64``.
            fft_shift (bool, optional): Center the data spectrum. Default: ``True``.
        """
        super().__init__()
        self.axis = axis
        self.num_angle_bins = num_angle_bins
        self.fft_shift = fft_shift

    @property
    def input_contract(self) -> AxisContract:
        """Require antenna positions in metres and frequency to verify ULA spacing."""
        return AxisContract(
            required_axes=[self.axis],
            output_axes=["angle"],
            required_metadata=[MetadataRequirement("center_freq", "physical", required=True)],
            required_extra_fields=["antenna_positions"],
        )

    @property
    def output_contract(self) -> AxisContract:
        """Declare a ``angle`` replacement axis."""
        return AxisContract(output_axes=["angle"])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Compute the radar FFT and replace the selected axis by ``angle``.

        Args:
            x (RadioTensor): Radar data satisfying the operator's physical contract.

        Returns:
            RadioTensor: Complex FFT data preserving other dimensions. Metadata is
                copied; dependent source coordinates are removed and output bins added.
                Angle coordinates use ``degrees(arcsin(2 * fftfreq(N)))`` and follow
                the same shift as the data. The half-wavelength ULA geometry is checked
                before interpreting FFT bins as angles.

        Raises:
            DimensionError: If physical metadata is absent or the array is not a
                half-wavelength ULA with one position per antenna.
            RuntimeError: If the FFT length is invalid.
        """

        # Check antenna_positions in metadata.extra
        if "antenna_positions" not in x.metadata.extra:
            raise DimensionError(
                "AngleFFT requires 'antenna_positions' in metadata.extra.\n"
                "Current extra keys: " + str(list(x.metadata.extra.keys())) + "\n"
                "Fix: Ensure the reader sets metadata.extra['antenna_positions'] "
                "to a list of (x, y, z) tuples."
            )

        dim = x.axis_schema.index(self.axis)
        data = x.as_tensor()

        center_freq = x.metadata.center_freq
        if center_freq is None or not math.isfinite(center_freq) or center_freq <= 0:
            raise DimensionError(
                "AngleFFT requires finite positive center_freq in Hz to verify "
                "half-wavelength antenna_positions in metres."
            )
        try:
            positions = np.asarray(x.metadata.extra["antenna_positions"], dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise DimensionError(
                "AngleFFT antenna_positions must be numeric (N, 3) metres."
            ) from exc
        count = data.shape[dim]
        if positions.shape != (count, 3) or count < 2 or not np.all(np.isfinite(positions)):
            raise DimensionError(
                "AngleFFT antenna_positions must contain one finite (x, y, z) position "
                f"per antenna, with at least two antennas; expected ({count}, 3)."
            )
        steps = np.diff(positions, axis=0)
        half_wavelength = _C / center_freq / 2.0
        if not np.allclose(
            steps, steps[0], rtol=1e-5, atol=half_wavelength * 1e-6
        ) or not np.isclose(np.linalg.norm(steps[0]), half_wavelength, rtol=1e-3, atol=0.0):
            raise DimensionError(
                "AngleFFT supports only half-wavelength uniform linear antenna_positions "
                "in antenna-axis order; use a geometry-aware estimator for other arrays."
            )

        # Zero-padded FFT along antenna dimension
        out = torch.fft.fft(data, n=self.num_angle_bins, dim=dim, norm="ortho")
        if self.fft_shift:
            out = torch.fft.fftshift(out, dim=dim)

        # Schema
        new_axes = list(x.axis_schema.axes)
        new_axes[dim] = "angle"
        meta_dict = dict(x.axis_schema.axis_metadata)
        meta_dict.pop(self.axis, None)
        meta_dict["angle"] = AxisMetadata("angle", "deg", "Angle bins")
        new_schema = AxisSchema(axes=tuple(new_axes), axis_metadata=meta_dict)

        # Metadata
        track_meta = is_tracking_meta()
        meta = x.metadata.copy()
        meta.drop_coords_for_axes([self.axis], "FFT replaces source axis")
        n = self.num_angle_bins
        angle_res_rad = 2.0 / n
        angle_res_deg = float(np.rad2deg(angle_res_rad))
        # Angle coordinates in degrees via arcsin mapping
        u = 2.0 * np.fft.fftfreq(n)
        if self.fft_shift:
            u = np.fft.fftshift(u)
        angle_coords = np.rad2deg(np.arcsin(np.clip(u, -1, 1)))
        meta.set_coord("angle", angle_coords, "deg")
        meta.extra["angle_resolution"] = angle_res_deg
        if track_meta:
            meta.add_transform(
                "AngleFFT",
                {"axis": self.axis, "num_angle_bins": n, "fft_shift": self.fft_shift},
            )

        return RadioTensor(out, new_schema, meta)


__all__ = ["AngleFFT", "DopplerFFT", "RangeFFT"]
