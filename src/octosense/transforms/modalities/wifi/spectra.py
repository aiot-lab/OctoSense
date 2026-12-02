"""WiFi spectral operators."""

import time

import numpy as np
import torch
import torch.nn.functional as F

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.io.semantics.metadata import CoordinateAxis
from octosense.io.semantics.sampling import derive_sampling, resolve_sampling
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


@registered_operator(
    required_axes=[],
    description="Compute temporal autocorrelation spectra over lag.",
)
class AutocorrelationSpectrum(BaseTransform):
    """Compute autocorrelation over a named time axis and emit a lag spectrum."""

    def __init__(
        self,
        axis_name: str = "time",
        *,
        max_lag: int | None = None,
        normalized: bool = True,
        value: str = "real",
    ) -> None:
        """Configure nonnegative-lag autocorrelation of a scalar projection.

        Args:
            axis_name (str, optional): Temporal axis. Default: ``"time"``.
            max_lag (int, optional): Largest lag in samples, clipped to length minus one.
                ``None`` retains all nonnegative lags; supply a nonnegative value.
            normalized (bool, optional): Divide by zero-lag energy clamped at ``1e-8``.
                Default: ``True``.
            value (str, optional): Complex-input projection: magnitude, real, or imag.
                Real input is unchanged apart from float32 conversion. Default: ``"real"``.

        Raises:
            ValueError: If the projection name is unsupported.
        """
        super().__init__()
        if value not in {"magnitude", "real", "imag"}:
            raise ValueError(f"Unsupported ACF projection '{value}'")
        self.axis_name = axis_name
        self.max_lag = max_lag
        self.normalized = normalized
        self.value = value

    @property
    def input_contract(self) -> AxisContract:
        """Require the temporal axis and a known effective time-domain sample rate."""
        return AxisContract(
            required_axes=[self.axis_name],
            required_sampling={self.axis_name: "time"},
        )

    @property
    def output_contract(self) -> AxisContract:
        """Remove the temporal axis and append ``lag``."""
        return AxisContract(remove_axes=[self.axis_name], add_axes=["lag"])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Compute zero-padded FFT autocorrelation without subtracting the mean.

        Args:
            x (RadioTensor): Signal on a known uniform temporal grid.

        Returns:
            RadioTensor: Contiguous float32 data shaped ``(*remaining_sizes, max_lag + 1)``.
                Lag is appended after remaining axes. Metadata is copied; lag coordinates
                are in seconds with zero origin and the source effective rate. Source
                temporal coordinates are invalidated; acquisition rate is unchanged.

        Raises:
            MetadataError: If the effective sampling grid cannot be resolved.
        """
        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        sampling = resolve_sampling(x, axis_name)

        axis_idx = x.get_axis_index(self.axis_name)
        data = x.as_tensor()
        if torch.is_complex(data):
            if self.value == "magnitude":
                data = data.abs().float()
            elif self.value == "real":
                data = data.real.float()
            else:
                data = data.imag.float()
        else:
            data = data.float()

        data = data.movedim(axis_idx, -1).contiguous()
        time_len = int(data.shape[-1])
        max_lag = time_len - 1 if self.max_lag is None else min(self.max_lag, time_len - 1)
        fft_len = 1
        while fft_len < 2 * time_len:
            fft_len *= 2

        flat = data.reshape(-1, time_len)
        spectrum = torch.fft.rfft(flat, n=fft_len, dim=-1)
        acf = torch.fft.irfft(spectrum.conj() * spectrum, n=fft_len, dim=-1)[..., : max_lag + 1]
        if self.normalized:
            denom = acf[..., :1].clamp_min(1e-8)
            acf = acf / denom
        acf = acf.reshape(*data.shape[:-1], max_lag + 1).contiguous()

        axis_names = list(x.axis_schema.axes)
        new_axes = [ax for ax in axis_names if ax != axis_name] + ["lag"]
        axis_metadata = {
            ax: meta for ax, meta in x.axis_schema.axis_metadata.items() if ax != axis_name
        }
        axis_metadata["lag"] = AxisMetadata("lag", "s", "Autocorrelation lag")

        metadata = x.metadata.copy()
        metadata.drop_coords_for_axes([axis_name], "Spectral projection replaces source axis")
        metadata.sampling.pop(axis_name, None)
        metadata.sampling["lag"] = derive_sampling(
            sampling,
            "AutocorrelationSpectrum",
            rate_hz=sampling.rate_hz,
            origin_s=0.0,
        )
        lag_values = np.arange(max_lag + 1, dtype=np.float64) / sampling.require_rate_hz()
        metadata.coords["lag"] = CoordinateAxis("lag", values=lag_values, unit="s")
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="AutocorrelationSpectrum",
                    params={
                        "axis_name": self.axis_name,
                        "max_lag": self.max_lag,
                        "normalized": self.normalized,
                        "value": self.value,
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(
            data=acf.float(),
            axis_schema=AxisSchema(tuple(new_axes), axis_metadata=axis_metadata),
            metadata=metadata,
        )


@registered_operator(
    required_axes=[],
    description="Compute a wavelet scalogram over pseudo-frequency and time.",
)
class WaveletScalogram(BaseTransform):
    """Compute a Morlet-style scalogram along a named time axis."""

    def __init__(
        self,
        axis_name: str = "time",
        *,
        num_frequencies: int = 32,
        min_frequency_hz: float = 1.0,
        max_frequency_hz: float | None = None,
        wavelet_cycles: float = 6.0,
        value: str = "real",
    ) -> None:
        """Configure Gaussian-windowed sine/cosine filters on a logarithmic frequency grid.

        Args:
            axis_name (str, optional): Temporal axis. Default: ``"time"``.
            num_frequencies (int, optional): Number of pseudo-frequency bins. Default: ``32``.
            min_frequency_hz (float, optional): Lowest positive frequency in Hz. Default: ``1``.
            max_frequency_hz (float, optional): Highest frequency in Hz, clipped to Nyquist.
                ``None`` uses the effective Nyquist frequency.
            wavelet_cycles (float, optional): Controls Gaussian temporal width.
                Default: ``6``.
            value (str, optional): Complex-input projection: magnitude, real, or imag.
                Real input is only converted to float32. Default: ``"real"``.

        Raises:
            ValueError: If the projection name is unsupported.
        """
        super().__init__()
        if value not in {"magnitude", "real", "imag"}:
            raise ValueError(f"Unsupported wavelet projection '{value}'")
        self.axis_name = axis_name
        self.num_frequencies = num_frequencies
        self.min_frequency_hz = min_frequency_hz
        self.max_frequency_hz = max_frequency_hz
        self.wavelet_cycles = wavelet_cycles
        self.value = value

    @property
    def input_contract(self) -> AxisContract:
        """Require a temporal axis and a known effective time-domain sampling grid."""
        return AxisContract(
            required_axes=[self.axis_name],
            required_sampling={self.axis_name: "time"},
        )

    @property
    def output_contract(self) -> AxisContract:
        """Replace the temporal axis by trailing ``pseudo_freq`` and ``frame`` axes."""
        return AxisContract(remove_axes=[self.axis_name], add_axes=["pseudo_freq", "frame"])

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Convolve projected data with Morlet-style quadrature filters.

        Args:
            x (RadioTensor): Signal with a resolvable effective temporal grid.

        Returns:
            RadioTensor: Contiguous float32 magnitudes shaped
                ``(*remaining_sizes, num_frequencies, source_time_length)``. Copied
                metadata includes logarithmic pseudo-frequencies in Hz and frame times
                in seconds. Compatible source second-valued coordinates are preserved;
                otherwise times derive from effective rate and origin.

        Raises:
            ValueError: If the requested frequency interval is invalid after Nyquist clipping.
            MetadataError: If effective sampling cannot be resolved.
        """
        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        sampling = resolve_sampling(x, axis_name)
        sample_rate = sampling.require_rate_hz()
        nyquist = float(sample_rate) / 2.0
        max_freq = nyquist if self.max_frequency_hz is None else min(self.max_frequency_hz, nyquist)
        if self.min_frequency_hz <= 0 or max_freq <= self.min_frequency_hz:
            raise ValueError("WaveletScalogram requires 0 < min_frequency_hz < max_frequency_hz")

        axis_idx = x.get_axis_index(self.axis_name)
        data = x.as_tensor()
        if torch.is_complex(data):
            if self.value == "magnitude":
                data = data.abs().float()
            elif self.value == "real":
                data = data.real.float()
            else:
                data = data.imag.float()
        else:
            data = data.float()

        data = data.movedim(axis_idx, -1).contiguous()
        time_len = int(data.shape[-1])
        flat = data.reshape(-1, 1, time_len)
        freq_values = np.geomspace(
            float(self.min_frequency_hz),
            float(max_freq),
            self.num_frequencies,
            dtype=np.float64,
        )
        freqs = torch.from_numpy(freq_values).to(device=flat.device, dtype=torch.float32)
        responses: list[torch.Tensor] = []
        for freq in freqs.tolist():
            sigma_t = self.wavelet_cycles / (2.0 * np.pi * float(freq))
            half_width = max(1, int(round(4.0 * sigma_t * float(sample_rate))))
            t = torch.arange(-half_width, half_width + 1, device=flat.device, dtype=torch.float32)
            t = t / float(sample_rate)
            envelope = torch.exp(-0.5 * (t / sigma_t) ** 2)
            kernel_cos = torch.cos(2.0 * np.pi * float(freq) * t) * envelope
            kernel_sin = torch.sin(2.0 * np.pi * float(freq) * t) * envelope
            kernel_cos = F.normalize(kernel_cos, p=1.0, dim=0, eps=1e-8).view(1, 1, -1)
            kernel_sin = F.normalize(kernel_sin, p=1.0, dim=0, eps=1e-8).view(1, 1, -1)
            resp_cos = F.conv1d(flat, kernel_cos, padding=kernel_cos.shape[-1] // 2)
            resp_sin = F.conv1d(flat, kernel_sin, padding=kernel_sin.shape[-1] // 2)
            responses.append(torch.hypot(resp_cos, resp_sin).squeeze(1))

        scalogram = torch.stack(responses, dim=1)
        scalogram = scalogram.reshape(*data.shape[:-1], self.num_frequencies, time_len).contiguous()

        axis_names = list(x.axis_schema.axes)
        new_axes = [ax for ax in axis_names if ax != axis_name] + ["pseudo_freq", "frame"]
        axis_metadata = {
            ax: meta for ax, meta in x.axis_schema.axis_metadata.items() if ax != axis_name
        }
        axis_metadata["pseudo_freq"] = AxisMetadata(
            "pseudo_freq",
            "Hz",
            "Wavelet pseudo-frequency bins",
        )
        axis_metadata["frame"] = AxisMetadata("frame", "s", "Wavelet time frames")

        metadata = x.metadata.copy()
        metadata.drop_coords_for_axes([axis_name], "Spectral projection replaces source axis")
        metadata.sampling.pop(axis_name, None)
        metadata.sampling["frame"] = derive_sampling(
            sampling,
            "WaveletScalogram",
            rate_hz=sample_rate,
            origin_s=sampling.origin_s,
        )
        metadata.coords["pseudo_freq"] = CoordinateAxis(
            "pseudo_freq",
            values=freq_values,
            unit="Hz",
        )
        time_coord = x.metadata.get_coord(axis_name)
        if (
            time_coord is not None
            and time_coord.values is not None
            and time_coord.dims == (axis_name,)
            and time_coord.unit == "s"
        ):
            frame_values = np.asarray(time_coord.values, dtype=np.float64)
        else:
            frame_values = (sampling.origin_s or 0.0) + (
                np.arange(time_len, dtype=np.float64) / sample_rate
            )
        metadata.coords["frame"] = CoordinateAxis("frame", values=frame_values, unit="s")
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="WaveletScalogram",
                    params={
                        "axis_name": self.axis_name,
                        "num_frequencies": self.num_frequencies,
                        "min_frequency_hz": self.min_frequency_hz,
                        "max_frequency_hz": max_freq,
                        "wavelet_cycles": self.wavelet_cycles,
                        "value": self.value,
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(
            data=scalogram.float(),
            axis_schema=AxisSchema(tuple(new_axes), axis_metadata=axis_metadata),
            metadata=metadata,
        )


__all__ = ["AutocorrelationSpectrum", "WaveletScalogram"]
