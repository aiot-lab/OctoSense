"""Frequency domain transforms (FFT, IFFT)."""

import time
from typing import Literal

import numpy as np
import torch

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.core.errors import DimensionError
from octosense.io.semantics.metadata import (
    CoordinateAxis,
    SamplingState,
    SignalMetadata,
)
from octosense.io.semantics.sampling import derive_sampling, resolve_sampling
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


def _fft(
    x: torch.Tensor,
    *,
    dim: int,
    norm: Literal["ortho", "forward", "backward"],
) -> torch.Tensor:
    result: torch.Tensor = torch.fft.fft(x, dim=dim, norm=norm)
    return result


def _ifft(
    x: torch.Tensor,
    *,
    dim: int,
    norm: Literal["ortho", "forward", "backward"],
) -> torch.Tensor:
    result: torch.Tensor = torch.fft.ifft(x, dim=dim, norm=norm)
    return result


@registered_operator(
    required_axes=[],
    description="FFT along time axis, produces freq axis output.",
)
class FFT(BaseTransform):
    """FFT transform for RadioTensor with time axis.

    Transforms time axis -> freq axis with metadata updates.
    """

    def __init__(
        self,
        axis_name: str = "time",
        norm: Literal["ortho", "forward", "backward"] = "ortho",
    ) -> None:
        """Configure the complex Fourier transform.

        Args:
            axis_name (str, optional): Source axis. Default: ``"time"``.
            norm (str, optional): PyTorch FFT normalization: ``"ortho"``, ``"forward"``,
                or ``"backward"``. Default: ``"ortho"``.
        """
        super().__init__()
        self.axis_name = axis_name
        self.norm = norm

    @property
    def input_contract(self) -> AxisContract:
        """Require complex data and a resolvable time-domain sampling grid."""
        return AxisContract(
            required_axes=[self.axis_name],
            dtype_constraint="complex",
            required_sampling={self.axis_name: "time"},
        )

    @property
    def output_contract(self) -> AxisContract:
        """Declare replacement of the selected axis by ``freq``."""
        return AxisContract(
            output_axes=["freq"],
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        # 1. Validate input
        """Transform the selected axis and replace it with ``freq``.

        Args:
            x (RadioTensor): Complex input with a known effective time-domain grid.

        Returns:
            RadioTensor: Complex data with unchanged sizes; the selected axis becomes
                ``freq`` at the same position. Metadata is copied, dependent source
                coordinates are invalidated, and unshifted frequency coordinates in Hz
                are created. Derived sampling provenance is retained even when history
                tracking is disabled; the acquisition sample rate is not overwritten.

        Raises:
            DimensionError: If input is not complex or violates the axis contract.
            MetadataError: If the effective sampling grid cannot be resolved.
        """
        if not x.dtype.is_complex:
            raise DimensionError(f"FFT requires complex dtype, got {x.dtype}")

        # 2. Resolve the effective grid independently of optional transform history.
        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        sampling = resolve_sampling(x, axis_name)

        # 3. Get axis dimension
        axis_dim = x.get_axis_index(axis_name)

        # 4. Apply FFT using the internal tensor kernel
        data_fft = _fft(
            x.as_tensor(),
            dim=axis_dim,
            norm=self.norm,
        )

        # 5. Update axis schema
        new_axes = list(x.axis_schema.axes)
        new_axes[axis_dim] = "freq"
        axis_metadata = dict(x.axis_schema.axis_metadata)
        axis_metadata.pop(axis_name, None)
        axis_metadata["freq"] = AxisMetadata(
            "freq",
            "Hz",
            "Frequency domain (after FFT)",
        )
        new_schema = AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

        # 6. Coordinate structure is independent of provenance tracking
        new_metadata = self._update_metadata_for_fft(
            x.metadata, axis_name, data_fft.shape[axis_dim], sampling
        )

        # 7. Create output RadioTensor
        return RadioTensor(
            data=data_fft,
            axis_schema=new_schema,
            metadata=new_metadata,
        )

    def _update_metadata_for_fft(
        self,
        metadata: SignalMetadata,
        axis_name: str,
        fft_size: int,
        sampling: SamplingState,
    ) -> SignalMetadata:
        # Use torch.fft.fftfreq to match unshifted FFT output
        sample_rate = sampling.require_rate_hz()
        freq_coords = torch.fft.fftfreq(fft_size, d=1.0 / sample_rate).cpu().numpy()

        # Create new metadata (copy Layer A and C, update Layer B)
        new_metadata = metadata.copy()

        # Remove old axis coordinate
        new_metadata.drop_coords_for_axes(
            (axis_name,), reason=f"{type(self).__name__}: replaced axis"
        )
        new_metadata.sampling.pop(axis_name, None)
        new_metadata.sampling["freq"] = derive_sampling(
            sampling,
            "FFT",
            rate_hz=sample_rate,
            origin_s=sampling.origin_s,
            domain="fourier",
            parameters={"axis": axis_name, "size": fft_size, "norm": self.norm},
        )

        # Update coordinate axes (Layer B)
        new_metadata.coords["freq"] = CoordinateAxis(
            axis_name="freq",
            values=freq_coords,
            unit="Hz",
        )

        # Append transform provenance (Layer C)
        if is_tracking_meta():
            new_metadata.transforms.append(
                TransformRecord(
                    name="FFT",
                    params={"axis_name": self.axis_name, "norm": self.norm},
                    timestamp=time.time(),
                )
            )

        return new_metadata


@registered_operator(
    required_axes=[],
    description="Inverse FFT along freq axis, produces time axis output.",
)
class InverseFFT(BaseTransform):
    """Inverse FFT transform for RadioTensor with freq axis."""

    def __init__(
        self,
        axis_name: str = "freq",
        norm: Literal["ortho", "forward", "backward"] = "ortho",
    ) -> None:
        """Configure the inverse complex Fourier transform.

        Args:
            axis_name (str, optional): Source axis. Default: ``"freq"``.
            norm (str, optional): PyTorch FFT normalization: ``"ortho"``, ``"forward"``,
                or ``"backward"``. Default: ``"ortho"``.
        """
        super().__init__()
        self.axis_name = axis_name
        self.norm = norm

    @property
    def input_contract(self) -> AxisContract:
        """Require complex data and a resolvable fourier-domain sampling grid."""
        return AxisContract(
            required_axes=[self.axis_name],
            dtype_constraint="complex",
            required_sampling={self.axis_name: "fourier"},
        )

    @property
    def output_contract(self) -> AxisContract:
        """Declare replacement of the selected axis by ``time``."""
        return AxisContract(
            output_axes=["time"],
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Transform the selected axis and replace it with ``time``.

        Args:
            x (RadioTensor): Complex input with a known effective fourier-domain grid.

        Returns:
            RadioTensor: Complex data with unchanged sizes; the selected axis becomes
                ``time`` at the same position. Metadata is copied, dependent source
                coordinates are invalidated, and time coordinates in seconds from the retained
                    origin
                are created. Derived sampling provenance is retained even when history
                tracking is disabled; the acquisition sample rate is not overwritten.

        Raises:
            DimensionError: If input is not complex or violates the axis contract.
            MetadataError: If the effective sampling grid cannot be resolved.
        """
        if not x.dtype.is_complex:
            raise DimensionError(f"InverseFFT requires complex dtype, got {x.dtype}")

        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        sampling = resolve_sampling(x, axis_name, domain="fourier")
        axis_dim = x.get_axis_index(axis_name)

        data_ifft = _ifft(
            x.as_tensor(),
            dim=axis_dim,
            norm=self.norm,
        )

        new_axes = list(x.axis_schema.axes)
        new_axes[axis_dim] = "time"
        axis_metadata = dict(x.axis_schema.axis_metadata)
        axis_metadata.pop(axis_name, None)
        axis_metadata["time"] = AxisMetadata(
            "time",
            "s",
            "Temporal samples (after IFFT)",
        )
        new_schema = AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

        new_metadata = self._update_metadata_for_ifft(
            x.metadata, axis_name, data_ifft.shape[axis_dim], sampling
        )

        return RadioTensor(
            data=data_ifft,
            axis_schema=new_schema,
            metadata=new_metadata,
        )

    def _update_metadata_for_ifft(
        self,
        metadata: SignalMetadata,
        axis_name: str,
        time_size: int,
        sampling: SamplingState,
    ) -> SignalMetadata:
        sample_rate = sampling.require_rate_hz()
        time_coords = (sampling.origin_s or 0.0) + np.arange(time_size) / sample_rate

        new_metadata = metadata.copy()

        new_metadata.drop_coords_for_axes((axis_name,), reason="InverseFFT: replaced axis")
        new_metadata.sampling.pop(axis_name, None)
        new_metadata.sampling["time"] = derive_sampling(
            sampling,
            "InverseFFT",
            rate_hz=sample_rate,
            origin_s=sampling.origin_s,
            domain="time",
            parameters={"axis": axis_name, "size": time_size, "norm": self.norm},
        )

        new_metadata.coords["time"] = CoordinateAxis(
            axis_name="time",
            values=time_coords,
            unit="s",
        )

        if is_tracking_meta():
            new_metadata.transforms.append(
                TransformRecord(
                    name="InverseFFT",
                    params={"axis_name": self.axis_name, "norm": self.norm},
                    timestamp=time.time(),
                )
            )

        return new_metadata


@registered_operator(
    required_axes=[],
    description="STFT along time axis, produces freq and frame axes.",
)
class STFT(BaseTransform):
    """STFT along a named axis, retaining other axes in their input order.

    The selected axis is removed and ``freq, frame`` are appended. For example,
    ``(time, antenna)`` becomes ``(antenna, freq, frame)``; frequency does not
    replace time at its original position.

    ``window`` accepts a torch.Tensor or None. None selects the default periodic
    Hann window; string window names are not supported.

    Query ``stft.expected_output_schema(input_rt).axes`` before execution to
    infer the axis layout without computing an STFT. After execution, inspect
    ``output.axis_schema.axes`` or ``output.get_axis_index("freq")`` instead of
    assuming dimension positions. Use ``ToImage(channel_axes=(...))`` to reorder
    and merge channels by name in the specified channel order. Retain the
    RadioTensor schema through these steps and call ``as_tensor()`` only at the
    model boundary, since a bare tensor does not carry axis semantics.
    """

    def __init__(
        self,
        axis_name: str = "time",
        n_fft: int = 256,
        hop_length: int | None = None,
        win_length: int | None = None,
        window: torch.Tensor | None = None,
        center: bool = True,
        pad_mode: str = "reflect",
        normalized: bool = False,
        onesided: bool | None = None,
    ) -> None:
        """Configure a short-time Fourier transform along a named axis.

        Args:
            axis_name (str, optional): Temporal axis. Default: ``"time"``.
            n_fft (int, optional): FFT size in samples. Default: ``256``.
            hop_length (int, optional): Frame spacing in samples. Default: ``n_fft // 4``.
            win_length (int, optional): Window length in samples. Default: ``n_fft``.
            window (torch.Tensor, optional): Window values, moved to input device and
                real dtype during execution. ``None`` creates a periodic Hann window.
            center (bool, optional): Pad to center the first frame on the first sample.
                Default: ``True``.
            pad_mode (str, optional): PyTorch padding mode. Default: ``"reflect"``.
            normalized (bool, optional): Enable PyTorch STFT normalization. Default: ``False``.
            onesided (bool, optional): Return nonnegative frequencies only. ``None``
                selects one-sided output for real data and two-sided output for complex data.

        Raises:
            TypeError: If the window is neither a tensor nor ``None``.
        """
        super().__init__()
        if window is not None and not isinstance(window, torch.Tensor):
            raise TypeError(
                "STFT window must be a torch.Tensor or None; use None for the default "
                "periodic Hann window (string names such as 'hann' are not supported)."
            )
        self.axis_name = axis_name
        self.n_fft = n_fft
        self.hop_length = hop_length
        self.win_length = win_length
        self.window = window
        self.center = center
        self.pad_mode = pad_mode
        self.normalized = normalized
        self.onesided = onesided

    @property
    def input_contract(self) -> AxisContract:
        """Require the selected axis and a known effective time-domain sampling grid."""
        return AxisContract(
            required_axes=[self.axis_name],
            required_sampling={self.axis_name: "time"},
        )

    @property
    def output_contract(self) -> AxisContract:
        """Remove the selected axis and append ``freq`` and ``frame`` axes."""
        return AxisContract(
            required_axes=[self.axis_name],
            remove_axes=[self.axis_name],
            add_axes=["freq", "frame"],
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        # 1. Early check: onesided=True with complex input is not supported
        """Compute complex spectra and attach frequency and frame-time coordinates.

        Args:
            x (RadioTensor): Real or complex signal with a known uniform effective
                sample rate on the selected axis.

        Returns:
            RadioTensor: Contiguous complex data shaped ``(*remaining_sizes, F, M)``.
                Remaining axes preserve input order, followed by ``freq, frame``.
                ``F`` is ``n_fft // 2 + 1`` for one-sided output, otherwise ``n_fft``.
                Frequency coordinates are in Hz; frame centers are in seconds, spaced
                by ``hop_length / effective_rate``. Metadata is copied and dependent
                source coordinates removed. Frame effective rate is derived; frequency
                sampling is marked unsuitable for ordinary ``InverseFFT``.

        Raises:
            DimensionError: If complex input requests one-sided output or axes are invalid.
            MetadataError: If effective sampling is unknown or inconsistent.
            RuntimeError: If window, FFT, or padding options are incompatible with the input.
        """
        if self.onesided is True and x.dtype.is_complex:
            raise DimensionError(
                "STFT with onesided=True is not supported for complex input. "
                "Complex signals require full-spectrum (two-sided) output. "
                "Fix: Use onesided=False or onesided=None (auto-detect)."
            )

        axis_name = x.axis_schema.resolve_axis_name(self.axis_name)
        sampling = resolve_sampling(x, axis_name)
        sample_rate = sampling.require_rate_hz()

        # 2. Move time axis to last
        axis_dim = x.get_axis_index(axis_name)
        data = x.as_tensor()
        if axis_dim != data.ndim - 1:
            perm = list(range(data.ndim))
            perm.pop(axis_dim)
            perm.append(axis_dim)
            data = data.permute(perm)

        # 3. Build window
        win_length = self.win_length or self.n_fft
        if self.window is None:
            window = torch.hann_window(win_length, device=data.device, dtype=data.real.dtype)
        else:
            window = self.window.to(device=data.device, dtype=data.real.dtype)

        hop_length = self.hop_length if self.hop_length is not None else self.n_fft // 4

        # Determine effective onesided: default to False for complex input and True for real input
        effective_onesided = (
            self.onesided if self.onesided is not None else (not x.dtype.is_complex)
        )

        # 4. Apply STFT
        leading_shape = data.shape[:-1]
        time_len = data.shape[-1]
        data_2d = data.reshape(-1, time_len)
        stft_out = torch.stft(
            data_2d,
            n_fft=self.n_fft,
            hop_length=hop_length,
            win_length=win_length,
            window=window,
            center=self.center,
            pad_mode=self.pad_mode,
            normalized=self.normalized,
            onesided=effective_onesided,
            return_complex=True,
        )
        if leading_shape:
            stft_out = stft_out.reshape(*leading_shape, stft_out.shape[-2], stft_out.shape[-1])
        else:
            stft_out = stft_out.reshape(stft_out.shape[-2], stft_out.shape[-1])
        stft_out = stft_out.contiguous()

        # 5. Update axis schema
        new_axes = [ax for ax in x.axis_schema.axes if ax != axis_name]
        new_axes.extend(["freq", "frame"])
        axis_metadata = {k: v for k, v in x.axis_schema.axis_metadata.items() if k != axis_name}
        axis_metadata["freq"] = AxisMetadata("freq", "Hz", "Frequency bins (STFT)")
        axis_metadata["frame"] = AxisMetadata("frame", "s", "Time frames (STFT)")
        new_schema = AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

        # 6. Update metadata coordinates
        new_metadata = x.metadata.copy()
        new_metadata.drop_coords_for_axes(
            (axis_name,), reason=f"{type(self).__name__}: replaced axis"
        )
        new_metadata.sampling.pop(axis_name, None)
        new_metadata.sampling["freq"] = derive_sampling(
            sampling,
            "STFT",
            rate_hz=None,
            origin_s=sampling.origin_s,
            domain="fourier",
            parameters={
                "axis": axis_name,
                "n_fft": self.n_fft,
                "hop_length": hop_length,
                "source_rate_hz": sample_rate,
                "onesided": effective_onesided,
            },
            reason="STFT windows require an inverse STFT contract, not ordinary InverseFFT",
        )

        if effective_onesided:
            freq_coords = torch.fft.rfftfreq(self.n_fft, d=1.0 / sample_rate).cpu().numpy()
        else:
            freq_coords = torch.fft.fftfreq(self.n_fft, d=1.0 / sample_rate).cpu().numpy()
        new_metadata.coords["freq"] = CoordinateAxis("freq", values=freq_coords, unit="Hz")

        frames = stft_out.shape[-1]
        frame_offset = 0.0 if self.center else (self.n_fft // 2) / sample_rate
        frame_origin = sampling.origin_s + frame_offset if sampling.origin_s is not None else None
        frame_start = (sampling.origin_s or 0.0) + frame_offset
        frame_times = frame_start + (np.arange(frames) * hop_length) / sample_rate
        new_metadata.coords["frame"] = CoordinateAxis("frame", values=frame_times, unit="s")
        new_metadata.sampling["frame"] = derive_sampling(
            sampling,
            "STFT.frames",
            rate_hz=sample_rate / hop_length,
            origin_s=frame_origin,
            domain="time",
            parameters={"hop_length": hop_length, "n_fft": self.n_fft, "center": self.center},
        )

        if is_tracking_meta():
            new_metadata.transforms.append(
                TransformRecord(
                    name="STFT",
                    params={
                        "axis_name": self.axis_name,
                        "n_fft": self.n_fft,
                        "hop_length": hop_length,
                        "win_length": win_length,
                        "center": self.center,
                        "pad_mode": self.pad_mode,
                        "normalized": self.normalized,
                        "onesided": effective_onesided,
                    },
                    timestamp=time.time(),
                )
            )

        return RadioTensor(data=stft_out, axis_schema=new_schema, metadata=new_metadata)


__all__ = ["FFT", "InverseFFT", "STFT"]
