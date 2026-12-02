"""Acoustic-specific transforms."""

import math
import time

import numpy as np
import torch

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.io.semantics.metadata import CoordinateAxis
from octosense.io.semantics.sampling import derive_sampling, resolve_sampling
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


@registered_operator(
    required_axes=["sample", "mic"],
    description="Delay-and-sum beamforming for microphone arrays.",
)
class AcousticBeamforming(BaseTransform):
    """Delay-and-sum beamforming for microphone arrays.

    Performs time-domain delay-and-sum beamforming given microphone positions
    and a target steering direction. This is a frequency-domain implementation
    using phase shifts.

    Input: (time, sample, mic) — multi-channel audio
    Output: (time, sample, angle) — steered beamformed output

    The mic axis is replaced by an angle axis representing steering directions.
    """

    def __init__(
        self,
        mic_positions: list[float] | None = None,
        angles_deg: list[float] | None = None,
        mic_spacing: float = 0.01,  # 1 cm default
        speed_of_sound: float = 343.0,
    ) -> None:
        """Configure frequency-domain delay-and-sum steering for a linear array.

        Args:
            mic_positions (list[float], optional): Microphone positions in meters along
                the array, one per microphone. Otherwise use equally spaced positions.
            angles_deg (list[float], optional): Steering angles in degrees. ``None`` or
                an empty list selects -90 through 90 degrees in 5-degree steps.
            mic_spacing (float, optional): Default microphone separation in meters.
                Default: ``0.01``.
            speed_of_sound (float, optional): Propagation speed in m/s. Default: ``343``.
        """
        super().__init__()
        # Default: linear array with 2 mics
        self.mic_positions = mic_positions
        self.mic_spacing = mic_spacing
        self.angles_deg = angles_deg or list(range(-90, 91, 5))
        self.speed_of_sound = speed_of_sound

    @property
    def input_contract(self) -> AxisContract:
        """Require sample and microphone axes with a known effective sample rate."""
        return AxisContract(
            required_axes=["sample", "mic"],
            required_sampling={"sample": "time"},
        )

    @property
    def output_contract(self) -> AxisContract:
        """Replace ``mic`` by the steering ``angle`` axis."""
        return AxisContract(
            remove_axes=["mic"],
            add_axes=["angle"],
        )

    def expected_output_schema(self, x: RadioTensor) -> AxisSchema:
        """Replace the microphone axis in place with angle metadata measured in degrees."""
        old_axes = list(x.axis_schema.axes)
        new_axes = ["angle" if ax == "mic" else ax for ax in old_axes]
        axis_metadata = {k: v for k, v in x.axis_schema.axis_metadata.items() if k != "mic"}
        axis_metadata["angle"] = AxisMetadata("angle", "deg", "Steering angle")
        return AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Sum phase-steered microphone spectra and reconstruct real waveforms.

        Args:
            x (RadioTensor): Real acoustic samples with ``sample`` and ``mic`` axes.

        Returns:
            RadioTensor: Contiguous float32 waveforms with microphone dimension replaced
                by the number of steering angles. The sum is not divided by microphone
                count. Metadata is copied, microphone-dependent coordinates invalidated,
                and degree-valued angle coordinates added. Effective sample rate is retained.

        Raises:
            MetadataError: If the effective sample grid cannot be resolved.
            RuntimeError: If input dtype or microphone geometry is incompatible.
        """

        sampling = resolve_sampling(x, "sample")
        sample_rate = sampling.require_rate_hz()

        data = x.as_tensor()
        sample_dim = x.get_axis_index("sample")
        mic_dim = x.get_axis_index("mic")
        n_mics = data.shape[mic_dim]
        n_samples = data.shape[sample_dim]

        # Determine mic positions
        if self.mic_positions is not None:
            positions = torch.tensor(self.mic_positions, dtype=torch.float32, device=data.device)
        else:
            positions = (
                torch.arange(n_mics, dtype=torch.float32, device=data.device) * self.mic_spacing
            )

        angles_rad = torch.tensor(
            [a * math.pi / 180.0 for a in self.angles_deg],
            dtype=torch.float32,
            device=data.device,
        )

        # FFT along sample axis for frequency-domain beamforming
        freqs = torch.fft.rfftfreq(n_samples, d=1.0 / sample_rate, device=data.device)
        data_fft = torch.fft.rfft(data, dim=sample_dim)

        # Build steering vectors: (n_angles, n_mics, n_freqs)
        # delay[a, m] = positions[m] * sin(angle[a]) / speed_of_sound
        delays = (
            torch.outer(torch.sin(angles_rad), positions) / self.speed_of_sound
        )  # (n_angles, n_mics)

        # Phase shift: exp(-j * 2*pi * f * delay)
        # steering: (n_angles, n_mics, n_freqs)
        steering = torch.exp(
            -1j * 2 * math.pi * delays.unsqueeze(-1) * freqs.unsqueeze(0).unsqueeze(0)
        ).to(torch.complex64)

        # Move mic and sample dims for einsum
        # data_fft shape: (..., sample_fft, ...) with mic_dim
        # Sum steering[angle, mic, freq] * data_fft[..., freq, mic] over microphones.

        # Move data to standard form: put mic last, sample(fft) second-to-last
        perm = list(range(data_fft.ndim))
        # Remove sample and mic dims
        remaining = [i for i in range(data_fft.ndim) if i not in (sample_dim, mic_dim)]
        # Rebuild: remaining + [sample_fft, mic]
        perm = remaining + [sample_dim, mic_dim]
        data_perm = data_fft.permute(perm)  # (..., freq, mic)

        leading_shape = data_perm.shape[:-2]
        n_freq = data_perm.shape[-2]
        data_flat = data_perm.reshape(-1, n_freq, n_mics)  # (batch, freq, mic)

        # Beamform: sum over mic, result: (batch, n_angles, freq)
        data_complex = data_flat.to(torch.complex64)
        # steering: (n_angles, n_mics, n_freq)
        # data_flat: (batch, n_freq, n_mics)
        # output: (batch, n_angles, n_freq)
        output = torch.einsum("amf,bfm->baf", steering, data_complex)

        # IFFT back to time domain: (batch, n_angles, sample)
        output_time = torch.fft.irfft(output, n=n_samples, dim=-1)

        # Reshape back to leading dims + (angle, sample)
        output_time = output_time.reshape(*leading_shape, len(self.angles_deg), n_samples)

        # Swap to (..., sample, angle) to match convention
        output_time = output_time.transpose(-2, -1)
        # Restore original dimension positions, with angle occupying mic's slot.
        inverse_perm = [perm.index(dim) for dim in range(len(perm))]
        output_time = output_time.permute(inverse_perm).contiguous()

        # Build new schema: replace mic with angle, keep order
        old_axes = list(x.axis_schema.axes)
        new_axes = ["angle" if ax == "mic" else ax for ax in old_axes]
        axis_metadata = {k: v for k, v in x.axis_schema.axis_metadata.items() if k != "mic"}
        axis_metadata["angle"] = AxisMetadata("angle", "deg", "Steering angle")
        new_schema = AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

        new_metadata = x.metadata.copy()
        new_metadata.sampling["sample"] = derive_sampling(
            sampling,
            "AcousticBeamforming",
            rate_hz=sample_rate,
            origin_s=sampling.origin_s,
        )
        new_metadata.drop_coords_for_axes(["mic"], "AcousticBeamforming consumes microphones")
        new_metadata.coords["angle"] = CoordinateAxis(
            "angle",
            values=np.array(self.angles_deg, dtype=np.float32),
            unit="deg",
        )

        if is_tracking_meta():
            new_metadata.transforms.append(
                TransformRecord(
                    name="AcousticBeamforming",
                    params={
                        "mic_spacing": self.mic_spacing,
                        "n_angles": len(self.angles_deg),
                        "speed_of_sound": self.speed_of_sound,
                    },
                    timestamp=time.time(),
                )
            )

        return RadioTensor(data=output_time, axis_schema=new_schema, metadata=new_metadata)


__all__ = ["AcousticBeamforming"]
