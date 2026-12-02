"""Source-faithful Widar3 G6CD preprocessing kernels for canonical adapters.

Uses only the approved cached CSI_Processed/DFS companions, never OctoSense.
"""

from __future__ import annotations

from typing import cast

import numpy as np
import torch

# SciPy is an optional runtime dependency in this repository and does not ship
# inline typing metadata in the supported environment.  Keep the untyped
# boundary local to these two source-faithful filter calls.
from scipy.signal import butter, filtfilt

from octosense.core.contracts import AxisContract
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


def _pad_middle(value: np.ndarray, length: int, axis: int = 0) -> np.ndarray:
    n = value.shape[axis]
    if n >= length:
        start = (n - length) // 2
        return np.take(value, range(start, start + length), axis=axis)
    shape = list(value.shape)
    shape[axis] = length
    result = np.zeros(shape, dtype=value.dtype)
    index = [slice(None)] * value.ndim
    index[axis] = slice(0, n)
    result[tuple(index)] = value
    return result


def clean_csi_source(csi: np.ndarray, sample_rate: int = 1000) -> np.ndarray:
    """RF-CRATE `preprocess_CSI` including its observed second-lowpass bug."""
    value = np.asarray(csi, dtype=np.complex128)
    if value.ndim != 4:
        raise ValueError(f"G6CD CSI needs [time,subc,rx,tx], got {value.shape}")
    norm = np.linalg.norm(value, ord=1, axis=1)
    value = value / norm[:, None, :, :]
    rx = value.shape[2]
    if rx == 1:
        cleaned = value
    elif rx == 2:
        cleaned = (value[:, :, 0, :] * np.conj(value[:, :, 1, :]))[:, :, None, :]
    else:
        cleaned = np.stack(
            [value[:, :, i, :] * np.conj(value[:, :, (i + 1) % rx, :]) for i in range(rx)], axis=2
        )
    low_a, low_b = butter(6, 60 / (sample_rate / 2), "low")
    for sub in range(cleaned.shape[1]):
        for r in range(cleaned.shape[2]):
            for tx in range(cleaned.shape[3]):
                cleaned[:, sub, r, tx] = filtfilt(low_a, low_b, cleaned[:, sub, r, tx])
                cleaned[:, sub, r, tx] = filtfilt(low_a, low_b, cleaned[:, sub, r, tx])
    return cast(np.ndarray, cleaned)


def rfnet_polar(value: np.ndarray, *, preprocessed: bool = True) -> torch.Tensor:
    """Convert Widar3 polar CSI to RFNet input.

    RF-CRATE loads ``CSI_Processed`` companions directly, so they must not be
    phase-cleaned a second time.  Raw CSI callers opt in explicitly.
    """
    csi = np.asarray(value)
    if csi.ndim != 4 or csi.shape[1:] != (30, 3, 1):
        raise ValueError(f"G6CD CSI needs [time,30,3,1], got {csi.shape}")
    if not preprocessed:
        csi = clean_csi_source(csi)
    # Match RF-CRATE Widar3_Dataset.load_csi's Torch complex kernels exactly.
    # NumPy abs/angle differs by complex64 ulps that remain input-tolerant but
    # amplify beyond the one-step RFNet gradient tolerance.
    num_frames, num_subcarriers, num_rx, num_tx = csi.shape
    padded_frames = max(num_frames, 2560)
    tensor = torch.tensor(csi).view(num_frames, num_subcarriers, num_rx * num_tx)
    tensor = torch.cat((torch.abs(tensor), torch.angle(tensor)), dim=-1)
    padded = torch.zeros(padded_frames, num_subcarriers, num_rx * num_tx * 2)
    padded[: tensor.shape[0], : tensor.shape[1], : tensor.shape[2] * 2] = tensor
    if padded_frames > 2560:
        start = (padded_frames - 2560) // 2
        padded = padded[start : start + 2560]
    else:
        padded = padded[:2560]
    result = padded.view(2560, -1)
    if tuple(result.shape) != (2560, 180):
        raise ValueError(f"G6CD RFNet requires [2560,180], got {tuple(result.shape)}")
    return result


def widargait_units_polar(value: np.ndarray, *, preprocessed: bool = True) -> torch.Tensor:
    """Match RF-CRATE WidarGait UniTS polar BLC preparation."""
    csi = np.asarray(value)
    if csi.ndim != 4 or csi.shape[1:] != (30, 3, 1):
        raise ValueError(f"WidarGait CSI needs [time,30,3,1], got {csi.shape}")
    if not preprocessed:
        csi = clean_csi_source(csi)
    frames, subcarriers, rx, tx = csi.shape
    padded_frames = max(frames, 3000)
    tensor = torch.tensor(csi).view(frames, subcarriers, rx * tx)
    polar = torch.cat((torch.abs(tensor), torch.angle(tensor)), dim=-1)
    padded = torch.zeros(padded_frames, subcarriers, rx * tx * 2)
    padded[: polar.shape[0], : polar.shape[1], : polar.shape[2]] = polar
    if padded_frames > 3000:
        start = (padded_frames - 3000) // 2
        padded = padded[start : start + 3000]
    result = padded.reshape(3000, -1)
    if tuple(result.shape) != (3000, 180):
        raise ValueError(f"WidarGait UniTS requires [3000,180], got {tuple(result.shape)}")
    return result


def resnet_dense_dfs(value: np.ndarray) -> torch.Tensor:
    """Convert a stored G6CD DFS companion to a ResNet amplitude image.

    Args:
        value (numpy.ndarray): Shape ``(time, 121, 30, 3, component)`` with at least
            80 time bins and one amplitude or two real/imaginary components.

    Returns:
        torch.Tensor: CPU float32 ``(90, 256, 121)`` after center-cropping or
            tail-padding to 256 bins and merging subcarrier/receiver channels.

    Raises:
        ValueError: If rank, source dimensions, time count, or component count is invalid.
    """
    raw = np.asarray(value)
    if raw.ndim != 5 or raw.shape[1:4] != (121, 30, 3):
        raise ValueError(f"G6CD DFS needs [time,121,30,3,2], got {raw.shape}")
    if raw.shape[0] < 80:
        raise ValueError("G6CD DFS source rejects time bins < 80")
    raw = _pad_middle(raw, 2560 // 10)
    if raw.shape[-1] == 2:
        raw = np.sqrt(raw[..., 0] ** 2 + raw[..., 1] ** 2)
    elif raw.shape[-1] == 1:
        raw = raw[..., 0]
    else:
        raise ValueError("G6CD DFS terminal axis must be 1 or 2")
    result = np.transpose(raw, (2, 3, 0, 1)).reshape(90, 256, 121).astype("float32")
    return torch.from_numpy(result)


def widar_dense_dfs_amplitude_image(
    value: torch.Tensor,
    *,
    target_time_bins: int,
) -> torch.Tensor:
    """Apply RF-CRATE's stored dense-DFS amplitude projection.

    ``value`` is the already-computed DFS companion, never raw CSI.  The
    source loader pads short sequences at the tail and takes a centered crop
    for long sequences before converting its real/imag terminal axis to
    amplitude and flattening ``subc`` and ``rx`` into 90 image channels.
    """

    if int(target_time_bins) <= 0:
        raise ValueError("target_time_bins must be positive")
    if value.ndim != 5 or tuple(value.shape[1:]) != (121, 30, 3, 2):
        raise ValueError(f"Widar dense DFS needs [time_bin,121,30,3,2], got {tuple(value.shape)}")
    time_bins = int(value.shape[0])
    if time_bins < 80:
        raise ValueError("Widar dense DFS source rejects time bins < 80")

    # Transcribe RF-CRATE's NumPy companion path, including its default
    # float64 padding for ``time_bins <= target`` and final float32 cast.  A
    # Torch float32 projection is input-close but is not one-step-equivalent
    # after the ResNet's BatchNorm/nonlinear path.
    device = value.device
    raw = np.ascontiguousarray(value.detach().cpu().numpy())
    target = int(target_time_bins)
    if time_bins <= target:
        padded = np.zeros((target, 121, 30, 3, 2))
        padded[:time_bins] = raw
    else:
        start = (time_bins - target) // 2
        padded = raw[start : start + target]
    amplitude = np.sqrt(padded[..., 0] ** 2 + padded[..., 1] ** 2)
    output = np.ascontiguousarray(
        np.transpose(amplitude, (2, 3, 0, 1)).reshape(90, target, 121).astype("float32")
    )
    return torch.from_numpy(output).to(device=device)


def _ordered_radio_numpy(sample: RadioTensor, axes: tuple[str, ...]) -> np.ndarray:
    """Read an unbatched RadioTensor in the source kernel's explicit axis order."""

    schema = sample.axis_schema
    if any(not schema.has_axis(axis) for axis in axes):
        raise ValueError(f"Widar3 G6CD source adapter needs axes {axes}, got {schema.axes}")
    permutation = tuple(schema.index(axis) for axis in axes)
    return sample.as_tensor().permute(permutation).detach().cpu().numpy()


def _project_g6cd_metadata(
    sample: RadioTensor, *, name: str, params: dict[str, object]
) -> SignalMetadata:
    metadata = sample.metadata.copy()
    metadata.drop_coords_for_axes(
        sample.axis_schema.axes, "Widar protocol redefines source coordinate axes"
    )
    if is_tracking_meta():
        metadata.add_transform(
            name,
            params,
            consumed_axes=list(sample.axis_schema.axes),
            produced_axes=(
                ["time", "feature"]
                if name.endswith("RFNetPolar")
                else ["channel", "height", "width"]
            ),
            derivation="RF-CRATE G6CD source-faithful companion representation.",
        )
    return metadata


@registered_operator(
    required_axes=["time", "subc", "rx", "tx"],
    description="Project preprocessed Widar3 G6CD CSI into RF-CRATE RFNet polar BLC features.",
)
class Widar3G6CDRFNetPolar(BaseTransform):
    """Use the approved CSI_Processed companion once to form [2560,180] polar features."""

    def __init__(self, *, preprocessed: bool = True) -> None:
        """Select whether CSI already contains the source preprocessing.

        Args:
            preprocessed (bool, optional): Skip repeated source cleaning for processed
                companions. ``False`` applies the source's L1/conjugate chain and its
                historical repeated low-pass stage at 1000 Hz. Default: ``True``.
        """
        super().__init__()
        self.preprocessed = bool(preprocessed)

    @property
    def input_contract(self) -> AxisContract:
        """Require complex time/subcarrier/RX/TX CSI."""
        return AxisContract(required_axes=["time", "subc", "rx", "tx"], dtype_constraint="complex")

    @property
    def output_contract(self) -> AxisContract:
        """Defer the time-feature layout to the output schema."""
        return AxisContract()

    def expected_output_schema(self, x: RadioTensor) -> AxisSchema:
        """Return the per-sample ``(time, feature)`` schema."""
        return AxisSchema(("time", "feature"))

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Convert source CSI into fixed-length amplitude/phase features.

        Args:
            x (RadioTensor): Complex CSI with 30 subcarriers, three RX, and one TX.

        Returns:
            RadioTensor: CPU float32 ``(2560, 180)``. Amplitude then wrapped phase
                in radians are concatenated per subcarrier. Frames are center-cropped
                or tail-padded. Conversion detaches through NumPy; metadata is copied
                and source coordinates and legacy subcarrier indices cleared.

        Raises:
            ValueError: If source dimensions do not match the protocol.
        """
        data = rfnet_polar(
            _ordered_radio_numpy(x, ("time", "subc", "rx", "tx")),
            preprocessed=self.preprocessed,
        )
        schema = AxisSchema(
            axes=("time", "feature"),
            axis_metadata={
                "time": AxisMetadata("time", description="G6CD padded/cropped CSI time index"),
                "feature": AxisMetadata("feature", description="G6CD amplitude then phase feature"),
            },
        )
        return RadioTensor(
            data=data,
            axis_schema=schema,
            metadata=_project_g6cd_metadata(
                x, name="Widar3G6CDRFNetPolar", params={"preprocessed": self.preprocessed}
            ),
        )


@registered_operator(
    required_axes=["time", "subc", "rx", "tx"],
    description="Project WidarGait CSI into RF-CRATE UniTS polar BLC features.",
)
class WidarGaitUnitsPolar(BaseTransform):
    """Use processed CSI to form the source ``[3000, 180]`` BLC tensor."""

    def __init__(self, *, preprocessed: bool = True) -> None:
        """Select whether CSI already contains the source preprocessing.

        Args:
            preprocessed (bool, optional): Skip repeated source cleaning for processed
                companions. ``False`` applies the source's L1/conjugate chain and its
                historical repeated low-pass stage at 1000 Hz. Default: ``True``.
        """
        super().__init__()
        self.preprocessed = bool(preprocessed)

    @property
    def input_contract(self) -> AxisContract:
        """Require complex time/subcarrier/RX/TX CSI."""
        return AxisContract(required_axes=["time", "subc", "rx", "tx"], dtype_constraint="complex")

    @property
    def output_contract(self) -> AxisContract:
        """Defer the time-feature layout to the output schema."""
        return AxisContract()

    def expected_output_schema(self, x: RadioTensor) -> AxisSchema:
        """Return the per-sample ``(time, feature)`` schema."""
        return AxisSchema(("time", "feature"))

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Convert source CSI into fixed-length amplitude/phase features.

        Args:
            x (RadioTensor): Complex CSI with 30 subcarriers, three RX, and one TX.

        Returns:
            RadioTensor: CPU float32 ``(3000, 180)``. Amplitude then wrapped phase
                in radians are concatenated per subcarrier. Frames are center-cropped
                or tail-padded. Conversion detaches through NumPy; metadata is copied
                and source coordinates and legacy subcarrier indices cleared.

        Raises:
            ValueError: If source dimensions do not match the protocol.
        """
        data = widargait_units_polar(
            _ordered_radio_numpy(x, ("time", "subc", "rx", "tx")),
            preprocessed=self.preprocessed,
        )
        schema = AxisSchema(
            axes=("time", "feature"),
            axis_metadata={
                "time": AxisMetadata("time", description="WidarGait padded/cropped CSI frame"),
                "feature": AxisMetadata(
                    "feature", description="WidarGait amplitude then phase feature"
                ),
            },
        )
        return RadioTensor(
            data=data,
            axis_schema=schema,
            metadata=_project_g6cd_metadata(
                x, name="WidarGaitUnitsPolar", params={"preprocessed": self.preprocessed}
            ),
        )


@registered_operator(
    required_axes=["time_bin", "freq_bin", "subc", "rx", "component"],
    description=(
        "Project stored RF-CRATE Widar dense DFS companions into "
        "source-faithful 90-channel amplitude images."
    ),
)
class WidarDenseDFSAmplitudeImage(BaseTransform):
    """Turn a stored [T,121,30,3,2] DFS companion into [90,T',121]."""

    def __init__(self, *, target_time_bins: int) -> None:
        """Set the stored-DFS image's temporal size.

        Args:
            target_time_bins (int): Positive output time-bin count; booleans are rejected.

        Raises:
            ValueError: If the target count is invalid.
        """
        super().__init__()
        if isinstance(target_time_bins, bool) or int(target_time_bins) <= 0:
            raise ValueError("target_time_bins must be a positive integer")
        self.target_time_bins = int(target_time_bins)

    @property
    def input_contract(self) -> AxisContract:
        """Require real stored-DFS time-bin/frequency-bin/subcarrier/RX/component axes."""
        return AxisContract(
            required_axes=["time_bin", "freq_bin", "subc", "rx", "component"],
            dtype_constraint="real",
        )

    @property
    def output_contract(self) -> AxisContract:
        """Defer channel/height/width layout to the output schema."""
        return AxisContract()

    def expected_output_schema(self, x: RadioTensor) -> AxisSchema:
        """Return ``(channel, height, width)`` for the amplitude image."""
        return AxisSchema(("channel", "height", "width"))

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Project a stored real/imaginary DFS companion into an amplitude image.

        Args:
            x (RadioTensor): Named stored DFS with ordered shape ``(T, 121, 30, 3, 2)``
                after permutation, where T is at least 80.

        Returns:
            RadioTensor: Float32 ``(90, target_time_bins, 121)`` on the source device.
                Processing detaches through CPU NumPy, so gradients are not retained.
                Short sequences are tail-padded and long sequences center-cropped.
                Metadata is copied and source coordinates and subcarrier indices cleared.

        Raises:
            ValueError: If the source shape or minimum time length is invalid.
        """
        required_axes = ("time_bin", "freq_bin", "subc", "rx", "component")
        schema = x.axis_schema
        permutation = tuple(schema.index(axis) for axis in required_axes)
        data = widar_dense_dfs_amplitude_image(
            x.as_tensor().permute(permutation),
            target_time_bins=self.target_time_bins,
        )
        output_schema = AxisSchema(
            axes=("channel", "height", "width"),
            axis_metadata={
                "channel": AxisMetadata(
                    "channel", description="Widar subcarrier × receiver channels"
                ),
                "height": AxisMetadata("height", description="Dense DFS time bins"),
                "width": AxisMetadata("width", description="Dense DFS frequency bins"),
            },
        )
        return RadioTensor(
            data=data,
            axis_schema=output_schema,
            metadata=_project_g6cd_metadata(
                x,
                name="WidarDenseDFSAmplitudeImage",
                params={"target_time_bins": self.target_time_bins},
            ),
        )


__all__ = [
    "WidarDenseDFSAmplitudeImage",
    "Widar3G6CDRFNetPolar",
    "WidarGaitUnitsPolar",
    "clean_csi_source",
    "resnet_dense_dfs",
    "rfnet_polar",
    "widargait_units_polar",
    "widar_dense_dfs_amplitude_image",
]
