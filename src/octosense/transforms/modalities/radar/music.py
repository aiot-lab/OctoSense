"""Parametric RF spectrum estimation transforms."""

from __future__ import annotations

import time
from typing import Literal

import numpy as np
import torch

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract, MetadataRequirement
from octosense.core.errors import DimensionError, MetadataError
from octosense.io.semantics.metadata import CoordinateAxis
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor, is_tracking_meta
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator

_C = 299_792_458.0


@registered_operator(
    required_axes=[],
    description="Estimate AoA/ToF pseudo-spectra with MUSIC subspace decomposition.",
)
class MUSICSpectrum(BaseTransform):
    """Estimate 1D MUSIC pseudo-spectra for AoA or ToF."""

    def __init__(
        self,
        *,
        mode: Literal["aoa", "tof"] = "aoa",
        sensor_axis: str | None = None,
        snapshot_axis: str = "time",
        num_sources: int = 1,
        num_scan_bins: int = 181,
        aoa_scan_range_deg: tuple[float, float] = (-90.0, 90.0),
        tof_scan_range_s: tuple[float, float] = (0.0, 200e-9),
    ) -> None:
        """Configure a one-dimensional MUSIC scan over angle or propagation delay.

        Args:
            mode (str, optional): ``"aoa"`` or ``"tof"``. Default: ``"aoa"``.
            sensor_axis (str, optional): Array axis; defaults to RX for AoA or subcarrier
                for ToF. Must differ from the snapshot axis.
            snapshot_axis (str, optional): Repeated observations. Default: ``"time"``.
            num_sources (int, optional): Signal-subspace dimension, smaller than sensor
                count. Default: ``1``.
            num_scan_bins (int, optional): Number of inclusive scan points. Default: ``181``.
            aoa_scan_range_deg (tuple[float, float], optional): AoA limits in degrees.
                Default: ``(-90, 90)``.
            tof_scan_range_s (tuple[float, float], optional): Delay limits in seconds.
                Default: ``(0, 200e-9)``.

        Note:
            Callers must supply a supported mode, nonnegative source count, and positive
            scan-bin count. The constructor does not validate these requirements. Any
            mode other than ``"aoa"`` follows the ToF branch; execution only checks the
            upper source-count bound against the number of sensors.
        """
        super().__init__()
        self.mode = mode
        self.sensor_axis = sensor_axis or ("rx" if mode == "aoa" else "subc")
        self.snapshot_axis = snapshot_axis
        self.num_sources = num_sources
        self.num_scan_bins = num_scan_bins
        self.aoa_scan_range_deg = aoa_scan_range_deg
        self.tof_scan_range_s = tof_scan_range_s

    @property
    def input_contract(self) -> AxisContract:
        """Require complex snapshots and sensors, plus geometry/RF metadata for the scan mode."""
        required_meta: list[MetadataRequirement] = []
        required_extra_fields: list[str] = []
        if self.mode == "aoa":
            required_meta.append(MetadataRequirement("center_freq", "physical", required=True))
            required_extra_fields.append("antenna_positions")
        else:
            required_meta.append(
                MetadataRequirement("subcarrier_spacing", "physical", required=True)
            )
        return AxisContract(
            required_axes=[self.snapshot_axis, self.sensor_axis],
            dtype_constraint="complex",
            required_metadata=required_meta,
            required_extra_fields=required_extra_fields,
        )

    @property
    def output_contract(self) -> AxisContract:
        """Consume snapshot and sensor axes and append ``aoa_bin`` or ``tof_bin``."""
        output_axis = "aoa_bin" if self.mode == "aoa" else "tof_bin"
        return AxisContract(
            remove_axes=[self.snapshot_axis, self.sensor_axis],
            add_axes=[output_axis],
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Estimate an unnormalized MUSIC pseudo-spectrum from the noise eigenspace.

        Args:
            x (RadioTensor): Complex samples with at least two snapshots. AoA uses the
                first column of antenna positions shaped ``(num_sensors, D)`` with D at
                least one, measured in meters, and center frequency in Hz;
                ToF uses subcarrier indices times subcarrier spacing in Hz.

        Returns:
            RadioTensor: Float32 data shaped ``(*remaining_sizes, num_scan_bins)``.
                Copied metadata includes scan coordinates in degrees or seconds and
                invalidates coordinates depending on consumed sensor/snapshot axes.

        Raises:
            DimensionError: If input is not complex, snapshots are insufficient,
                source count reaches sensor count, or the antenna-position row count or
                subcarrier-index count differs from the sensor count.
            MetadataError: If steering metadata is unavailable.
            ValueError: If snapshot and sensor axes are the same.
            IndexError: If antenna positions have insufficient rank or no first column.
        """
        if not x.dtype.is_complex:
            raise DimensionError(f"MUSICSpectrum requires complex dtype, got {x.dtype}")
        if self.sensor_axis == self.snapshot_axis:
            raise ValueError("sensor_axis and snapshot_axis must be different")

        sensor_idx = x.get_axis_index(self.sensor_axis)
        snapshot_idx = x.get_axis_index(self.snapshot_axis)
        axis_names = list(x.axis_schema.axes)
        remaining = [idx for idx in range(len(axis_names)) if idx not in {sensor_idx, snapshot_idx}]
        perm = remaining + [snapshot_idx, sensor_idx]
        data = x.as_tensor().permute(perm).contiguous()
        snapshots = int(data.shape[-2])
        num_sensors = int(data.shape[-1])
        if snapshots < 2:
            raise DimensionError("MUSICSpectrum requires at least 2 snapshots")
        if self.num_sources >= num_sensors:
            raise DimensionError("num_sources must be smaller than the sensor-axis size")

        flat = data.reshape(-1, snapshots, num_sensors)
        # Each snapshot is a sensor vector in the last dimension. Complex
        # covariance must preserve that orientation: R = X^T X* / N.
        cov = flat.transpose(-1, -2) @ flat.conj() / float(snapshots)
        eigvals, eigvecs = torch.linalg.eigh(cov)
        noise_dim = num_sensors - self.num_sources
        noise_space = eigvecs[..., :noise_dim]

        if self.mode == "aoa":
            scan_values = torch.linspace(
                self.aoa_scan_range_deg[0],
                self.aoa_scan_range_deg[1],
                self.num_scan_bins,
                dtype=torch.float32,
                device=flat.device,
            )
            steering = self._build_aoa_steering(x, num_sensors, scan_values, flat.device)
            output_axis = "aoa_bin"
            output_unit = "deg"
            output_values = scan_values.detach().cpu().numpy().astype(np.float64, copy=False)
        else:
            scan_values = torch.linspace(
                self.tof_scan_range_s[0],
                self.tof_scan_range_s[1],
                self.num_scan_bins,
                dtype=torch.float32,
                device=flat.device,
            )
            steering = self._build_tof_steering(x, num_sensors, scan_values, flat.device)
            output_axis = "tof_bin"
            output_unit = "s"
            output_values = scan_values.detach().cpu().numpy().astype(np.float64, copy=False)

        noise_projection = noise_space @ noise_space.conj().transpose(-1, -2)
        a = steering.unsqueeze(0).expand(flat.shape[0], -1, -1)
        numerator = torch.einsum("bfs,bst,bft->bf", a.conj(), noise_projection, a).real
        spectrum = (1.0 / numerator.clamp_min(1e-8)).reshape(
            *data.shape[:-2],
            self.num_scan_bins,
        )

        new_axes = [axis_names[idx] for idx in remaining] + [output_axis]
        axis_metadata = {
            key: value for key, value in x.axis_schema.axis_metadata.items() if key in new_axes
        }
        axis_metadata[output_axis] = AxisMetadata(
            output_axis,
            output_unit,
            "MUSIC pseudo-spectrum scan bins",
        )

        metadata = x.metadata.copy()
        metadata.drop_coords_for_axes(
            [self.sensor_axis, self.snapshot_axis],
            "MUSICSpectrum consumes sensor and snapshot axes",
        )
        metadata.coords[output_axis] = CoordinateAxis(
            output_axis,
            values=output_values,
            unit=output_unit,
        )
        if is_tracking_meta():
            metadata.transforms.append(
                TransformRecord(
                    name="MUSICSpectrum",
                    params={
                        "mode": self.mode,
                        "sensor_axis": self.sensor_axis,
                        "snapshot_axis": self.snapshot_axis,
                        "num_sources": self.num_sources,
                        "num_scan_bins": self.num_scan_bins,
                    },
                    timestamp=time.time(),
                )
            )
        return RadioTensor(
            data=spectrum.float(),
            axis_schema=AxisSchema(tuple(new_axes), axis_metadata=axis_metadata),
            metadata=metadata,
        )

    def _build_aoa_steering(
        self,
        x: RadioTensor,
        num_sensors: int,
        scan_values_deg: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        antenna_positions = x.metadata.extra.get("antenna_positions")
        if antenna_positions is None:
            raise MetadataError(
                "MUSICSpectrum(mode='aoa') requires metadata.extra['antenna_positions']"
            )
        positions = torch.as_tensor(antenna_positions, dtype=torch.float32, device=device)
        if positions.shape[0] != num_sensors:
            raise DimensionError(
                "Antenna geometry length must match the selected sensor axis size for MUSIC AoA"
            )
        if x.metadata.center_freq is None:
            raise ValueError("MUSICSpectrum requires center_freq in Hz for angle of arrival")
        wavelength = _C / float(x.metadata.center_freq)
        theta = torch.deg2rad(scan_values_deg)
        x_pos = positions[:, 0]
        phase = 2.0 * np.pi / wavelength * torch.sin(theta).unsqueeze(-1) * x_pos.unsqueeze(0)
        return torch.exp(-1j * phase.to(torch.float32)).to(torch.complex64)

    def _build_tof_steering(
        self,
        x: RadioTensor,
        num_sensors: int,
        scan_values_s: torch.Tensor,
        device: torch.device,
    ) -> torch.Tensor:
        subc_coord = x.metadata.get_coord(self.sensor_axis)
        if (
            subc_coord is not None
            and subc_coord.values is not None
            and subc_coord.unit == "Hz"
            and len(subc_coord.values) == num_sensors
        ):
            freq_offsets = torch.as_tensor(subc_coord.values, dtype=torch.float32, device=device)
        else:
            spacing = x.metadata.subcarrier_spacing
            if spacing is None:
                raise MetadataError(
                    "MUSICSpectrum(mode='tof') requires metadata.subcarrier_spacing"
                )
            indices = x.metadata.subcarrier_indices
            if len(indices) != num_sensors:
                raise DimensionError(
                    "subcarrier_indices length must match the selected sensor axis size "
                    "for MUSIC ToF"
                )
            freq_offsets = torch.as_tensor(indices, dtype=torch.float32, device=device) * float(
                spacing
            )
        phase = 2.0 * np.pi * scan_values_s.unsqueeze(-1) * freq_offsets.unsqueeze(0)
        return torch.exp(-1j * phase.to(torch.float32)).to(torch.complex64)


__all__ = ["MUSICSpectrum"]
