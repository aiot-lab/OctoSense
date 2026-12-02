"""mmWave board and geometry profiles."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import NotRequired, TypedDict

from octosense.io.readers._sidecars import load_reader_definition_bundle

_C = 299_792_458.0
_CONFIG = load_reader_definition_bundle("mmwave", "ti_dca1000").device_config
_PRESETS = _CONFIG["presets"]
_DEFAULT_RADAR_CONFIG = _CONFIG["default_radar_config"]


class _RadarFields(TypedDict):
    num_tx: int
    num_rx: int
    num_adc_samples: int
    num_chirps_per_frame: int
    num_frames: NotRequired[int]
    sample_rate: NotRequired[float | None]
    center_freq: NotRequired[float | None]
    bandwidth: NotRequired[float | None]
    chirp_period: NotRequired[float | None]


class _RadarPayload(_RadarFields):
    antenna_positions: NotRequired[Sequence[Sequence[float]] | None]


class _RadarPreset(_RadarPayload):
    virtual_array_center_freq_hz: NotRequired[float]
    virtual_array_count: NotRequired[int]


def _physical_value(value: float | None, name: str) -> float:
    return float(_DEFAULT_RADAR_CONFIG[name]) if value is None else value


def build_linear_antenna_positions(
    center_freq_hz: float,
    count: int,
    speed_of_light_mps: float = _C,
) -> tuple[tuple[float, float, float], ...]:
    """Place antenna elements on the x axis at half-wavelength spacing.

    Args:
        center_freq_hz (float): Carrier frequency in Hz; must be nonzero.
        count (int): Number of elements. Nonpositive counts produce an empty tuple.
        speed_of_light_mps (float): Propagation speed in meters per second.

    Returns:
        tuple: ``count`` Cartesian ``(x, y, z)`` positions in meters, starting
        at the origin. No physical-validity checks are performed.

    Raises:
        ZeroDivisionError: If the carrier frequency is zero.
    """
    spacing = speed_of_light_mps / center_freq_hz / 2.0
    return tuple((idx * spacing, 0.0, 0.0) for idx in range(count))


@dataclass(frozen=True, init=False)
class RadarConfig:
    """Describe the acquisition geometry and timing of an FMCW radar capture.

    Args:
        num_tx (int): Positive transmitter count.
        num_rx (int): Positive receiver count.
        num_adc_samples (int): Positive number of ADC samples per chirp.
        num_chirps_per_frame (int): Positive number of chirp loops per frame.
        num_frames (int): Frame count used for expected file-size calculations.
            Defaults to the reader-sidecar setting.
        sample_rate (float, optional): ADC sampling rate in Hz.
        center_freq (float, optional): Carrier frequency in Hz.
        bandwidth (float, optional): FMCW sweep bandwidth in Hz.
        chirp_period (float, optional): Chirp period in seconds.
        antenna_positions (tuple, optional): Virtual antenna ``(x, y, z)``
            positions in meters, with ``num_tx * num_rx`` entries.

    Raises:
        ValueError: If ``num_tx``, ``num_rx``, ``num_adc_samples``,
            ``num_chirps_per_frame``, or physical parameters are not positive,
            or the antenna-position count is inconsistent.

    Note:
        ``num_frames`` is checked when calculating expected file size, rather
        than during construction.

        Omitted physical parameters use the TI DCA1000 reader's configured
        defaults. These defaults describe a profile, not a measurement inferred
        from a data file.
    """

    num_tx: int
    num_rx: int
    num_adc_samples: int
    num_chirps_per_frame: int
    num_frames: int
    sample_rate: float
    center_freq: float
    bandwidth: float
    chirp_period: float
    antenna_positions: tuple[tuple[float, ...], ...] | None

    def __init__(
        self,
        num_tx: int,
        num_rx: int,
        num_adc_samples: int,
        num_chirps_per_frame: int,
        num_frames: int = int(_DEFAULT_RADAR_CONFIG["num_frames"]),
        sample_rate: float | None = None,
        center_freq: float | None = None,
        bandwidth: float | None = None,
        chirp_period: float | None = None,
        antenna_positions: tuple[tuple[float, ...], ...] | None = None,
    ) -> None:
        object.__setattr__(self, "num_tx", num_tx)
        object.__setattr__(self, "num_rx", num_rx)
        object.__setattr__(self, "num_adc_samples", num_adc_samples)
        object.__setattr__(self, "num_chirps_per_frame", num_chirps_per_frame)
        object.__setattr__(self, "num_frames", num_frames)
        object.__setattr__(self, "sample_rate", _physical_value(sample_rate, "sample_rate"))
        object.__setattr__(self, "center_freq", _physical_value(center_freq, "center_freq"))
        object.__setattr__(self, "bandwidth", _physical_value(bandwidth, "bandwidth"))
        object.__setattr__(self, "chirp_period", _physical_value(chirp_period, "chirp_period"))
        object.__setattr__(self, "antenna_positions", antenna_positions)
        if self.num_tx <= 0:
            raise ValueError(f"num_tx must be > 0, got {self.num_tx}")
        if self.num_rx <= 0:
            raise ValueError(f"num_rx must be > 0, got {self.num_rx}")
        if self.num_adc_samples <= 0:
            raise ValueError(f"num_adc_samples must be > 0, got {self.num_adc_samples}")
        if self.num_chirps_per_frame <= 0:
            raise ValueError(f"num_chirps_per_frame must be > 0, got {self.num_chirps_per_frame}")
        if self.sample_rate <= 0:
            raise ValueError(f"sample_rate must be > 0, got {self.sample_rate}")
        if self.center_freq <= 0:
            raise ValueError(f"center_freq must be > 0, got {self.center_freq}")
        if self.bandwidth <= 0:
            raise ValueError(f"bandwidth must be > 0, got {self.bandwidth}")
        if self.chirp_period <= 0:
            raise ValueError(f"chirp_period must be > 0, got {self.chirp_period}")
        if (
            self.antenna_positions is not None
            and len(self.antenna_positions) != self.num_virtual_antennas
        ):
            raise ValueError(
                f"antenna_positions length ({len(self.antenna_positions)}) must equal "
                f"num_virtual_antennas ({self.num_virtual_antennas} = "
                f"{self.num_tx} * {self.num_rx})"
            )

    @property
    def num_virtual_antennas(self) -> int:
        """Return the transmitter-receiver pair count ``num_tx * num_rx``."""
        return self.num_tx * self.num_rx

    @property
    def wavelength(self) -> float:
        """Return the carrier wavelength in meters."""
        return _C / self.center_freq

    @property
    def range_resolution(self) -> float:
        """Return nominal range resolution in meters, ``c / (2 * bandwidth)``."""
        return _C / (2.0 * self.bandwidth)

    @property
    def max_range(self) -> float:
        """Return the profile range limit in meters using half the ADC sample count."""
        return self.range_resolution * self.num_adc_samples / 2.0

    @property
    def doppler_resolution(self) -> float:
        """Return nominal radial-velocity bin spacing in meters per second."""
        return self.wavelength / (2.0 * self.num_chirps_per_frame * self.chirp_period)

    @property
    def max_velocity(self) -> float:
        """Return the profile unambiguous radial-speed limit in meters per second."""
        return self.doppler_resolution * self.num_chirps_per_frame / 2.0

    def expected_file_size(self, num_frames: int | None = None) -> int:
        """Calculate payload size for signed 16-bit interleaved I/Q samples.

        Args:
            num_frames (int, optional): Frame count overriding the configured count.

        Returns:
            int: Bytes for all frames, chirps, transmitter-receiver pairs, and ADC
            samples, at four bytes per complex sample. Container headers are excluded.

        Raises:
            ValueError: If the resolved frame count is not positive.
        """
        nf = num_frames if num_frames is not None else self.num_frames
        if nf <= 0:
            raise ValueError("num_frames must be > 0 to compute expected file size")
        return nf * self.num_chirps_per_frame * self.num_tx * self.num_rx * self.num_adc_samples * 4

    def to_dict(self) -> _RadarPayload:
        """Serialize the configuration, converting antenna-position tuples to lists."""
        positions = self.antenna_positions
        return {
            "num_tx": self.num_tx,
            "num_rx": self.num_rx,
            "num_adc_samples": self.num_adc_samples,
            "num_chirps_per_frame": self.num_chirps_per_frame,
            "num_frames": self.num_frames,
            "sample_rate": self.sample_rate,
            "center_freq": self.center_freq,
            "bandwidth": self.bandwidth,
            "chirp_period": self.chirp_period,
            "antenna_positions": [list(position) for position in positions]
            if positions is not None
            else None,
        }

    @classmethod
    def from_dict(cls, payload: _RadarPayload) -> RadarConfig:
        """Construct and validate a radar configuration from a field mapping.

        Antenna-position sequences are converted to tuples. Constructor defaults,
        required fields, and physical-validity checks are otherwise unchanged.
        """
        data = payload.copy()
        positions = data.pop("antenna_positions", None)
        fields: _RadarFields = data
        return cls(
            **fields,
            antenna_positions=tuple(tuple(item) for item in positions)
            if positions is not None
            else None,
        )

    @classmethod
    def from_mmwave_studio_dict(cls, payload: Mapping[str, object]) -> RadarConfig:
        """Read the first device, profile, and chirp from a TI mmWave Studio export.

        Args:
            payload (dict): Decoded mmWave Studio configuration with ``mmWaveDevices``.

        Returns:
            RadarConfig: Configuration with frequencies and sample rate in Hz and
            chirp period in seconds. Transmitter/receiver counts come from enabled
            channel masks; bandwidth is slope times ramp duration.

        Raises:
            ValueError: If the top-level device/profile structure is invalid or
                parsed physical parameters fail validation.
            KeyError: If required fields within the selected configuration are absent.
        """
        try:
            devices = payload["mmWaveDevices"]
            if not isinstance(devices, Sequence) or not isinstance(devices[0], Mapping):
                raise TypeError("mmWaveDevices must hold device mappings")
            device = devices[0]
            rf_config = device["rfConfig"]
            channel_cfg = rf_config["rlChanCfg_t"]
            profile_cfg = rf_config["rlProfiles"][0]["rlProfileCfg_t"]
            chirp_cfg = rf_config["rlChirps"][0]["rlChirpCfg_t"]
            frame_cfg = rf_config["rlFrameCfg_t"]
        except (KeyError, IndexError, TypeError) as exc:
            raise ValueError("Invalid TI mmWave Studio config payload") from exc
        tx_enable = int(chirp_cfg["txEnable"], 16)
        rx_enable = int(channel_cfg["rxChannelEn"], 16)
        ramp_end_usec = float(profile_cfg["rampEndTime_usec"])
        slope_mhz_per_usec = float(profile_cfg["freqSlopeConst_MHz_usec"])
        return cls(
            num_tx=bin(tx_enable).count("1"),
            num_rx=bin(rx_enable).count("1"),
            num_adc_samples=int(profile_cfg["numAdcSamples"]),
            num_chirps_per_frame=int(frame_cfg["numLoops"]),
            num_frames=int(frame_cfg["numFrames"]),
            sample_rate=float(profile_cfg["digOutSampleRate"]) * 1000.0,
            center_freq=float(profile_cfg["startFreqConst_GHz"]) * 1e9,
            bandwidth=slope_mhz_per_usec * ramp_end_usec * 1e6,
            chirp_period=(float(profile_cfg["idleTimeConst_usec"]) + ramp_end_usec) * 1e-6,
        )

    @classmethod
    def from_mmwave_studio_json(cls, path: str | Path) -> RadarConfig:
        """Load a UTF-8 TI mmWave Studio JSON file as a radar configuration.

        Args:
            path (str or Path): Configuration file, not a raw ADC capture.

        Returns:
            RadarConfig: Parsed and validated first-device configuration.

        Raises:
            OSError: If the file cannot be read.
            TypeError: If the JSON root is not an object.
            ValueError: If JSON parsing or radar configuration validation fails.
        """
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError(
                f"TI mmWave Studio JSON must decode to an object, got {type(payload)!r}"
            )
        return cls.from_mmwave_studio_dict(payload)

    @classmethod
    def _from_named_preset(cls, preset_name: str) -> RadarConfig:
        payload: _RadarPreset = _PRESETS[preset_name].copy()
        payload["antenna_positions"] = build_linear_antenna_positions(
            center_freq_hz=float(payload.pop("virtual_array_center_freq_hz")),
            count=int(payload.pop("virtual_array_count")),
        )
        return cls.from_dict(payload)

    @classmethod
    def IWR1443(cls) -> RadarConfig:
        """Construct the declared IWR1443 preset with its linear virtual array."""
        return cls._from_named_preset("IWR1443")

    @classmethod
    def AWR1843(cls) -> RadarConfig:
        """Construct the declared AWR1843 preset with its linear virtual array."""
        return cls._from_named_preset("AWR1843")

    @classmethod
    def IWR6843(cls) -> RadarConfig:
        """Construct the declared IWR6843 preset with its linear virtual array."""
        return cls._from_named_preset("IWR6843")


__all__ = ["RadarConfig", "build_linear_antenna_positions"]
