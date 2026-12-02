"""Base class for mmWave radar readers."""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path

from octosense.io.profiles.mmwave import RadarConfig
from octosense.io.readers._base import CanonicalReader, ReaderError
from octosense.io.tensor import RadioTensor


class BaseRadarReader(CanonicalReader, ABC):
    """Abstract base for all mmWave radar readers.

    Follows the same hardware-named pattern as BaseWiFiReader.
    Each concrete reader is named after the capture hardware (e.g., TI_DCA1000Reader).
    """

    modality: str = "mmwave"
    device_family: str = "generic"
    device_name: str = "UnknownRadar"
    reader_version: str = "1.0"

    @abstractmethod
    def read(
        self,
        file_path: str | Path,
        config: RadarConfig,
    ) -> RadioTensor:
        """Read radar ADC data from binary file."""

    @abstractmethod
    def validate_format(
        self,
        file_path: str | Path,
        config: RadarConfig,
    ) -> tuple[bool, str]:
        """Validate file format and size against config.

        Returns:
            (is_valid, error_message). error_message is empty when valid.
        """


__all__ = ["BaseRadarReader", "ReaderError"]
