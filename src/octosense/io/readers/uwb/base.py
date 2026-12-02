"""Base UWB reader interface."""

import logging
from abc import ABC, abstractmethod
from pathlib import Path

from octosense.io.readers._base import CanonicalReader, ReaderError
from octosense.io.tensor import RadioTensor

logger = logging.getLogger(__name__)


class BaseUWBReader(CanonicalReader, ABC):
    """Abstract base class for UWB hardware readers.

    UWB (Ultra-Wideband) uses impulse-based signaling, NOT OFDM.
    The Channel Impulse Response (CIR) taps represent multipath delay bins,
    not subcarriers.

    Attributes:
        device_name: Hardware device name (e.g., 'Qorvo_DW3000')
        reader_version: Reader implementation version
    """

    modality: str = "uwb"
    device_family: str = "generic"
    device_name: str = "UnknownUWBDevice"
    reader_version: str = "1.0"

    @abstractmethod
    def read_streams(self, file_path: str | Path) -> list[RadioTensor]:
        """Read UWB CIR snapshots from file and return per-snapshot RadioTensors."""

    def read(self, file_path: str | Path, *, stream_index: int | None = None) -> RadioTensor:
        """Read a UWB CIR file as a single RadioTensor (concatenated along ``time`` by default)."""
        streams = self.read_streams(file_path)
        if not streams:
            raise ReaderError(f"No UWB CIR streams decoded from {file_path}")
        if stream_index is not None:
            if not 0 <= stream_index < len(streams):
                raise IndexError(
                    f"stream_index={stream_index} out of range for {len(streams)} UWB snapshot(s)"
                )
            return streams[stream_index]
        if len(streams) == 1:
            return streams[0]
        return RadioTensor.concat(streams, axis="time")

    @abstractmethod
    def validate_format(self, file_path: str | Path) -> tuple[bool, str]:
        """Validate that file format matches this reader.

        Args:
            file_path: Path to UWB data file

        Returns:
            Tuple of (is_valid, error_message). error_message is empty when valid.
        """
        pass


__all__ = ["BaseUWBReader", "ReaderError"]
