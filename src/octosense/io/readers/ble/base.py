"""Base BLE reader interface."""

import logging
from abc import ABC, abstractmethod
from pathlib import Path

from octosense.io.readers._base import CanonicalReader, ReaderError
from octosense.io.tensor import RadioTensor

logger = logging.getLogger(__name__)


class BaseBLEReader(CanonicalReader, ABC):
    """Abstract base class for BLE hardware readers.

    All BLE readers must inherit from this class and implement
    the required methods.

    Attributes:
        device_name: Hardware device name (e.g., 'BLE_Scanner')
        reader_version: Reader implementation version
    """

    modality: str = "ble"
    device_family: str = "generic"
    device_name: str = "UnknownBLEDevice"
    reader_version: str = "1.0"

    @abstractmethod
    def read_streams(self, file_path: str | Path) -> list[RadioTensor]:
        """Read BLE data from file and return one RadioTensor per observed stream."""

    def read(self, file_path: str | Path, *, stream_index: int = 0) -> RadioTensor:
        """Read a single BLE stream tensor from ``file_path``."""
        streams = self.read_streams(file_path)
        if not streams:
            raise ReaderError(f"No BLE streams decoded from {file_path}")
        if not 0 <= stream_index < len(streams):
            raise IndexError(
                f"stream_index={stream_index} out of range for {len(streams)} BLE stream(s)"
            )
        return streams[stream_index]

    @abstractmethod
    def validate_format(self, file_path: str | Path) -> tuple[bool, str]:
        """Validate that file format matches this reader.

        Args:
            file_path: Path to BLE data file

        Returns:
            Tuple of (is_valid, error_message). error_message is empty when valid.
        """
        pass


__all__ = ["BaseBLEReader", "ReaderError"]
