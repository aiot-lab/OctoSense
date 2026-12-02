"""BLE RSSI CSV reader implementation.

Reads BLE RSSI data from CSV files with the generic format:
  timestamp, mac_address, rssi, channel

Each unique timestamp forms one time step; the channel axis holds
RSSI values for each BLE channel observed at that timestamp.

BLE channels: 37, 38, 39 (advertising) + 0-36 (data channels).
"""

import csv
import logging
from pathlib import Path

import numpy as np
import torch

from octosense.io.profiles.ble import BLE_CHANNEL_FREQ_MHZ
from octosense.io.readers._binding import (
    apply_reader_runtime_contract,
    build_reader_axis_schema,
)
from octosense.io.readers._sidecars import load_reader_definition_bundle
from octosense.io.readers.ble.base import BaseBLEReader, ReaderError
from octosense.io.tensor import RadioTensor, SignalMetadata

logger = logging.getLogger(__name__)

_READER_DEFINITION_BUNDLE = load_reader_definition_bundle("ble", "rssi_csv")
_CONFIG = _READER_DEFINITION_BUNDLE.config
_VALIDATION = _CONFIG["validation"]
_SIGNAL_DEFAULTS = _CONFIG["signal_defaults"]
FILE_EXTENSIONS = tuple(_VALIDATION["file_extensions"])
REQUIRED_COLUMNS = set(_VALIDATION["required_fields"])
CHANNEL_BANDWIDTH_HZ = float(_SIGNAL_DEFAULTS["channel_bandwidth_hz"])
DEFAULT_CENTER_FREQ_HZ = float(_SIGNAL_DEFAULTS["center_freq_hz"])


class BLERSSIReader(BaseBLEReader):
    """BLE RSSI CSV reader.

    Reads RSSI data from CSV files and outputs RadioTensor objects
    with BLE_RSSI family schema (time, channel).

    Expected CSV columns: timestamp, mac_address, rssi, channel

    Example:
        Read a capture in the documented file format:

        >>> from octosense.io.readers.ble import BLERSSIReader
        >>> reader = BLERSSIReader()
        >>> signal = reader.read("ble_rssi.csv")
        >>> signal.axis_schema.axes
        ('time', 'channel')
    """

    modality = "ble"
    device_family = "rssi_csv"
    device_name = str(_CONFIG["device_name"])
    reader_version = str(_CONFIG["reader_version"])

    def validate_format(self, file_path: str | Path) -> tuple[bool, str]:
        """Validate CSV format with required columns.

        Args:
            file_path: Path to CSV file

        Returns:
            Tuple of (is_valid, error_message). error_message is empty when valid.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            return False, f"File not found: {file_path}"

        if file_path.suffix.lower() not in FILE_EXTENSIONS:
            return False, (
                f"Invalid file extension: {file_path.suffix}. "
                f"BLERSSIReader expects {', '.join(FILE_EXTENSIONS)} files."
            )

        try:
            with open(file_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = set(reader.fieldnames or [])

                missing = REQUIRED_COLUMNS - fieldnames
                if missing:
                    return False, (
                        f"Missing required columns: {missing}. Found columns: {list(fieldnames)}."
                    )

                return True, ""

        except Exception as e:
            return False, f"Failed to read CSV: {e}"

    def read_streams(self, file_path: str | Path) -> list[RadioTensor]:
        """Read all BLE RSSI data from CSV file.

        Groups rows by timestamp to create (time, channel) tensors.
        Returns one RadioTensor per unique MAC address observed.

        Args:
            file_path: Path to BLE RSSI CSV file

        Returns:
            List of RadioTensor objects (one per MAC address)

        Raises:
            ReaderError: If file format is invalid or parsing fails
        """
        file_path = Path(file_path)
        is_valid, msg = self.validate_format(file_path)
        if not is_valid:
            raise ReaderError(msg)

        # Parse all rows into a structured dict: {mac: [(timestamp, rssi, channel), ...]}
        mac_data: dict[str, list[tuple[float, float, int]]] = {}

        with open(file_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader, start=1):
                try:
                    timestamp = float(row["timestamp"])
                    mac_address = row["mac_address"].strip()
                    rssi = float(row["rssi"])
                    channel = int(row["channel"])
                except (KeyError, ValueError) as e:
                    raise ReaderError(
                        f"Failed to parse row {i}: {e}",
                        offset=i,
                        context={"row": row},
                    ) from e

                if mac_address not in mac_data:
                    mac_data[mac_address] = []
                mac_data[mac_address].append((timestamp, rssi, channel))

        if not mac_data:
            raise ReaderError(
                f"No valid BLE RSSI data found in {file_path}. "
                f"Fix: Check that file contains rows with timestamp, mac_address, rssi, channel."
            )

        signals = []
        for mac_address, entries in mac_data.items():
            signal = self._build_signal(mac_address, entries)
            signals.append(signal)

        logger.info(f"Read {len(signals)} BLE RSSI signals from {file_path}")
        return signals

    def _build_signal(
        self, mac_address: str, entries: list[tuple[float, float, int]]
    ) -> RadioTensor:
        """Build a RadioTensor from parsed entries for one MAC address.

        Args:
            mac_address: BLE device MAC address
            entries: List of (timestamp, rssi, channel) tuples

        Returns:
            RadioTensor with BLE RSSI semantics
        """
        # Sort by timestamp
        entries.sort(key=lambda x: x[0])

        # Discover unique timestamps and channels
        timestamps = sorted(set(e[0] for e in entries))
        channels = sorted(set(e[2] for e in entries))

        ts_to_idx = {ts: i for i, ts in enumerate(timestamps)}
        ch_to_idx = {ch: i for i, ch in enumerate(channels)}

        n_time = len(timestamps)
        n_channel = len(channels)

        # Build (time, channel) RSSI tensor — fill with NaN for missing observations
        data = torch.full((n_time, n_channel), float("nan"), dtype=torch.float32)
        for ts, rssi, ch in entries:
            data[ts_to_idx[ts], ch_to_idx[ch]] = rssi

        # Compute center frequency from observed channels
        if channels:
            freqs = [BLE_CHANNEL_FREQ_MHZ.get(ch, DEFAULT_CENTER_FREQ_HZ / 1e6) for ch in channels]
            center_freq = float(np.mean(freqs)) * 1e6  # Convert MHz to Hz
        else:
            center_freq = DEFAULT_CENTER_FREQ_HZ

        bandwidth = CHANNEL_BANDWIDTH_HZ

        # Build metadata
        timestamp_start = timestamps[0] if timestamps else 0.0
        metadata = SignalMetadata(
            modality="ble",
            center_freq=center_freq,
            bandwidth=bandwidth,
            timestamp_start=timestamp_start,
            reader_id=self.reader_id,
            capture_device=self.device_name,
        )

        # Set coordinate axes
        time_values = np.array(timestamps, dtype=np.float64)
        metadata.set_coord("time", time_values - time_values[0], unit="s")
        metadata.set_coord("channel", np.array(channels), unit="")

        apply_reader_runtime_contract(
            metadata,
            _READER_DEFINITION_BUNDLE,
            raw_payload={
                "timestamp": timestamp_start,
                "mac_address": mac_address,
            },
        )

        tensor = RadioTensor(
            data,
            build_reader_axis_schema(_READER_DEFINITION_BUNDLE),
            metadata,
        )
        tensor.validate()
        return tensor
