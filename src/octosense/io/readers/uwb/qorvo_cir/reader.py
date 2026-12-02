"""Qorvo DW1000/DW3000 UWB CIR reader implementation.

Reads Channel Impulse Response (CIR) data from Qorvo (formerly Decawave)
UWB chips (DW1000, DW3000).

Format:
- CSV format with columns: timestamp, tap_index, real, imag, antenna_id
- CIR taps represent multipath delay bins (impulse-based, NOT OFDM)
- Each row is one complex CIR tap sample
"""

import csv
import logging
from pathlib import Path

import numpy as np
import torch

from octosense.core.errors import MetadataError
from octosense.io.profiles.uwb import (
    DEFAULT_UWB_BANDWIDTH_HZ,
    DEFAULT_UWB_CENTER_FREQ_HZ,
    DEFAULT_UWB_PULSE_RATE_HZ,
)
from octosense.io.readers._base import ReaderError
from octosense.io.readers._binding import (
    apply_reader_runtime_contract,
    build_reader_axis_schema,
)
from octosense.io.readers._sidecars import load_reader_definition_bundle
from octosense.io.readers.uwb.base import BaseUWBReader
from octosense.io.tensor import RadioTensor, SignalMetadata

logger = logging.getLogger(__name__)

_READER_DEFINITION_BUNDLE = load_reader_definition_bundle("uwb", "qorvo_cir")
_CONFIG = _READER_DEFINITION_BUNDLE.config
_VALIDATION = _CONFIG["validation"]
_SIGNAL_DEFAULTS = _CONFIG["signal_defaults"]
FILE_EXTENSIONS = tuple(_VALIDATION["file_extensions"])
REQUIRED_COLUMNS = set(_VALIDATION["required_fields"])
DEFAULT_CENTER_FREQ = DEFAULT_UWB_CENTER_FREQ_HZ
DEFAULT_BANDWIDTH = DEFAULT_UWB_BANDWIDTH_HZ
DEFAULT_PULSE_RATE = DEFAULT_UWB_PULSE_RATE_HZ


class QorvoCIRReader(BaseUWBReader):
    """Qorvo DW1000/DW3000 UWB CIR reader.

    Reads CIR data from Qorvo UWB chips and outputs RadioTensor objects
    with UWB_CIR signal family.

    The CIR (Channel Impulse Response) captures the multipath profile
    of the UWB channel. Each tap represents a delay bin — the complex
    amplitude at that propagation delay.

    Example:
        Read a capture in the documented file format:

        >>> from octosense.io.readers.uwb import QorvoCIRReader
        >>> reader = QorvoCIRReader()
        >>> signal = reader.read("qorvo_cir.csv")
        >>> signal.axis_schema.axes
        ('time', 'tap', 'ant')
    """

    modality = "uwb"
    device_family = "qorvo_cir"
    device_name = str(_CONFIG["device_name"])
    reader_version = str(_CONFIG["reader_version"])

    def __init__(
        self,
        center_freq: float = DEFAULT_CENTER_FREQ,
        bandwidth: float = DEFAULT_BANDWIDTH,
        pulse_rate: float = DEFAULT_PULSE_RATE,
    ) -> None:
        """Initialize Qorvo CIR reader.

        Args:
            center_freq: Center frequency in Hz (default: 6.4896 GHz, UWB CH5)
            bandwidth: Bandwidth in Hz (default: 499.2 MHz)
            pulse_rate: Pulse repetition frequency in Hz (default: 64 MHz)
        """
        super().__init__()
        self.center_freq = center_freq
        self.bandwidth = bandwidth
        self.pulse_rate = pulse_rate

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
                f"QorvoCIRReader expects {', '.join(FILE_EXTENSIONS)} files."
            )

        try:
            with open(file_path, encoding="utf-8") as f:
                reader = csv.DictReader(f)
                fieldnames = set(reader.fieldnames or [])

                missing = REQUIRED_COLUMNS - fieldnames
                if missing:
                    return False, (
                        f"Missing required columns: {missing}. Found columns: {sorted(fieldnames)}."
                    )

                return True, ""

        except Exception as e:
            return False, f"Failed to read CSV: {e}"

    def read(self, file_path: str | Path, *, stream_index: int | None = None) -> RadioTensor:
        """Read a recording with seconds relative to its first snapshot, or select one snapshot."""
        if stream_index is not None:
            return super().read(file_path, stream_index=stream_index)

        snapshots = self.read_streams(file_path)
        first = snapshots[0]
        if len(snapshots) == 1:
            return first

        for axis in ("tap", "ant"):
            reference = first[axis].values
            if any(
                not np.array_equal(snapshot[axis].values, reference) for snapshot in snapshots[1:]
            ):
                raise MetadataError(f"Qorvo CIR {axis!r} coordinates differ between snapshots")

        timestamps = np.asarray(
            [snapshot.metadata.timestamp_start for snapshot in snapshots], dtype=np.float64
        )
        metadata = first.metadata.copy()
        metadata.set_coord("time", timestamps - timestamps[0], unit="s")
        data = torch.cat([snapshot.as_tensor() for snapshot in snapshots], dim=0)
        recording = RadioTensor(data, first.axis_schema, metadata)
        recording.validate()
        return recording

    def read_streams(self, file_path: str | Path) -> list[RadioTensor]:
        """Read all CIR snapshots from Qorvo CSV file.

        Each unique timestamp in the CSV becomes one RadioTensor with
        shape (1, num_taps, num_antennas). Any malformed row or failed snapshot
        construction raises ReaderError; partial recordings are not returned.

        Args:
            file_path: Path to Qorvo CIR CSV file

        Returns:
            List of RadioTensor objects (one per CIR snapshot)

        Raises:
            ReaderError: If file format is invalid or parsing fails
        """
        file_path = Path(file_path)
        is_valid, msg = self.validate_format(file_path)
        if not is_valid:
            raise ReaderError(msg)

        # Parse all rows and group by timestamp
        snapshots: dict[float, list[dict[str, float]]] = {}
        snapshot_offsets: dict[float, int] = {}

        with open(file_path, encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for i, row in enumerate(reader, start=1):
                try:
                    ts = float(row["timestamp"])
                    if not np.isfinite(ts):
                        raise ValueError("timestamp must be finite")
                    parsed = {
                        "tap_index": int(row["tap_index"]),
                        "antenna_id": int(row["antenna_id"]),
                        "real": float(row["real"]),
                        "imag": float(row["imag"]),
                    }
                    if ts not in snapshots:
                        snapshots[ts] = []
                        snapshot_offsets[ts] = i
                    snapshots[ts].append(parsed)
                except (ValueError, TypeError, KeyError, OverflowError) as e:
                    raise ReaderError(
                        f"Failed to parse Qorvo CIR row {i}: {e}",
                        offset=i,
                        context={"file_path": str(file_path)},
                    ) from e

        if not snapshots:
            raise ReaderError(
                f"No valid CIR data found in {file_path}. "
                f"Fix: Check that file contains rows with valid timestamp, "
                f"tap_index, real, imag, and antenna_id columns."
            )

        # Convert each snapshot to RadioTensor
        signals = []
        for ts in sorted(snapshots.keys()):
            rows = snapshots[ts]
            try:
                signal = self._build_signal(rows, ts)
                signals.append(signal)
            except Exception as e:
                raise ReaderError(
                    f"Failed to build Qorvo CIR snapshot at timestamp {ts}: {e}",
                    offset=snapshot_offsets[ts],
                    context={"file_path": str(file_path), "timestamp": ts},
                ) from e

        if not signals:
            raise ReaderError(f"No valid CIR snapshots could be constructed from {file_path}.")

        logger.info(f"Read {len(signals)} CIR snapshots from {file_path}")
        return signals

    def _build_signal(self, rows: list[dict[str, float]], timestamp: float) -> RadioTensor:
        """Build a RadioTensor from rows belonging to one CIR snapshot.

        Args:
            rows: CSV rows for a single timestamp
            timestamp: Timestamp value

        Returns:
            RadioTensor with UWB CIR semantics
        """
        # Extract unique tap indices and antenna IDs
        tap_indices = sorted({int(r["tap_index"]) for r in rows})
        antenna_ids = sorted({int(r["antenna_id"]) for r in rows})

        num_taps = len(tap_indices)
        num_ants = len(antenna_ids)

        # Build index maps for fast lookup
        tap_map = {t: i for i, t in enumerate(tap_indices)}
        ant_map = {a: i for i, a in enumerate(antenna_ids)}

        # Build complex CIR array: (num_taps, num_ants)
        cir = np.zeros((num_taps, num_ants), dtype=np.complex64)
        for r in rows:
            ti = tap_map[int(r["tap_index"])]
            ai = ant_map[int(r["antenna_id"])]
            cir[ti, ai] = float(r["real"]) + 1j * float(r["imag"])

        # Shape: (1, num_taps, num_ants) = (time, tap, ant)
        data = torch.from_numpy(cir).unsqueeze(0)

        # Build metadata
        metadata = SignalMetadata(
            modality="uwb",
            # Layer A - Physical Constants
            center_freq=self.center_freq,
            bandwidth=self.bandwidth,
            # Layer B - Coordinate Axes
            timestamp_start=timestamp,
            # Layer C - Provenance
            reader_id=self.reader_id,
            capture_device=self.device_name,
        )

        tap_resolution = 1.0 / self.bandwidth  # seconds per tap

        # Set coordinate axes
        metadata.set_coord("time", np.array([0.0]), unit="s")
        metadata.set_coord(
            "tap", np.array(tap_indices, dtype=np.float64) * tap_resolution, unit="s"
        )
        metadata.set_coord("ant", np.array(antenna_ids, dtype=np.int64), unit="")
        apply_reader_runtime_contract(
            metadata,
            _READER_DEFINITION_BUNDLE,
            raw_payload={
                "timestamp": timestamp,
                "center_freq": self.center_freq,
                "bandwidth": self.bandwidth,
                "pulse_rate": self.pulse_rate,
            },
        )

        tensor = RadioTensor(
            data,
            build_reader_axis_schema(_READER_DEFINITION_BUNDLE),
            metadata=metadata,
        )
        tensor.validate()
        return tensor
