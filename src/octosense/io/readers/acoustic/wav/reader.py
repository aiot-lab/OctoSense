"""WAV file reader for acoustic sensing.

Reads standard WAV/PCM audio files and outputs RadioTensor objects with
acoustic waveform metadata identity.

Supported formats:
- 16-bit PCM (most common)
- 24-bit PCM
- 32-bit PCM
- 32-bit float
- Mono and stereo (1-2 channels mapped to mic axis)
"""

import logging
import wave
from pathlib import Path

import numpy as np
import torch

from octosense.io.codecs.wav import decode_pcm
from octosense.io.readers._base import CanonicalReader, ReaderError
from octosense.io.readers._binding import (
    apply_reader_runtime_contract,
    build_reader_axis_schema,
)
from octosense.io.readers._sidecars import load_reader_definition_bundle
from octosense.io.tensor import RadioTensor, SignalMetadata

logger = logging.getLogger(__name__)

_READER_DEFINITION_BUNDLE = load_reader_definition_bundle("acoustic", "wav")
_CONFIG = _READER_DEFINITION_BUNDLE.config
_VALIDATION = _CONFIG["validation"]
FILE_EXTENSIONS = tuple(_VALIDATION["file_extensions"])
SUPPORTED_SAMPLE_WIDTH_BYTES = {int(value) for value in _VALIDATION["supported_sample_width_bytes"]}


class WAVReader(CanonicalReader):
    """WAV audio file reader.

    Reads WAV files and produces RadioTensor objects with coarse acoustic
    modality metadata. Supports mono and stereo audio.

    Example:
        Read a capture in the documented file format:

        >>> from octosense.io.readers.acoustic import WAVReader
        >>> reader = WAVReader()
        >>> signal = reader.read("recording.wav")
        >>> signal.axis_schema.axes
        ('time', 'sample', 'mic')
    """

    modality = "acoustic"
    device_family = "wav"
    device_name = str(_CONFIG["device_name"])
    reader_version = str(_CONFIG["reader_version"])

    def validate_format(self, file_path: str | Path) -> tuple[bool, str]:
        """Validate that file is a valid WAV file.

        Args:
            file_path: Path to audio file

        Returns:
            Tuple of (is_valid, error_message). error_message is empty when valid.
        """
        file_path = Path(file_path)

        if not file_path.exists():
            return False, f"File not found: {file_path}"

        if file_path.suffix.lower() not in FILE_EXTENSIONS:
            return False, (
                f"Invalid file extension: {file_path.suffix}. "
                f"WAVReader expects {', '.join(FILE_EXTENSIONS)} files."
            )

        try:
            with wave.open(str(file_path), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                n_frames = wf.getnframes()

                if n_channels < 1:
                    return False, f"Invalid channel count: {n_channels}"
                if sampwidth not in SUPPORTED_SAMPLE_WIDTH_BYTES:
                    return False, (
                        f"Unsupported sample width: {sampwidth} bytes. "
                        f"Supported: {sorted(SUPPORTED_SAMPLE_WIDTH_BYTES)}."
                    )
                if n_frames == 0:
                    return False, "WAV file contains no audio frames"

                return True, ""

        except wave.Error as e:
            return False, f"Invalid WAV file: {e}"
        except Exception as e:
            return False, f"Failed to read WAV: {e}"

    def read(
        self,
        file_path: str | Path,
        chunk_duration_s: float | None = None,
    ) -> RadioTensor:
        """Read WAV file into a RadioTensor.

        Args:
            file_path: Path to WAV file
            chunk_duration_s: If set, split audio into chunks of this duration
                in seconds. Each chunk becomes a time-axis entry.
                If None, the entire file is one chunk (time=1).

        Returns:
            RadioTensor with acoustic waveform identity in metadata.

        Shape:
            ``(time, sample, mic)``, where ``time`` is the chunk count (one
            without chunking), ``sample`` is the samples per chunk, and
            ``mic`` is the channel count.

        Raises:
            ReaderError: If file format is invalid or reading fails
        """
        file_path = Path(file_path)
        is_valid, msg = self.validate_format(file_path)
        if not is_valid:
            raise ReaderError(msg)

        try:
            with wave.open(str(file_path), "rb") as wf:
                n_channels = wf.getnchannels()
                sampwidth = wf.getsampwidth()
                sample_rate = wf.getframerate()
                n_frames = wf.getnframes()

                # Read all raw bytes
                raw_bytes = wf.readframes(n_frames)

        except Exception as e:
            raise ReaderError(f"Failed to read WAV file: {e}") from e

        # Decode PCM bytes to float32 numpy array
        audio = decode_pcm(
            raw_bytes,
            n_frames=n_frames,
            n_channels=n_channels,
            sampwidth=sampwidth,
        )

        # Reshape to (time, sample, mic) via chunking
        if chunk_duration_s is not None and chunk_duration_s > 0:
            chunk_samples = int(sample_rate * chunk_duration_s)
            if chunk_samples < 1:
                raise ReaderError(
                    f"chunk_duration_s={chunk_duration_s} too small for sample_rate={sample_rate}"
                )
            # Truncate to full chunks
            n_chunks = n_frames // chunk_samples
            if n_chunks == 0:
                raise ReaderError(
                    f"Audio too short ({n_frames} samples) for "
                    f"chunk_duration_s={chunk_duration_s} "
                    f"(needs {chunk_samples} samples per chunk)"
                )
            audio = audio[: n_chunks * chunk_samples]
            # (total_samples, mic) -> (n_chunks, chunk_samples, mic)
            audio = audio.reshape(n_chunks, chunk_samples, n_channels)
        else:
            # Single chunk: (1, n_frames, mic)
            audio = audio.reshape(1, n_frames, n_channels)

        # Convert to torch tensor
        data = torch.from_numpy(audio)  # (time, sample, mic)

        # Build metadata
        metadata = SignalMetadata(
            modality="acoustic",
            sample_rate=float(sample_rate),
            reader_id=self.reader_id,
            capture_device=self.device_name,
        )
        time_step_s = (
            float(chunk_duration_s)
            if chunk_duration_s is not None and chunk_duration_s > 0
            else 0.0
        )
        metadata.set_coord(
            "time",
            np.arange(data.shape[0], dtype=np.float64) * time_step_s,
            unit="s",
        )
        metadata.set_coord(
            "sample",
            np.arange(data.shape[1]) / sample_rate,
            unit="s",
        )
        metadata.set_coord("mic", np.arange(data.shape[2], dtype=np.int64), unit="")
        apply_reader_runtime_contract(
            metadata,
            _READER_DEFINITION_BUNDLE,
            raw_payload={
                "framerate": sample_rate,
                "n_channels": n_channels,
                "sampwidth": sampwidth,
                "n_frames": n_frames,
            },
        )

        tensor = RadioTensor(
            data,
            build_reader_axis_schema(_READER_DEFINITION_BUNDLE),
            metadata,
        )
        tensor.validate()

        logger.info(
            f"Read WAV: {file_path.name}, "
            f"shape={tuple(data.shape)}, "
            f"sample_rate={sample_rate} Hz, "
            f"channels={n_channels}"
        )

        return tensor
