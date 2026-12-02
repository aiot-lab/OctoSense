"""WAV/PCM decoding helpers."""

from __future__ import annotations

import struct
import wave
from pathlib import Path

import numpy as np


def read_wav(path: str | Path) -> tuple[int, int, int, bytes]:
    """Read WAV metadata and all encoded frame bytes.

    Args:
        path (str or Path): WAV file supported by Python's ``wave`` module.

    Returns:
        tuple[int, int, int, bytes]: Sample rate in Hz, channel count, sample width
        in bytes, and interleaved PCM bytes. Samples are not normalized here.

    Raises:
        wave.Error: If the container or encoding is unsupported.
        OSError: If the file cannot be read.
    """
    with wave.open(str(Path(path)), "rb") as wf:
        return (
            wf.getframerate(),
            wf.getnchannels(),
            wf.getsampwidth(),
            wf.readframes(wf.getnframes()),
        )


def decode_pcm(
    raw_bytes: bytes,
    *,
    n_frames: int,
    n_channels: int,
    sampwidth: int,
) -> np.ndarray:
    """Decode little-endian signed PCM into normalized float32 samples.

    Args:
        raw_bytes (bytes): Interleaved PCM sample bytes.
        n_frames (int): Number of sample frames to decode.
        n_channels (int): Number of interleaved audio channels.
        sampwidth (int): Bytes per signed sample: 2, 3, or 4.

    Returns:
        numpy.ndarray: Float32 audio of shape ``(n_frames, n_channels)``, scaled
        by ``2 ** (8 * sampwidth - 1)``.

    Raises:
        ValueError: If the sample width is unsupported or dimensions cannot reshape.
        struct.error: If 16-bit or 32-bit payload size does not match the requested
            sample count.

    Note:
        The 24-bit path slices samples individually and does not enforce total
        byte length. Callers should validate payload size before decoding.
    """
    total_samples = n_frames * n_channels
    if sampwidth == 2:
        audio = np.array(struct.unpack(f"<{total_samples}h", raw_bytes), dtype=np.float32) / 32768.0
    elif sampwidth == 3:
        audio = np.zeros(total_samples, dtype=np.float32)
        for index in range(total_samples):
            offset = index * 3
            audio[index] = (
                int.from_bytes(raw_bytes[offset : offset + 3], byteorder="little", signed=True)
                / 8388608.0
            )
    elif sampwidth == 4:
        audio = (
            np.array(struct.unpack(f"<{total_samples}i", raw_bytes), dtype=np.float32)
            / 2147483648.0
        )
    else:
        raise ValueError(f"Unsupported sample width: {sampwidth} bytes")
    return audio.reshape(n_frames, n_channels)


__all__ = ["decode_pcm", "read_wav"]
