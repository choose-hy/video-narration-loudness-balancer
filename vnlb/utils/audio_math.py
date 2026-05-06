"""Small audio math helpers used across analysis and rendering."""

from __future__ import annotations

import math
import wave
from pathlib import Path
from typing import Any

import numpy as np


def db_to_linear(db: float) -> float:
    """Convert decibels to a linear amplitude multiplier."""

    return float(10.0 ** (db / 20.0))


def linear_to_db(value: float, floor_db: float = -120.0) -> float:
    """Convert a linear amplitude value to decibels with a floor."""

    if value <= 0:
        return floor_db
    return float(max(floor_db, 20.0 * math.log10(value)))


def peak_dbfs(audio: np.ndarray) -> float | None:
    """Return sample peak in dBFS, or None for silence/empty audio."""

    if audio.size == 0:
        return None
    peak = float(np.max(np.abs(audio)))
    if peak <= 0:
        return None
    return linear_to_db(peak)


def rms_dbfs(audio: np.ndarray) -> float | None:
    """Return RMS level in dBFS, or None for silence/empty audio."""

    if audio.size == 0:
        return None
    arr = np.asarray(audio, dtype=np.float64)
    rms = float(np.sqrt(np.mean(arr * arr)))
    if rms <= 0:
        return None
    return linear_to_db(rms)


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Return a mono float array from mono or multichannel audio."""

    arr = np.asarray(audio, dtype=np.float32)
    if arr.ndim == 1:
        return arr
    return np.asarray(np.mean(arr, axis=1, dtype=np.float32), dtype=np.float32)


def normalize_int_audio(data: np.ndarray) -> np.ndarray:
    """Convert common integer PCM arrays to float32 in [-1, 1]."""

    if np.issubdtype(data.dtype, np.floating):
        return data.astype(np.float32, copy=False)
    if data.dtype == np.int16:
        return (data.astype(np.float32) / 32768.0).clip(-1.0, 1.0)
    if data.dtype == np.int32:
        return (data.astype(np.float32) / 2147483648.0).clip(-1.0, 1.0)
    if data.dtype == np.uint8:
        return ((data.astype(np.float32) - 128.0) / 128.0).clip(-1.0, 1.0)
    max_value = float(np.iinfo(data.dtype).max)
    return (data.astype(np.float32) / max_value).clip(-1.0, 1.0)


def read_audio(path: str | Path) -> tuple[np.ndarray, int]:
    """Read audio with soundfile, falling back to Python's wave module for PCM WAV."""

    audio_path = Path(path)
    try:
        import soundfile as sf  # type: ignore

        data, sample_rate = sf.read(str(audio_path), always_2d=False, dtype="float32")
        return np.asarray(data, dtype=np.float32), int(sample_rate)
    except Exception as exc:
        if audio_path.suffix.lower() != ".wav":
            raise RuntimeError(
                f"Could not read '{audio_path}'. Install soundfile for non-WAV inputs or ensure FFmpeg extraction succeeded."
            ) from exc
        with wave.open(str(audio_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_rate = wf.getframerate()
            sample_width = wf.getsampwidth()
            frames = wf.readframes(wf.getnframes())
        if sample_width == 2:
            dtype: Any = np.int16
        elif sample_width == 4:
            dtype = np.int32
        elif sample_width == 1:
            dtype = np.uint8
        else:
            raise RuntimeError(f"Unsupported WAV sample width: {sample_width} bytes.") from exc
        data = np.frombuffer(frames, dtype=dtype)
        if channels > 1:
            data = data.reshape(-1, channels)
        return normalize_int_audio(data), int(sample_rate)


def write_audio(path: str | Path, audio: np.ndarray, sample_rate: int) -> None:
    """Write floating point audio to a WAV file using soundfile."""

    try:
        import soundfile as sf  # type: ignore
    except Exception as exc:  # pragma: no cover - only hit when dependency is absent
        raise RuntimeError("Writing audio requires the 'soundfile' package.") from exc
    sf.write(str(path), np.asarray(audio, dtype=np.float32), sample_rate)
