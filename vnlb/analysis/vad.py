"""Voice activity detection with Silero and a local energy fallback."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import numpy as np

from vnlb.utils.audio_math import read_audio, to_mono

LOGGER = logging.getLogger(__name__)


def detect_speech_segments(
    audio_path: str | Path, prefer_silero: bool = True
) -> tuple[list[dict[str, Any]], list[str]]:
    """Detect speech intervals and return a unified segment schema."""

    warnings: list[str] = []
    if prefer_silero:
        try:
            segments = _silero_vad(audio_path)
            if segments:
                return _add_silence_gaps(segments, _audio_duration(audio_path)), warnings
            warnings.append("Silero VAD returned no speech intervals; using energy fallback.")
        except Exception as exc:
            warnings.append(f"Silero VAD unavailable or failed: {exc}. Using energy fallback.")
            LOGGER.debug("Silero VAD failed", exc_info=True)
    fallback = _energy_vad(audio_path)
    return _add_silence_gaps(fallback, _audio_duration(audio_path)), warnings


def _silero_vad(audio_path: str | Path) -> list[dict[str, Any]]:
    """Run Silero VAD when the optional dependency is installed."""

    try:
        from silero_vad import get_speech_timestamps, load_silero_vad  # type: ignore
        from silero_vad import read_audio as silero_read_audio
    except Exception as exc:
        raise RuntimeError("silero-vad is not installed") from exc

    model = load_silero_vad()
    wav = silero_read_audio(str(audio_path), sampling_rate=16000)
    timestamps = get_speech_timestamps(wav, model, sampling_rate=16000)
    segments: list[dict[str, Any]] = []
    for item in timestamps:
        start = float(item["start"]) / 16000.0
        end = float(item["end"]) / 16000.0
        if end > start:
            segments.append(
                {
                    "start": start,
                    "end": end,
                    "type": "speech",
                    "confidence": float(item.get("confidence", 0.9)),
                    "source": "silero_vad",
                }
            )
    return _merge_close_segments(segments, max_gap=0.25)


def _energy_vad(audio_path: str | Path, frame_ms: float = 30.0, min_speech_s: float = 0.25) -> list[dict[str, Any]]:
    """A simple local VAD based on frame RMS energy."""

    audio, sample_rate = read_audio(audio_path)
    mono = to_mono(audio)
    if mono.size == 0:
        return []
    frame = max(1, int(round(sample_rate * frame_ms / 1000.0)))
    frame_count = int(np.ceil(mono.size / frame))
    rms_values = np.zeros(frame_count, dtype=np.float32)
    for idx in range(frame_count):
        chunk = mono[idx * frame : min(mono.size, (idx + 1) * frame)]
        if chunk.size:
            chunk64 = np.asarray(chunk, dtype=np.float64)
            rms_values[idx] = float(np.sqrt(np.mean(chunk64 * chunk64)))

    if float(rms_values.max(initial=0.0)) <= 0:
        return []

    nonzero = rms_values[rms_values > 0]
    median = float(np.median(nonzero)) if nonzero.size else 0.0
    mad = float(np.median(np.abs(nonzero - median))) if nonzero.size else 0.0
    dynamic_threshold = median + 2.5 * mad
    peak_threshold = float(rms_values.max()) * 0.10
    floor_threshold = 10.0 ** (-50.0 / 20.0)
    threshold = max(dynamic_threshold, peak_threshold, floor_threshold)
    speech_mask = rms_values >= threshold

    segments: list[dict[str, Any]] = []
    start_idx: int | None = None
    for idx, is_speech in enumerate(speech_mask):
        if is_speech and start_idx is None:
            start_idx = idx
        elif not is_speech and start_idx is not None:
            _append_energy_segment(segments, start_idx, idx, frame, sample_rate, rms_values, threshold)
            start_idx = None
    if start_idx is not None:
        _append_energy_segment(segments, start_idx, frame_count, frame, sample_rate, rms_values, threshold)

    min_duration = max(min_speech_s, frame_ms / 1000.0)
    segments = [segment for segment in segments if segment["end"] - segment["start"] >= min_duration]
    return _merge_close_segments(segments, max_gap=0.20)


def _append_energy_segment(
    segments: list[dict[str, Any]],
    start_frame: int,
    end_frame: int,
    frame_size: int,
    sample_rate: int,
    rms_values: np.ndarray,
    threshold: float,
) -> None:
    """Append a speech segment from energy frames."""

    start = max(0.0, (start_frame * frame_size) / float(sample_rate) - 0.05)
    end = (end_frame * frame_size) / float(sample_rate) + 0.05
    local_rms = float(np.mean(rms_values[start_frame:end_frame])) if end_frame > start_frame else threshold
    confidence = min(0.85, max(0.35, local_rms / max(threshold * 3.0, 1e-8)))
    segments.append(
        {
            "start": start,
            "end": end,
            "type": "speech",
            "confidence": float(confidence),
            "source": "energy_vad",
        }
    )


def _merge_close_segments(segments: list[dict[str, Any]], max_gap: float) -> list[dict[str, Any]]:
    """Merge adjacent speech intervals separated by small gaps."""

    if not segments:
        return []
    ordered = sorted(segments, key=lambda item: float(item["start"]))
    merged = [dict(ordered[0])]
    for segment in ordered[1:]:
        current = merged[-1]
        if float(segment["start"]) - float(current["end"]) <= max_gap:
            current["end"] = max(float(current["end"]), float(segment["end"]))
            current["confidence"] = max(float(current.get("confidence", 0.5)), float(segment.get("confidence", 0.5)))
        else:
            merged.append(dict(segment))
    return merged


def _audio_duration(audio_path: str | Path) -> float:
    """Return audio duration in seconds."""

    audio, sample_rate = read_audio(audio_path)
    return float(np.asarray(audio).shape[0] / sample_rate)


def _add_silence_gaps(speech_segments: list[dict[str, Any]], duration: float) -> list[dict[str, Any]]:
    """Insert silence segments between speech intervals."""

    result: list[dict[str, Any]] = []
    cursor = 0.0
    for segment in sorted(speech_segments, key=lambda item: float(item["start"])):
        start = max(0.0, float(segment["start"]))
        end = min(duration, float(segment["end"]))
        if start > cursor:
            result.append({"start": cursor, "end": start, "type": "silence", "confidence": 1.0, "source": "vad_gap"})
        if end > start:
            item = dict(segment)
            item["start"] = start
            item["end"] = end
            result.append(item)
        cursor = max(cursor, end)
    if duration > cursor:
        result.append({"start": cursor, "end": duration, "type": "silence", "confidence": 1.0, "source": "vad_gap"})
    return [segment for segment in result if float(segment["end"]) > float(segment["start"])]
