"""LUFS and segment loudness measurement."""

from __future__ import annotations

import math
from collections.abc import Iterable
from typing import Any

import numpy as np

from vnlb.utils.audio_math import peak_dbfs, rms_dbfs, to_mono

MIN_LUFS_DURATION_SECONDS = 0.4
SILENCE_RMS_DBFS = -70.0


def _fallback_lufs(audio_array: np.ndarray) -> float | None:
    """Return a rough LUFS-like value when pyloudnorm is unavailable."""

    mono = to_mono(audio_array)
    rms = rms_dbfs(mono)
    if rms is None or rms < SILENCE_RMS_DBFS:
        return None
    # BS.1770 K-weighting is not approximated here. The offset keeps fallback
    # values in a familiar LUFS-ish range for tests and conservative operation.
    return float(rms - 0.691)


def measure_lufs(audio_array: np.ndarray, sample_rate: int) -> float | None:
    """Measure integrated LUFS for an audio array.

    Returns None for empty, too-short, silent, or invalid input. pyloudnorm is
    preferred; a rough RMS-based fallback is used only when the dependency is
    unavailable.
    """

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    audio = np.asarray(audio_array, dtype=np.float32)
    if audio.size == 0:
        return None
    duration = audio.shape[0] / float(sample_rate)
    if duration < MIN_LUFS_DURATION_SECONDS:
        return None
    if (rms_dbfs(to_mono(audio)) or -120.0) < SILENCE_RMS_DBFS:
        return None
    try:
        import pyloudnorm as pyln  # type: ignore

        meter = pyln.Meter(sample_rate)
        value = float(meter.integrated_loudness(audio))
        if not math.isfinite(value):
            return None
        return value
    except Exception:
        return _fallback_lufs(audio)


def measure_segment_lufs(
    audio_array: np.ndarray,
    sample_rate: int,
    start: float,
    end: float,
    min_duration: float = MIN_LUFS_DURATION_SECONDS,
) -> float | None:
    """Measure LUFS for a time slice in seconds."""

    if end <= start:
        return None
    if end - start < min_duration:
        return None
    start_idx = max(0, int(round(start * sample_rate)))
    end_idx = min(np.asarray(audio_array).shape[0], int(round(end * sample_rate)))
    if end_idx <= start_idx:
        return None
    return measure_lufs(np.asarray(audio_array)[start_idx:end_idx], sample_rate)


def measure_segment_peak_dbfs(audio_array: np.ndarray, sample_rate: int, start: float, end: float) -> float | None:
    """Measure sample peak dBFS for a time slice in seconds."""

    if end <= start:
        return None
    sr = int(sample_rate)
    start_idx = max(0, int(round(start * sr)))
    end_idx = min(np.asarray(audio_array).shape[0], int(round(end * sr)))
    if end_idx <= start_idx:
        return None
    return peak_dbfs(np.asarray(audio_array)[start_idx:end_idx])


def annotate_segments_with_loudness(
    segments: Iterable[dict[str, Any]],
    audio_array: np.ndarray,
    sample_rate: int,
    min_lufs_duration: float = MIN_LUFS_DURATION_SECONDS,
) -> list[dict[str, Any]]:
    """Return segments with duration, LUFS, and peak fields attached."""

    annotated: list[dict[str, Any]] = []
    for segment in segments:
        item = dict(segment)
        start = float(item.get("start", 0.0))
        end = float(item.get("end", start))
        item["duration"] = max(0.0, end - start)
        item["lufs"] = measure_segment_lufs(audio_array, sample_rate, start, end, min_lufs_duration)
        item["peak_dbfs"] = _segment_peak(audio_array, sample_rate, start, end)
        annotated.append(item)
    return annotated


def _segment_peak(audio_array: np.ndarray, sample_rate: int, start: float, end: float) -> float | None:
    """Internal peak helper with the correct sample-rate indexing."""

    start_idx = max(0, int(round(start * sample_rate)))
    end_idx = min(np.asarray(audio_array).shape[0], int(round(end * sample_rate)))
    if end_idx <= start_idx:
        return None
    return peak_dbfs(np.asarray(audio_array)[start_idx:end_idx])


def robust_category_loudness(
    segments: Iterable[dict[str, Any]],
    label: str | None = None,
    type_values: set[str] | None = None,
    source_subtype_values: set[str] | None = None,
    min_segment_duration: float = 1.0,
    method: str = "trimmed_duration_weighted_mean",
) -> dict[str, Any]:
    """Compute a robust category loudness estimate from segment measurements.

    The estimate excludes silence, low-duration segments, missing LUFS values,
    and obvious peak-heavy outliers before calculating a median or duration-
    weighted trimmed mean. It never normalizes individual segments.
    """

    candidates: list[dict[str, Any]] = []
    excluded: dict[str, int] = {
        "short": 0,
        "silence": 0,
        "missing_lufs": 0,
        "peak_outlier": 0,
        "low_confidence": 0,
        "mixed": 0,
    }
    for raw in segments:
        segment = dict(raw)
        if label is not None and segment.get("label") != label:
            continue
        if type_values is not None and segment.get("type") not in type_values:
            continue
        if source_subtype_values is not None and segment.get("source_subtype") not in source_subtype_values:
            continue
        if segment.get("label") == "silence" or segment.get("type") == "silence":
            excluded["silence"] += 1
            continue
        if segment.get("label") == "mixed":
            excluded["mixed"] += 1
            continue
        if float(segment.get("confidence") or 1.0) < 0.45:
            excluded["low_confidence"] += 1
            continue
        duration = float(segment.get("duration") or (float(segment.get("end", 0)) - float(segment.get("start", 0))))
        lufs = segment.get("lufs")
        if duration < min_segment_duration or lufs is None:
            excluded["short" if duration < min_segment_duration else "missing_lufs"] += 1
            continue
        try:
            lufs_value = float(lufs)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(lufs_value):
            continue
        peak = segment.get("peak_dbfs")
        # Skip very peak-heavy short events, which are often impacts, explosions,
        # or effects that should not pull the source category reference upward.
        if peak is not None and float(peak) > -0.5 and duration < 3.0:
            excluded["peak_outlier"] += 1
            continue
        segment["duration"] = duration
        segment["lufs"] = lufs_value
        candidates.append(segment)

    if not candidates:
        return {
            "lufs": None,
            "count": 0,
            "total_duration": 0.0,
            "method": method,
            "excluded_reason": "no_valid_segments",
            "excluded": excluded,
        }

    if len(candidates) <= 2 or method == "median":
        values = [float(item["lufs"]) for item in candidates]
        return {
            "lufs": float(np.median(values)),
            "count": len(candidates),
            "total_duration": float(sum(float(item["duration"]) for item in candidates)),
            "method": "median",
            "excluded": excluded,
        }

    sorted_items = sorted(candidates, key=lambda item: float(item["lufs"]))
    trim_each_side = max(1, int(round(len(sorted_items) * 0.1)))
    if len(sorted_items) - 2 * trim_each_side >= 2:
        sorted_items = sorted_items[trim_each_side:-trim_each_side]

    weights = np.array([float(item["duration"]) for item in sorted_items], dtype=np.float64)
    np_values = np.array([float(item["lufs"]) for item in sorted_items], dtype=np.float64)
    estimate = (
        float(np.median(np_values)) if float(weights.sum()) <= 0 else float(np.average(np_values, weights=weights))
    )
    return {
        "lufs": estimate,
        "count": len(sorted_items),
        "total_duration": float(weights.sum()),
        "method": "trimmed_duration_weighted_mean",
        "excluded": excluded,
    }
