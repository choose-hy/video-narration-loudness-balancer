"""Gain envelope generation."""

from __future__ import annotations

from typing import Any

import numpy as np

from vnlb.utils.audio_math import db_to_linear


def build_gain_envelope(
    timeline: list[dict[str, Any]],
    sample_rate: int,
    sample_count: int,
    smoothing_ms: int = 250,
) -> np.ndarray:
    """Build a sample-level gain envelope with smoothed segment boundaries."""

    if sample_rate <= 0:
        raise ValueError("sample_rate must be positive.")
    if sample_count < 0:
        raise ValueError("sample_count must be non-negative.")
    envelope_db = np.zeros(sample_count, dtype=np.float32)
    if sample_count == 0:
        return envelope_db

    ordered = sorted(timeline, key=lambda item: float(item.get("start", 0.0)))
    for segment in ordered:
        start_idx = _time_to_index(float(segment.get("start", 0.0)), sample_rate, sample_count)
        end_idx = _time_to_index(float(segment.get("end", 0.0)), sample_rate, sample_count)
        if end_idx > start_idx:
            envelope_db[start_idx:end_idx] = float(segment.get("applied_gain_db", segment.get("gain_db", 0.0)) or 0.0)

    smoothing_samples = int(round(sample_rate * max(0, smoothing_ms) / 1000.0))
    if smoothing_samples <= 1 or len(ordered) <= 1:
        return np.array([db_to_linear(float(db)) for db in envelope_db], dtype=np.float32)

    half = max(1, smoothing_samples // 2)
    for prev, current in zip(ordered, ordered[1:], strict=False):
        boundary = _time_to_index(float(current.get("start", prev.get("end", 0.0))), sample_rate, sample_count)
        left = max(0, boundary - half)
        right = min(sample_count, boundary + half)
        if right <= left:
            continue
        prev_gain = float(prev.get("applied_gain_db", prev.get("gain_db", 0.0)) or 0.0)
        next_gain = float(current.get("applied_gain_db", current.get("gain_db", 0.0)) or 0.0)
        if abs(prev_gain - next_gain) < 1e-6:
            continue
        ramp = np.linspace(prev_gain, next_gain, right - left, endpoint=False, dtype=np.float32)
        envelope_db[left:right] = ramp

    return np.power(10.0, envelope_db / 20.0).astype(np.float32)


def _time_to_index(seconds: float, sample_rate: int, sample_count: int) -> int:
    """Convert seconds to a clipped sample index."""

    return max(0, min(sample_count, int(round(seconds * sample_rate))))
