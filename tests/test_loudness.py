from __future__ import annotations

import numpy as np

from vnlb.analysis.loudness import measure_lufs, measure_segment_lufs


def test_measure_lufs_sine_does_not_crash() -> None:
    sample_rate = 16000
    t = np.arange(sample_rate, dtype=np.float32) / sample_rate
    audio = 0.1 * np.sin(2 * np.pi * 440 * t)
    value = measure_lufs(audio, sample_rate)
    assert value is None or isinstance(value, float)


def test_too_short_segment_returns_none() -> None:
    sample_rate = 16000
    audio = np.zeros(sample_rate, dtype=np.float32)
    assert measure_segment_lufs(audio, sample_rate, 0.0, 0.1) is None
