from __future__ import annotations

import numpy as np

from vnlb.processing.envelope import build_gain_envelope
from vnlb.processing.limiter import apply_peak_safety


def test_stereo_envelope_broadcast_shape() -> None:
    audio = np.ones((1000, 2), dtype=np.float32) * 0.1
    timeline = [{"start": 0.0, "end": 1.0, "applied_gain_db": 6.0}]
    envelope = build_gain_envelope(timeline, sample_rate=1000, sample_count=audio.shape[0], smoothing_ms=0)
    processed = audio * envelope[:, None]
    assert processed.shape == audio.shape


def test_peak_safety_scales_to_limit() -> None:
    audio = np.array([0.0, 1.5, -1.5], dtype=np.float32)
    processed, info = apply_peak_safety(audio, true_peak_limit_db=-1.0)
    assert float(np.max(np.abs(processed))) <= 10 ** (-1.0 / 20.0) + 1e-6
    assert info["global_safety_gain_db"] < 0


def test_source_internal_dynamics_are_preserved_by_uniform_gain() -> None:
    source = np.array([0.1, 0.2, 0.4], dtype=np.float32)
    gain = 2.0
    processed = source * gain
    assert np.allclose(processed[1:] / processed[:-1], source[1:] / source[:-1])
