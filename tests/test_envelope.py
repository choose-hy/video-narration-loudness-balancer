from __future__ import annotations

import numpy as np

from vnlb.processing.envelope import build_gain_envelope


def test_envelope_length_and_smoothing() -> None:
    timeline = [
        {"start": 0.0, "end": 1.0, "applied_gain_db": 0.0},
        {"start": 1.0, "end": 2.0, "applied_gain_db": 6.0},
    ]
    envelope = build_gain_envelope(timeline, sample_rate=1000, sample_count=2000, smoothing_ms=250)
    assert len(envelope) == 2000
    max_jump = float(np.max(np.abs(np.diff(envelope))))
    assert max_jump < 0.05
    assert envelope[100] == 1.0
    assert envelope[-1] > 1.9
