"""Peak safety scaling."""

from __future__ import annotations

from typing import Any

import numpy as np

from vnlb.utils.audio_math import db_to_linear, linear_to_db


def apply_peak_safety(audio: np.ndarray, true_peak_limit_db: float = -1.0) -> tuple[np.ndarray, dict[str, Any]]:
    """Scale the full output down if sample peak exceeds the requested limit."""

    arr = np.asarray(audio, dtype=np.float32)
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    target_peak = db_to_linear(true_peak_limit_db)
    clip_count = int(np.sum(np.abs(arr) >= 1.0)) if arr.size else 0
    sample_count = int(arr.size)
    if peak <= 0:
        return arr, {
            "post_peak_dbfs_before_safety": None,
            "target_peak_dbfs": float(true_peak_limit_db),
            "global_safety_gain_db": 0.0,
            "final_peak_dbfs": None,
            "clipping_count_before_safety": clip_count,
            "clipping_rate_before_safety": 0.0,
            "scaled": False,
            "note": "true_peak_limit_db is enforced as sample-peak safety in the current alpha unless FFmpeg true-peak/loudnorm validation is enabled.",
        }
    if peak > target_peak:
        scale = target_peak / peak
        gain_db = linear_to_db(scale)
        scaled = (arr * scale).astype(np.float32)
        final_peak = float(np.max(np.abs(scaled))) if scaled.size else 0.0
        return scaled, {
            "post_peak_dbfs_before_safety": linear_to_db(peak),
            "target_peak_dbfs": float(true_peak_limit_db),
            "global_safety_gain_db": float(gain_db),
            "final_peak_dbfs": linear_to_db(final_peak) if final_peak > 0 else None,
            "clipping_count_before_safety": clip_count,
            "clipping_rate_before_safety": float(clip_count / max(1, sample_count)),
            "scaled": True,
            "note": "true_peak_limit_db is enforced as sample-peak safety in the current alpha unless FFmpeg true-peak/loudnorm validation is enabled.",
        }
    return arr, {
        "post_peak_dbfs_before_safety": linear_to_db(peak),
        "target_peak_dbfs": float(true_peak_limit_db),
        "global_safety_gain_db": 0.0,
        "final_peak_dbfs": linear_to_db(peak),
        "clipping_count_before_safety": clip_count,
        "clipping_rate_before_safety": float(clip_count / max(1, sample_count)),
        "scaled": False,
        "note": "true_peak_limit_db is enforced as sample-peak safety in the current alpha unless FFmpeg true-peak/loudnorm validation is enabled.",
    }
