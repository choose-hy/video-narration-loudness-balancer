"""Narrator speaker scoring heuristics."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

import numpy as np


def detect_narrator_speaker(
    diarization_intervals: list[dict[str, Any]],
    duration: float | None = None,
    confidence_threshold: float = 0.45,
) -> dict[str, Any]:
    """Infer the narrator speaker from diarization intervals.

    The scoring favors speakers that recur throughout the whole file, appear in
    many intervals, have substantial total duration, and exhibit stable loudness.
    """

    if not diarization_intervals:
        return {
            "narrator_speaker": None,
            "score": 0.0,
            "low_confidence": True,
            "reason": {},
            "speaker_scores": {},
            "warning": "No diarization intervals available; narrator requires manual confirmation.",
        }

    if duration is None:
        duration = max(float(item["end"]) for item in diarization_intervals)
    duration = max(float(duration or 0.0), 1e-6)
    thirds = [(0.0, duration / 3.0), (duration / 3.0, 2.0 * duration / 3.0), (2.0 * duration / 3.0, duration)]
    by_speaker: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for interval in diarization_intervals:
        by_speaker[str(interval["speaker"])].append(interval)

    max_duration = max(sum(_interval_duration(item) for item in items) for items in by_speaker.values())
    max_count = max(len(items) for items in by_speaker.values())
    speaker_scores: dict[str, dict[str, Any]] = {}

    for speaker, intervals in by_speaker.items():
        total_duration = sum(_interval_duration(item) for item in intervals)
        segment_count = len(intervals)
        coverage_values = [_coverage_in_range(intervals, start, end) for start, end in thirds]
        coverage_flags = [value > 0.01 for value in coverage_values]
        coverage_score = sum(coverage_flags) / 3.0
        recurrence_score = min(1.0, segment_count / 10.0)
        duration_score = total_duration / max(max_duration, 1e-6)
        count_score = segment_count / max(max_count, 1)
        loudness_stability = _loudness_stability(intervals)
        final_score = (
            0.30 * duration_score
            + 0.20 * count_score
            + 0.25 * coverage_score
            + 0.15 * recurrence_score
            + 0.10 * loudness_stability
        )
        speaker_scores[speaker] = {
            "total_duration": float(total_duration),
            "segment_count": int(segment_count),
            "coverage_first_third": float(coverage_values[0]),
            "coverage_second_third": float(coverage_values[1]),
            "coverage_third_third": float(coverage_values[2]),
            "coverage_across_video": float(coverage_score),
            "recurrence_score": float(recurrence_score),
            "loudness_stability": float(loudness_stability),
            "final_score": float(final_score),
        }

    best_speaker, best = max(speaker_scores.items(), key=lambda pair: pair[1]["final_score"])
    score = float(best["final_score"])
    return {
        "narrator_speaker": best_speaker,
        "score": score,
        "low_confidence": score < confidence_threshold,
        "reason": best,
        "speaker_scores": speaker_scores,
    }


def _interval_duration(interval: dict[str, Any]) -> float:
    """Return interval duration."""

    return max(0.0, float(interval.get("end", 0.0)) - float(interval.get("start", 0.0)))


def _coverage_in_range(intervals: list[dict[str, Any]], start: float, end: float) -> float:
    """Return fraction of a third covered by a speaker."""

    span = max(1e-6, end - start)
    covered = 0.0
    for interval in intervals:
        overlap = max(0.0, min(float(interval["end"]), end) - max(float(interval["start"]), start))
        covered += overlap
    return min(1.0, covered / span)


def _loudness_stability(intervals: list[dict[str, Any]]) -> float:
    """Map speaker LUFS standard deviation to a [0, 1] stability score."""

    values: list[float] = []
    for interval in intervals:
        lufs = interval.get("lufs")
        if lufs is None:
            continue
        try:
            value = float(lufs)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    if len(values) < 2:
        return 0.5
    std = float(np.std(values))
    return float(max(0.0, min(1.0, 1.0 - std / 12.0)))
