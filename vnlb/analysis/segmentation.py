"""Optional richer segmentation wrappers."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from vnlb.analysis.vad import detect_speech_segments

LOGGER = logging.getLogger(__name__)


def run_segmentation(audio_path: str | Path, use_inaspeech: bool = False) -> tuple[list[dict[str, Any]], list[str]]:
    """Run speech/music/noise segmentation with safe fallback to VAD."""

    warnings: list[str] = []
    if use_inaspeech:
        try:
            segments = _run_inaspeech(audio_path)
            if segments:
                return segments, warnings
            warnings.append("inaSpeechSegmenter returned no segments; using VAD fallback.")
        except Exception as exc:
            warnings.append(f"inaSpeechSegmenter unavailable or failed: {exc}. Using VAD fallback.")
            LOGGER.debug("inaSpeechSegmenter failed", exc_info=True)
    vad_segments, vad_warnings = detect_speech_segments(audio_path, prefer_silero=True)
    warnings.extend(vad_warnings)
    return vad_segments, warnings


def _run_inaspeech(audio_path: str | Path) -> list[dict[str, Any]]:
    """Run inaSpeechSegmenter if installed."""

    try:
        from inaSpeechSegmenter import Segmenter  # type: ignore
    except Exception as exc:
        raise RuntimeError("inaSpeechSegmenter is not installed") from exc

    segmenter = Segmenter()
    raw_segments = segmenter(str(audio_path))
    mapped: list[dict[str, Any]] = []
    for label, start, end in raw_segments:
        normalized = str(label).lower()
        if "speech" in normalized or normalized in {"male", "female"}:
            kind = "speech"
        elif "music" in normalized:
            kind = "music"
        elif "noise" in normalized:
            kind = "noise"
        elif "silence" in normalized:
            kind = "silence"
        else:
            kind = "unknown"
        if float(end) > float(start):
            mapped.append(
                {
                    "start": float(start),
                    "end": float(end),
                    "type": kind,
                    "confidence": 0.75,
                    "source": "inaSpeechSegmenter",
                    "raw_type": str(label),
                }
            )
    return mapped
