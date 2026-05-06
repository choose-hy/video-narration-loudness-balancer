"""Optional pyannote.audio speaker diarization wrapper."""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class DiarizationResult:
    """Diarization intervals plus warnings."""

    intervals: list[dict[str, Any]]
    speakers: list[str]
    warnings: list[str]


class PyannoteDiarizer:
    """Load and run a pyannote.audio diarization pipeline when configured."""

    def __init__(self, hf_token: str | None = None, pipeline_name: str | None = None) -> None:
        self.hf_token = hf_token or os.getenv("HF_TOKEN")
        self.pipeline_name = (
            pipeline_name or os.getenv("PYANNOTE_PIPELINE") or "pyannote/speaker-diarization-community-1"
        )

    def run(self, audio_path: str | Path, skip: bool = False) -> DiarizationResult:
        """Run diarization or return a warning-only fallback result."""

        if skip:
            return DiarizationResult([], [], ["Diarization skipped by user."])
        if not self.hf_token:
            return DiarizationResult([], [], ["HF_TOKEN not provided; using non-diarization fallback mode."])
        try:
            from pyannote.audio import Pipeline  # type: ignore
        except Exception as exc:
            return DiarizationResult([], [], [f"pyannote.audio is not installed: {exc}."])

        try:
            try:
                pipeline = Pipeline.from_pretrained(self.pipeline_name, token=self.hf_token)
            except TypeError:
                pipeline = Pipeline.from_pretrained(self.pipeline_name, use_auth_token=self.hf_token)
            diarization = pipeline(str(audio_path))
        except Exception as exc:
            LOGGER.debug("pyannote diarization failed", exc_info=True)
            return DiarizationResult(
                [],
                [],
                [
                    "pyannote.audio diarization failed. Check HF_TOKEN, model terms, dependency versions, and device setup. "
                    f"Original error: {exc}"
                ],
            )

        intervals: list[dict[str, Any]] = []
        speakers: set[str] = set()
        for turn, _, speaker in diarization.itertracks(yield_label=True):
            start = float(turn.start)
            end = float(turn.end)
            if end <= start:
                continue
            speaker_name = str(speaker)
            speakers.add(speaker_name)
            intervals.append(
                {
                    "start": start,
                    "end": end,
                    "speaker": speaker_name,
                    "confidence": None,
                    "source": "pyannote.audio",
                }
            )
        intervals.sort(key=lambda item: (float(item["start"]), float(item["end"])))
        return DiarizationResult(intervals, sorted(speakers), [])
