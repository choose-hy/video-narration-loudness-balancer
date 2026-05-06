"""Helpers for extracting user-facing media metadata."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from vnlb.io.ffmpeg_utils import get_media_info as ffprobe_media_info
from vnlb.io.ffmpeg_utils import has_video_stream


def summarize_media(input_path: str | Path) -> dict[str, Any]:
    """Return compact input metadata suitable for reports."""

    info = ffprobe_media_info(input_path)
    fmt = info.get("format", {})
    streams = info.get("streams", [])
    audio_streams = [stream for stream in streams if stream.get("codec_type") == "audio"]
    video_streams = [stream for stream in streams if stream.get("codec_type") == "video"]
    duration = None
    try:
        duration = float(fmt.get("duration")) if fmt.get("duration") is not None else None
    except (TypeError, ValueError):
        duration = None
    return {
        "path": str(Path(input_path).resolve()),
        "format_name": fmt.get("format_name"),
        "duration": duration,
        "bit_rate": fmt.get("bit_rate"),
        "has_video": has_video_stream(info),
        "audio_streams": audio_streams,
        "video_streams": video_streams,
    }
