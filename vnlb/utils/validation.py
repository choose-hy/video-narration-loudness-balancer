"""Input validation helpers."""

from __future__ import annotations

from pathlib import Path

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}
AUDIO_EXTENSIONS = {".wav", ".mp3", ".aac", ".m4a", ".flac", ".ogg"}


def ensure_existing_file(path: str | Path) -> Path:
    """Return a resolved path or raise a user-readable error."""

    resolved = Path(path).expanduser().resolve()
    if not resolved.exists() or not resolved.is_file():
        raise FileNotFoundError(f"Input file does not exist: {resolved}")
    return resolved


def is_video_path(path: str | Path) -> bool:
    """Return True when the file extension is a known video container."""

    return Path(path).suffix.lower() in VIDEO_EXTENSIONS


def is_audio_path(path: str | Path) -> bool:
    """Return True when the file extension is a known audio container."""

    return Path(path).suffix.lower() in AUDIO_EXTENSIONS
