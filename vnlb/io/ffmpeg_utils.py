"""FFmpeg and ffprobe wrappers."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path
from typing import Any


class FFmpegError(RuntimeError):
    """Raised when an FFmpeg command fails."""


def check_ffmpeg() -> None:
    """Raise a clear error when ffmpeg or ffprobe is unavailable."""

    missing = [name for name in ("ffmpeg", "ffprobe") if shutil.which(name) is None]
    if missing:
        raise FFmpegError(
            "Missing required FFmpeg executable(s): "
            + ", ".join(missing)
            + ". Install FFmpeg and ensure ffmpeg/ffprobe are on PATH."
        )


def run_command(command: list[str]) -> subprocess.CompletedProcess[str]:
    """Run a subprocess command and raise FFmpegError on failure."""

    completed = subprocess.run(command, capture_output=True, text=True)
    if completed.returncode != 0:
        stderr = (completed.stderr or "").strip()
        stdout = (completed.stdout or "").strip()
        details = stderr or stdout or "No FFmpeg output captured."
        raise FFmpegError(f"Command failed: {' '.join(command)}\n{details[-3000:]}")
    return completed


def get_media_info(input_path: str | Path) -> dict[str, Any]:
    """Return ffprobe JSON media information."""

    check_ffmpeg()
    command = [
        "ffprobe",
        "-v",
        "error",
        "-print_format",
        "json",
        "-show_format",
        "-show_streams",
        str(input_path),
    ]
    completed = run_command(command)
    try:
        return json.loads(completed.stdout)
    except json.JSONDecodeError as exc:
        raise FFmpegError(f"Could not parse ffprobe JSON for '{input_path}'.") from exc


def has_video_stream(media_info: dict[str, Any]) -> bool:
    """Return True if ffprobe metadata contains at least one video stream."""

    return any(stream.get("codec_type") == "video" for stream in media_info.get("streams", []))


def extract_audio_for_analysis(input_path: str | Path, output_wav: str | Path) -> Path:
    """Extract mono 16 kHz PCM WAV for VAD, diarization, and lightweight analysis."""

    check_ffmpeg()
    output = Path(output_wav)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-map",
        "0:a:0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(output),
    ]
    run_command(command)
    return output


def extract_audio_for_render(input_path: str | Path, output_wav: str | Path) -> Path:
    """Extract first audio stream as PCM WAV for final gain-envelope rendering."""

    check_ffmpeg()
    output = Path(output_wav)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_path),
        "-vn",
        "-map",
        "0:a:0",
        "-c:a",
        "pcm_s16le",
        str(output),
    ]
    run_command(command)
    return output


def mux_audio_with_video(input_video: str | Path, processed_audio: str | Path, output_video: str | Path) -> Path:
    """Mux processed audio with the original video stream, copying video by default."""

    check_ffmpeg()
    output = Path(output_video)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_video),
        "-i",
        str(processed_audio),
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-c:v",
        "copy",
        "-c:a",
        "aac",
        "-b:a",
        "192k",
        "-shortest",
        str(output),
    ]
    run_command(command)
    return output


def encode_mp3(input_wav: str | Path, output_mp3: str | Path) -> Path:
    """Encode a WAV file to MP3 for audio-only outputs."""

    check_ffmpeg()
    output = Path(output_mp3)
    output.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(input_wav),
        "-codec:a",
        "libmp3lame",
        "-q:a",
        "2",
        str(output),
    ]
    run_command(command)
    return output
