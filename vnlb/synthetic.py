"""Legal synthetic demo generation for tests and examples."""

from __future__ import annotations

import argparse
import csv
import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from vnlb.utils.audio_math import write_audio


def generate_synthetic_wav(output: str | Path, duration: float = 30.0, sample_rate: int = 48000) -> dict[str, Any]:
    """Generate a fully synthetic WAV demo and ground-truth timeline."""

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    total_samples = int(round(duration * sample_rate))
    audio = np.zeros(total_samples, dtype=np.float32)
    segments = _default_segments(duration)
    rng = np.random.default_rng(42)

    for segment in segments:
        start = int(round(segment["start"] * sample_rate))
        end = int(round(segment["end"] * sample_rate))
        t = np.arange(end - start, dtype=np.float32) / sample_rate
        label = segment["label"]
        subtype = segment["source_subtype"]
        if label == "narrator":
            signal = _am_tone(t, 190.0, 0.18, 4.0)
        elif subtype == "source_speech":
            signal = _am_tone(t, 330.0, 0.08, 5.5)
        elif subtype in {"source_music_noise", "source_music"}:
            signal = 0.06 * np.sin(2 * np.pi * 220 * t) + 0.04 * np.sin(2 * np.pi * 440 * t)
        elif subtype == "source_effect":
            signal = np.zeros_like(t)
            burst_len = min(len(signal), int(0.25 * sample_rate))
            signal[:burst_len] = 0.7 * np.hanning(burst_len) * rng.uniform(-1, 1, burst_len)
        elif label == "mixed":
            signal = _am_tone(t, 190.0, 0.10, 4.0) + _am_tone(t, 330.0, 0.06, 5.5)
        else:
            signal = np.zeros_like(t)
        audio[start:end] += signal.astype(np.float32)

    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    if peak > 0.95:
        audio *= 0.95 / peak
    write_audio(output_path, audio, sample_rate)
    timeline_path = output_path.parent / "ground_truth_timeline.csv"
    _write_ground_truth(timeline_path, segments)
    return {"output_wav": str(output_path.resolve()), "ground_truth_timeline": str(timeline_path.resolve())}


def generate_synthetic_video(output: str | Path, duration: float = 30.0) -> dict[str, Any]:
    """Generate a simple legal MP4 with synthetic audio when FFmpeg is available."""

    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    wav_path = output_path.with_suffix(".wav")
    info = generate_synthetic_wav(wav_path, duration=duration)
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required for synthetic video generation but is not on PATH.")
    command = [
        "ffmpeg",
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=0x1f2937:s=1280x720:d={duration}",
        "-i",
        str(wav_path),
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-shortest",
        str(output_path),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout or "ffmpeg synthetic video failed")[-2000:])
    info["output_video"] = str(output_path.resolve())
    return info


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m vnlb.synthetic")
    subparsers = parser.add_subparsers(dest="command", required=True)
    generate = subparsers.add_parser("generate", help="Generate synthetic WAV and ground-truth CSV.")
    generate.add_argument("--output", required=True)
    generate.add_argument("--duration", type=float, default=30.0)
    generate_video = subparsers.add_parser("generate-video", help="Generate synthetic MP4 when FFmpeg is installed.")
    generate_video.add_argument("--output", required=True)
    generate_video.add_argument("--duration", type=float, default=30.0)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.command == "generate":
            info = generate_synthetic_wav(args.output, duration=args.duration)
        else:
            info = generate_synthetic_video(args.output, duration=args.duration)
    except Exception as exc:
        parser.exit(1, f"synthetic generation failed: {exc}\n")
    import json

    print(json.dumps(info, indent=2, ensure_ascii=False))
    return 0


def _am_tone(t: np.ndarray, freq: float, amp: float, mod_freq: float) -> np.ndarray:
    """Create a speech-surrogate amplitude-modulated tone plus light noise."""

    mod = 0.55 + 0.45 * np.sin(2 * np.pi * mod_freq * t)
    return amp * mod * np.sin(2 * np.pi * freq * t)


def _default_segments(duration: float) -> list[dict[str, Any]]:
    """Return synthetic timeline segments clipped to the requested duration."""

    raw = [
        (0.0, 5.0, "narrator", "none", "SPEAKER_00", "synthetic narrator"),
        (5.0, 10.0, "source", "source_speech", "SPEAKER_01", "synthetic source speech"),
        (10.0, 15.0, "narrator", "none", "SPEAKER_00", "synthetic narrator"),
        (15.0, 20.0, "source", "source_music_noise", "", "synthetic music/noise"),
        (20.0, 24.0, "mixed", "source_unknown", "", "synthetic overlap"),
        (24.0, 25.0, "source", "source_effect", "", "synthetic effect burst"),
        (25.0, duration, "silence", "none", "", "synthetic silence"),
    ]
    segments = []
    for start, end, label, subtype, speaker, note in raw:
        if start >= duration:
            continue
        clipped_end = min(end, duration)
        if clipped_end > start:
            segments.append(
                {
                    "start": start,
                    "end": clipped_end,
                    "label": label,
                    "source_subtype": subtype,
                    "speaker": speaker,
                    "confidence": 1.0 if label != "mixed" else 0.6,
                    "note": note,
                }
            )
    return segments


def _write_ground_truth(path: Path, segments: list[dict[str, Any]]) -> None:
    """Write ground-truth timeline CSV."""

    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["start", "end", "label", "source_subtype", "speaker", "confidence", "note"],
        )
        writer.writeheader()
        writer.writerows(segments)


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
