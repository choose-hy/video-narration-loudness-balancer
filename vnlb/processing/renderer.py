"""Audio rendering and media finalization."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from vnlb.io.ffmpeg_utils import encode_mp3, mux_audio_with_video
from vnlb.processing.envelope import build_gain_envelope
from vnlb.processing.limiter import apply_peak_safety
from vnlb.utils.audio_math import peak_dbfs, read_audio, write_audio


def render_processed_wav(
    render_wav: str | Path,
    output_wav: str | Path,
    timeline: list[dict[str, Any]],
    smoothing_ms: int = 250,
    true_peak_limit_db: float = -1.0,
) -> dict[str, Any]:
    """Apply a gain envelope to render.wav and write processed.wav."""

    audio, sample_rate = read_audio(render_wav)
    sample_count = int(np.asarray(audio).shape[0])
    pre_peak = peak_dbfs(np.asarray(audio, dtype=np.float32))
    envelope = build_gain_envelope(
        timeline, sample_rate=sample_rate, sample_count=sample_count, smoothing_ms=smoothing_ms
    )
    if np.asarray(audio).ndim == 1:
        processed = np.asarray(audio, dtype=np.float32) * envelope
    else:
        processed = np.asarray(audio, dtype=np.float32) * envelope[:, None]
    processed, limiter_info = apply_peak_safety(processed, true_peak_limit_db=true_peak_limit_db)
    limiter_info["pre_peak_dbfs"] = pre_peak
    output_path = Path(output_wav)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    write_audio(output_path, processed, sample_rate)
    return {
        "processed_wav": str(output_path.resolve()),
        "sample_rate": int(sample_rate),
        "sample_count": int(sample_count),
        "peak_safety": limiter_info,
    }


def finalize_outputs(
    input_path: str | Path,
    processed_wav: str | Path,
    output_path: str | Path,
    is_video: bool,
) -> dict[str, Any]:
    """Mux processed audio into video or create audio-only deliverables."""

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    if is_video:
        final = mux_audio_with_video(input_path, processed_wav, output)
        return {"processed_video": str(final.resolve())}

    # WAV is already the lossless audio output; also produce MP3 for convenience.
    wav_output = output.with_suffix(".wav") if output.suffix.lower() != ".wav" else output
    if Path(processed_wav).resolve() != wav_output.resolve():
        import shutil

        shutil.copyfile(processed_wav, wav_output)
    mp3_output = wav_output.with_suffix(".mp3")
    try:
        encode_mp3(wav_output, mp3_output)
        return {"processed_audio_wav": str(wav_output.resolve()), "processed_audio_mp3": str(mp3_output.resolve())}
    except Exception as exc:
        return {
            "processed_audio_wav": str(wav_output.resolve()),
            "processed_audio_mp3": None,
            "mp3_warning": f"MP3 encoding failed: {exc}",
        }
