"""Baseline comparison helpers."""

from __future__ import annotations

import shutil
import subprocess
from pathlib import Path
from typing import Any

import numpy as np

from vnlb.analysis.loudness import annotate_segments_with_loudness, measure_lufs
from vnlb.config import ProcessingConfig
from vnlb.io.ffmpeg_utils import mux_audio_with_video
from vnlb.io.paths import make_output_dir
from vnlb.processing.envelope import build_gain_envelope
from vnlb.processing.gain_planner import cap_gain, create_gain_plan
from vnlb.processing.renderer import finalize_outputs, render_processed_wav
from vnlb.reports.report_writer import write_report_json
from vnlb.utils.audio_math import db_to_linear, peak_dbfs, read_audio, write_audio


def compare_file(
    input_path: str | Path,
    config: ProcessingConfig,
    output_dir: str | Path | None = None,
    hf_token: str | None = None,
    hf_token_env: str | None = None,
    manual_labels_path: str | Path | None = None,
    skip_diarization: bool = False,
) -> dict[str, Any]:
    """Run category-aware processing beside global-gain and loudnorm baselines."""

    from vnlb.pipeline import analyze_file

    out_dir = make_output_dir(input_path, output_dir)
    analysis = analyze_file(
        input_path=input_path,
        config=config,
        output_dir=out_dir,
        hf_token=hf_token,
        hf_token_env=hf_token_env,
        manual_labels_path=manual_labels_path,
        skip_diarization=skip_diarization,
    )
    warnings = list(analysis.get("warnings", []))
    render_wav = Path(analysis["render_wav"])

    category_wav = out_dir / "processed_category_aware.wav"
    category_render = render_processed_wav(
        render_wav,
        category_wav,
        analysis["timeline"],
        smoothing_ms=config.smoothing_ms,
        true_peak_limit_db=config.true_peak_limit_db,
    )
    category_output = _finalize_named_output(
        analysis["input_file"], category_wav, out_dir, analysis["is_video"], "processed_category_aware"
    )

    global_gain_wav, global_gain_info = _render_global_gain(render_wav, out_dir / "processed_global_gain.wav", config)
    global_gain_output = _finalize_named_output(
        analysis["input_file"], global_gain_wav, out_dir, analysis["is_video"], "processed_global_gain"
    )

    loudnorm_output: dict[str, Any] = {}
    loudnorm_info: dict[str, Any] = {"skipped": True}
    if shutil.which("ffmpeg"):
        try:
            loudnorm_wav = out_dir / "processed_global_loudnorm.wav"
            _render_ffmpeg_loudnorm(render_wav, loudnorm_wav, config.target_lufs, config.true_peak_limit_db)
            loudnorm_output = _finalize_named_output(
                analysis["input_file"], loudnorm_wav, out_dir, analysis["is_video"], "processed_global_loudnorm"
            )
            loudnorm_info = {"skipped": False, "processed_wav": str(loudnorm_wav.resolve())}
        except Exception as exc:
            warnings.append(f"global_loudnorm baseline failed and was skipped: {exc}")
            loudnorm_info = {"skipped": True, "warning": str(exc)}
    else:
        warnings.append("global_loudnorm baseline skipped because ffmpeg is not on PATH.")

    compare_report = _build_compare_report(
        analysis=analysis,
        config=config,
        category_render=category_render,
        global_gain_info=global_gain_info,
        loudnorm_info=loudnorm_info,
        outputs={
            "category_aware": category_output,
            "global_gain": global_gain_output,
            "global_loudnorm": loudnorm_output,
        },
        warnings=warnings,
    )
    report_json = write_report_json(compare_report, out_dir / "compare_report.json")
    report_md = _write_compare_markdown(compare_report, out_dir / "compare_report.md")
    loudness_plot = _write_loudness_timeline_plot(analysis["timeline"], out_dir / "loudness_timeline.png")
    envelope_plot = _write_gain_envelope_plot(analysis["timeline"], render_wav, config, out_dir / "gain_envelope.png")
    compare_report["output_files"].update(
        {
            "compare_report_json": str(report_json.resolve()),
            "compare_report_md": str(report_md.resolve()),
            "loudness_timeline_png": str(loudness_plot.resolve()) if loudness_plot else None,
            "gain_envelope_png": str(envelope_plot.resolve()) if envelope_plot else None,
        }
    )
    write_report_json(compare_report, report_json)
    return compare_report


def _render_global_gain(render_wav: Path, output_wav: Path, config: ProcessingConfig) -> tuple[Path, dict[str, Any]]:
    """Render a simple global-gain baseline."""

    audio, sample_rate = read_audio(render_wav)
    lufs = measure_lufs(audio, sample_rate)
    raw_gain = 0.0 if lufs is None else config.target_lufs - lufs
    gain_db = cap_gain(raw_gain, config.max_gain_db, config.max_cut_db)
    processed = np.asarray(audio, dtype=np.float32) * db_to_linear(gain_db)
    from vnlb.processing.limiter import apply_peak_safety

    processed, peak_info = apply_peak_safety(processed, config.true_peak_limit_db)
    peak_info["pre_peak_dbfs"] = peak_dbfs(np.asarray(audio, dtype=np.float32))
    write_audio(output_wav, processed, sample_rate)
    return output_wav, {
        "input_lufs": lufs,
        "target_lufs": config.target_lufs,
        "gain_db": gain_db,
        "peak_safety": peak_info,
    }


def _render_ffmpeg_loudnorm(render_wav: Path, output_wav: Path, target_lufs: float, peak_limit_db: float) -> None:
    """Render an FFmpeg loudnorm baseline to WAV."""

    command = [
        "ffmpeg",
        "-y",
        "-i",
        str(render_wav),
        "-af",
        f"loudnorm=I={target_lufs}:TP={peak_limit_db}:LRA=11",
        str(output_wav),
    ]
    completed = subprocess.run(command, capture_output=True, text=True, check=False)
    if completed.returncode != 0:
        raise RuntimeError((completed.stderr or completed.stdout or "ffmpeg loudnorm failed")[-2000:])


def _finalize_named_output(
    input_file: str | Path, wav_path: Path, out_dir: Path, is_video: bool, stem: str
) -> dict[str, Any]:
    """Create named compare output files."""

    if is_video:
        try:
            video = mux_audio_with_video(input_file, wav_path, out_dir / f"{stem}.mp4")
            return {"processed_video": str(video.resolve()), "processed_wav": str(wav_path.resolve())}
        except Exception as exc:
            return {"processed_video": None, "processed_wav": str(wav_path.resolve()), "warning": str(exc)}
    return finalize_outputs(input_file, wav_path, out_dir / f"{stem}.wav", is_video=False)


def _build_compare_report(
    analysis: dict[str, Any],
    config: ProcessingConfig,
    category_render: dict[str, Any],
    global_gain_info: dict[str, Any],
    loudnorm_info: dict[str, Any],
    outputs: dict[str, Any],
    warnings: list[str],
) -> dict[str, Any]:
    """Build compare report data."""

    before = analysis.get("report", {})
    after_stats = _after_category_stats(category_render["processed_wav"], analysis["timeline"], config)
    return {
        "mode": config.mode,
        "explanation": {
            "category_aware": "Uses one gain offset per narrator/source category and preserves within-source dynamics.",
            "global_loudnorm": "Normalizes the entire program globally and cannot distinguish narrator/source category differences.",
            "global_gain": "Applies one gain to the whole track based on full-file LUFS.",
        },
        "before": {
            "narrator_lufs": before.get("narrator_lufs"),
            "source_reference_lufs": before.get("source_lufs"),
            "peak_dbfs": category_render.get("peak_safety", {}).get("pre_peak_dbfs"),
        },
        "after_category_aware": after_stats,
        "global_gain": global_gain_info,
        "global_loudnorm": loudnorm_info,
        "mixed_segment_count": before.get("segment_statistics", {}).get("label_counts", {}).get("mixed", 0),
        "computed_gains": analysis.get("gain_plan", {}).get("computed_gains", {}),
        "output_files": outputs,
        "warnings": list(dict.fromkeys(warnings)),
    }


def _after_category_stats(
    processed_wav: str | Path, timeline: list[dict[str, Any]], config: ProcessingConfig
) -> dict[str, Any]:
    """Measure post-processing category loudness with the same segment timeline."""

    audio, sample_rate = read_audio(processed_wav)
    annotated = annotate_segments_with_loudness(timeline, audio, sample_rate)
    plan = create_gain_plan(annotated, config)
    peak = peak_dbfs(np.asarray(audio, dtype=np.float32))
    peak_info = plan.get("category_loudness", {})
    return {
        "narrator_lufs": _lufs(peak_info.get("narrator", {})),
        "source_reference_lufs": _lufs(peak_info.get("source_reference", {})),
        "peak_dbfs": peak,
    }


def _lufs(stat: dict[str, Any]) -> float | None:
    value = stat.get("lufs") if isinstance(stat, dict) else None
    return None if value is None else float(value)


def _write_compare_markdown(report: dict[str, Any], output_md: Path) -> Path:
    """Write a small human-readable compare report."""

    lines = [
        "# VNLB Compare Report",
        "",
        "## What this compares",
        "",
        "- category_aware: category-level narrator/source gain offsets that preserve source dynamics.",
        "- global_loudnorm: FFmpeg whole-track loudness normalization when FFmpeg is available.",
        "- global_gain: one gain value applied to the whole audio track.",
        "",
        "## Summary",
        "",
        f"- Mode: `{report.get('mode')}`",
        f"- Before narrator LUFS: `{report.get('before', {}).get('narrator_lufs')}`",
        f"- Before source reference LUFS: `{report.get('before', {}).get('source_reference_lufs')}`",
        f"- Category-aware gains: `{report.get('computed_gains')}`",
        f"- Mixed segment count: `{report.get('mixed_segment_count')}`",
        "",
        "## Warnings",
        "",
    ]
    warnings = report.get("warnings") or ["None"]
    lines.extend(f"- {warning}" for warning in warnings)
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_md


def _write_loudness_timeline_plot(timeline: list[dict[str, Any]], output_png: Path) -> Path | None:
    """Plot segment LUFS over time."""

    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return None
    fig, ax = plt.subplots(figsize=(12, 4))
    for segment in timeline:
        if segment.get("lufs") is None:
            continue
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", start))
        ax.plot([start, end], [float(segment["lufs"]), float(segment["lufs"])], linewidth=4)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Segment LUFS")
    ax.set_title("Segment loudness timeline")
    fig.tight_layout()
    fig.savefig(output_png, dpi=140)
    plt.close(fig)
    return output_png


def _write_gain_envelope_plot(
    timeline: list[dict[str, Any]], render_wav: Path, config: ProcessingConfig, output_png: Path
) -> Path | None:
    """Plot the category-aware gain envelope."""

    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        return None
    audio, sample_rate = read_audio(render_wav)
    sample_count = int(np.asarray(audio).shape[0])
    envelope = build_gain_envelope(timeline, sample_rate, sample_count, config.smoothing_ms)
    step = max(1, len(envelope) // 4000)
    times = np.arange(0, len(envelope), step) / float(sample_rate)
    gains = 20.0 * np.log10(np.maximum(envelope[::step], 1e-8))
    fig, ax = plt.subplots(figsize=(12, 4))
    ax.plot(times, gains)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Gain (dB)")
    ax.set_title("Category-aware gain envelope")
    fig.tight_layout()
    fig.savefig(output_png, dpi=140)
    plt.close(fig)
    return output_png
