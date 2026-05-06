"""End-to-end analysis and processing orchestration."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from vnlb.analysis.classification import classify_segments
from vnlb.analysis.diarization import PyannoteDiarizer
from vnlb.analysis.loudness import annotate_segments_with_loudness, measure_segment_lufs
from vnlb.analysis.narrator_detection import detect_narrator_speaker
from vnlb.analysis.segmentation import run_segmentation
from vnlb.config import ProcessingConfig
from vnlb.io.ffmpeg_utils import extract_audio_for_analysis, extract_audio_for_render
from vnlb.io.media_info import summarize_media
from vnlb.io.paths import default_output_for_input, make_output_dir
from vnlb.processing.gain_planner import create_gain_plan
from vnlb.processing.renderer import finalize_outputs, render_processed_wav
from vnlb.reports.report_writer import write_report_json, write_timeline_plot
from vnlb.reports.timeline_writer import write_timeline_csv
from vnlb.utils.audio_math import peak_dbfs, read_audio, to_mono, write_audio
from vnlb.utils.validation import ensure_existing_file, is_video_path


def analyze_file(
    input_path: str | Path,
    config: ProcessingConfig,
    output_dir: str | Path | None = None,
    hf_token: str | None = None,
    hf_token_env: str | None = None,
    manual_labels_path: str | Path | None = None,
    skip_diarization: bool = False,
    use_inaspeech: bool = False,
) -> dict[str, Any]:
    """Run extraction, segmentation, optional diarization, LUFS, and gain planning."""

    config.validate()
    _load_dotenv_if_available()
    input_file = ensure_existing_file(input_path)
    out_dir = make_output_dir(input_file, output_dir)
    analysis_wav = out_dir / "analysis.wav"
    render_wav = out_dir / "render.wav"
    timeline_csv = out_dir / "timeline.csv"
    report_json = out_dir / "report.json"
    timeline_png = out_dir / "timeline.png"

    media, is_video = _prepare_audio_inputs(input_file, analysis_wav, render_wav)

    render_audio, render_sr = read_audio(render_wav)
    duration = float(media.get("duration") or (render_audio.shape[0] / float(render_sr)))
    warnings: list[str] = []

    base_segments, segmentation_warnings = run_segmentation(analysis_wav, use_inaspeech=use_inaspeech)
    warnings.extend(segmentation_warnings)

    token = _resolve_hf_token(hf_token, hf_token_env)
    diarizer = PyannoteDiarizer(hf_token=token)
    diarization = diarizer.run(analysis_wav, skip=skip_diarization)
    warnings.extend(diarization.warnings)
    diarization_intervals = _annotate_diarization_loudness(diarization.intervals, render_audio, render_sr)

    narrator_guess = detect_narrator_speaker(diarization_intervals, duration=duration)
    if narrator_guess.get("low_confidence"):
        warnings.append("Narrator speaker guess is low confidence; manual confirmation is recommended.")
    narrator_speaker = narrator_guess.get("narrator_speaker")

    manual_labels = load_manual_labels(manual_labels_path) if manual_labels_path else []
    if manual_labels:
        warnings.append(
            "Manual labels were provided and will override automatic segment classification where overlapping."
        )

    classified = classify_segments(
        base_segments=base_segments,
        diarization_intervals=diarization_intervals,
        narrator_speaker=narrator_speaker,
        min_segment_duration=config.min_segment_duration,
        manual_labels=manual_labels,
    )
    timeline = annotate_segments_with_loudness(classified, render_audio, render_sr)
    gain_plan = create_gain_plan(timeline, config)
    timeline = gain_plan["timeline"]
    warnings.extend(gain_plan.get("warnings", []))

    report = _build_report(
        input_file=input_file,
        media=media,
        duration=duration,
        config=config,
        base_segments=base_segments,
        diarization_intervals=diarization_intervals,
        narrator_guess=narrator_guess,
        gain_plan=gain_plan,
        timeline=timeline,
        warnings=warnings,
        output_files={},
        render_info={},
        is_video=is_video,
    )
    write_timeline_csv(timeline, timeline_csv)
    plot_path, plot_warning = write_timeline_plot(timeline, timeline_png)
    if plot_warning:
        warnings.append(plot_warning)
        report["warnings"] = warnings
    if plot_path:
        report["output_files"]["timeline_plot"] = str(plot_path.resolve())
    report["output_files"]["timeline_csv"] = str(timeline_csv.resolve())
    write_report_json(report, report_json)
    report["output_files"]["report_json"] = str(report_json.resolve())
    write_report_json(report, report_json)

    return {
        "input_file": str(input_file),
        "output_dir": str(out_dir),
        "analysis_wav": str(analysis_wav),
        "render_wav": str(render_wav),
        "is_video": is_video,
        "media": media,
        "duration": duration,
        "base_segments": base_segments,
        "manual_labels": manual_labels,
        "diarization_intervals": diarization_intervals,
        "detected_speakers": diarization.speakers,
        "narrator_guess": narrator_guess,
        "timeline": timeline,
        "gain_plan": gain_plan,
        "warnings": warnings,
        "report": report,
        "report_json": str(report_json.resolve()),
        "timeline_csv": str(timeline_csv.resolve()),
        "timeline_plot": str(plot_path.resolve()) if plot_path else None,
    }


def process_file(
    input_path: str | Path,
    config: ProcessingConfig,
    output_dir: str | Path | None = None,
    output: str | Path | None = None,
    hf_token: str | None = None,
    hf_token_env: str | None = None,
    manual_labels_path: str | Path | None = None,
    skip_diarization: bool = False,
    dry_run: bool = False,
    use_inaspeech: bool = False,
) -> dict[str, Any]:
    """Analyze an input file and render processed audio/video unless dry-run."""

    result = analyze_file(
        input_path=input_path,
        config=config,
        output_dir=output_dir,
        hf_token=hf_token,
        hf_token_env=hf_token_env,
        manual_labels_path=manual_labels_path,
        skip_diarization=skip_diarization,
        use_inaspeech=use_inaspeech,
    )
    if dry_run:
        result["dry_run"] = True
        return result

    out_dir = Path(result["output_dir"])
    processed_wav = out_dir / "processed.wav"
    render_info = render_processed_wav(
        result["render_wav"],
        processed_wav,
        result["timeline"],
        smoothing_ms=config.smoothing_ms,
        true_peak_limit_db=config.true_peak_limit_db,
    )
    if output:
        output_path = Path(output)
        if not output_path.is_absolute():
            output_path = Path.cwd() / output_path
    else:
        output_path = default_output_for_input(result["input_file"], out_dir, result["is_video"])
    output_files = finalize_outputs(result["input_file"], processed_wav, output_path, result["is_video"])
    output_files["processed_wav"] = render_info["processed_wav"]

    report = dict(result["report"])
    report["clipping_prevention"] = render_info["peak_safety"]
    report["output_files"].update(output_files)
    report["render_info"] = render_info
    report_path = Path(result["report_json"])
    write_report_json(report, report_path)
    result["report"] = report
    result["render_info"] = render_info
    result["output_files"] = output_files
    return result


def rebuild_gain_plan(
    analysis_result: dict[str, Any],
    config: ProcessingConfig,
    narrator_speaker: str | None,
) -> dict[str, Any]:
    """Reclassify and rewrite reports after a user manually selects narrator speaker."""

    render_audio, render_sr = read_audio(analysis_result["render_wav"])
    timeline = classify_segments(
        base_segments=analysis_result["base_segments"],
        diarization_intervals=analysis_result["diarization_intervals"],
        narrator_speaker=narrator_speaker,
        min_segment_duration=config.min_segment_duration,
        manual_labels=analysis_result.get("manual_labels", []),
    )
    timeline = annotate_segments_with_loudness(timeline, render_audio, render_sr)
    gain_plan = create_gain_plan(timeline, config)
    timeline = gain_plan["timeline"]

    report = _build_report(
        input_file=Path(analysis_result["input_file"]),
        media=analysis_result["media"],
        duration=float(analysis_result["duration"]),
        config=config,
        base_segments=analysis_result["base_segments"],
        diarization_intervals=analysis_result["diarization_intervals"],
        narrator_guess={
            **analysis_result["narrator_guess"],
            "narrator_speaker": narrator_speaker,
            "manual_override": True,
        },
        gain_plan=gain_plan,
        timeline=timeline,
        warnings=[*analysis_result.get("warnings", []), "Narrator speaker manually overridden in UI."],
        output_files={},
        render_info={},
        is_video=bool(analysis_result["is_video"]),
    )
    out_dir = Path(analysis_result["output_dir"])
    timeline_csv = write_timeline_csv(timeline, out_dir / "timeline.csv")
    plot_path, plot_warning = write_timeline_plot(timeline, out_dir / "timeline.png")
    if plot_warning:
        report["warnings"].append(plot_warning)
    report["output_files"]["timeline_csv"] = str(timeline_csv.resolve())
    if plot_path:
        report["output_files"]["timeline_plot"] = str(plot_path.resolve())
    report_json = write_report_json(report, out_dir / "report.json")
    report["output_files"]["report_json"] = str(report_json.resolve())
    write_report_json(report, report_json)

    updated = dict(analysis_result)
    updated["timeline"] = timeline
    updated["gain_plan"] = gain_plan
    updated["report"] = report
    updated["report_json"] = str(report_json.resolve())
    updated["timeline_csv"] = str(timeline_csv.resolve())
    updated["timeline_plot"] = str(plot_path.resolve()) if plot_path else None
    return updated


def load_manual_labels(path: str | Path | None) -> list[dict[str, Any]]:
    """Load manual labels from CSV or JSON."""

    if not path:
        return []
    label_path = Path(path).expanduser().resolve()
    if not label_path.exists():
        raise FileNotFoundError(f"Manual labels file does not exist: {label_path}")
    if label_path.suffix.lower() == ".json":
        data = json.loads(label_path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            data = data.get("labels", [])
        return [_normalize_label_row(row) for row in data]
    rows: list[dict[str, Any]] = []
    with label_path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            rows.append(_normalize_label_row(row))
    return rows


def _prepare_audio_inputs(input_file: Path, analysis_wav: Path, render_wav: Path) -> tuple[dict[str, Any], bool]:
    """Prepare analysis/render WAVs, using a no-FFmpeg path for local WAV input."""

    if input_file.suffix.lower() == ".wav":
        audio, sample_rate = read_audio(input_file)
        render_wav.parent.mkdir(parents=True, exist_ok=True)
        write_audio(render_wav, audio, sample_rate)
        mono = to_mono(np.asarray(audio, dtype=np.float32))
        analysis = _resample_mono(mono, sample_rate, 16000)
        write_audio(analysis_wav, analysis, 16000)
        duration = float(np.asarray(audio).shape[0] / float(sample_rate))
        media = {
            "path": str(input_file.resolve()),
            "format_name": "wav",
            "duration": duration,
            "bit_rate": None,
            "has_video": False,
            "audio_streams": [{"codec_type": "audio", "sample_rate": str(sample_rate)}],
            "video_streams": [],
            "probe": "soundfile_wav_no_ffmpeg",
        }
        return media, False

    media = summarize_media(input_file)
    is_video = bool(media.get("has_video")) or is_video_path(input_file)
    extract_audio_for_analysis(input_file, analysis_wav)
    extract_audio_for_render(input_file, render_wav)
    return media, is_video


def _resample_mono(audio: np.ndarray, sample_rate: int, target_sample_rate: int) -> np.ndarray:
    """Resample mono audio for analysis without requiring FFmpeg."""

    if sample_rate == target_sample_rate:
        return np.asarray(audio, dtype=np.float32)
    try:
        from scipy.signal import resample_poly  # type: ignore

        gcd = int(np.gcd(sample_rate, target_sample_rate))
        up = target_sample_rate // gcd
        down = sample_rate // gcd
        return np.asarray(resample_poly(audio, up, down), dtype=np.float32)
    except Exception:
        duration = len(audio) / float(sample_rate)
        target_count = max(1, int(round(duration * target_sample_rate)))
        old_x = np.linspace(0.0, duration, num=len(audio), endpoint=False)
        new_x = np.linspace(0.0, duration, num=target_count, endpoint=False)
        return np.interp(new_x, old_x, audio).astype(np.float32)


def _normalize_label_row(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize one manual label row."""

    label = str(row.get("label", "")).strip().lower()
    if label not in {"narrator", "source", "mixed", "silence", "unknown"}:
        raise ValueError(f"Unsupported manual label '{label}'.")
    source_subtype = (
        str(row.get("source_subtype") or ("none" if label != "source" else "source_unknown")).strip().lower()
    )
    if source_subtype not in {
        "source_speech",
        "source_music",
        "source_noise",
        "source_effect",
        "source_music_noise",
        "source_unknown",
        "none",
    }:
        raise ValueError(f"Unsupported manual source_subtype '{source_subtype}'.")
    start = float(row["start"])
    end = float(row["end"])
    if end <= start:
        raise ValueError(f"Manual label has end <= start: {row}")
    confidence_raw = row.get("confidence")
    confidence = 1.0 if confidence_raw in {None, ""} else max(0.0, min(1.0, float(str(confidence_raw))))
    return {
        "start": start,
        "end": end,
        "label": label,
        "source_subtype": source_subtype,
        "speaker": row.get("speaker") or None,
        "confidence": confidence,
        "note": row.get("note") or "",
        "source": "manual",
    }


def _annotate_diarization_loudness(
    intervals: list[dict[str, Any]],
    audio: Any,
    sample_rate: int,
) -> list[dict[str, Any]]:
    """Attach LUFS and peak measurements to diarization intervals."""

    annotated: list[dict[str, Any]] = []
    for interval in intervals:
        item = dict(interval)
        start = float(item["start"])
        end = float(item["end"])
        item["duration"] = max(0.0, end - start)
        item["lufs"] = measure_segment_lufs(audio, sample_rate, start, end)
        start_idx = max(0, int(round(start * sample_rate)))
        end_idx = min(audio.shape[0], int(round(end * sample_rate)))
        item["peak_dbfs"] = peak_dbfs(audio[start_idx:end_idx]) if end_idx > start_idx else None
        annotated.append(item)
    return annotated


def _build_report(
    input_file: Path,
    media: dict[str, Any],
    duration: float,
    config: ProcessingConfig,
    base_segments: list[dict[str, Any]],
    diarization_intervals: list[dict[str, Any]],
    narrator_guess: dict[str, Any],
    gain_plan: dict[str, Any],
    timeline: list[dict[str, Any]],
    warnings: list[str],
    output_files: dict[str, Any],
    render_info: dict[str, Any],
    is_video: bool,
) -> dict[str, Any]:
    """Build the report JSON object."""

    label_counts: dict[str, int] = {}
    label_durations: dict[str, float] = {}
    for segment in timeline:
        label = str(segment.get("label", "unknown"))
        label_counts[label] = label_counts.get(label, 0) + 1
        label_durations[label] = label_durations.get(label, 0.0) + float(segment.get("duration", 0.0))

    low_confidence_segments = [
        {
            "start": segment.get("start"),
            "end": segment.get("end"),
            "label": segment.get("label"),
            "type": segment.get("type"),
            "confidence": segment.get("confidence"),
        }
        for segment in timeline
        if segment.get("label") in {"mixed", "unknown"} or float(segment.get("confidence") or 1.0) < 0.45
    ]
    manual_overrides = [
        {
            "start": segment.get("start"),
            "end": segment.get("end"),
            "label": segment.get("label"),
            "source_subtype": segment.get("source_subtype"),
            "speaker": segment.get("speaker"),
            "reason": segment.get("classification_reason"),
        }
        for segment in timeline
        if segment.get("is_manual_override")
    ]
    category_loudness = gain_plan.get("category_loudness", {})
    return {
        "input": {
            "path": str(input_file.resolve()),
            "is_video": is_video,
            "media_info": media,
        },
        "duration": float(duration),
        "detected_speakers": sorted({str(item["speaker"]) for item in diarization_intervals if item.get("speaker")}),
        "narrator_speaker_guess": narrator_guess,
        "segment_statistics": {
            "base_segment_count": len(base_segments),
            "timeline_segment_count": len(timeline),
            "label_counts": label_counts,
            "label_durations": label_durations,
            "manual_override_count": len(manual_overrides),
        },
        "narrator_lufs": _maybe_lufs(category_loudness.get("narrator", {})),
        "source_lufs": _maybe_lufs(category_loudness.get("source_reference", {})),
        "source_speech_lufs": _maybe_lufs(category_loudness.get("source_speech", {})),
        "source_music_noise_lufs": _maybe_lufs(category_loudness.get("source_music_noise", {})),
        "source_all_lufs": _maybe_lufs(category_loudness.get("source_all", {})),
        "selected_mode": config.mode,
        "config": config.to_dict(),
        "computed_gains": gain_plan.get("computed_gains", {}),
        "category_loudness": category_loudness,
        "low_confidence_segments": low_confidence_segments,
        "manual_override_count": len(manual_overrides),
        "manual_overrides": manual_overrides,
        "clipping_prevention": render_info.get("peak_safety") if render_info else None,
        "output_files": output_files,
        "warnings": _dedupe_preserve_order(warnings),
    }


def _maybe_lufs(stat: dict[str, Any]) -> float | None:
    """Extract lufs from a stats dict."""

    if not isinstance(stat, dict):
        return None
    value = stat.get("lufs")
    return None if value is None else float(value)


def _resolve_hf_token(hf_token: str | None, hf_token_env: str | None) -> str | None:
    """Resolve HF token from explicit value or env var name."""

    if hf_token:
        return hf_token
    if hf_token_env:
        return os.getenv(hf_token_env)
    return os.getenv("HF_TOKEN")


def _load_dotenv_if_available() -> None:
    """Load .env when python-dotenv is installed."""

    try:
        from dotenv import load_dotenv  # type: ignore

        load_dotenv()
    except Exception:
        return


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    """Remove duplicate warnings without changing order."""

    seen: set[str] = set()
    result: list[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        result.append(item)
    return result
