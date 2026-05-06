"""Gradio local web UI."""

from __future__ import annotations

import traceback
from pathlib import Path
from typing import Any

from vnlb.compare import compare_file
from vnlb.config import LowConfidencePolicy, ProcessingConfig, ProcessingMode
from vnlb.doctor import format_doctor_text, run_doctor
from vnlb.logging_utils import configure_logging
from vnlb.pipeline import analyze_file, process_file, rebuild_gain_plan

MODE_LABELS = {
    "以博主解说为准": ProcessingMode.NARRATOR_REFERENCE.value,
    "以原片声音为准": ProcessingMode.SOURCE_REFERENCE.value,
    "两者折中": ProcessingMode.BALANCED.value,
    "自定义目标 LUFS": ProcessingMode.CUSTOM_TARGET.value,
}


def _make_config(
    mode_label: str,
    target_lufs: float,
    max_gain_db: float,
    max_cut_db: float,
    true_peak_limit_db: float,
    smoothing_ms: int,
    min_segment_duration: float,
    low_confidence_policy: str,
) -> ProcessingConfig:
    """Create ProcessingConfig from UI controls."""

    return ProcessingConfig(
        mode=MODE_LABELS[mode_label],
        target_lufs=float(target_lufs),
        max_gain_db=float(max_gain_db),
        max_cut_db=float(max_cut_db),
        true_peak_limit_db=float(true_peak_limit_db),
        smoothing_ms=int(smoothing_ms),
        min_segment_duration=float(min_segment_duration),
        low_confidence_policy=low_confidence_policy,
    )


def _file_path(file_obj: Any) -> str:
    """Return Gradio uploaded file path."""

    if file_obj is None:
        raise ValueError("请先上传本地视频或音频文件。")
    if isinstance(file_obj, str):
        return file_obj
    if hasattr(file_obj, "name"):
        return str(file_obj.name)
    if isinstance(file_obj, dict) and file_obj.get("name"):
        return str(file_obj["name"])
    raise ValueError("无法读取上传文件路径。")


def _optional_file_path(file_obj: Any) -> str | None:
    """Return an optional Gradio uploaded file path."""

    if file_obj is None:
        return None
    return _file_path(file_obj)


def _format_analysis(result: dict[str, Any]) -> str:
    """Create a compact Markdown analysis summary."""

    report = result.get("report", {})
    gains = report.get("computed_gains", {})
    lines = [
        f"narrator speaker guess: `{report.get('narrator_speaker_guess', {}).get('narrator_speaker')}`",
        f"narrator confidence: `{report.get('narrator_speaker_guess', {}).get('score')}`",
        f"narrator LUFS: `{report.get('narrator_lufs')}`",
        f"source speech LUFS: `{report.get('source_speech_lufs')}`",
        f"source all LUFS: `{report.get('source_all_lufs')}`",
        f"source reference LUFS: `{report.get('source_lufs')}`",
        f"narrator gain: `{gains.get('narrator_gain_db')}` dB",
        f"source gain: `{gains.get('source_gain_db')}` dB",
    ]
    warnings = report.get("warnings", [])
    if warnings:
        lines.append("\nWarnings:")
        lines.extend(f"- {warning}" for warning in warnings)
    return "\n".join(lines)


def _timeline_rows(result: dict[str, Any]) -> list[list[Any]]:
    """Return rows for a Gradio dataframe."""

    rows: list[list[Any]] = []
    for segment in result.get("timeline", []):
        rows.append(
            [
                segment.get("start"),
                segment.get("end"),
                segment.get("label"),
                segment.get("source_subtype"),
                segment.get("speaker"),
                segment.get("type"),
                segment.get("lufs"),
                segment.get("applied_gain_db", segment.get("gain_db")),
                segment.get("confidence"),
                segment.get("classification_reason"),
            ]
        )
    return rows


def doctor_ui() -> str:
    """Return environment diagnostics for the UI."""

    try:
        return format_doctor_text(run_doctor())
    except Exception as exc:
        return f"Environment check failed: {exc}"


def analyze_ui(
    file_obj: Any,
    manual_labels_file: Any,
    mode_label: str,
    target_lufs: float,
    max_gain_db: float,
    max_cut_db: float,
    true_peak_limit_db: float,
    smoothing_ms: int,
    min_segment_duration: float,
    low_confidence_policy: str,
    hf_token: str,
    skip_diarization: bool,
) -> tuple[dict[str, Any] | None, str, list[list[Any]], Any, str | None, str | None, str | None]:
    """Gradio analyze button handler."""

    try:
        config = _make_config(
            mode_label,
            target_lufs,
            max_gain_db,
            max_cut_db,
            true_peak_limit_db,
            smoothing_ms,
            min_segment_duration,
            low_confidence_policy,
        )
        result = analyze_file(
            _file_path(file_obj),
            config=config,
            hf_token=hf_token.strip() or None,
            manual_labels_path=_optional_file_path(manual_labels_file),
            skip_diarization=skip_diarization,
        )
        speakers = result.get("detected_speakers") or []
        selected = result.get("narrator_guess", {}).get("narrator_speaker")
        try:
            import gradio as gr  # type: ignore

            dropdown = gr.update(choices=speakers, value=selected)
        except Exception:
            dropdown = selected
        return (
            result,
            _format_analysis(result),
            _timeline_rows(result),
            dropdown,
            result.get("report_json"),
            result.get("timeline_csv"),
            result.get("timeline_plot"),
        )
    except Exception as exc:
        return None, f"分析失败：{exc}", [], None, None, None, None


def replan_ui(
    state: dict[str, Any] | None,
    selected_speaker: str | None,
    mode_label: str,
    target_lufs: float,
    max_gain_db: float,
    max_cut_db: float,
    true_peak_limit_db: float,
    smoothing_ms: int,
    min_segment_duration: float,
    low_confidence_policy: str,
) -> tuple[dict[str, Any] | None, str, list[list[Any]], str | None, str | None, str | None]:
    """Regenerate gain plan after manual narrator speaker selection."""

    try:
        if not state:
            raise ValueError("请先完成分析。")
        config = _make_config(
            mode_label,
            target_lufs,
            max_gain_db,
            max_cut_db,
            true_peak_limit_db,
            smoothing_ms,
            min_segment_duration,
            low_confidence_policy,
        )
        result = rebuild_gain_plan(state, config, selected_speaker)
        return (
            result,
            _format_analysis(result),
            _timeline_rows(result),
            result.get("report_json"),
            result.get("timeline_csv"),
            result.get("timeline_plot"),
        )
    except Exception as exc:
        return state, f"重新生成失败：{exc}", _timeline_rows(state or {}), None, None, None


def process_ui(
    state: dict[str, Any] | None,
    file_obj: Any,
    manual_labels_file: Any,
    selected_speaker: str | None,
    mode_label: str,
    target_lufs: float,
    max_gain_db: float,
    max_cut_db: float,
    true_peak_limit_db: float,
    smoothing_ms: int,
    min_segment_duration: float,
    low_confidence_policy: str,
    hf_token: str,
    skip_diarization: bool,
) -> tuple[str, str | None, str | None, str | None]:
    """Gradio process button handler."""

    try:
        config = _make_config(
            mode_label,
            target_lufs,
            max_gain_db,
            max_cut_db,
            true_peak_limit_db,
            smoothing_ms,
            min_segment_duration,
            low_confidence_policy,
        )
        if state:
            from vnlb.processing.renderer import finalize_outputs, render_processed_wav
            from vnlb.reports.report_writer import write_report_json

            state = rebuild_gain_plan(
                state, config, selected_speaker or state.get("narrator_guess", {}).get("narrator_speaker")
            )
            out_dir = Path(state["output_dir"])
            processed_wav = out_dir / "processed.wav"
            render_info = render_processed_wav(
                state["render_wav"],
                processed_wav,
                state["timeline"],
                smoothing_ms=config.smoothing_ms,
                true_peak_limit_db=config.true_peak_limit_db,
            )
            output_path = out_dir / (
                f"{Path(state['input_file']).stem}_processed.mp4" if state["is_video"] else "processed_audio.wav"
            )
            output_files = finalize_outputs(state["input_file"], processed_wav, output_path, state["is_video"])
            report_path = state.get("report_json")
            if report_path:
                report = dict(state.get("report", {}))
                report["clipping_prevention"] = render_info.get("peak_safety")
                report.setdefault("output_files", {}).update(output_files)
                report["output_files"]["processed_wav"] = render_info["processed_wav"]
                report["render_info"] = render_info
                write_report_json(report, report_path)
            status = f"处理完成。peak safety: {render_info.get('peak_safety')}"
            media_output = output_files.get("processed_video") or output_files.get("processed_audio_wav")
            return status, media_output, report_path, state.get("timeline_csv")

        result = process_file(
            _file_path(file_obj),
            config=config,
            hf_token=hf_token.strip() or None,
            manual_labels_path=_optional_file_path(manual_labels_file),
            skip_diarization=skip_diarization,
        )
        output_files = result.get("output_files", {})
        media_output = output_files.get("processed_video") or output_files.get("processed_audio_wav")
        return "处理完成。", media_output, result.get("report_json"), result.get("timeline_csv")
    except Exception as exc:
        return f"处理失败：{exc}", None, None, None


def compare_ui(
    file_obj: Any,
    manual_labels_file: Any,
    mode_label: str,
    target_lufs: float,
    max_gain_db: float,
    max_cut_db: float,
    true_peak_limit_db: float,
    smoothing_ms: int,
    min_segment_duration: float,
    low_confidence_policy: str,
    hf_token: str,
    skip_diarization: bool,
) -> tuple[str, str | None, str | None, str | None]:
    """Run category-aware vs baseline comparison from the UI."""

    try:
        config = _make_config(
            mode_label,
            target_lufs,
            max_gain_db,
            max_cut_db,
            true_peak_limit_db,
            smoothing_ms,
            min_segment_duration,
            low_confidence_policy,
        )
        report = compare_file(
            _file_path(file_obj),
            config=config,
            hf_token=hf_token.strip() or None,
            manual_labels_path=_optional_file_path(manual_labels_file),
            skip_diarization=skip_diarization,
        )
        output_files = report.get("output_files", {})
        return (
            "Compare complete.",
            output_files.get("compare_report_json"),
            output_files.get("loudness_timeline_png"),
            output_files.get("gain_envelope_png"),
        )
    except Exception as exc:
        return f"Compare failed: {exc}", None, None, None


def build_app() -> Any:
    """Build the Gradio Blocks UI."""

    try:
        import gradio as gr  # type: ignore
    except Exception as exc:  # pragma: no cover - depends on optional install
        raise RuntimeError("Gradio is not installed. Run `pip install -r requirements.txt`.") from exc

    with gr.Blocks(title="VNLB") as demo:
        state = gr.State(value=None)
        gr.Markdown("# video-narration-loudness-balancer")
        with gr.Accordion("Environment / Doctor", open=False):
            doctor_button = gr.Button("Check environment")
            doctor_output = gr.Textbox(label="Doctor result", lines=16)
            doctor_button.click(doctor_ui, outputs=doctor_output)
        with gr.Row():
            file_input = gr.File(label="本地视频或音频文件", file_types=["video", "audio", ".mkv", ".mov", ".aac"])
            with gr.Column():
                manual_labels_input = gr.File(label="manual labels CSV/JSON（可选）", file_types=[".csv", ".json"])
                mode = gr.Dropdown(list(MODE_LABELS.keys()), value="以博主解说为准", label="处理模式")
                hf_token = gr.Textbox(label="HF_TOKEN", type="password", placeholder="可选；用于 pyannote.audio")
                skip_diarization = gr.Checkbox(label="跳过 diarization", value=False)

        with gr.Accordion("高级参数", open=False):
            target_lufs = gr.Slider(-40, -6, value=-18, step=0.5, label="target_lufs")
            max_gain_db = gr.Slider(0, 20, value=8, step=0.5, label="max_gain_db")
            max_cut_db = gr.Slider(0, 24, value=10, step=0.5, label="max_cut_db")
            true_peak_limit_db = gr.Slider(-6, 0, value=-1, step=0.1, label="true_peak_limit_db")
            smoothing_ms = gr.Slider(0, 2000, value=250, step=10, label="smoothing_ms")
            min_segment_duration = gr.Slider(0.2, 10, value=1.0, step=0.1, label="min_segment_duration")
            low_confidence_policy = gr.Dropdown(
                [policy.value for policy in LowConfidencePolicy],
                value=LowConfidencePolicy.KEEP.value,
                label="low_confidence_policy",
            )

        analyze_button = gr.Button("分析")
        summary = gr.Markdown()
        speaker_dropdown = gr.Dropdown(label="手动修正 narrator speaker", choices=[], value=None)
        replan_button = gr.Button("重新生成增益计划")
        timeline = gr.Dataframe(
            headers=[
                "start",
                "end",
                "label",
                "source_subtype",
                "speaker",
                "type",
                "lufs",
                "gain_db",
                "confidence",
                "reason",
            ],
            datatype=["number", "number", "str", "str", "str", "str", "number", "number", "number", "str"],
            label="时间轴",
        )
        process_button = gr.Button("处理")
        compare_button = gr.Button("Compare category-aware vs baselines")
        status = gr.Textbox(label="状态")
        media_output = gr.File(label="processed video/audio")
        report_output = gr.File(label="report.json")
        timeline_output = gr.File(label="timeline.csv")
        plot_output = gr.Image(label="timeline.png", type="filepath")
        compare_report_output = gr.File(label="compare_report.json")
        compare_loudness_plot = gr.Image(label="loudness_timeline.png", type="filepath")
        compare_envelope_plot = gr.Image(label="gain_envelope.png", type="filepath")

        analyze_inputs = [
            file_input,
            manual_labels_input,
            mode,
            target_lufs,
            max_gain_db,
            max_cut_db,
            true_peak_limit_db,
            smoothing_ms,
            min_segment_duration,
            low_confidence_policy,
            hf_token,
            skip_diarization,
        ]
        analyze_button.click(
            analyze_ui,
            inputs=analyze_inputs,
            outputs=[state, summary, timeline, speaker_dropdown, report_output, timeline_output, plot_output],
        )
        replan_button.click(
            replan_ui,
            inputs=[
                state,
                speaker_dropdown,
                mode,
                target_lufs,
                max_gain_db,
                max_cut_db,
                true_peak_limit_db,
                smoothing_ms,
                min_segment_duration,
                low_confidence_policy,
            ],
            outputs=[state, summary, timeline, report_output, timeline_output, plot_output],
        )
        process_button.click(
            process_ui,
            inputs=[
                state,
                file_input,
                manual_labels_input,
                speaker_dropdown,
                mode,
                target_lufs,
                max_gain_db,
                max_cut_db,
                true_peak_limit_db,
                smoothing_ms,
                min_segment_duration,
                low_confidence_policy,
                hf_token,
                skip_diarization,
            ],
            outputs=[status, media_output, report_output, timeline_output],
        )
        compare_button.click(
            compare_ui,
            inputs=analyze_inputs,
            outputs=[status, compare_report_output, compare_loudness_plot, compare_envelope_plot],
        )
    return demo


def main() -> None:
    """Launch the Gradio app."""

    configure_logging()
    try:
        app = build_app()
        app.launch()
    except Exception as exc:
        print(f"Failed to launch Gradio app: {exc}")
        print(traceback.format_exc())
        raise SystemExit(1) from exc


if __name__ == "__main__":  # pragma: no cover
    main()
