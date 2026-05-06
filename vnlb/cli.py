"""Command-line interface for video-narration-loudness-balancer."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from typing import Any

from vnlb.benchmark import run_benchmark
from vnlb.compare import compare_file
from vnlb.config import LowConfidencePolicy, ProcessingConfig, ProcessingMode
from vnlb.doctor import doctor_exit_code, format_doctor_json, format_doctor_text, run_doctor
from vnlb.logging_utils import configure_logging
from vnlb.pipeline import analyze_file, process_file
from vnlb.synthetic import generate_synthetic_video, generate_synthetic_wav

LOGGER = logging.getLogger(__name__)


def build_parser() -> argparse.ArgumentParser:
    """Build the argparse parser."""

    parser = argparse.ArgumentParser(
        prog="python -m vnlb.cli",
        description="Local category-level loudness balancing for narration/source video audio.",
    )
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    doctor = subparsers.add_parser("doctor", help="Check local environment and optional dependencies.")
    doctor.add_argument("--json", action="store_true", help="Print machine-readable JSON.")

    analyze = subparsers.add_parser("analyze", help="Analyze media and write report/timeline without rendering.")
    _add_common_args(analyze)

    process = subparsers.add_parser("process", help="Analyze and render processed audio/video.")
    _add_common_args(process)
    process.add_argument(
        "--output", type=str, default=None, help="Final output path. Defaults to outputs/<input>_processed.*"
    )
    process.add_argument("--dry-run", action="store_true", help="Analyze only; do not render processed media.")
    process.add_argument("--compare-baseline", action="store_true", help="Also render category-aware/global baselines.")

    compare = subparsers.add_parser("compare", help="Compare category-aware output with global baselines.")
    _add_common_args(compare)

    synthetic = subparsers.add_parser("synthetic", help="Generate legal synthetic examples.")
    synthetic_sub = synthetic.add_subparsers(dest="synthetic_command", required=True)
    synth_wav = synthetic_sub.add_parser("generate", help="Generate synthetic WAV and ground-truth CSV.")
    synth_wav.add_argument("--output", required=True)
    synth_wav.add_argument("--duration", type=float, default=30.0)
    synth_video = synthetic_sub.add_parser("generate-video", help="Generate synthetic MP4 when FFmpeg is installed.")
    synth_video.add_argument("--output", required=True)
    synth_video.add_argument("--duration", type=float, default=30.0)

    benchmark = subparsers.add_parser("benchmark", help="Run minimal interval-overlap benchmark.")
    benchmark.add_argument("input", type=str)
    benchmark.add_argument("--ground-truth", required=True)
    benchmark.add_argument("--output-dir", default=None)
    return parser


def _add_common_args(parser: argparse.ArgumentParser) -> None:
    """Add shared analyze/process arguments."""

    parser.add_argument("input", type=str, help="Local input media file: MP4/MKV/MOV/WAV/MP3/AAC/etc.")
    parser.add_argument(
        "--mode",
        choices=[mode.value for mode in ProcessingMode],
        default=ProcessingMode.NARRATOR_REFERENCE.value,
        help="Gain planning mode.",
    )
    parser.add_argument("--target-lufs", type=float, default=-18.0, help="Target LUFS for custom_target mode.")
    parser.add_argument("--max-gain-db", type=float, default=8.0, help="Maximum positive category gain.")
    parser.add_argument("--max-cut-db", type=float, default=10.0, help="Maximum category cut magnitude.")
    parser.add_argument("--true-peak-limit-db", type=float, default=-1.0, help="Sample-peak safety limit.")
    parser.add_argument("--smoothing-ms", type=int, default=250, help="Gain smoothing around segment boundaries.")
    parser.add_argument(
        "--min-segment-duration", type=float, default=1.0, help="Minimum segment duration for robust stats."
    )
    parser.add_argument(
        "--low-confidence-policy",
        choices=[policy.value for policy in LowConfidencePolicy],
        default=LowConfidencePolicy.KEEP.value,
        help="How to process mixed/unknown segments.",
    )
    parser.add_argument("--hf-token", type=str, default=None, help="Hugging Face token for pyannote.audio.")
    parser.add_argument(
        "--hf-token-env",
        type=str,
        default="HF_TOKEN",
        help="Environment variable name containing the Hugging Face token.",
    )
    parser.add_argument("--output-dir", type=str, default=None, help="Directory for analysis artifacts and reports.")
    parser.add_argument("--manual-labels", type=str, default=None, help="Manual labels CSV or JSON.")
    parser.add_argument(
        "--skip-diarization", action="store_true", help="Skip pyannote diarization even if token exists."
    )
    parser.add_argument(
        "--use-inaspeech",
        action="store_true",
        help="Try optional inaSpeechSegmenter before VAD fallback.",
    )


def _config_from_args(args: argparse.Namespace) -> ProcessingConfig:
    """Build ProcessingConfig from parsed args."""

    return ProcessingConfig(
        mode=args.mode,
        target_lufs=args.target_lufs,
        max_gain_db=args.max_gain_db,
        max_cut_db=args.max_cut_db,
        true_peak_limit_db=args.true_peak_limit_db,
        min_segment_duration=args.min_segment_duration,
        smoothing_ms=args.smoothing_ms,
        low_confidence_policy=args.low_confidence_policy,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""

    parser = build_parser()
    args = parser.parse_args(argv)
    configure_logging(verbose=args.verbose)

    try:
        if args.command == "doctor":
            report = run_doctor()
            sys.stdout.write((format_doctor_json(report) if args.json else format_doctor_text(report)) + "\n")
            return doctor_exit_code(report)

        if args.command == "synthetic":
            if args.synthetic_command == "generate":
                result = generate_synthetic_wav(args.output, duration=args.duration)
            else:
                result = generate_synthetic_video(args.output, duration=args.duration)
            sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
            return 0

        if args.command == "benchmark":
            result = run_benchmark(args.input, args.ground_truth, output_dir=args.output_dir)
            sys.stdout.write(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
            return 0

        config = _config_from_args(args)
        if args.command == "analyze":
            result = analyze_file(
                input_path=args.input,
                config=config,
                output_dir=args.output_dir,
                hf_token=args.hf_token,
                hf_token_env=args.hf_token_env,
                manual_labels_path=args.manual_labels,
                skip_diarization=args.skip_diarization,
                use_inaspeech=args.use_inaspeech,
            )
        elif args.command == "process":
            if args.compare_baseline:
                result = compare_file(
                    input_path=args.input,
                    config=config,
                    output_dir=args.output_dir,
                    hf_token=args.hf_token,
                    hf_token_env=args.hf_token_env,
                    manual_labels_path=args.manual_labels,
                    skip_diarization=args.skip_diarization,
                )
            else:
                result = process_file(
                    input_path=args.input,
                    config=config,
                    output_dir=args.output_dir,
                    output=args.output,
                    hf_token=args.hf_token,
                    hf_token_env=args.hf_token_env,
                    manual_labels_path=args.manual_labels,
                    skip_diarization=args.skip_diarization,
                    dry_run=args.dry_run,
                    use_inaspeech=args.use_inaspeech,
                )
        elif args.command == "compare":
            result = compare_file(
                input_path=args.input,
                config=config,
                output_dir=args.output_dir,
                hf_token=args.hf_token,
                hf_token_env=args.hf_token_env,
                manual_labels_path=args.manual_labels,
                skip_diarization=args.skip_diarization,
            )
        else:  # pragma: no cover - argparse prevents this
            parser.error(f"Unknown command: {args.command}")
            return 2
    except Exception as exc:
        LOGGER.error("%s", exc)
        if getattr(args, "verbose", False):
            LOGGER.exception("Detailed traceback")
        return 1

    _print_result_summary(result)
    return 0


def _print_result_summary(result: dict[str, Any]) -> None:
    """Print a compact JSON summary for users and scripts."""

    if "explanation" in result and "output_files" in result:
        sys.stdout.write(
            json.dumps(
                {
                    "compare_report_json": result.get("output_files", {}).get("compare_report_json"),
                    "compare_report_md": result.get("output_files", {}).get("compare_report_md"),
                    "loudness_timeline_png": result.get("output_files", {}).get("loudness_timeline_png"),
                    "gain_envelope_png": result.get("output_files", {}).get("gain_envelope_png"),
                    "warnings": result.get("warnings", []),
                    "outputs": result.get("output_files", {}),
                },
                indent=2,
                ensure_ascii=False,
            )
            + "\n"
        )
        return

    summary = {
        "output_dir": result.get("output_dir"),
        "report_json": result.get("report_json"),
        "timeline_csv": result.get("timeline_csv"),
        "timeline_plot": result.get("timeline_plot"),
        "computed_gains": result.get("gain_plan", {}).get("computed_gains"),
        "narrator_speaker_guess": result.get("narrator_guess", {}).get("narrator_speaker"),
        "warnings": result.get("warnings", []),
        "output_files": result.get("output_files", {}),
    }
    sys.stdout.write(json.dumps(summary, indent=2, ensure_ascii=False) + "\n")


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
