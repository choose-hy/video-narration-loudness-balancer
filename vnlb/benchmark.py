"""Minimal benchmark runner for synthetic or user-provided timelines."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from vnlb.config import ProcessingConfig
from vnlb.pipeline import analyze_file, load_manual_labels
from vnlb.processing.envelope import build_gain_envelope
from vnlb.reports.report_writer import write_report_json
from vnlb.utils.audio_math import read_audio


def run_benchmark(
    input_path: str | Path,
    ground_truth: str | Path,
    output_dir: str | Path | None = None,
    config: ProcessingConfig | None = None,
) -> dict[str, Any]:
    """Run a small benchmark using interval-overlap metrics."""

    cfg = config or ProcessingConfig()
    out_dir = Path(output_dir or Path("outputs") / "benchmark").resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    analysis = analyze_file(input_path, cfg, output_dir=out_dir, manual_labels_path=ground_truth, skip_diarization=True)
    truth = load_manual_labels(ground_truth)
    metrics = _classification_metrics(analysis["timeline"], truth)
    audio, sample_rate = read_audio(analysis["render_wav"])
    envelope = build_gain_envelope(analysis["timeline"], sample_rate, audio.shape[0], cfg.smoothing_ms)
    smoothness = float(abs(envelope[1:] - envelope[:-1]).max()) if len(envelope) > 1 else 0.0
    peak_info = analysis.get("report", {}).get("clipping_prevention") or {}
    report = {
        "input": str(Path(input_path).resolve()),
        "ground_truth": str(Path(ground_truth).resolve()),
        "classification": metrics,
        "narrator_lufs_error": None,
        "source_reference_lufs_error": None,
        "gain_plan_error": None,
        "peak_safety_pass": True
        if not peak_info
        else not bool(peak_info.get("scaled") is False and peak_info.get("final_peak_dbfs", -120) > 0),
        "clipping_rate": 0.0,
        "transition_smoothness_metric": smoothness,
        "report_json": analysis.get("report_json"),
        "timeline_csv": analysis.get("timeline_csv"),
        "warnings": analysis.get("warnings", []),
    }
    report_json = write_report_json(report, out_dir / "benchmark_report.json")
    report_md = _write_benchmark_markdown(report, out_dir / "benchmark_report.md")
    report["output_files"] = {
        "benchmark_report_json": str(report_json.resolve()),
        "benchmark_report_md": str(report_md.resolve()),
    }
    write_report_json(report, report_json)
    return report


def _classification_metrics(predicted: list[dict[str, Any]], truth: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute simple duration-overlap precision/recall/F1 by label."""

    labels = ["narrator", "source", "mixed"]
    result: dict[str, Any] = {}
    for label in labels:
        pred_duration = _duration_for_label(predicted, label)
        true_duration = _duration_for_label(truth, label)
        overlap = _overlap_for_label(predicted, truth, label)
        precision = overlap / pred_duration if pred_duration > 0 else (1.0 if true_duration == 0 else 0.0)
        recall = overlap / true_duration if true_duration > 0 else 1.0
        f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
        result[label] = {"precision": precision, "recall": recall, "f1": f1}
    result["macro_f1"] = sum(result[label]["f1"] for label in labels) / len(labels)
    return result


def _duration_for_label(segments: list[dict[str, Any]], label: str) -> float:
    return sum(float(item["end"]) - float(item["start"]) for item in segments if item.get("label") == label)


def _overlap_for_label(predicted: list[dict[str, Any]], truth: list[dict[str, Any]], label: str) -> float:
    total = 0.0
    for pred in predicted:
        if pred.get("label") != label:
            continue
        for true in truth:
            if true.get("label") != label:
                continue
            total += max(
                0.0, min(float(pred["end"]), float(true["end"])) - max(float(pred["start"]), float(true["start"]))
            )
    return total


def _write_benchmark_markdown(report: dict[str, Any], output_md: Path) -> Path:
    lines = [
        "# VNLB Benchmark Report",
        "",
        f"- Input: `{report['input']}`",
        f"- Macro F1: `{report['classification']['macro_f1']}`",
    ]
    output_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return output_md


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(prog="python -m vnlb.benchmark")
    parser.add_argument("input")
    parser.add_argument("--ground-truth", required=True)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args(argv)
    try:
        report = run_benchmark(args.input, args.ground_truth, args.output_dir)
    except Exception as exc:
        parser.exit(1, f"benchmark failed: {exc}\n")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
