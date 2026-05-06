"""Category-level gain planning."""

from __future__ import annotations

from typing import Any

from vnlb.analysis.loudness import robust_category_loudness
from vnlb.config import LowConfidencePolicy, ProcessingConfig, ProcessingMode


def cap_gain(gain_db: float, max_gain_db: float, max_cut_db: float) -> float:
    """Cap gain to [-max_cut_db, +max_gain_db]."""

    return float(min(max_gain_db, max(-max_cut_db, gain_db)))


def create_gain_plan(timeline: list[dict[str, Any]], config: ProcessingConfig) -> dict[str, Any]:
    """Create a category-level gain plan and attach applied gain to each segment."""

    config.validate()
    timeline = [_with_loudness_role(segment, config) for segment in timeline]
    stats = _category_stats(timeline, config)
    warnings: list[str] = []
    warnings.extend(_quality_warnings(timeline, stats, config))

    narrator_lufs = _stat_lufs(stats["narrator"])
    source_lufs = _select_source_reference(stats, warnings)

    narrator_gain = 0.0
    source_gain = 0.0
    target_lufs: float | None = None

    if config.mode == ProcessingMode.NARRATOR_REFERENCE.value:
        target_lufs = narrator_lufs
        if target_lufs is None or source_lufs is None:
            warnings.append(
                "narrator_reference mode could not compute both narrator and source LUFS; gains kept at 0 dB."
            )
        else:
            source_gain = target_lufs - source_lufs
    elif config.mode == ProcessingMode.SOURCE_REFERENCE.value:
        target_lufs = source_lufs
        if target_lufs is None or narrator_lufs is None:
            warnings.append(
                "source_reference mode could not compute both narrator and source LUFS; gains kept at 0 dB."
            )
        else:
            narrator_gain = target_lufs - narrator_lufs
    elif config.mode == ProcessingMode.BALANCED.value:
        if narrator_lufs is None and source_lufs is None:
            warnings.append("balanced mode has no valid narrator/source LUFS; gains kept at 0 dB.")
        elif narrator_lufs is None:
            target_lufs = source_lufs
            warnings.append("balanced mode missing narrator LUFS; using source LUFS as target.")
        elif source_lufs is None:
            target_lufs = narrator_lufs
            warnings.append("balanced mode missing source LUFS; using narrator LUFS as target.")
        else:
            total_weight = config.balanced_narrator_weight + config.balanced_source_weight
            target_lufs = (
                narrator_lufs * config.balanced_narrator_weight + source_lufs * config.balanced_source_weight
            ) / total_weight
            narrator_gain = target_lufs - narrator_lufs
            source_gain = target_lufs - source_lufs
    elif config.mode == ProcessingMode.CUSTOM_TARGET.value:
        target_lufs = config.target_lufs
        if narrator_lufs is None:
            warnings.append("custom_target mode missing narrator LUFS; narrator gain kept at 0 dB.")
        else:
            narrator_gain = target_lufs - narrator_lufs
        if source_lufs is None:
            warnings.append("custom_target mode missing source LUFS; source gain kept at 0 dB.")
        else:
            source_gain = target_lufs - source_lufs

    capped_narrator_gain = cap_gain(narrator_gain, config.max_gain_db, config.max_cut_db)
    capped_source_gain = cap_gain(source_gain, config.max_gain_db, config.max_cut_db)
    if capped_narrator_gain != narrator_gain:
        warnings.append(f"Narrator gain capped from {narrator_gain:.2f} dB to {capped_narrator_gain:.2f} dB.")
    if capped_source_gain != source_gain:
        warnings.append(f"Source gain capped from {source_gain:.2f} dB to {capped_source_gain:.2f} dB.")

    planned_timeline = [
        _apply_segment_gain(segment, capped_narrator_gain, capped_source_gain, config.low_confidence_policy)
        for segment in timeline
    ]

    return {
        "mode": config.mode,
        "target_lufs": target_lufs,
        "category_loudness": stats,
        "computed_gains": {
            "narrator_gain_db": float(capped_narrator_gain),
            "source_gain_db": float(capped_source_gain),
            "raw_narrator_gain_db": float(narrator_gain),
            "raw_source_gain_db": float(source_gain),
        },
        "low_confidence_policy": config.low_confidence_policy,
        "timeline": planned_timeline,
        "warnings": warnings,
    }


def _category_stats(timeline: list[dict[str, Any]], config: ProcessingConfig) -> dict[str, Any]:
    """Compute robust narrator/source loudness stats."""

    source_speech = robust_category_loudness(
        timeline,
        label="source",
        source_subtype_values={"source_speech"},
        min_segment_duration=config.min_segment_duration,
    )
    source_music_noise = robust_category_loudness(
        timeline,
        label="source",
        type_values={"music", "noise", "effects"},
        min_segment_duration=config.min_segment_duration,
    )
    source_all = robust_category_loudness(timeline, label="source", min_segment_duration=config.min_segment_duration)
    mixed = robust_category_loudness(timeline, label="mixed", min_segment_duration=config.min_segment_duration)
    source_reference = source_speech if _has_enough_reference(source_speech, config) else source_all
    return {
        "narrator": robust_category_loudness(
            timeline, label="narrator", min_segment_duration=config.min_segment_duration
        ),
        "source_speech": source_speech,
        "source_music_noise": source_music_noise,
        "source_all": source_all,
        "source_reference": source_reference,
        "mixed": mixed,
    }


def _select_source_reference(stats: dict[str, Any], warnings: list[str]) -> float | None:
    """Select source speech LUFS first, falling back to source all."""

    source_speech = _stat_lufs(stats["source_speech"])
    if source_speech is not None and stats["source_reference"] is stats["source_speech"]:
        return source_speech
    source_all = _stat_lufs(stats["source_all"])
    if source_all is not None:
        warnings.append("No enough source speech LUFS; using source_all_lufs as source reference.")
        return source_all
    return None


def _stat_lufs(stat: dict[str, Any]) -> float | None:
    """Extract a LUFS value from a robust stats dict."""

    value = stat.get("lufs")
    return None if value is None else float(value)


def _apply_segment_gain(
    segment: dict[str, Any],
    narrator_gain_db: float,
    source_gain_db: float,
    policy: str,
) -> dict[str, Any]:
    """Attach the category-level gain for a timeline segment."""

    item = dict(segment)
    label = item.get("label")
    if label == "narrator":
        gain = narrator_gain_db
    elif label == "source":
        gain = source_gain_db
    elif label == "silence":
        gain = 0.0
    elif policy == LowConfidencePolicy.NARRATOR.value:
        gain = narrator_gain_db
    elif policy == LowConfidencePolicy.SOURCE.value:
        gain = source_gain_db
    elif policy == LowConfidencePolicy.MILD.value:
        gain = 0.3 * ((narrator_gain_db + source_gain_db) / 2.0)
    else:
        gain = 0.0
    item["applied_gain_db"] = float(gain)
    item["gain_db"] = float(gain)
    return item


def _has_enough_reference(stat: dict[str, Any], config: ProcessingConfig) -> bool:
    """Return True when a robust stat has enough material to act as reference."""

    return (
        stat.get("lufs") is not None
        and int(stat.get("count") or 0) >= 2
        and float(stat.get("total_duration") or 0.0) >= max(2.0 * config.min_segment_duration, 3.0)
    )


def _with_loudness_role(segment: dict[str, Any], config: ProcessingConfig) -> dict[str, Any]:
    """Attach an explainable loudness-role field without changing labels."""

    item = dict(segment)
    label = item.get("label")
    duration = float(item.get("duration") or (float(item.get("end", 0)) - float(item.get("start", 0))))
    peak = item.get("peak_dbfs")
    confidence = float(item.get("confidence") or 1.0)
    if label == "silence" or item.get("type") == "silence":
        role = "excluded_silence"
    elif duration < config.min_segment_duration:
        role = "excluded_short"
    elif peak is not None and float(peak) > -0.5 and duration < 3.0:
        role = "excluded_peak_outlier"
    elif confidence < 0.45:
        role = "excluded_low_confidence"
    elif label == "mixed":
        role = "excluded_mixed"
    elif label == "narrator":
        role = "narrator_reference_candidate"
    elif label == "source" and item.get("source_subtype") == "source_speech":
        role = "source_speech_reference_candidate"
    elif label == "source":
        role = "source_all_reference_candidate"
    else:
        role = "unknown"
    item["loudness_role"] = role
    return item


def _quality_warnings(timeline: list[dict[str, Any]], stats: dict[str, Any], config: ProcessingConfig) -> list[str]:
    """Create user-facing quality warnings for the gain plan."""

    warnings: list[str] = []
    if not _has_enough_reference(stats.get("narrator", {}), config):
        warnings.append("Narrator reference has insufficient confident material; manual confirmation is recommended.")
    if not _has_enough_reference(stats.get("source_speech", {}), config):
        warnings.append(
            "source_speech segments are insufficient; source_reference_lufs may fall back to source_all_lufs."
        )
    total_duration = sum(float(segment.get("duration") or 0.0) for segment in timeline)
    if total_duration > 0:
        mixed_duration = sum(
            float(segment.get("duration") or 0.0) for segment in timeline if segment.get("label") == "mixed"
        )
        low_conf_duration = sum(
            float(segment.get("duration") or 0.0)
            for segment in timeline
            if float(segment.get("confidence") or 1.0) < 0.45
        )
        if mixed_duration / total_duration > 0.25:
            warnings.append("Mixed segment ratio is high; category gain estimates may be unreliable.")
        if low_conf_duration / total_duration > 0.25:
            warnings.append(
                "Low-confidence segment ratio is high; consider manual labels or narrator speaker override."
            )
    peak_outlier_count = sum(1 for segment in timeline if segment.get("loudness_role") == "excluded_peak_outlier")
    if peak_outlier_count:
        warnings.append(f"Excluded {peak_outlier_count} peak outlier segment(s) from loudness reference statistics.")
    return warnings
