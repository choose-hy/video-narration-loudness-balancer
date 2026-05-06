"""Timeline classification from segmentation, diarization, and manual labels."""

from __future__ import annotations

from typing import Any

VALID_LABELS = {"narrator", "source", "mixed", "silence", "unknown"}
VALID_SOURCE_SUBTYPES = {
    "source_speech",
    "source_music",
    "source_noise",
    "source_effect",
    "source_music_noise",
    "source_unknown",
    "none",
}


def classify_segments(
    base_segments: list[dict[str, Any]],
    diarization_intervals: list[dict[str, Any]],
    narrator_speaker: str | None,
    min_segment_duration: float = 1.0,
    manual_labels: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Classify timeline segments into narrator/source/mixed/silence/unknown."""

    split_segments = _split_by_boundaries(base_segments, diarization_intervals, manual_labels or [])
    classified: list[dict[str, Any]] = []
    for segment in split_segments:
        item = dict(segment)
        start = float(item["start"])
        end = float(item["end"])
        duration = end - start
        segment_type = str(item.get("type", "unknown"))
        confidence = _as_float(item.get("confidence"), 0.5)

        manual = _dominant_manual_label(start, end, manual_labels or [])
        if manual:
            label = str(manual.get("label"))
            speaker = manual.get("speaker") or "MANUAL"
            source_subtype = str(manual.get("source_subtype") or _default_source_subtype(label, segment_type))
            confidence = _as_float(manual.get("confidence"), 1.0)
            reason = f"manual_override: {manual.get('note') or 'user supplied label'}"
            is_manual_override = True
            item["type"] = _manual_segment_type(label, source_subtype, segment_type)
        elif segment_type == "silence":
            label = "silence"
            speaker = None
            source_subtype = "none"
            reason = "segment_type_silence"
            is_manual_override = False
        elif duration < min_segment_duration and segment_type != "silence":
            label = "unknown"
            speaker = None
            source_subtype = "none"
            reason = "segment_shorter_than_min_segment_duration"
            is_manual_override = False
        elif segment_type in {"music", "noise", "effects"}:
            label = "source"
            speaker = None
            source_subtype = _default_source_subtype(label, segment_type)
            reason = f"non_speech_segment_type_{segment_type}"
            is_manual_override = False
        elif segment_type == "speech":
            overlaps = _overlapping_speakers(start, end, diarization_intervals)
            speakers = [speaker_name for speaker_name, overlap in overlaps.items() if overlap >= 0.05]
            if not speakers:
                label = "unknown"
                speaker = None
                source_subtype = "none"
                reason = "speech_without_diarization_speaker"
            elif len(speakers) > 1:
                label = "mixed"
                speaker = ",".join(sorted(speakers))
                source_subtype = "source_unknown"
                reason = "multiple_overlapping_speakers"
            elif narrator_speaker and speakers[0] == narrator_speaker and confidence >= 0.45:
                label = "narrator"
                speaker = speakers[0]
                source_subtype = "none"
                reason = "diarization_speaker_matches_narrator"
            elif narrator_speaker and confidence >= 0.45:
                label = "source"
                speaker = speakers[0]
                source_subtype = "source_speech"
                reason = "diarization_speaker_not_narrator"
            else:
                label = "unknown"
                speaker = speakers[0]
                source_subtype = "none"
                reason = "no_confirmed_narrator_speaker"
            is_manual_override = False
        else:
            label = "unknown"
            speaker = None
            source_subtype = "none"
            reason = f"unknown_segment_type_{segment_type}"
            is_manual_override = False

        if confidence < 0.35 and label not in {"silence", "unknown"}:
            label = "mixed" if label in {"narrator", "source"} else "unknown"
            source_subtype = "source_unknown"
            reason = "low_confidence_conservative_mixed"

        item["label"] = label
        item["speaker"] = speaker
        item["source_subtype"] = source_subtype if source_subtype in VALID_SOURCE_SUBTYPES else "source_unknown"
        item["classification_reason"] = reason
        item["is_manual_override"] = bool(is_manual_override)
        item["duration"] = max(0.0, duration)
        classified.append(item)

    return [segment for segment in classified if float(segment["end"]) > float(segment["start"])]


def _split_by_boundaries(
    base_segments: list[dict[str, Any]],
    diarization_intervals: list[dict[str, Any]],
    manual_labels: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Split base segments at diarization and manual-label boundaries."""

    result: list[dict[str, Any]] = []
    boundaries = []
    for interval in diarization_intervals + manual_labels:
        boundaries.extend([float(interval["start"]), float(interval["end"])])
    for segment in base_segments:
        start = float(segment["start"])
        end = float(segment["end"])
        internal = sorted(value for value in boundaries if start < value < end)
        points = [start, *internal, end]
        for left, right in zip(points, points[1:], strict=False):
            if right <= left:
                continue
            item = dict(segment)
            item["start"] = left
            item["end"] = right
            result.append(item)
    return result


def _overlapping_speakers(start: float, end: float, diarization_intervals: list[dict[str, Any]]) -> dict[str, float]:
    """Return speaker overlap duration for a timeline slice."""

    overlaps: dict[str, float] = {}
    for interval in diarization_intervals:
        overlap = max(0.0, min(end, float(interval["end"])) - max(start, float(interval["start"])))
        if overlap > 0:
            speaker = str(interval["speaker"])
            overlaps[speaker] = overlaps.get(speaker, 0.0) + overlap
    return overlaps


def _dominant_manual_label(start: float, end: float, manual_labels: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Return the manual label with largest overlap, if meaningful."""

    best_label: dict[str, Any] | None = None
    best_overlap = 0.0
    for item in manual_labels:
        label = str(item.get("label", "")).strip().lower()
        if label not in VALID_LABELS:
            continue
        overlap = max(0.0, min(end, float(item["end"])) - max(start, float(item["start"])))
        if overlap > best_overlap:
            best_overlap = overlap
            best_label = item
    if best_label and best_overlap / max(1e-6, end - start) >= 0.50:
        return best_label
    return None


def _default_source_subtype(label: str, segment_type: str) -> str:
    """Map a label and segment type to a source subtype."""

    if label != "source":
        return "none" if label in {"narrator", "silence", "unknown"} else "source_unknown"
    if segment_type == "speech":
        return "source_speech"
    if segment_type == "music":
        return "source_music"
    if segment_type == "noise":
        return "source_noise"
    if segment_type == "effects":
        return "source_effect"
    return "source_unknown"


def _as_float(value: Any, default: float) -> float:
    """Convert a possibly missing value to float."""

    if value is None:
        return default
    return float(value)


def _manual_segment_type(label: str, source_subtype: str, fallback: str) -> str:
    """Infer segment type from a manual label row."""

    if label in {"narrator", "mixed"}:
        return "speech"
    if label == "silence":
        return "silence"
    if label == "source":
        if source_subtype == "source_speech":
            return "speech"
        if source_subtype in {"source_music", "source_music_noise"}:
            return "music"
        if source_subtype == "source_noise":
            return "noise"
        if source_subtype == "source_effect":
            return "effects"
    return fallback
