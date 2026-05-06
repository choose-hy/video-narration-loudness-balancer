from __future__ import annotations

from vnlb.config import ProcessingConfig
from vnlb.processing.gain_planner import create_gain_plan


def _timeline(narrator_lufs: float, source_lufs: float) -> list[dict[str, float | str]]:
    return [
        {
            "start": 0.0,
            "end": 3.0,
            "duration": 3.0,
            "label": "narrator",
            "type": "speech",
            "lufs": narrator_lufs,
            "peak_dbfs": -6.0,
            "confidence": 0.9,
        },
        {
            "start": 3.0,
            "end": 6.0,
            "duration": 3.0,
            "label": "source",
            "type": "speech",
            "lufs": source_lufs,
            "peak_dbfs": -6.0,
            "confidence": 0.9,
        },
    ]


def test_narrator_reference_boosts_source() -> None:
    plan = create_gain_plan(_timeline(-18.0, -24.0), ProcessingConfig(mode="narrator_reference"))
    assert plan["computed_gains"]["source_gain_db"] == 6.0
    assert plan["computed_gains"]["narrator_gain_db"] == 0.0


def test_narrator_reference_cuts_source() -> None:
    plan = create_gain_plan(_timeline(-18.0, -12.0), ProcessingConfig(mode="narrator_reference"))
    assert plan["computed_gains"]["source_gain_db"] == -6.0


def test_max_gain_cap() -> None:
    plan = create_gain_plan(
        _timeline(-18.0, -40.0),
        ProcessingConfig(mode="narrator_reference", max_gain_db=8.0),
    )
    assert plan["computed_gains"]["source_gain_db"] == 8.0


def test_max_cut_cap() -> None:
    plan = create_gain_plan(
        _timeline(-18.0, -2.0),
        ProcessingConfig(mode="narrator_reference", max_cut_db=10.0),
    )
    assert plan["computed_gains"]["source_gain_db"] == -10.0


def test_balanced_mode_moves_both_categories() -> None:
    plan = create_gain_plan(_timeline(-18.0, -24.0), ProcessingConfig(mode="balanced"))
    assert plan["computed_gains"]["narrator_gain_db"] == -3.0
    assert plan["computed_gains"]["source_gain_db"] == 3.0


def test_source_speech_reference_preferred_when_sufficient() -> None:
    timeline = [
        {
            "start": 0,
            "end": 3,
            "duration": 3,
            "label": "narrator",
            "type": "speech",
            "source_subtype": "none",
            "lufs": -18,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
        {
            "start": 3,
            "end": 6,
            "duration": 3,
            "label": "narrator",
            "type": "speech",
            "source_subtype": "none",
            "lufs": -18,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
        {
            "start": 6,
            "end": 9,
            "duration": 3,
            "label": "source",
            "type": "speech",
            "source_subtype": "source_speech",
            "lufs": -24,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
        {
            "start": 9,
            "end": 12,
            "duration": 3,
            "label": "source",
            "type": "speech",
            "source_subtype": "source_speech",
            "lufs": -24,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
        {
            "start": 12,
            "end": 15,
            "duration": 3,
            "label": "source",
            "type": "music",
            "source_subtype": "source_music",
            "lufs": -10,
            "peak_dbfs": -3,
            "confidence": 0.9,
        },
    ]
    plan = create_gain_plan(timeline, ProcessingConfig(mode="narrator_reference"))
    assert plan["category_loudness"]["source_reference"]["lufs"] == -24
    assert plan["computed_gains"]["source_gain_db"] == 6


def test_source_speech_reference_falls_back_when_insufficient() -> None:
    timeline = [
        {
            "start": 0,
            "end": 3,
            "duration": 3,
            "label": "narrator",
            "type": "speech",
            "source_subtype": "none",
            "lufs": -18,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
        {
            "start": 3,
            "end": 6,
            "duration": 3,
            "label": "source",
            "type": "speech",
            "source_subtype": "source_speech",
            "lufs": -24,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
        {
            "start": 6,
            "end": 9,
            "duration": 3,
            "label": "source",
            "type": "music",
            "source_subtype": "source_music",
            "lufs": -18,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
    ]
    plan = create_gain_plan(timeline, ProcessingConfig(mode="narrator_reference"))
    assert plan["category_loudness"]["source_reference"]["lufs"] != -24


def test_peak_outlier_does_not_dominate_source_reference() -> None:
    timeline = [
        {
            "start": 0,
            "end": 3,
            "duration": 3,
            "label": "narrator",
            "type": "speech",
            "source_subtype": "none",
            "lufs": -18,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
        {
            "start": 3,
            "end": 6,
            "duration": 3,
            "label": "source",
            "type": "speech",
            "source_subtype": "source_speech",
            "lufs": -24,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
        {
            "start": 6,
            "end": 9,
            "duration": 3,
            "label": "source",
            "type": "speech",
            "source_subtype": "source_speech",
            "lufs": -24,
            "peak_dbfs": -6,
            "confidence": 0.9,
        },
        {
            "start": 9,
            "end": 10,
            "duration": 1,
            "label": "source",
            "type": "effects",
            "source_subtype": "source_effect",
            "lufs": -3,
            "peak_dbfs": -0.1,
            "confidence": 0.9,
        },
    ]
    plan = create_gain_plan(timeline, ProcessingConfig(mode="narrator_reference"))
    assert plan["category_loudness"]["source_reference"]["lufs"] == -24


def test_all_source_segments_receive_same_category_gain() -> None:
    plan = create_gain_plan(_timeline(-18.0, -24.0), ProcessingConfig(mode="narrator_reference"))
    source_gains = {segment["applied_gain_db"] for segment in plan["timeline"] if segment["label"] == "source"}
    assert source_gains == {6.0}
