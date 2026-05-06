from __future__ import annotations

from vnlb.analysis.classification import classify_segments


def test_manual_labels_override_automatic_classification() -> None:
    base = [{"start": 0.0, "end": 4.0, "type": "speech", "confidence": 0.9}]
    diarization = [{"start": 0.0, "end": 4.0, "speaker": "SPEAKER_01"}]
    manual = [
        {
            "start": 0.0,
            "end": 4.0,
            "label": "narrator",
            "source_subtype": "none",
            "speaker": "SPEAKER_00",
            "confidence": 1.0,
            "note": "manual narrator",
        }
    ]
    timeline = classify_segments(base, diarization, narrator_speaker="SPEAKER_01", manual_labels=manual)
    assert timeline[0]["label"] == "narrator"
    assert timeline[0]["is_manual_override"] is True
    assert "manual_override" in timeline[0]["classification_reason"]
