from __future__ import annotations

from vnlb.analysis.narrator_detection import detect_narrator_speaker


def test_narrator_detects_recurring_speaker() -> None:
    intervals = [
        {"start": 0.0, "end": 5.0, "speaker": "SPEAKER_00"},
        {"start": 20.0, "end": 25.0, "speaker": "SPEAKER_00"},
        {"start": 40.0, "end": 45.0, "speaker": "SPEAKER_00"},
        {"start": 23.0, "end": 27.0, "speaker": "SPEAKER_01"},
    ]
    result = detect_narrator_speaker(intervals, duration=60.0)
    assert result["narrator_speaker"] == "SPEAKER_00"
    assert result["score"] > result["speaker_scores"]["SPEAKER_01"]["final_score"]
