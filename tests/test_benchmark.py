from __future__ import annotations

from vnlb.benchmark import _classification_metrics


def test_interval_overlap_metrics_perfect_match() -> None:
    truth = [{"start": 0.0, "end": 2.0, "label": "narrator"}, {"start": 2.0, "end": 4.0, "label": "source"}]
    metrics = _classification_metrics(truth, truth)
    assert metrics["narrator"]["f1"] == 1.0
    assert metrics["source"]["f1"] == 1.0
    assert metrics["macro_f1"] >= 2.0 / 3.0
