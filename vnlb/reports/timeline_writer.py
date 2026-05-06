"""CSV timeline output."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import Any

TIMELINE_COLUMNS = [
    "start",
    "end",
    "label",
    "source_subtype",
    "speaker",
    "type",
    "lufs",
    "peak_dbfs",
    "gain_db",
    "confidence",
    "classification_reason",
    "loudness_role",
    "is_manual_override",
    "source",
]


def write_timeline_csv(timeline: list[dict[str, Any]], output_csv: str | Path) -> Path:
    """Write timeline rows to a UTF-8 CSV that Excel can open."""

    output = Path(output_csv)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=TIMELINE_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        for row in timeline:
            clean = dict(row)
            clean["gain_db"] = clean.get("applied_gain_db", clean.get("gain_db"))
            writer.writerow({key: clean.get(key) for key in TIMELINE_COLUMNS})
    return output
