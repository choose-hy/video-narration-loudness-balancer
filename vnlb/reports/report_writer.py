"""JSON and visualization report writers."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def write_report_json(report: dict[str, Any], output_json: str | Path) -> Path:
    """Write a readable JSON report."""

    output = Path(output_json)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
        handle.write("\n")
    return output


def write_timeline_plot(timeline: list[dict[str, Any]], output_png: str | Path) -> tuple[Path | None, str | None]:
    """Write a simple timeline PNG if matplotlib is available."""

    try:
        import matplotlib  # type: ignore

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt  # type: ignore
    except Exception as exc:
        return None, f"matplotlib unavailable; timeline plot skipped: {exc}"

    colors = {
        "narrator": "#2f80ed",
        "source": "#27ae60",
        "mixed": "#f2994a",
        "unknown": "#828282",
        "silence": "#d9d9d9",
    }
    output = Path(output_png)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 2.8))
    y = 10
    for segment in timeline:
        start = float(segment.get("start", 0.0))
        end = float(segment.get("end", start))
        label = str(segment.get("label", "unknown"))
        ax.broken_barh([(start, max(0.0, end - start))], (y, 8), facecolors=colors.get(label, "#828282"))
    ax.set_ylim(0, 30)
    ax.set_xlabel("Time (s)")
    ax.set_yticks([])
    ax.set_title("VNLB timeline labels")
    handles = [plt.Rectangle((0, 0), 1, 1, color=color, label=label) for label, color in colors.items()]
    ax.legend(handles=handles, loc="upper center", ncol=len(handles), bbox_to_anchor=(0.5, 1.35), frameon=False)
    fig.tight_layout()
    fig.savefig(output, dpi=140)
    plt.close(fig)
    return output, None
