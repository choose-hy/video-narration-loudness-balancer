"""Output directory helpers."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path


def make_output_dir(input_path: str | Path, output_dir: str | Path | None = None) -> Path:
    """Create and return an output directory for an input file."""

    if output_dir:
        base = Path(output_dir)
    else:
        stem = Path(input_path).stem
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        base = Path("outputs") / f"{stem}_{stamp}"
    base.mkdir(parents=True, exist_ok=True)
    return base.resolve()


def default_output_for_input(input_path: str | Path, output_dir: str | Path, is_video: bool) -> Path:
    """Return a conventional processed output path."""

    suffix = ".mp4" if is_video else ".wav"
    name = f"{Path(input_path).stem}_processed{suffix}"
    return Path(output_dir) / name
