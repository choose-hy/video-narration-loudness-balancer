# Contributing

VNLB is in v0.1.0-alpha. Contributions should preserve the core design: category-aware loudness balancing, not global loudnorm or aggressive compression.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -e ".[dev,ui]"
```

## Tests

```bash
python -m compileall vnlb
pytest -p no:cacheprovider
ruff check .
ruff format --check .
mypy vnlb
```

Tests must not require pyannote, WhisperX, Demucs, GPUs, or FFmpeg unless they are marked with `requires_pyannote`, `requires_ffmpeg`, or `slow`.

## Style

- Keep optional imports optional.
- Use logging, not print, inside library code.
- Keep source-region internal dynamics intact.
- Avoid large refactors when a focused change is enough.

## Adding Segmenters Or Diarizers

Add adapters behind optional imports. Return the existing segment schema and include confidence and reason fields where possible. Missing optional dependencies must produce a warning or fallback, not a hard crash.

## Adding Benchmark Cases

Use synthetic, public-domain, or otherwise legally redistributable audio only. Commit ground-truth CSVs rather than copyrighted media.

## Copyright Rules For Samples

Do not commit movie clips, platform videos, private recordings, or copyrighted music. Use `vnlb synthetic generate` for reproducible examples.
