# Video Narration Loudness Balancer

Category-aware loudness balancing for commentary videos — reduce narrator/source volume jumps without flattening original dynamics.

![Python](https://img.shields.io/badge/python-3.10%20%7C%203.11%20%7C%203.12-blue)
![Version](https://img.shields.io/badge/version-v0.1.0--alpha-orange)
![License](https://img.shields.io/badge/license-MIT-green)

`video-narration-loudness-balancer` is a local Python tool for commentary, reaction, recap, and mixed-edit videos where the narrator sounds fine, then the original clip suddenly becomes too loud or too quiet.

The key idea is simple: global loudness normalization treats the whole mixed track as one object. VNLB tries to classify timeline regions as `narrator`, `source`, `mixed`, `silence`, or `unknown`, then applies one category-level gain offset to narrator/source regions. It does not normalize every second or every segment independently.

## What It Does

- Extracts audio from local media with FFmpeg when needed.
- Runs VAD and optional diarization to build an explainable timeline.
- Measures LUFS with `pyloudnorm`.
- Computes robust narrator/source loudness references.
- Applies category-level gain offsets with smoothed boundaries.
- Preserves source-internal dynamics such as quiet dialogue, ambience, music peaks, and effects.
- Writes processed media plus `report.json`, `timeline.csv`, and plots.
- Falls back gracefully when optional ML dependencies or `HF_TOKEN` are unavailable.

## Quickstart

Install FFmpeg first:

- Windows: `winget install Gyan.FFmpeg` or `choco install ffmpeg`
- macOS: `brew install ffmpeg`
- Ubuntu/Debian: `sudo apt-get update && sudo apt-get install -y ffmpeg`

Create an environment and install the package:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -U pip
pip install -e ".[ui]"
```

Check your environment:

```bash
vnlb doctor
```

Run a fully legal synthetic demo:

```bash
vnlb synthetic generate --output examples/synthetic/demo.wav
vnlb benchmark examples/synthetic/demo.wav --ground-truth examples/synthetic/ground_truth_timeline.csv
vnlb process examples/synthetic/demo.wav --manual-labels examples/synthetic/ground_truth_timeline.csv --mode narrator_reference --output-dir outputs/synthetic_smoke
```

Launch the local UI:

```bash
python -m vnlb.app
# or, after editable install:
vnlb-ui
```

## Installation Profiles

Minimal local CLI:

```bash
pip install -e .
```

Local UI and plots:

```bash
pip install -e ".[ui]"
```

Optional diarization with pyannote.audio:

```bash
pip install -e ".[ui,diarization]"
```

Development:

```bash
pip install -e ".[dev,ui]"
```

Optional experimental extras:

```bash
pip install -e ".[asr]"
pip install -e ".[separation]"
```

Demucs is not part of the default processing chain. It is a music source separation model and is not a reliable narrator-vs-source separator. This repository treats it as optional experimental functionality only.

## CLI Examples

```bash
vnlb doctor
vnlb analyze input.mp4 --mode narrator_reference
vnlb process input.mp4 --mode narrator_reference --output-dir outputs/run1
vnlb process input.mp4 --mode custom_target --target-lufs -18
vnlb process input.mp4 --manual-labels examples/sample_labels.csv
vnlb compare input.mp4 --mode narrator_reference --output-dir outputs/compare_demo
vnlb synthetic generate --output examples/synthetic/demo.wav
vnlb benchmark examples/synthetic/demo.wav --ground-truth examples/synthetic/ground_truth_timeline.csv
```

`python -m vnlb.cli ...` works the same way as `vnlb ...`.

## Processing Modes

- `narrator_reference`: keep narrator gain at 0 dB and adjust source regions toward narrator loudness.
- `source_reference`: keep source gain at 0 dB and adjust narrator regions toward source loudness.
- `balanced`: choose a midpoint target and lightly adjust both categories.
- `custom_target`: compute narrator/source category offsets relative to a user target LUFS.

All modes use category-level gain offsets. VNLB does not make each segment hit the target LUFS independently.

## Manual Labels

Diarization can be wrong. Manual labels are first-class input:

```csv
start,end,label,source_subtype,speaker,confidence,note
0.0,8.2,narrator,none,SPEAKER_00,1.0,manual narrator
8.2,20.5,source,source_speech,SPEAKER_01,1.0,manual source speech
20.5,25.0,mixed,source_unknown,,0.5,overlap
```

Use them from CLI:

```bash
vnlb process input.mp4 --manual-labels labels.csv --mode narrator_reference
```

Or upload them in the Gradio UI, edit the exported `timeline.csv`, and re-upload.

## Algorithm Overview

1. Extract analysis audio and render audio.
2. Segment speech/silence with Silero VAD or energy fallback.
3. Optionally run pyannote.audio diarization if `HF_TOKEN` is available.
4. Score the most likely narrator speaker by recurrence, coverage, duration, and loudness stability.
5. Classify timeline regions as narrator/source/mixed/silence/unknown.
6. Compute robust LUFS references:
   - `narrator_lufs`
   - `source_speech_lufs`
   - `source_all_lufs`
   - `source_reference_lufs`
7. Build one narrator gain and one source gain.
8. Render a smoothed gain envelope.
9. Apply final sample-peak safety scaling.
10. Export processed media and explainable reports.

More detail: [docs/ALGORITHM.md](docs/ALGORITHM.md).

## Why Not Just FFmpeg loudnorm?

FFmpeg `loudnorm` is useful for whole-program loudness normalization. It answers: "How loud is this complete file?"

VNLB answers a different question: "Are narrator regions and source regions mismatched, and can we shift one category without flattening the source material itself?"

Global loudnorm may make the whole file hit a target, but it cannot know that a quiet original-film dialogue region and a loud narrator region should be compared as different categories. VNLB uses category-aware gain offsets, so the original source region keeps its internal dynamics while the narrator/source jump becomes less distracting.

## Outputs

Typical output directory:

- `analysis.wav`
- `render.wav`
- `processed.wav`
- `processed_*.mp4` or `processed_audio.wav`
- `report.json`
- `timeline.csv`
- `timeline.png`
- compare mode: `compare_report.json`, `compare_report.md`, `loudness_timeline.png`, `gain_envelope.png`

## Limitations

- This is v0.1.0-alpha software, not a validated broadcast mastering tool.
- VNLB is not a general source separator.
- It does not guarantee perfect narrator detection.
- Long-term overlap between narrator and source dialogue is hard to solve from a single mixed track.
- Background music, effects, and explosions can affect source statistics, so peak outliers are excluded conservatively.
- pyannote.audio models may require a Hugging Face token and model-term acceptance.
- Demucs is experimental here and not a default narrator-vs-source solution.
- VNLB does not download platform videos, bypass DRM, or manage copyright.

## Privacy And Copyright

VNLB is designed for local processing. It does not upload your media. It does not include Bilibili, Douyin, YouTube, or other platform downloaders.

Do not commit copyrighted media, private videos, `.env`, `HF_TOKEN`, `GITHUB_TOKEN`, or other secrets. The repository examples are synthetic and legally redistributable.

## CI And Quality

The repository includes GitHub Actions for unit tests, lint checks, FFmpeg smoke tests, security scanning, and release artifact builds. Local checks:

```bash
python -m compileall vnlb
vnlb --help
vnlb doctor
pytest -p no:cacheprovider
ruff check .
ruff format --check .
mypy vnlb
```

## Publishing To GitHub

The first public release should be tagged `v0.1.0-alpha`, not `v1.0`. Suggested repository description:

> Category-aware loudness balancing for commentary videos. Reduce narrator/source volume jumps without flattening original dynamics.

Suggested topics: `audio-processing`, `loudness`, `lufs`, `ffmpeg`, `video-processing`, `speaker-diarization`, `voice-activity-detection`, `gradio`, `python`, `media-tools`, `commentary-video`.

See [docs/PUBLISHING.md](docs/PUBLISHING.md) and `scripts/check_repo_ready.py`.

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md).

## Third-Party Dependencies

Core and optional integrations include FFmpeg, pyloudnorm, pyannote.audio, Silero VAD, inaSpeechSegmenter, WhisperX, Demucs, and Gradio. See [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md) and [CITATION.md](CITATION.md).

## Citation

If you use VNLB in research, evaluation, or a public technical write-up, see [CITATION.cff](CITATION.cff) and [CITATION.md](CITATION.md).

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md). Samples must be synthetic, public-domain, or otherwise legally redistributable.
