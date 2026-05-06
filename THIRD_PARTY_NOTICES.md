# Third Party Notices

This repository does not own FFmpeg, pyloudnorm, pyannote.audio, Silero VAD, inaSpeechSegmenter, WhisperX, Demucs, or Gradio. VNLB calls, imports, or remains compatible with these tools where available. Users are responsible for complying with upstream licenses, model terms, and platform terms.

## Maturity Status

- Core runtime dependency: required for common local operation.
- Optional maintained dependency: supported when installed, not required for the base workflow.
- Optional experimental dependency: integration is exploratory and not part of the default chain.
- Archived/experimental dependency: upstream project status requires extra caution.

## FFmpeg

- Project: FFmpeg
- Purpose in this repository: media probing, audio extraction, audio encoding, and muxing processed audio back into video
- Maturity status: Core external executable dependency for video and compressed-audio workflows
- License: LGPL-2.1-or-later for default FFmpeg builds; GPL-2.0-or-later may apply when GPL components are enabled in the user's FFmpeg build
- URL: https://ffmpeg.org/
- Notes: VNLB shells out to the user's installed `ffmpeg` and `ffprobe` binaries. It does not vendor FFmpeg binaries.

## pyloudnorm

- Project: pyloudnorm
- Purpose in this repository: LUFS loudness measurement using an implementation of ITU-R BS.1770
- Maturity status: Core runtime dependency
- License: MIT
- URL: https://github.com/csteinmetz1/pyloudnorm
- Notes: Used as the preferred loudness meter. A rough RMS fallback exists only to prevent hard crashes in constrained environments.

## pyannote.audio

- Project: pyannote.audio
- Purpose in this repository: optional speaker diarization
- Maturity status: Optional maintained dependency
- License: MIT for the library
- URL: https://github.com/pyannote/pyannote-audio
- Notes: Some pretrained models are hosted on Hugging Face and may require `HF_TOKEN` plus model-term acceptance. VNLB does not bundle pyannote models.

## Silero VAD

- Project: Silero VAD
- Purpose in this repository: optional voice activity detection
- Maturity status: Optional maintained dependency
- License: MIT
- URL: https://github.com/snakers4/silero-vad
- Notes: Used when installed. If loading fails, VNLB falls back to a simple local energy-based VAD.

## inaSpeechSegmenter

- Project: inaSpeechSegmenter
- Purpose in this repository: optional speech/music/noise segmentation
- Maturity status: Optional maintained dependency
- License: MIT
- URL: https://github.com/ina-foss/inaSpeechSegmenter
- Notes: Not required for the default MVP path. If installed, it can provide richer segment types than basic VAD.

## WhisperX

- Project: WhisperX
- Purpose in this repository: reserved optional interface for future ASR, word timestamps, and diarization display
- Maturity status: Optional experimental dependency
- License: BSD-2-Clause
- URL: https://github.com/m-bain/whisperX
- Notes: Not a default dependency and not imported by the default pipeline.

## Demucs

- Project: Demucs
- Purpose in this repository: reserved optional experimental source separation path
- Maturity status: Archived/experimental dependency
- License: MIT
- URL: https://github.com/facebookresearch/demucs
- Notes: `facebookresearch/demucs` is archived/read-only as of Jan 1, 2025. Demucs is a music source separation model. It may separate vocals/music in some cases, but VNLB does not treat it as a reliable narrator-vs-source separator and does not include it in the default processing chain.

## Gradio

- Project: Gradio
- Purpose in this repository: local web UI
- Maturity status: Optional maintained dependency
- License: Apache-2.0
- URL: https://github.com/gradio-app/gradio
- Notes: Used for local interaction only. VNLB does not host or upload user media.
