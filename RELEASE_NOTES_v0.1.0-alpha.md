# v0.1.0-alpha - Public alpha

Initial public alpha release of Video Narration Loudness Balancer.

## Highlights

- Local CLI and Gradio UI
- FFmpeg-based media extraction and remuxing
- LUFS-based loudness measurement
- VAD fallback
- Optional pyannote speaker diarization
- Narrator/source/mixed/silence/unknown timeline classification
- Category-level gain planning
- Smooth gain envelope rendering
- Peak safety
- Synthetic demo and benchmark tools
- Baseline comparison against global gain / global loudnorm where available
- GitHub Actions, docs, citation, security and contribution templates

## Core idea

This project does not simply normalize the entire audio track. It estimates narrator/source segments and applies category-level gain offsets while preserving the internal dynamics of original source segments.

## Known limitations

- Public alpha; not a stable 1.0 release.
- Speaker diarization may require manual correction.
- Overlapped narrator/source speech is not reliably separated.
- Background music and effects can affect loudness statistics.
- Demucs is experimental and not part of the default processing chain.
- FFmpeg is required for video extraction/remuxing.
- This project does not download platform videos and does not bypass DRM.
