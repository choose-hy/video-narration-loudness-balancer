# Publishing Guide

Recommended first public release: `v0.1.0-alpha`.

Do not tag this project as `v1.0` until end-to-end video processing is validated across operating systems and real-world failure modes are documented.

## Repository Metadata

Description:

> Category-aware loudness balancing for commentary videos. Reduce narrator/source volume jumps without flattening original dynamics.

Topics:

- audio-processing
- loudness
- lufs
- ffmpeg
- video-processing
- speaker-diarization
- voice-activity-detection
- gradio
- python
- media-tools
- commentary-video

Social preview: `docs/assets/social-preview.png`.

## Before Publishing

```bash
python scripts/check_repo_ready.py
```

Then use `scripts/publish_alpha.ps1` on Windows or `scripts/publish_alpha.sh` on Linux/macOS.

After creating the public repository, enable:

- GitHub secret scanning
- CodeQL
- Dependabot
- branch protection or repository rulesets
- required CI checks
