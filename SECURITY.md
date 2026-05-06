# Security Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| v0.1.x alpha | Yes |

## Reporting A Vulnerability

Please report suspected vulnerabilities privately through GitHub Security Advisories once the public repository is created. If advisories are not enabled yet, contact the maintainer listed in `CODEOWNERS`.

Do not open public issues containing tokens, private media, private logs, or exploit details.

## Token And Media Handling

- Never commit `.env`, `HF_TOKEN`, `GITHUB_TOKEN`, API keys, or private credentials.
- VNLB only checks whether `HF_TOKEN` is set. It must not print token values.
- Do not upload copyrighted sample media unless you have the rights to share it.
- Prefer synthetic or anonymized samples for bug reports.
- The project does not include platform downloaders or DRM bypass logic.
