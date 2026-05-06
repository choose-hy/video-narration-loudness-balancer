# Examples

`sample_labels.csv` shows the manual labeling format accepted by the CLI and UI.

Manual labels are useful when diarization is unavailable or when the automatically guessed narrator speaker is wrong.

```bash
python -m vnlb.cli process path/to/input.mp4 --manual-labels examples/sample_labels.csv
```
