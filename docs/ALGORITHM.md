# Algorithm Notes

VNLB performs category-aware loudness balancing. It deliberately avoids per-segment normalization.

## LUFS

LUFS measurements use `pyloudnorm` where available. LUFS values are negative; values closer to zero are louder.

## Category-Aware Gain

The gain plan contains one narrator gain and one source gain:

- `narrator_gain_db`
- `source_gain_db`

Every source segment receives the same source gain. Every narrator segment receives the same narrator gain. Mixed and unknown regions follow the selected low-confidence policy.

## Robust Statistics

Reference loudness excludes:

- short segments
- silence
- low-confidence segments
- mixed segments by default
- peak-heavy short outliers such as bursts or impacts

`source_speech_lufs` is preferred for `source_reference_lufs` when enough source speech exists. Otherwise VNLB falls back to `source_all_lufs`.

## Mixed Policy

Overlapping speech and uncertain regions are labeled `mixed` or `unknown`. They are not used as default reference candidates.

## Peak Safety

The alpha release enforces `true_peak_limit_db` as sample-peak safety unless FFmpeg true-peak validation is enabled in a future workflow. This is a final safety scale, not an aggressive compressor.

## Why Preserve Dynamics

Original source material may intentionally contain quiet dialogue, ambience, loud effects, and music peaks. VNLB shifts source regions as a category so those internal contrasts remain intact.
