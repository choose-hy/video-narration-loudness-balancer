"""Configuration objects and validation for VNLB."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from enum import Enum
from typing import Any


class ProcessingMode(str, Enum):
    """Supported category-level gain planning modes."""

    NARRATOR_REFERENCE = "narrator_reference"
    SOURCE_REFERENCE = "source_reference"
    BALANCED = "balanced"
    CUSTOM_TARGET = "custom_target"


class LowConfidencePolicy(str, Enum):
    """Policies for mixed, unknown, or low-confidence timeline sections."""

    KEEP = "keep"
    MILD = "mild"
    SOURCE = "source"
    NARRATOR = "narrator"


@dataclass(slots=True)
class ProcessingConfig:
    """User-facing processing parameters."""

    mode: str = ProcessingMode.NARRATOR_REFERENCE.value
    target_lufs: float = -18.0
    max_gain_db: float = 8.0
    max_cut_db: float = 10.0
    true_peak_limit_db: float = -1.0
    min_segment_duration: float = 1.0
    smoothing_ms: int = 250
    low_confidence_policy: str = LowConfidencePolicy.KEEP.value
    balanced_narrator_weight: float = 0.5
    balanced_source_weight: float = 0.5

    def validate(self) -> None:
        """Raise ValueError if a user-facing parameter is invalid."""

        valid_modes = {mode.value for mode in ProcessingMode}
        if self.mode not in valid_modes:
            raise ValueError(f"Unsupported mode '{self.mode}'. Expected one of {sorted(valid_modes)}.")

        valid_policies = {policy.value for policy in LowConfidencePolicy}
        if self.low_confidence_policy not in valid_policies:
            raise ValueError(
                "Unsupported low confidence policy "
                f"'{self.low_confidence_policy}'. Expected one of {sorted(valid_policies)}."
            )

        if self.max_gain_db < 0:
            raise ValueError("max_gain_db must be non-negative.")
        if self.max_cut_db < 0:
            raise ValueError("max_cut_db must be non-negative.")
        if self.min_segment_duration <= 0:
            raise ValueError("min_segment_duration must be positive.")
        if self.smoothing_ms < 0:
            raise ValueError("smoothing_ms must be non-negative.")
        if self.true_peak_limit_db > 0:
            raise ValueError("true_peak_limit_db should be <= 0 dBFS/dBTP.")
        if self.mode == ProcessingMode.CUSTOM_TARGET.value and not -60.0 <= self.target_lufs <= 0.0:
            raise ValueError("target_lufs should be between -60 and 0 LUFS.")
        total_weight = self.balanced_narrator_weight + self.balanced_source_weight
        if total_weight <= 0:
            raise ValueError("Balanced mode weights must sum to a positive value.")

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-serializable dict."""

        return asdict(self)


def config_from_mapping(values: dict[str, Any] | None = None) -> ProcessingConfig:
    """Create and validate a ProcessingConfig from a mapping."""

    cfg = ProcessingConfig(**(values or {}))
    cfg.validate()
    return cfg
