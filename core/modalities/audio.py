"""Audio adapter contract and explicit NOT_SUPPORTED status.

This module records a design plan for future spoof detection. It never uses
audio energy, duration or a spectrogram-through-image-model as a classifier,
and it produces no prediction without a real audio model.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from core.interfaces.capabilities import unsupported_modality_result
from core.interfaces.contracts import ModalityResult

AUDIO_FEATURE_METHODS = ("log_mel", "lfcc", "cqcc", "learned_waveform_embedding")
AUDIO_ATTACK_CATEGORIES = ("replay", "synthesis", "voice_conversion", "UNKNOWN")

REJECTED_CLASSIFIERS = (
    "audio energy threshold",
    "audio duration threshold",
    "spectrogram passed through the image classifier",
)


@dataclass(frozen=True)
class AudioFeatureConfig:
    feature_method: str = "log_mel"
    attack_category: str = "UNKNOWN"
    sample_rate_hz: int = 16000

    def __post_init__(self) -> None:
        if self.feature_method not in AUDIO_FEATURE_METHODS:
            raise ValueError(
                "feature_method must be one of " + ", ".join(AUDIO_FEATURE_METHODS)
            )
        if self.attack_category not in AUDIO_ATTACK_CATEGORIES:
            raise ValueError(
                "attack_category must be one of " + ", ".join(AUDIO_ATTACK_CATEGORIES)
            )
        if self.sample_rate_hz < 8000:
            raise ValueError("sample_rate_hz must be at least 8000")

    def to_dict(self) -> dict[str, Any]:
        return {
            "feature_method": self.feature_method,
            "attack_category": self.attack_category,
            "sample_rate_hz": self.sample_rate_hz,
            "status": "PLAN_ONLY",
        }


def audio_feature_plan(
    audio_path: str | Path,
    *,
    config: AudioFeatureConfig | None = None,
) -> dict[str, Any]:
    """Describe the intended acoustic feature plan without extracting features."""

    path = Path(audio_path).expanduser()
    active = config or AudioFeatureConfig()
    return {
        "status": "PLAN_ONLY",
        "filename": path.name,
        "exists": path.is_file(),
        "config": active.to_dict(),
        "rejected_classifiers": list(REJECTED_CLASSIFIERS),
        "claim_boundary": (
            "A feature plan is not an audio spoof detector. No score or label is "
            "produced unless a real, validated audio model is implemented."
        ),
    }


def audio_detection_result(
    audio_path: str | Path,
    *,
    config: AudioFeatureConfig | None = None,
) -> ModalityResult:
    """Return the explicit NOT_SUPPORTED result for audio spoof detection."""

    _ = config
    path = Path(audio_path).expanduser()
    return unsupported_modality_result(
        "audio",
        capability_id="audio_spoof_detection",
        reason=f"No audio spoof model is implemented; input {path.name} was not classified.",
    )


__all__ = [
    "AUDIO_ATTACK_CATEGORIES",
    "AUDIO_FEATURE_METHODS",
    "REJECTED_CLASSIFIERS",
    "AudioFeatureConfig",
    "audio_detection_result",
    "audio_feature_plan",
]
