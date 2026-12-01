"""Aggregation of caller-supplied frame scores.

This module never runs a model. It summarizes scores that a caller obtained
from an actual frame-level detector, marks surface-level consecutive-score
changes, and explicitly states that no temporal model was used.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable


@dataclass(frozen=True)
class FrameObservation:
    frame_index: int
    fake_probability: float
    reliability: float | None = None
    timestamp_seconds: float | None = None
    source_model: str | None = None

    def __post_init__(self) -> None:
        if isinstance(self.frame_index, bool) or not isinstance(self.frame_index, int):
            raise ValueError("frame_index must be an integer")
        if self.frame_index < 0:
            raise ValueError("frame_index must be non-negative")
        for name, value in (
            ("fake_probability", self.fake_probability),
            ("reliability", self.reliability),
        ):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            number = float(value)
            if not math.isfinite(number) or not 0.0 <= number <= 1.0:
                raise ValueError(f"{name} must be a finite number between 0 and 1")
        if self.timestamp_seconds is not None:
            if isinstance(self.timestamp_seconds, bool) or not isinstance(
                self.timestamp_seconds, (int, float)
            ):
                raise ValueError("timestamp_seconds must be a number or None")
            if not math.isfinite(float(self.timestamp_seconds)) or self.timestamp_seconds < 0:
                raise ValueError("timestamp_seconds must be finite and non-negative")


@dataclass(frozen=True)
class FrameScoreSummary:
    observation_count: int
    included_frame_indices: tuple[int, ...]
    excluded_frame_indices: tuple[int, ...]
    mean_fake_probability: float | None
    min_fake_probability: float | None
    max_fake_probability: float | None
    video_level_confidence: float | None
    suspicious_frame_indices: tuple[int, ...]
    consecutive_delta_max: float | None
    inconsistent_transition_indices: tuple[int, ...]
    fps: float | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": "COMPLETED" if self.observation_count else "BLOCKED",
            "observation_count": self.observation_count,
            "included_frame_indices": list(self.included_frame_indices),
            "excluded_frame_indices": list(self.excluded_frame_indices),
            "mean_fake_probability": self.mean_fake_probability,
            "min_fake_probability": self.min_fake_probability,
            "max_fake_probability": self.max_fake_probability,
            "video_level_confidence": self.video_level_confidence,
            "suspicious_frame_indices": list(self.suspicious_frame_indices),
            "consecutive_delta_max": self.consecutive_delta_max,
            "inconsistent_transition_indices": list(self.inconsistent_transition_indices),
            "fps": self.fps,
            "temporal_model_used": False,
            "temporal_analysis": False,
            "claim_scope": (
                "Aggregation of caller-supplied frame scores only; not temporal "
                "deepfake detection or a video-level authenticity verdict."
            ),
        }


def summarize_frame_scores(
    observations: Iterable[FrameObservation],
    *,
    min_reliability: float = 0.0,
    fake_threshold: float = 0.5,
    inconsistency_threshold: float = 0.2,
    fps: float | None = None,
) -> FrameScoreSummary:
    """Summarize existing frame scores without assigning new fake scores."""

    if not 0.0 <= min_reliability <= 1.0:
        raise ValueError("min_reliability must be between 0 and 1")
    if not 0.0 <= fake_threshold <= 1.0:
        raise ValueError("fake_threshold must be between 0 and 1")
    if not 0.0 <= inconsistency_threshold <= 1.0:
        raise ValueError("inconsistency_threshold must be between 0 and 1")

    items = list(observations)
    if any(not isinstance(item, FrameObservation) for item in items):
        raise ValueError("observations must contain FrameObservation instances")
    indices = [item.frame_index for item in items]
    if len(indices) != len(set(indices)):
        raise ValueError("frame_index values must be unique")

    included: list[FrameObservation] = []
    excluded: list[int] = []
    for item in items:
        reliability = item.reliability
        if reliability is not None and reliability < min_reliability:
            excluded.append(item.frame_index)
            continue
        included.append(item)

    if not included:
        return FrameScoreSummary(
            observation_count=len(items),
            included_frame_indices=(),
            excluded_frame_indices=tuple(sorted(excluded)),
            mean_fake_probability=None,
            min_fake_probability=None,
            max_fake_probability=None,
            video_level_confidence=None,
            suspicious_frame_indices=(),
            consecutive_delta_max=None,
            inconsistent_transition_indices=(),
            fps=fps,
        )

    ordered = sorted(included, key=lambda item: item.frame_index)
    scores = [float(item.fake_probability) for item in ordered]
    mean_score = sum(scores) / len(scores)
    max_delta = (
        max(abs(scores[index] - scores[index - 1]) for index in range(1, len(scores)))
        if len(scores) > 1
        else None
    )

    return FrameScoreSummary(
        observation_count=len(items),
        included_frame_indices=tuple(item.frame_index for item in ordered),
        excluded_frame_indices=tuple(sorted(excluded)),
        mean_fake_probability=round(mean_score, 6),
        min_fake_probability=round(min(scores), 6),
        max_fake_probability=round(max(scores), 6),
        video_level_confidence=round(max(mean_score, 1.0 - mean_score), 6),
        suspicious_frame_indices=tuple(
            item.frame_index for item, score in zip(ordered, scores) if score >= fake_threshold
        ),
        consecutive_delta_max=None if max_delta is None else round(max_delta, 6),
        inconsistent_transition_indices=tuple(
            ordered[index].frame_index
            for index in range(1, len(scores))
            if abs(scores[index] - scores[index - 1]) >= inconsistency_threshold
        ),
        fps=fps,
    )


__all__ = [
    "FrameObservation",
    "FrameScoreSummary",
    "summarize_frame_scores",
]
