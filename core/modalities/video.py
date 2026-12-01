"""Video planning and frame-score aggregation adapters.

The existing experimental video path applies an image model to sampled frames.
This module represents that distinction explicitly: it can plan sampling and
summarize supplied frame scores, but it refuses to emit a temporal-model result.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable

from core.interfaces.capabilities import unsupported_modality_result
from core.interfaces.contracts import ModalityResult
from core.temporal.aggregation import (
    FrameObservation,
    FrameScoreSummary,
    summarize_frame_scores,
)
from core.temporal.sampling import (
    FrameSamplingConfig,
    plan_frame_indices,
    timestamp_seconds,
)


@dataclass(frozen=True)
class VideoAnalysisConfig:
    sampling: FrameSamplingConfig = FrameSamplingConfig()
    fake_threshold: float = 0.5
    min_reliability: float = 0.0
    inconsistency_threshold: float = 0.2
    fps: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.sampling, FrameSamplingConfig):
            raise ValueError("sampling must be a FrameSamplingConfig")
        for name, value in (
            ("fake_threshold", self.fake_threshold),
            ("min_reliability", self.min_reliability),
            ("inconsistency_threshold", self.inconsistency_threshold),
        ):
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.fps is not None:
            timestamp_seconds(0, self.fps)

    def to_dict(self) -> dict[str, Any]:
        return {
            "sampling": self.sampling.to_dict(),
            "fake_threshold": self.fake_threshold,
            "min_reliability": self.min_reliability,
            "inconsistency_threshold": self.inconsistency_threshold,
            "fps": self.fps,
        }


def plan_video_analysis(
    frame_count: int,
    *,
    config: VideoAnalysisConfig | None = None,
    fps: float | None = None,
) -> dict[str, Any]:
    """Return a deterministic frame sampling plan without decoding a video."""

    active = config or VideoAnalysisConfig()
    active_fps = fps if fps is not None else active.fps
    indices = plan_frame_indices(frame_count, config=active.sampling)
    return {
        "status": "COMPLETED" if indices else "BLOCKED",
        "frame_count": frame_count,
        "fps": active_fps,
        "indices": list(indices),
        "timestamps_seconds": [
            timestamp_seconds(index, active_fps) for index in indices
        ],
        "sampling": active.sampling.to_dict(),
        "temporal_model_used": False,
        "claim_boundary": (
            "A sampling plan is not frame-level detection or temporal modeling."
        ),
    }


def summarize_video_frame_scores(
    observations: Iterable[FrameObservation],
    *,
    config: VideoAnalysisConfig | None = None,
) -> FrameScoreSummary:
    """Summarize frame scores produced by an external, real frame-level model."""

    active = config or VideoAnalysisConfig()
    return summarize_frame_scores(
        observations,
        min_reliability=active.min_reliability,
        fake_threshold=active.fake_threshold,
        inconsistency_threshold=active.inconsistency_threshold,
        fps=active.fps,
    )


def temporal_video_result(
    video_path: str,
    *,
    config: VideoAnalysisConfig | None = None,
) -> ModalityResult:
    """Return the explicit NOT_SUPPORTED result for temporal video detection."""

    _ = (video_path, config)
    return unsupported_modality_result(
        "video",
        capability_id="video_temporal_model",
        reason="No learned temporal video model is implemented in Phase 3A.",
    )


__all__ = [
    "VideoAnalysisConfig",
    "plan_video_analysis",
    "summarize_video_frame_scores",
    "temporal_video_result",
]
