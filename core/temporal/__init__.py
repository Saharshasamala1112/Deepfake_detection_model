"""Deterministic frame sampling and score aggregation utilities.

These helpers plan or summarize work over caller-supplied frame scores. They
are not temporal deepfake models and produce no video-level detection claim.
"""

from __future__ import annotations

from .aggregation import (
    FrameObservation,
    FrameScoreSummary,
    summarize_frame_scores,
)
from .sampling import (
    FrameSamplingConfig,
    plan_frame_indices,
    timestamp_seconds,
)

__all__ = [
    "FrameObservation",
    "FrameSamplingConfig",
    "FrameScoreSummary",
    "plan_frame_indices",
    "summarize_frame_scores",
    "timestamp_seconds",
]
