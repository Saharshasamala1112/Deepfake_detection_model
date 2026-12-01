"""Configurable, deterministic frame sampling plans.

No video is decoded here. Given a known frame count and optional FPS, these
functions produce a reproducible index plan that can be applied by a video
reader. This is a sampling utility, not temporal modeling.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

FRAME_SAMPLING_STRATEGIES = ("uniform", "every_n_frames")


@dataclass(frozen=True)
class FrameSamplingConfig:
    strategy: str = "uniform"
    max_frames: int = 32
    step: int = 1
    start_frame: int = 0

    def __post_init__(self) -> None:
        if self.strategy not in FRAME_SAMPLING_STRATEGIES:
            raise ValueError(
                "strategy must be one of " + ", ".join(FRAME_SAMPLING_STRATEGIES)
            )
        if self.max_frames < 1:
            raise ValueError("max_frames must be positive")
        if self.step < 1:
            raise ValueError("step must be positive")
        if self.start_frame < 0:
            raise ValueError("start_frame must be non-negative")

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy": self.strategy,
            "max_frames": self.max_frames,
            "step": self.step,
            "start_frame": self.start_frame,
        }


def plan_frame_indices(
    frame_count: int,
    *,
    config: FrameSamplingConfig | None = None,
) -> tuple[int, ...]:
    """Return a deterministic tuple of frame indices to inspect."""

    if isinstance(frame_count, bool) or not isinstance(frame_count, int):
        raise ValueError("frame_count must be an integer")
    if frame_count < 0:
        raise ValueError("frame_count must be non-negative")
    active = config or FrameSamplingConfig()
    if frame_count == 0:
        return ()

    available = range(active.start_frame, frame_count)
    if active.start_frame >= frame_count:
        return ()

    if active.strategy == "every_n_frames":
        return tuple(list(available)[:: active.step][: active.max_frames])

    count = min(active.max_frames, frame_count - active.start_frame)
    if count <= 0:
        return ()
    if count == 1:
        return (active.start_frame,)
    last = frame_count - 1
    indices = {
        active.start_frame + round(position * (last - active.start_frame) / (count - 1))
        for position in range(count)
    }
    return tuple(sorted(indices))


def timestamp_seconds(frame_index: int, fps: float | None) -> float | None:
    """Convert a frame index to a timestamp when a valid FPS is known."""

    if isinstance(frame_index, bool) or not isinstance(frame_index, int):
        raise ValueError("frame_index must be an integer")
    if frame_index < 0:
        raise ValueError("frame_index must be non-negative")
    if fps is None:
        return None
    if isinstance(fps, bool) or not isinstance(fps, (int, float)):
        raise ValueError("fps must be a number or None")
    value = float(fps)
    if not value > 0:
        raise ValueError("fps must be positive when supplied")
    return round(frame_index / value, 6)


__all__ = [
    "FRAME_SAMPLING_STRATEGIES",
    "FrameSamplingConfig",
    "plan_frame_indices",
    "timestamp_seconds",
]
