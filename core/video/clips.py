"""Phase 3H.1 temporal clip construction.

A :class:`VideoClip` groups ordered sampled frames into a temporal sequence.
Clip construction is deterministic, never pads or duplicates frames unless a
clip is marked incomplete, and records sampling/preprocessing provenance.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Optional, Sequence

from core.temporal.sampling import FrameSamplingConfig


@dataclass(frozen=True)
class VideoClip:
    """One ordered temporal clip derived from sampled frames."""

    clip_id: str
    source_video_id: str
    source_file_hash: Optional[str]
    frame_indices: tuple[int, ...]
    timestamps_seconds: tuple[Optional[float], ...]
    start_seconds: Optional[float]
    end_seconds: Optional[float]
    frame_count: int
    clip_length: int
    stride: int
    complete: bool
    sampling_config_hash: Optional[str]
    preprocessing_config_hash: Optional[str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip_id": self.clip_id,
            "source_video_id": self.source_video_id,
            "source_file_hash": self.source_file_hash,
            "frame_indices": list(self.frame_indices),
            "timestamps_seconds": [
                value for value in self.timestamps_seconds if value is not None
            ],
            "start_seconds": self.start_seconds,
            "end_seconds": self.end_seconds,
            "frame_count": self.frame_count,
            "clip_length": self.clip_length,
            "stride": self.stride,
            "complete": self.complete,
            "sampling_config_hash": self.sampling_config_hash,
            "preprocessing_config_hash": self.preprocessing_config_hash,
        }


def _sampling_config_hash(config: FrameSamplingConfig) -> Optional[str]:
    payload = f"frame_sampling:{config.to_dict()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def build_clips(
    frames: Sequence[tuple[int, Optional[float]]],
    *,
    source_video_id: str,
    source_file_hash: Optional[str],
    sampling_config: FrameSamplingConfig,
    clip_length: int,
    stride: int,
    preprocessing_config_hash: Optional[str] = None,
    fps: Optional[float] = None,
) -> list[VideoClip]:
    """Group ordered ``(frame_index, timestamp_seconds)`` pairs into clips.

    ``clip_length`` is the number of frames per clip and ``stride`` is the
    frame offset between consecutive clip starts. A final window shorter than
    ``clip_length`` is emitted with ``complete=False``; it is never padded or
    duplicated unless a future explicit strategy is configured.
    """

    if isinstance(clip_length, bool) or not isinstance(clip_length, int) or clip_length < 1:
        raise ValueError("clip_length must be a positive integer")
    if isinstance(stride, bool) or not isinstance(stride, int) or stride < 1:
        raise ValueError("stride must be a positive integer")

    sampling_hash = _sampling_config_hash(sampling_config)
    clips: list[VideoClip] = []
    total = len(frames)
    starts = list(range(0, total, stride)) if total else []
    for start in starts:
        window = list(frames[start : start + clip_length])
        indices = tuple(int(frame[0]) for frame in window)
        timestamps = tuple(frame[1] for frame in window)
        start_seconds = timestamps[0] if timestamps else None
        end_seconds = timestamps[-1]
        if fps is not None and fps > 0.0 and end_seconds is not None:
            end_seconds = round(end_seconds + round(1.0 / float(fps), 6), 6)
        token = hashlib.sha256(
            f"{source_video_id}:{','.join(str(index) for index in indices)}:{sampling_hash}".encode(
                "utf-8"
            )
        ).hexdigest()[:16]
        clips.append(
            VideoClip(
                clip_id=f"CLIP_{token}_{start}_{len(indices)}",
                source_video_id=source_video_id,
                source_file_hash=source_file_hash,
                frame_indices=indices,
                timestamps_seconds=timestamps,
                start_seconds=start_seconds,
                end_seconds=end_seconds,
                frame_count=len(window),
                clip_length=clip_length,
                stride=stride,
                complete=len(window) == clip_length,
                sampling_config_hash=sampling_hash,
                preprocessing_config_hash=preprocessing_config_hash,
            )
        )
    return clips


__all__ = ["VideoClip", "build_clips"]
