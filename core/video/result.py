"""Phase 3H.1 video ingestion orchestration result and entry point.

The Phase 3H.1 pipeline composes, in order: read-only validation, structured
metadata extraction, deterministic frame sampling, frame decoding, frame
preprocessing and temporal clip construction. It never trains, accepts terms,
downloads or writes protected artifacts, and never invents frame labels.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
from torch import Tensor

from core.temporal.sampling import FrameSamplingConfig, plan_frame_indices, timestamp_seconds
from core.video.clips import VideoClip, build_clips
from core.video.frames import ExtractedFrame
from core.video.metadata import (
    VideoLimits,
    VideoMetadata,
    VideoValidationResult,
    validate_video,
)
from core.video.preprocessing import (
    FramePreprocessingConfig,
    preprocess_frame,
)

FRAME_SCHEMA_VERSION = "1.0"


@dataclass(frozen=True)
class VideoPreprocessingResult:
    """Outcome of one Phase 3H.1 video ingestion pass."""

    status: str
    validation: VideoValidationResult
    metadata: Optional[VideoMetadata]
    frames: tuple[ExtractedFrame, ...] = ()
    frame_tensors: tuple[Tensor, ...] = ()
    clips: tuple[VideoClip, ...] = ()
    failures: tuple[dict[str, Any], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "validation": self.validation.to_dict(),
            "metadata": self.metadata.to_dict() if self.metadata is not None else None,
            "frame_count": len(self.frames),
            "frames": [frame.to_dict() for frame in self.frames],
            "clip_count": len(self.clips),
            "clips": [clip.to_dict() for clip in self.clips],
            "failures": [dict(failure) for failure in self.failures],
        }


def _sampling_config_hash(config: FrameSamplingConfig) -> str:
    payload = f"frame_sampling:{config.to_dict()}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def preprocess_video(
    path: str | Path,
    *,
    sampling: FrameSamplingConfig = FrameSamplingConfig(),
    frame_preprocessing: FramePreprocessingConfig = FramePreprocessingConfig(),
    clip_length: int = 1,
    stride: int = 1,
    limits: Optional[VideoLimits] = None,
) -> VideoPreprocessingResult:
    """Run the Phase 3H.1 read-only video ingestion pipeline."""

    validation = validate_video(path, limits=limits or VideoLimits.from_settings())
    if not validation.is_valid():
        return VideoPreprocessingResult(
            status="BLOCKED",
            validation=validation,
            metadata=validation.metadata,
            frames=(),
            frame_tensors=(),
            clips=(),
            failures=tuple(
                {"stage": "validation", "reason": error} for error in validation.errors
            ),
        )

    metadata: Optional[VideoMetadata] = validation.metadata
    if metadata is None:  # pragma: no cover - defensive; VALID implies metadata
        return VideoPreprocessingResult(
            status="BLOCKED",
            validation=validation,
            metadata=None,
            frames=(),
            frame_tensors=(),
            clips=(),
            failures=("missing video metadata",),
        )

    source_sha256 = metadata.source_sha256
    source_video_id = metadata.video_id
    frame_count = metadata.frame_count or 0
    fps = metadata.fps or 0.0
    indices = list(plan_frame_indices(frame_count, config=sampling))
    active_limits = limits or VideoLimits.from_settings()
    if active_limits.max_frames_per_pass is not None and len(indices) > int(
        active_limits.max_frames_per_pass
    ):
        indices = indices[: int(active_limits.max_frames_per_pass)]
    timestamps = {
        index: timestamp_seconds(index, fps) for index in indices
    }

    frames: list[ExtractedFrame] = []
    tensors: list[Tensor] = []
    failures: list[dict[str, Any]] = []
    if indices:
        capture = cv2.VideoCapture(str(Path(path).expanduser()))
        try:
            if not capture.isOpened():
                failures.append(
                    {
                        "frame_index": indices[0],
                        "reason": f"video could not be opened by OpenCV: {path}",
                    }
                )
            for index in indices:
                capture.set(cv2.CAP_PROP_POS_FRAMES, index)
                ok, frame = capture.read()
                if not ok or frame is None:
                    failures.append(
                        {"frame_index": index, "reason": "frame could not be decoded"}
                    )
                    continue
                if frame.ndim != 3 or frame.shape[2] != 3:
                    failures.append(
                        {"frame_index": index, "reason": "frame is not a 3-channel image"}
                    )
                    continue
                try:
                    tensor = preprocess_frame(frame, config=frame_preprocessing)
                except Exception as exc:  # noqa: BLE001 - surfaced through failures
                    failures.append(
                        {"frame_index": index, "reason": f"frame preprocessing failed: {exc}"}
                    )
                    continue
                frames.append(
                    ExtractedFrame(
                        frame_index=index,
                        timestamp_seconds=timestamps.get(index),
                        source_video_id=source_video_id,
                        source_file_hash=source_sha256,
                        source_sample_id=None,
                        sampling_config_hash=_sampling_config_hash(sampling),
                        preprocessing_config_hash=frame_preprocessing.config_hash,
                    )
                )
                tensors.append(tensor)
        finally:
            capture.release()

    clips: list[VideoClip] = []
    if frames:
        clips = build_clips(
            [(frame.frame_index, frame.timestamp_seconds) for frame in frames],
            source_video_id=source_video_id,
            source_file_hash=source_sha256,
            sampling_config=sampling,
            clip_length=clip_length,
            stride=stride,
            preprocessing_config_hash=frame_preprocessing.config_hash,
            fps=fps if fps > 0.0 else None,
        )

    status = "COMPLETED" if frames else "BLOCKED"
    return VideoPreprocessingResult(
        status=status,
        validation=validation,
        metadata=metadata,
        frames=tuple(frames),
        frame_tensors=tuple(tensors),
        clips=tuple(clips),
        failures=tuple(failures),
    )


__all__ = [
    "FRAME_SCHEMA_VERSION",
    "VideoPreprocessingResult",
    "preprocess_video",
]
