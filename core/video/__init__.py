"""Phase 3H.1 video ingestion, deterministic sampling, preprocessing and clips."""

from core.temporal.sampling import (
    FRAME_SAMPLING_STRATEGIES,
    FrameSamplingConfig,
    plan_frame_indices,
    timestamp_seconds,
)
from core.video.clips import VideoClip, build_clips
from core.video.frames import ExtractedFrame
from core.video.metadata import (
    METADATA_STATUSES,
    UNAVAILABLE,
    UNKNOWN,
    UNSUPPORTED_CODEC,
    VIDEO_VALIDATION_STATUSES,
    VideoLimits,
    VideoMetadata,
    VideoValidationResult,
    extract_video_metadata,
    validate_video,
)
from core.video.preprocessing import (
    FramePreprocessingConfig,
    preprocess_frame,
    preprocess_frames,
    resize_frame,
)
from core.video.result import VideoPreprocessingResult, preprocess_video

__all__ = [
    "FRAME_SAMPLING_STRATEGIES",
    "METADATA_STATUSES",
    "UNKNOWN",
    "UNAVAILABLE",
    "UNSUPPORTED_CODEC",
    "VIDEO_VALIDATION_STATUSES",
    "VideoClip",
    "VideoLimits",
    "VideoMetadata",
    "VideoPreprocessingResult",
    "VideoValidationResult",
    "build_clips",
    "extract_video_metadata",
    "FramePreprocessingConfig",
    "ExtractedFrame",
    "preprocess_frame",
    "preprocess_frames",
    "preprocess_video",
    "plan_frame_indices",
    "resize_frame",
    "timestamp_seconds",
    "validate_video",
]
