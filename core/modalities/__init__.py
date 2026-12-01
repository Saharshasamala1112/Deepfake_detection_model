"""Modality adapters built on typed Phase 3A contracts.

Only the existing image adapter produces a model-based result. Video and audio
adapters expose plans and explicit NOT_SUPPORTED results until real models are
implemented and validated.
"""

from __future__ import annotations

from .audio import (
    AUDIO_ATTACK_CATEGORIES,
    AUDIO_FEATURE_METHODS,
    AudioFeatureConfig,
    audio_detection_result,
    audio_feature_plan,
)
from .image import (
    image_result_from_model,
    load_rgb_image,
)
from .video import (
    VideoAnalysisConfig,
    plan_video_analysis,
    summarize_video_frame_scores,
    temporal_video_result,
)

__all__ = [
    "AUDIO_ATTACK_CATEGORIES",
    "AUDIO_FEATURE_METHODS",
    "AudioFeatureConfig",
    "VideoAnalysisConfig",
    "audio_detection_result",
    "audio_feature_plan",
    "image_result_from_model",
    "load_rgb_image",
    "plan_video_analysis",
    "summarize_video_frame_scores",
    "temporal_video_result",
]
