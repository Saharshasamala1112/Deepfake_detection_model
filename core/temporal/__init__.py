"""Temporal utilities: sampling, score aggregation, Phase 3H.2 clip inference
and Phase 3H.3 temporal localization.

Sampling/aggregation helpers are deterministic utilities. The clip inference
interface runs caller-supplied temporal models; it does not train models and
does not invent predictions when a model is unavailable. Localization decodes
suspicious segments from uncalibrated frame scores over original video frame
indices and timestamps.
"""

from __future__ import annotations

from .aggregation import (
    FrameObservation,
    FrameScoreSummary,
    summarize_frame_scores,
)
from .inference import (
    TemporalClipInferenceResult,
    TemporalInferenceError,
    run_temporal_batch_inference,
    run_temporal_clip_inference,
)
from .localization import (
    LOCALIZATION_CLAIM_BOUNDARY,
    LOCALIZATION_STATUSES,
    TEMPORAL_EVIDENCE_SCHEMA,
    TemporalLocalizationInferenceError,
    TemporalLocalizationResult,
    run_temporal_localization_inference,
    temporal_localization_evidence,
)
from .sampling import (
    FrameSamplingConfig,
    plan_frame_indices,
    timestamp_seconds,
)
from .segments import (
    SEGMENT_CLAIM_BOUNDARY,
    SEGMENT_STATUSES,
    SegmentDecoderConfig,
    SegmentDecodingError,
    SuspiciousTemporalSegment,
    decode_suspicious_segments,
    sigmoid_score,
)

__all__ = [
    "FrameObservation",
    "FrameSamplingConfig",
    "FrameScoreSummary",
    "LOCALIZATION_CLAIM_BOUNDARY",
    "LOCALIZATION_STATUSES",
    "SEGMENT_CLAIM_BOUNDARY",
    "SEGMENT_STATUSES",
    "TEMPORAL_EVIDENCE_SCHEMA",
    "SegmentDecoderConfig",
    "SegmentDecodingError",
    "SuspiciousTemporalSegment",
    "TemporalClipInferenceResult",
    "TemporalInferenceError",
    "TemporalLocalizationInferenceError",
    "TemporalLocalizationResult",
    "decode_suspicious_segments",
    "plan_frame_indices",
    "run_temporal_batch_inference",
    "run_temporal_clip_inference",
    "run_temporal_localization_inference",
    "sigmoid_score",
    "summarize_frame_scores",
    "temporal_localization_evidence",
    "timestamp_seconds",
]
