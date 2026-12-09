"""Phase 3H.4 end-to-end video forensic analysis integration.

This module composes existing components; it does not introduce a new model
architecture, evidence schema or API contract:

* Phase 3H.1 ingestion (``core.video.preprocess_video``) for validation,
  metadata, deterministic sampling, frame preprocessing and clips.
* Phase 3H.2 spatial feature extraction and temporal encoders.
* Phase 3H.3 localization head, frame inference, segment decoding and the
  additive evidence adapter.

Model outputs are software integration artifacts. Untrained models are marked
``EXPERIMENTAL_UNTRAINED`` and are never presented as trained or validated
deepfake detectors.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

import torch
from torch import nn

from core.checkpoint import CheckpointError
from core.interfaces.contracts import EvidenceItem
from core.model import DeepfakeModel
from core.models import (
    FeatureExtractionError,
    TemporalGRUConfig,
    TemporalTransformerConfig,
    build_spatial_feature_extractor,
    build_temporal_localizer,
    load_backbone_checkpoint,
    load_pretrained_weights_safely,
)
from core.temporal import (
    FrameSamplingConfig,
    SegmentDecoderConfig,
    SuspiciousTemporalSegment,
    TemporalLocalizationResult,
    run_temporal_localization_inference,
    temporal_localization_evidence,
)
from core.video import (
    FramePreprocessingConfig,
    VideoLimits,
    VideoMetadata,
    VideoValidationResult,
    preprocess_video,
)
from core.video.clips import VideoClip

VIDEO_ANALYSIS_SCHEMA = "indicdeepguard_video_forensic_analysis_v1"

VIDEO_ANALYSIS_STATUSES = ("SUCCESS", "PARTIAL", "BLOCKED")

MODEL_READINESS_STATES = (
    "EXPERIMENTAL_UNTRAINED",
    "LOCAL_CHECKPOINT_LOADED",
    "TRAINED_UNVALIDATED",
    "VALIDATED",
)

CHECKPOINT_ROLES = ("spatial_backbone", "temporal_encoder", "localization_head")

TEMPORAL_ENCODER_IDS = ("temporal_transformer_v1", "temporal_gru_v1")

VIDEO_ANALYSIS_CLAIM_BOUNDARY = (
    "Software integration output from untrained or locally initialized "
    "models using uncalibrated scores. It is not a validated deepfake "
    "detector, not a calibrated probability and not a forensic conclusion. "
    "A successful analysis with no suspicious segments does not establish "
    "that a video is authentic."
)


class VideoAnalysisError(ValueError):
    """Raised for invalid Phase 3H.4 orchestration configuration."""


@dataclass(frozen=True)
class ModelReadinessRecord:
    """Explicit readiness for one model role; states are never collapsed."""

    role: str
    model_id: str
    architecture: str
    architecture_available: bool
    instantiated: bool
    checkpoint_path: Optional[str]
    checkpoint_loaded: bool
    readiness: str
    trained_claim: bool = False
    validated_claim: bool = False

    def __post_init__(self) -> None:
        if self.role not in CHECKPOINT_ROLES:
            raise ValueError(f"unknown model role: {self.role}")
        if self.readiness not in MODEL_READINESS_STATES:
            raise ValueError(f"unknown readiness state: {self.readiness}")
        if not self.architecture_available or not self.instantiated:
            raise ValueError("a recorded model must be available and instantiated")
        if self.checkpoint_loaded and self.checkpoint_path is None:
            raise ValueError("checkpoint_loaded requires an explicit checkpoint_path")
        if self.trained_claim or self.validated_claim:
            raise ValueError(
                "this phase never claims a model is trained or validated"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "model_id": self.model_id,
            "architecture": self.architecture,
            "architecture_available": self.architecture_available,
            "instantiated": self.instantiated,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_loaded": self.checkpoint_loaded,
            "readiness": self.readiness,
            "trained_claim": self.trained_claim,
            "validated_claim": self.validated_claim,
        }


@dataclass(frozen=True)
class ClipAnalysisRecord:
    """One clip's Phase 3H.1 identity paired with its 3H.3 inference result."""

    clip: VideoClip
    localization: TemporalLocalizationResult

    def __post_init__(self) -> None:
        if not isinstance(self.clip, VideoClip):
            raise ValueError("clip must be a VideoClip")
        if not isinstance(self.localization, TemporalLocalizationResult):
            raise ValueError("localization must be a TemporalLocalizationResult")
        if self.localization.status != "SUCCESS":
            raise ValueError("only successful localization results are recorded")

    def to_dict(self) -> dict[str, Any]:
        return {
            "clip": self.clip.to_dict(),
            "localization": self.localization.to_dict(),
        }


def _validate_error(entry: Any) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        raise ValueError("errors entries must be mappings")
    cleaned = {
        "stage": entry.get("stage"),
        "error_type": entry.get("error_type"),
        "error": entry.get("error"),
        "clip_id": entry.get("clip_id"),
    }
    for name in ("stage", "error_type", "error"):
        value = cleaned[name]
        if not isinstance(value, str) or not value.strip():
            raise ValueError(f"errors entries require a non-empty {name}")
    if cleaned["clip_id"] is not None and not isinstance(cleaned["clip_id"], str):
        raise ValueError("errors clip_id must be a string or None")
    return cleaned


@dataclass(frozen=True)
class VideoForensicAnalysisResult:
    """Structured internal video forensic report. No canonical schema change."""

    status: str
    validation: VideoValidationResult
    metadata: Optional[VideoMetadata]
    sampling: dict[str, Any]
    preprocessing: dict[str, Any]
    clips: tuple[ClipAnalysisRecord, ...]
    segments: tuple[SuspiciousTemporalSegment, ...]
    evidence: tuple[EvidenceItem, ...]
    models: tuple[ModelReadinessRecord, ...]
    decoder_config: dict[str, Any]
    warnings: tuple[str, ...]
    errors: tuple[dict[str, Any], ...]
    claim_boundary: str = VIDEO_ANALYSIS_CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if self.status not in VIDEO_ANALYSIS_STATUSES:
            raise ValueError(f"unknown video analysis status: {self.status}")
        if not isinstance(self.validation, VideoValidationResult):
            raise ValueError("validation must be a VideoValidationResult")
        if self.metadata is not None and not isinstance(self.metadata, VideoMetadata):
            raise ValueError("metadata must be VideoMetadata or None")
        for record in self.clips:
            if not isinstance(record, ClipAnalysisRecord):
                raise ValueError("clips entries must be ClipAnalysisRecord instances")
        for segment in self.segments:
            if not isinstance(segment, SuspiciousTemporalSegment):
                raise ValueError(
                    "segments entries must be SuspiciousTemporalSegment instances"
                )
        for item in self.evidence:
            if not isinstance(item, EvidenceItem):
                raise ValueError("evidence entries must be EvidenceItem instances")
        for record in self.models:
            if not isinstance(record, ModelReadinessRecord):
                raise ValueError(
                    "models entries must be ModelReadinessRecord instances"
                )
        for warning in self.warnings:
            if not isinstance(warning, str) or not warning.strip():
                raise ValueError("warnings entries must be non-empty strings")
        if self.status == "SUCCESS" and self.errors:
            raise ValueError("SUCCESS must not carry errors; use PARTIAL or BLOCKED")
        if self.status == "BLOCKED" and self.clips:
            raise ValueError("BLOCKED must not carry analyzed clips")
        object.__setattr__(
            self, "errors", tuple(_validate_error(entry) for entry in self.errors)
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": VIDEO_ANALYSIS_SCHEMA,
            "status": self.status,
            "validation": self.validation.to_dict(),
            "metadata": self.metadata.to_dict() if self.metadata is not None else None,
            "sampling": dict(self.sampling),
            "preprocessing": dict(self.preprocessing),
            "clip_count": len(self.clips),
            "clips": [record.to_dict() for record in self.clips],
            "segment_count": len(self.segments),
            "segments": [segment.to_dict() for segment in self.segments],
            "evidence": [item.to_dict() for item in self.evidence],
            "models": [record.to_dict() for record in self.models],
            "decoder_config": dict(self.decoder_config),
            "warnings": list(self.warnings),
            "errors": [dict(entry) for entry in self.errors],
            "claim_boundary": self.claim_boundary,
        }


def _sampling_payload(
    sampling: FrameSamplingConfig, ingestion: Any
) -> dict[str, Any]:
    metadata = ingestion.metadata
    return {
        "sampling_config": sampling.to_dict(),
        "video_id": metadata.video_id if metadata is not None else None,
        "sampled_frame_indices": [
            frame.frame_index for frame in ingestion.frames
        ],
        "sampled_timestamps_seconds": [
            frame.timestamp_seconds for frame in ingestion.frames
        ],
        "frame_count": len(ingestion.frames),
        "clip_count": len(ingestion.clips),
        "frame_failures": [dict(failure) for failure in ingestion.failures],
    }


def _preprocessing_payload(config: FramePreprocessingConfig) -> dict[str, Any]:
    payload = config.to_dict()
    payload["config_hash"] = config.config_hash
    return payload


def _checkpoint_paths(
    checkpoints: Optional[Mapping[str, str | Path]],
) -> dict[str, str]:
    if checkpoints is None:
        return {}
    if not isinstance(checkpoints, Mapping):
        raise VideoAnalysisError("checkpoints must be a mapping or None")
    resolved: dict[str, str] = {}
    for role, value in checkpoints.items():
        if role not in CHECKPOINT_ROLES:
            raise VideoAnalysisError(
                f"unknown checkpoint role {role!r}; expected one of "
                + ", ".join(CHECKPOINT_ROLES)
            )
        if not isinstance(value, (str, Path)) or not str(value).strip():
            raise VideoAnalysisError(
                f"checkpoint path for {role} must be a non-empty string or Path"
            )
        resolved[role] = str(Path(value).expanduser())
    return resolved


def _readiness_record(
    *,
    role: str,
    model_id: str,
    architecture: str,
    checkpoint_path: Optional[str],
    checkpoint_loaded: bool,
) -> ModelReadinessRecord:
    return ModelReadinessRecord(
        role=role,
        model_id=model_id,
        architecture=architecture,
        architecture_available=True,
        instantiated=True,
        checkpoint_path=checkpoint_path,
        checkpoint_loaded=checkpoint_loaded,
        readiness=(
            "LOCAL_CHECKPOINT_LOADED"
            if checkpoint_loaded
            else "EXPERIMENTAL_UNTRAINED"
        ),
    )


def _model_identity(model: nn.Module) -> tuple[str, str]:
    config = getattr(model, "config", None)
    model_id = getattr(config, "model_id", None) or type(model).__name__
    architecture = getattr(model, "architecture", None) or type(model).__name__
    return str(model_id), str(architecture)


def _dedupe_evidence(
    items: list[EvidenceItem],
) -> tuple[EvidenceItem, ...]:
    seen: set[tuple[Any, ...]] = set()
    unique: list[EvidenceItem] = []
    for item in items:
        key = (
            item.kind,
            item.modality,
            item.description,
            item.score,
            item.frame_index,
            item.timestamp_seconds,
            item.interval,
            item.provenance,
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(item)
    return tuple(unique)


def analyze_video(
    path: str | Path,
    *,
    spatial_backbone: Optional[nn.Module] = None,
    temporal_encoder_id: str = "temporal_transformer_v1",
    localization_model: Optional[nn.Module] = None,
    checkpoints: Optional[Mapping[str, str | Path]] = None,
    sampling: FrameSamplingConfig = FrameSamplingConfig(),
    frame_preprocessing: FramePreprocessingConfig = FramePreprocessingConfig(),
    clip_length: int = 8,
    stride: int = 8,
    max_clips: Optional[int] = None,
    decoder_config: Optional[SegmentDecoderConfig] = None,
    limits: Optional[VideoLimits] = None,
    device: Optional[torch.device | str] = None,
) -> VideoForensicAnalysisResult:
    """Run the integrated video analysis workflow on one local video.

    No model is substituted for another, no checkpoint is downloaded and no
    checkpoint is written. A missing or incompatible explicit checkpoint
    blocks the analysis instead of silently using random weights.
    """

    if temporal_encoder_id not in TEMPORAL_ENCODER_IDS:
        raise VideoAnalysisError(
            f"temporal_encoder_id must be one of {', '.join(TEMPORAL_ENCODER_IDS)}"
        )
    if not isinstance(sampling, FrameSamplingConfig):
        raise VideoAnalysisError("sampling must be a FrameSamplingConfig")
    if not isinstance(frame_preprocessing, FramePreprocessingConfig):
        raise VideoAnalysisError("frame_preprocessing must be a FramePreprocessingConfig")
    if decoder_config is not None and not isinstance(
        decoder_config, SegmentDecoderConfig
    ):
        raise VideoAnalysisError("decoder_config must be a SegmentDecoderConfig or None")
    if max_clips is not None and (
        isinstance(max_clips, bool) or not isinstance(max_clips, int) or max_clips < 1
    ):
        raise VideoAnalysisError("max_clips must be a positive integer or None")
    if spatial_backbone is not None and not isinstance(spatial_backbone, nn.Module):
        raise VideoAnalysisError("spatial_backbone must be a torch.nn.Module or None")
    if localization_model is not None and not isinstance(localization_model, nn.Module):
        raise VideoAnalysisError("localization_model must be a torch.nn.Module or None")

    checkpoint_paths = _checkpoint_paths(checkpoints)
    active_decoder = decoder_config or SegmentDecoderConfig()
    active_limits = limits or VideoLimits.from_settings()
    active_device = torch.device(device) if device is not None else torch.device("cpu")

    ingestion = preprocess_video(
        path,
        sampling=sampling,
        frame_preprocessing=frame_preprocessing,
        clip_length=clip_length,
        stride=stride,
        limits=active_limits,
    )
    sampling_payload = _sampling_payload(sampling, ingestion)
    preprocessing_payload = _preprocessing_payload(frame_preprocessing)

    def blocked(errors: tuple[dict[str, Any], ...], models: tuple[ModelReadinessRecord, ...] = ()) -> VideoForensicAnalysisResult:
        return VideoForensicAnalysisResult(
            status="BLOCKED",
            validation=ingestion.validation,
            metadata=ingestion.metadata,
            sampling=sampling_payload,
            preprocessing=preprocessing_payload,
            clips=(),
            segments=(),
            evidence=(),
            models=models,
            decoder_config=active_decoder.to_dict(),
            warnings=(),
            errors=errors,
        )

    if ingestion.status != "COMPLETED":
        errors = tuple(
            {
                "stage": "video_ingestion",
                "error_type": (
                    failure.get("stage")
                    or (
                        "frame_decode"
                        if "frame_index" in failure
                        else "video_ingestion"
                    )
                ),
                "error": (
                    f"frame {failure['frame_index']}: {failure.get('reason', '')}"
                    if "frame_index" in failure
                    else str(failure.get("reason", "video ingestion failed"))
                ),
                "clip_id": None,
            }
            for failure in ingestion.failures
        ) or (
            {
                "stage": "video_ingestion",
                "error_type": (
                    "empty_sampling"
                    if ingestion.validation.is_valid()
                    else ingestion.validation.status.lower()
                ),
                "error": "; ".join(ingestion.validation.errors)
                or "sampling produced no frames",
                "clip_id": None,
            },
        )
        return blocked(errors)
    if not ingestion.frames or not ingestion.clips:
        return blocked(
            (
                {
                    "stage": "video_ingestion",
                    "error_type": "empty_sampling",
                    "error": "no sampled frames or clips were produced",
                    "clip_id": None,
                },
            )
        )

    models: list[ModelReadinessRecord] = []
    try:
        backbone = (
            spatial_backbone
            if spatial_backbone is not None
            else DeepfakeModel(pretrained=False)
        )
        spatial_checkpoint = checkpoint_paths.get("spatial_backbone")
        extractor = build_spatial_feature_extractor(
            backbone,
            backbone_id=type(backbone).__name__,
            trainable=False,
            checkpoint_path=spatial_checkpoint,
        )
        models.append(
            _readiness_record(
                role="spatial_backbone",
                model_id=extractor.config.backbone_id,
                architecture=type(backbone).__name__,
                checkpoint_path=spatial_checkpoint,
                checkpoint_loaded=spatial_checkpoint is not None,
            )
        )

        if localization_model is None:
            if temporal_encoder_id == "temporal_transformer_v1":
                encoder_config: Any = TemporalTransformerConfig(
                    feature_dim=extractor.feature_dim
                )
            else:
                encoder_config = TemporalGRUConfig(feature_dim=extractor.feature_dim)
            model = build_temporal_localizer(
                temporal_encoder_id, encoder_config=encoder_config
            )
        else:
            model = localization_model
            if not callable(getattr(model, "localize", None)):
                raise VideoAnalysisError(
                    "localization_model must expose a localize() method"
                )

        encoder = getattr(model, "encoder", None)
        head = getattr(model, "head", None)
        temporal_checkpoint = checkpoint_paths.get("temporal_encoder")
        if temporal_checkpoint is not None:
            if not isinstance(encoder, nn.Module):
                raise VideoAnalysisError(
                    "temporal_encoder checkpoint requires a localization model "
                    "with an encoder module"
                )
            load_pretrained_weights_safely(encoder, temporal_checkpoint)
        if isinstance(encoder, nn.Module):
            encoder_id, encoder_arch = _model_identity(encoder)
            models.append(
                _readiness_record(
                    role="temporal_encoder",
                    model_id=encoder_id,
                    architecture=encoder_arch,
                    checkpoint_path=temporal_checkpoint,
                    checkpoint_loaded=temporal_checkpoint is not None,
                )
            )
        head_checkpoint = checkpoint_paths.get("localization_head")
        if head_checkpoint is not None:
            if not isinstance(head, nn.Module):
                raise VideoAnalysisError(
                    "localization_head checkpoint requires a localization model "
                    "with a head module"
                )
            load_pretrained_weights_safely(head, head_checkpoint)
        if isinstance(head, nn.Module):
            head_id, head_arch = _model_identity(head)
            models.append(
                _readiness_record(
                    role="localization_head",
                    model_id=head_id,
                    architecture=head_arch,
                    checkpoint_path=head_checkpoint,
                    checkpoint_loaded=head_checkpoint is not None,
                )
            )
        extractor.to(active_device).eval()
        model.to(active_device).eval()
    except (FileNotFoundError, CheckpointError, VideoAnalysisError, ValueError) as exc:
        return blocked(
            (
                {
                    "stage": "model_initialization",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "clip_id": None,
                },
            ),
            models=tuple(models),
        )

    tensor_by_index = {
        frame.frame_index: tensor
        for frame, tensor in zip(ingestion.frames, ingestion.frame_tensors)
    }
    selected_clips = (
        ingestion.clips[:max_clips] if max_clips is not None else ingestion.clips
    )
    records: list[ClipAnalysisRecord] = []
    errors: list[dict[str, Any]] = [
        {
            "stage": "frame_decoding",
            "error_type": "decode_failure",
            "error": f"frame {failure.get('frame_index')}: {failure.get('reason', '')}",
            "clip_id": None,
        }
        for failure in ingestion.failures
        if "frame_index" in failure
    ]
    for clip in selected_clips:
        missing = [index for index in clip.frame_indices if index not in tensor_by_index]
        if missing:
            errors.append(
                {
                    "stage": "clip_assembly",
                    "error_type": "missing_frame_tensor",
                    "error": f"missing preprocessed tensors for frames {missing}",
                    "clip_id": clip.clip_id,
                }
            )
            continue
        frames = torch.cat(
            [tensor_by_index[index] for index in clip.frame_indices], dim=0
        ).unsqueeze(0)
        try:
            with torch.inference_mode():
                features = extractor(frames.to(active_device))
        except (FeatureExtractionError, ValueError, RuntimeError) as exc:
            errors.append(
                {
                    "stage": "spatial_feature_extraction",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "clip_id": clip.clip_id,
                }
            )
            continue
        localization = run_temporal_localization_inference(
            model,
            features,
            clip=clip,
            decoder_config=active_decoder,
            device=active_device,
        )
        if localization.status != "SUCCESS":
            errors.append(
                {
                    "stage": "temporal_localization",
                    "error_type": localization.status.lower(),
                    "error": localization.error or "temporal localization failed",
                    "clip_id": clip.clip_id,
                }
            )
            continue
        records.append(ClipAnalysisRecord(clip=clip, localization=localization))

    evidence_items: list[EvidenceItem] = []
    for record in records:
        try:
            evidence_items.extend(
                temporal_localization_evidence(record.localization)
            )
        except (ValueError, TypeError, RuntimeError) as exc:
            errors.append(
                {
                    "stage": "evidence_conversion",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "clip_id": record.clip.clip_id,
                }
            )

    segments = tuple(
        segment for record in records for segment in record.localization.segments
    )
    evidence = _dedupe_evidence(evidence_items)

    warnings: list[str] = []
    if any(record.readiness == "EXPERIMENTAL_UNTRAINED" for record in models):
        warnings.append(
            "One or more models are EXPERIMENTAL_UNTRAINED; outputs are "
            "software integration artifacts, not research predictions."
        )
    warnings.append(
        "Clip and frame scores are uncalibrated sigmoid values; they are not "
        "probabilities or confidence values."
    )
    if not segments:
        warnings.append(
            "No suspicious segments were decoded; this does not establish that "
            "the video is authentic."
        )
    if max_clips is not None and len(ingestion.clips) > max_clips:
        warnings.append(
            f"Only the first {max_clips} of {len(ingestion.clips)} clips were analyzed."
        )
    if ingestion.metadata is not None and ingestion.metadata.status != "EXTRACTED":
        warnings.append(
            "Video metadata is partially unavailable; missing fields remain None."
        )

    if not records:
        status = "BLOCKED"
    elif errors:
        status = "PARTIAL"
    else:
        status = "SUCCESS"

    return VideoForensicAnalysisResult(
        status=status,
        validation=ingestion.validation,
        metadata=ingestion.metadata,
        sampling=sampling_payload,
        preprocessing=preprocessing_payload,
        clips=tuple(records),
        segments=segments,
        evidence=evidence,
        models=tuple(models),
        decoder_config=active_decoder.to_dict(),
        warnings=tuple(warnings),
        errors=tuple(errors),
    )


__all__ = [
    "CHECKPOINT_ROLES",
    "MODEL_READINESS_STATES",
    "TEMPORAL_ENCODER_IDS",
    "VIDEO_ANALYSIS_CLAIM_BOUNDARY",
    "VIDEO_ANALYSIS_SCHEMA",
    "VIDEO_ANALYSIS_STATUSES",
    "ClipAnalysisRecord",
    "ModelReadinessRecord",
    "VideoAnalysisError",
    "VideoForensicAnalysisResult",
    "analyze_video",
]
