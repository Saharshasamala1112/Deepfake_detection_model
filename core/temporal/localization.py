"""Phase 3H.3 temporal localization inference interface.

Runs a localization-capable temporal model over one clip's feature sequence,
preserves frame indices and timestamps, and decodes suspicious segments with
the deterministic decoder in :mod:`core.temporal.segments`.

This module does not train models, does not invent predictions when a model is
missing, and never produces calibrated probabilities. It is separate from
Phase 3E image-space localization and does not modify the canonical forensic
evidence schema.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
from torch import Tensor, nn

from core.interfaces.contracts import EvidenceItem

from .segments import (
    SegmentDecoderConfig,
    SegmentDecodingError,
    SuspiciousTemporalSegment,
    decode_suspicious_segments,
    sigmoid_score,
)

LOCALIZATION_STATUSES = ("SUCCESS", "NOT_SUPPORTED", "INVALID_INPUT", "ERROR")

LOCALIZATION_CLAIM_BOUNDARY = (
    "Frame-level temporal localization output from a software architecture "
    "using uncalibrated scores. It is not a validated forensic explanation, "
    "not a calibrated probability and was not measured against real "
    "annotations."
)

TEMPORAL_EVIDENCE_SCHEMA = "indicdeepguard_temporal_localization_v1"


class TemporalLocalizationInferenceError(RuntimeError):
    """Raised when temporal localization inference cannot produce a valid output."""


@dataclass(frozen=True)
class TemporalLocalizationResult:
    """Structured clip-level localization output with preserved provenance."""

    status: str
    clip_id: Optional[str]
    video_id: Optional[str]
    frame_indices: tuple[int, ...]
    timestamps_seconds: tuple[Optional[float], ...]
    sequence_mask: tuple[bool, ...]
    frame_logits: tuple[Optional[float], ...]
    frame_scores: tuple[Optional[float], ...]
    clip_logit: Optional[float]
    clip_fake_probability: Optional[float]
    segments: tuple[SuspiciousTemporalSegment, ...]
    model_id: Optional[str]
    model_version: Optional[str]
    model_config: dict[str, Any]
    decoder_config: dict[str, Any]
    temporal_feature_dim: Optional[int]
    error: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in LOCALIZATION_STATUSES:
            raise ValueError(f"unknown localization status: {self.status}")
        if len(self.frame_indices) != len(self.timestamps_seconds):
            raise ValueError(
                "frame_indices and timestamps_seconds must have equal lengths"
            )
        if not (
            len(self.sequence_mask)
            == len(self.frame_logits)
            == len(self.frame_scores)
        ):
            raise ValueError(
                "sequence_mask, frame_logits and frame_scores must have equal lengths"
            )
        if self.status == "SUCCESS" and len(self.sequence_mask) != len(
            self.frame_indices
        ):
            raise ValueError(
                "SUCCESS requires one mask/logit/score entry per frame index"
            )
        if self.status != "SUCCESS":
            if (
                self.frame_logits
                or self.frame_scores
                or self.segments
                or self.clip_logit is not None
                or self.clip_fake_probability is not None
            ):
                raise ValueError(
                    "non-SUCCESS localization results must not carry frame "
                    "logits, scores, segments or clip predictions"
                )
        for segment in self.segments:
            if not isinstance(segment, SuspiciousTemporalSegment):
                raise ValueError(
                    "segments entries must be SuspiciousTemporalSegment instances"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": TEMPORAL_EVIDENCE_SCHEMA,
            "status": self.status,
            "clip_id": self.clip_id,
            "video_id": self.video_id,
            "frame_indices": list(self.frame_indices),
            "timestamps_seconds": list(self.timestamps_seconds),
            "sequence_mask": list(self.sequence_mask),
            "frame_logits": list(self.frame_logits),
            "frame_scores": list(self.frame_scores),
            "frame_score_boundary": (
                "Sigmoid values are uncalibrated scores, not probabilities or confidence."
            ),
            "clip_logit": self.clip_logit,
            "clip_fake_probability": self.clip_fake_probability,
            "segments": [segment.to_dict() for segment in self.segments],
            "model_id": self.model_id,
            "model_version": self.model_version,
            "model_config": dict(self.model_config),
            "decoder_config": dict(self.decoder_config),
            "temporal_feature_dim": self.temporal_feature_dim,
            "error": self.error,
            "claim_boundary": LOCALIZATION_CLAIM_BOUNDARY,
        }


def _model_metadata(
    model: nn.Module,
) -> tuple[Optional[str], Optional[str], dict[str, Any]]:
    describe = getattr(model, "describe", None)
    if callable(describe):
        payload = describe()
        if isinstance(payload, dict):
            return payload.get("model_id"), payload.get("version"), dict(payload)
    config = getattr(model, "config", None)
    return (
        getattr(config, "model_id", None),
        getattr(config, "version", None),
        config.to_dict() if hasattr(config, "to_dict") else {},
    )


def _feature_dim(features: Any) -> Optional[int]:
    if isinstance(features, Tensor) and features.ndim in (2, 3):
        return int(features.shape[-1])
    return None


def _clip_metadata(
    clip: Any,
    frame_indices: Optional[Sequence[int]],
    timestamps_seconds: Optional[Sequence[Optional[float]]],
) -> tuple[Optional[str], Optional[str], Optional[tuple[int, ...]], Optional[tuple[Optional[float], ...]]]:
    clip_id = getattr(clip, "clip_id", None)
    video_id = getattr(clip, "source_video_id", None) or getattr(clip, "video_id", None)
    indices = (
        tuple(int(index) for index in frame_indices)
        if frame_indices is not None
        else (
            tuple(int(index) for index in getattr(clip, "frame_indices"))
            if clip is not None and getattr(clip, "frame_indices", None) is not None
            else None
        )
    )
    timestamps: Optional[tuple[Optional[float], ...]]
    if timestamps_seconds is not None:
        timestamps = tuple(timestamps_seconds)
    elif clip is not None and getattr(clip, "timestamps_seconds", None) is not None:
        timestamps = tuple(getattr(clip, "timestamps_seconds"))
    else:
        timestamps = None
    return clip_id, video_id, indices, timestamps


def _failure(
    *,
    status: str,
    clip_id: Optional[str],
    video_id: Optional[str],
    indices: tuple[int, ...],
    timestamps: tuple[Optional[float], ...],
    error: str,
    model_id: Optional[str] = None,
    model_version: Optional[str] = None,
    model_config: Optional[dict[str, Any]] = None,
    decoder_config: Optional[dict[str, Any]] = None,
    temporal_feature_dim: Optional[int] = None,
) -> TemporalLocalizationResult:
    return TemporalLocalizationResult(
        status=status,
        clip_id=clip_id,
        video_id=video_id,
        frame_indices=indices,
        timestamps_seconds=timestamps,
        sequence_mask=(),
        frame_logits=(),
        frame_scores=(),
        clip_logit=None,
        clip_fake_probability=None,
        segments=(),
        model_id=model_id,
        model_version=model_version,
        model_config=dict(model_config or {}),
        decoder_config=dict(decoder_config or {}),
        temporal_feature_dim=temporal_feature_dim,
        error=error,
    )


def run_temporal_localization_inference(
    model: Optional[nn.Module],
    features: Tensor,
    *,
    clip: Any = None,
    frame_indices: Optional[Sequence[int]] = None,
    timestamps_seconds: Optional[Sequence[Optional[float]]] = None,
    mask: Optional[Tensor] = None,
    lengths: Optional[Tensor] = None,
    decoder_config: Optional[SegmentDecoderConfig] = None,
    device: Optional[torch.device | str] = None,
) -> TemporalLocalizationResult:
    """Run one clip through a localization-capable temporal model.

    ``features`` must be ``(T, D)`` or ``(B, T, D)`` with ``B == 1``. Frame
    indices and timestamps come from ``clip`` (a Phase 3H.1 ``VideoClip``) or
    explicit arguments, which take precedence, and must match ``T``.
    """

    active_decoder = decoder_config or SegmentDecoderConfig()
    clip_id, video_id, raw_indices, raw_timestamps = _clip_metadata(
        clip, frame_indices, timestamps_seconds
    )
    indices = raw_indices or ()
    timestamps = raw_timestamps or ()
    dim = _feature_dim(features)

    if model is None:
        return _failure(
            status="NOT_SUPPORTED",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            error="No temporal localization model is available; prediction was not invented.",
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=dim,
        )

    model_id, model_version, model_config = _model_metadata(model)

    if not isinstance(features, Tensor):
        return _failure(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            error="features must be a torch.Tensor",
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=dim,
        )

    x = features.unsqueeze(0) if features.ndim == 2 else features
    if x.ndim != 3:
        return _failure(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            error=(
                f"features must have shape (T,D) or (B,T,D), got {tuple(features.shape)}"
            ),
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=dim,
        )
    if x.shape[0] != 1:
        return _failure(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            error=(
                "run_temporal_localization_inference accepts a single clip (B==1)"
            ),
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=dim,
        )

    localize = getattr(model, "localize", None)
    if not callable(localize):
        return _failure(
            status="NOT_SUPPORTED",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            error=(
                "The supplied model does not expose a temporal localization head."
            ),
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=dim,
        )

    length = int(x.shape[1])
    if len(indices) != length:
        return _failure(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=(),
            timestamps=(),
            error=(
                f"frame_indices length {len(indices)} does not match sequence length {length}"
            ),
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=dim,
        )
    if len(timestamps) != length:
        return _failure(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=(),
            timestamps=(),
            error=(
                f"timestamps_seconds length {len(timestamps)} does not match "
                f"sequence length {length}"
            ),
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=dim,
        )

    try:
        parameters = list(model.parameters())
        active_device = (
            torch.device(device)
            if device is not None
            else (parameters[0].device if parameters else torch.device("cpu"))
        )
        model.eval()
        x = x.to(active_device)
        active_mask = mask.to(active_device) if isinstance(mask, Tensor) else mask
        active_lengths = (
            lengths.to(active_device) if isinstance(lengths, Tensor) else lengths
        )
        with torch.inference_mode():
            output = localize(x, mask=active_mask, lengths=active_lengths)
        frame_logits = output.frame_logits
        frame_scores = output.frame_scores
        valid_mask = output.valid_frame_mask
        if (
            not isinstance(frame_logits, Tensor)
            or frame_logits.ndim != 3
            or frame_logits.shape != (1, length, 1)
        ):
            raise TemporalLocalizationInferenceError(
                "localization head must return frame logits shaped "
                f"(1,{length},1), got {getattr(frame_logits, 'shape', None)}"
            )
        if not isinstance(frame_scores, Tensor) or frame_scores.shape != frame_logits.shape:
            raise TemporalLocalizationInferenceError(
                "localization head must return frame scores matching frame logits"
            )
        if not isinstance(valid_mask, Tensor) or valid_mask.shape != (1, length):
            raise TemporalLocalizationInferenceError(
                "localization head must return a valid-frame mask shaped (1,T)"
            )
        sequence_mask = tuple(
            bool(value) for value in valid_mask[0].detach().cpu().tolist()
        )
        logits_row = frame_logits[0, :, 0].detach().cpu().tolist()
        scores_row = frame_scores[0, :, 0].detach().cpu().tolist()
        preserved_logits = tuple(
            float(logits_row[position]) if sequence_mask[position] else None
            for position in range(length)
        )
        preserved_scores = tuple(
            float(scores_row[position]) if sequence_mask[position] else None
            for position in range(length)
        )
        segments = decode_suspicious_segments(
            [float(value) for value in logits_row],
            frame_indices=indices,
            timestamps_seconds=timestamps,
            mask=sequence_mask,
            config=active_decoder,
        )
        clip_logit = (
            float(output.clip_logits[0, 0].detach().cpu().item())
            if isinstance(output.clip_logits, Tensor)
            and output.clip_logits.ndim == 2
            and output.clip_logits.shape == (1, 1)
            else None
        )
        return TemporalLocalizationResult(
            status="SUCCESS",
            clip_id=clip_id,
            video_id=video_id,
            frame_indices=indices,
            timestamps_seconds=timestamps,
            sequence_mask=sequence_mask,
            frame_logits=preserved_logits,
            frame_scores=preserved_scores,
            clip_logit=clip_logit,
            clip_fake_probability=(
                sigmoid_score(clip_logit) if clip_logit is not None else None
            ),
            segments=segments,
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=int(x.shape[-1]),
            error=None,
        )
    except (
        SegmentDecodingError,
        TemporalLocalizationInferenceError,
        ValueError,
        TypeError,
    ) as exc:
        return _failure(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            error=str(exc),
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=dim,
        )
    except Exception as exc:  # pragma: no cover - defensive
        return _failure(
            status="ERROR",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            error=f"{type(exc).__name__}: {exc}",
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            decoder_config=active_decoder.to_dict(),
            temporal_feature_dim=dim,
        )


def temporal_localization_evidence(
    result: TemporalLocalizationResult,
) -> tuple[EvidenceItem, ...]:
    """Map segments into existing ``EvidenceItem`` objects without schema change.

    Multi-frame segments with known timestamps also populate the existing
    ``interval`` field (which requires ``start < end``). Single-frame segments
    carry only a frame index and timestamp. No ``score`` is emitted, because the
    existing field is unit-bounded and would be misread as calibrated
    confidence.
    """

    if not isinstance(result, TemporalLocalizationResult):
        raise ValueError("result must be a TemporalLocalizationResult")
    provenance = f"temporal_localization:{result.model_id or 'unavailable'}"
    items: list[EvidenceItem] = []
    for segment in result.segments:
        interval = None
        if (
            segment.start_timestamp_seconds is not None
            and segment.end_timestamp_seconds is not None
            and segment.end_timestamp_seconds > segment.start_timestamp_seconds
        ):
            interval = (
                segment.start_timestamp_seconds,
                segment.end_timestamp_seconds,
            )
        items.append(
            EvidenceItem(
                kind="frame_timestamp",
                modality="video",
                description=(
                    f"Suspicious temporal segment {segment.segment_id}: frames "
                    f"{segment.start_frame_index}-{segment.end_frame_index} inclusive "
                    f"({segment.valid_frame_count} sampled frames, uncalibrated)."
                ),
                frame_index=segment.start_frame_index,
                timestamp_seconds=segment.start_timestamp_seconds,
                interval=interval,
                provenance=provenance,
            )
        )
    if items:
        items.append(
            EvidenceItem(
                kind="limitation",
                modality="video",
                description=(
                    "Temporal localization scores are uncalibrated and were not "
                    "validated against authorized annotations; segments are not "
                    "forensic conclusions."
                ),
                provenance=provenance,
            )
        )
    return tuple(items)


__all__ = [
    "LOCALIZATION_CLAIM_BOUNDARY",
    "LOCALIZATION_STATUSES",
    "TEMPORAL_EVIDENCE_SCHEMA",
    "TemporalLocalizationInferenceError",
    "TemporalLocalizationResult",
    "run_temporal_localization_inference",
    "temporal_localization_evidence",
]
