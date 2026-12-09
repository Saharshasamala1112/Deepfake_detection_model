"""Clip-level temporal inference interface for Phase 3H.2.

This module accepts validated feature sequences (or Phase 3H.1 clip metadata
plus precomputed features) and runs a temporal model in evaluation mode. It
does not invent predictions for unavailable models and does not perform
training.

Two entry points exist:

* :func:`run_temporal_clip_inference` runs exactly one clip.
* :func:`run_temporal_batch_inference` runs a batch of clips and returns one
  structured result per item, preserving per-clip metadata and masks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Sequence

import torch
from torch import Tensor, nn

from core.models.temporal import TemporalModelError, TemporalModelOutput

CLAIM_BOUNDARY = (
    "Clip-level software inference output. Sigmoid output is not a calibrated "
    "probability and no real-data performance claim is made."
)

ATTENTION_BOUNDARY = (
    "Attention weights are debugging/evidence artifacts only, not manipulation "
    "probabilities or forensic explanations."
)


class TemporalInferenceError(RuntimeError):
    """Raised when temporal inference cannot produce a valid output."""


@dataclass(frozen=True)
class TemporalClipInferenceResult:
    """Deterministic clip-level temporal inference output."""

    status: str
    clip_id: Optional[str]
    video_id: Optional[str]
    frame_indices: tuple[int, ...]
    timestamps_seconds: tuple[Optional[float], ...]
    valid_frame_count: int
    model_id: Optional[str]
    model_version: Optional[str]
    model_config: dict[str, Any]
    logit: Optional[float]
    fake_probability: Optional[float]
    temporal_evidence: Optional[dict[str, Any]]
    sequence_mask: tuple[bool, ...] = ()
    temporal_feature_dim: Optional[int] = None
    error: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "clip_id": self.clip_id,
            "video_id": self.video_id,
            "frame_indices": list(self.frame_indices),
            "timestamps_seconds": list(self.timestamps_seconds),
            "valid_frame_count": self.valid_frame_count,
            "sequence_mask": list(self.sequence_mask),
            "temporal_feature_dim": self.temporal_feature_dim,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "model_config": dict(self.model_config),
            "logit": self.logit,
            "fake_probability": self.fake_probability,
            "temporal_evidence": self.temporal_evidence,
            "error": self.error,
            "claim_boundary": CLAIM_BOUNDARY,
        }


def _model_metadata(model: nn.Module) -> tuple[Optional[str], Optional[str], dict[str, Any]]:
    config = getattr(model, "config", None)
    model_id = getattr(config, "model_id", None) if config is not None else None
    model_version = getattr(config, "version", None) if config is not None else None
    config_dict = config.to_dict() if hasattr(config, "to_dict") else {}
    return model_id, model_version, dict(config_dict)


def _feature_dim(features: Any) -> Optional[int]:
    if isinstance(features, Tensor) and features.ndim in (2, 3):
        return int(features.shape[-1])
    return None


def _as_frame_metadata(
    clip: Any,
    frame_indices: Optional[Sequence[int]],
    timestamps_seconds: Optional[Sequence[Optional[float]]],
) -> tuple[Optional[str], Optional[str], tuple[int, ...], tuple[Optional[float], ...]]:
    clip_id = getattr(clip, "clip_id", None)
    video_id = getattr(clip, "source_video_id", None) or getattr(clip, "video_id", None)
    indices = (
        tuple(int(i) for i in frame_indices)
        if frame_indices is not None
        else tuple(int(i) for i in getattr(clip, "frame_indices", ()))
    )
    timestamps = (
        tuple(timestamps_seconds)
        if timestamps_seconds is not None
        else tuple(getattr(clip, "timestamps_seconds", (None for _ in indices)))
    )
    if len(timestamps) != len(indices):
        raise TemporalInferenceError(
            "timestamps_seconds length must match frame_indices length"
        )
    return clip_id, video_id, indices, timestamps


def _build_result(
    *,
    status: str,
    clip_id: Optional[str],
    video_id: Optional[str],
    indices: tuple[int, ...],
    timestamps: tuple[Optional[float], ...],
    valid_count: int,
    model_id: Optional[str],
    model_version: Optional[str],
    model_config: dict[str, Any],
    logit: Optional[float] = None,
    fake_probability: Optional[float] = None,
    temporal_evidence: Optional[dict[str, Any]] = None,
    sequence_mask: tuple[bool, ...] = (),
    temporal_feature_dim: Optional[int] = None,
    error: Optional[str] = None,
) -> TemporalClipInferenceResult:
    return TemporalClipInferenceResult(
        status=status,
        clip_id=clip_id,
        video_id=video_id,
        frame_indices=indices,
        timestamps_seconds=timestamps,
        valid_frame_count=valid_count,
        model_id=model_id,
        model_version=model_version,
        model_config=model_config,
        logit=logit,
        fake_probability=fake_probability,
        temporal_evidence=temporal_evidence,
        sequence_mask=sequence_mask,
        temporal_feature_dim=temporal_feature_dim,
        error=error,
    )


def _model_device(model: nn.Module) -> torch.device:
    parameter = next(model.parameters(), None)
    return parameter.device if parameter is not None else torch.device("cpu")


def _attention_frame_weights(attention: Tensor, index: int = 0) -> list[float]:
    """Reduce (B, heads, T, T) attention to per-key mass for one item.

    Returned values are attention mass, not probabilities of manipulation.
    """

    item = attention[index]
    if item.ndim != 3:
        raise TemporalInferenceError(
            f"attention must be (heads, T, T) per item, got {tuple(item.shape)}"
        )
    weights = item.mean(dim=0).mean(dim=0)
    return [float(value) for value in weights.detach().cpu().tolist()]


def _evidence_from_output(
    output: TemporalModelOutput,
    *,
    index: int = 0,
    return_attention: bool,
) -> tuple[dict[str, Any], tuple[bool, ...]]:
    mask_row = output.valid_frame_mask[index]
    sequence_mask = tuple(bool(value) for value in mask_row.detach().cpu().tolist())
    evidence: dict[str, Any] = {
        "temporal_embeddings_shape": list(output.temporal_embeddings.shape),
        "pooled_embedding_shape": list(output.pooled_embedding.shape),
        "valid_frame_mask": list(sequence_mask),
        "attention_weights_shape": (
            list(output.attention_weights.shape)
            if output.attention_weights is not None
            else None
        ),
        "attention_claim_boundary": ATTENTION_BOUNDARY,
    }
    if return_attention and output.attention_weights is not None:
        evidence["frame_attention_weights"] = _attention_frame_weights(
            output.attention_weights, index=index
        )
    return evidence, sequence_mask


def run_temporal_clip_inference(
    model: Optional[nn.Module],
    features: Tensor,
    *,
    clip: Any = None,
    frame_indices: Optional[Sequence[int]] = None,
    timestamps_seconds: Optional[Sequence[Optional[float]]] = None,
    mask: Optional[Tensor] = None,
    lengths: Optional[Tensor] = None,
    device: Optional[torch.device | str] = None,
    return_attention: bool = False,
) -> TemporalClipInferenceResult:
    """Run clip-level temporal inference on one validated feature sequence.

    ``features`` must be ``(T, D)`` or ``(B, T, D)`` with ``B == 1``. For a
    batch of clips use :func:`run_temporal_batch_inference`.
    """

    clip_id, video_id, indices, timestamps = _as_frame_metadata(
        clip, frame_indices, timestamps_seconds
    )
    dim = _feature_dim(features)

    if model is None:
        return _build_result(
            status="NOT_SUPPORTED",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            valid_count=0,
            model_id=None,
            model_version=None,
            model_config={},
            temporal_feature_dim=dim,
            error="No temporal model is available; prediction was not invented.",
        )

    if not isinstance(features, Tensor):
        return _build_result(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            valid_count=0,
            model_id=None,
            model_version=None,
            model_config={},
            temporal_feature_dim=dim,
            error="features must be a torch.Tensor",
        )

    x = features.unsqueeze(0) if features.ndim == 2 else features
    if x.ndim != 3:
        return _build_result(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            valid_count=0,
            model_id=None,
            model_version=None,
            model_config={},
            temporal_feature_dim=dim,
            error=f"features must have shape (T,D) or (B,T,D), got {tuple(features.shape)}",
        )
    if x.shape[0] != 1:
        return _build_result(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            valid_count=0,
            model_id=None,
            model_version=None,
            model_config={},
            temporal_feature_dim=dim,
            error=(
                "run_temporal_clip_inference accepts a single clip (B==1); "
                "use run_temporal_batch_inference for batch>1"
            ),
        )

    model_id, model_version, model_config = _model_metadata(model)
    active_device = torch.device(device) if device is not None else _model_device(model)

    try:
        model.eval()
        x = x.to(active_device)
        active_mask = mask.to(active_device) if isinstance(mask, Tensor) else mask
        active_lengths = lengths.to(active_device) if isinstance(lengths, Tensor) else lengths
        with torch.inference_mode():
            if hasattr(model, "forward_features"):
                output: TemporalModelOutput = model.forward_features(
                    x, mask=active_mask, lengths=active_lengths, return_attention=return_attention
                )
                logits = output.logits
                evidence, sequence_mask = _evidence_from_output(
                    output, index=0, return_attention=return_attention
                )
                valid_count = int(sum(sequence_mask))
            else:
                logits = (
                    model(x, active_mask, active_lengths)
                    if active_mask is not None or active_lengths is not None
                    else model(x)
                )
                evidence = None
                sequence_mask = tuple([True] * int(x.shape[1]))
                valid_count = int(x.shape[1])
        if not isinstance(logits, Tensor) or logits.ndim != 2 or logits.shape[1] != 1:
            raise TemporalInferenceError(
                f"temporal model must return logits shaped (B,1), got {getattr(logits, 'shape', None)}"
            )
        if logits.shape[0] != 1:
            raise TemporalInferenceError(
                f"temporal model returned {logits.shape[0]} rows for a single clip"
            )
        logit = float(logits[0, 0].detach().cpu().item())
        fake_probability = float(torch.sigmoid(logits[0, 0]).detach().cpu().item())
        return _build_result(
            status="SUCCESS",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            valid_count=valid_count,
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            logit=logit,
            fake_probability=fake_probability,
            temporal_evidence=evidence,
            sequence_mask=sequence_mask,
            temporal_feature_dim=int(x.shape[-1]),
            error=None,
        )
    except (TemporalModelError, TemporalInferenceError, ValueError, TypeError) as exc:
        return _build_result(
            status="INVALID_INPUT",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            valid_count=0,
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            temporal_feature_dim=int(x.shape[-1]),
            error=str(exc),
        )
    except Exception as exc:  # pragma: no cover - defensive
        return _build_result(
            status="ERROR",
            clip_id=clip_id,
            video_id=video_id,
            indices=indices,
            timestamps=timestamps,
            valid_count=0,
            model_id=model_id,
            model_version=model_version,
            model_config=model_config,
            temporal_feature_dim=int(x.shape[-1]),
            error=f"{type(exc).__name__}: {exc}",
        )


def _batch_metadata(
    *,
    clips: Optional[Sequence[Any]],
    frame_indices: Optional[Sequence[Sequence[int]]],
    timestamps_seconds: Optional[Sequence[Sequence[Optional[float]]]],
    index: int,
) -> tuple[Optional[str], Optional[str], tuple[int, ...], tuple[Optional[float], ...]]:
    clip = clips[index] if clips is not None else None
    indices = frame_indices[index] if frame_indices is not None else None
    timestamps = timestamps_seconds[index] if timestamps_seconds is not None else None
    return _as_frame_metadata(clip, indices, timestamps)


def run_temporal_batch_inference(
    model: Optional[nn.Module],
    features: Tensor,
    *,
    clips: Optional[Sequence[Any]] = None,
    frame_indices: Optional[Sequence[Sequence[int]]] = None,
    timestamps_seconds: Optional[Sequence[Sequence[Optional[float]]]] = None,
    mask: Optional[Tensor] = None,
    lengths: Optional[Tensor] = None,
    device: Optional[torch.device | str] = None,
    return_attention: bool = False,
) -> tuple[TemporalClipInferenceResult, ...]:
    """Run temporal inference on a batch of clips.

    ``features`` must be ``(B, T, D)`` with ``B >= 1``. Per-item metadata may be
    supplied through ``clips`` (Phase 3H.1 :class:`~core.video.clips.VideoClip`
    objects) or parallel ``frame_indices`` / ``timestamps_seconds`` sequences.
    One result is returned per batch item, in input order.
    """

    if not isinstance(features, Tensor):
        raise TemporalInferenceError("features must be a torch.Tensor for batch inference")
    if features.ndim != 3:
        raise TemporalInferenceError(
            f"batch features must be shaped (B,T,D), got {tuple(features.shape)}"
        )
    batch, length, _ = features.shape
    if batch < 1 or length < 1:
        raise TemporalInferenceError("batch and sequence length must be positive")

    for name, value in (
        ("clips", clips),
        ("frame_indices", frame_indices),
        ("timestamps_seconds", timestamps_seconds),
    ):
        if value is not None and len(value) != batch:
            raise TemporalInferenceError(
                f"{name} length {len(value)} does not match batch size {batch}"
            )

    dim = int(features.shape[-1])
    metadata = [
        _batch_metadata(
            clips=clips,
            frame_indices=frame_indices,
            timestamps_seconds=timestamps_seconds,
            index=index,
        )
        for index in range(batch)
    ]

    if model is None:
        return tuple(
            _build_result(
                status="NOT_SUPPORTED",
                clip_id=clip_id,
                video_id=video_id,
                indices=indices,
                timestamps=timestamps,
                valid_count=0,
                model_id=None,
                model_version=None,
                model_config={},
                temporal_feature_dim=dim,
                error="No temporal model is available; prediction was not invented.",
            )
            for clip_id, video_id, indices, timestamps in metadata
        )

    model_id, model_version, model_config = _model_metadata(model)
    active_device = torch.device(device) if device is not None else _model_device(model)

    try:
        model.eval()
        x = features.to(active_device)
        active_mask = mask.to(active_device) if isinstance(mask, Tensor) else mask
        active_lengths = lengths.to(active_device) if isinstance(lengths, Tensor) else lengths
        with torch.inference_mode():
            if hasattr(model, "forward_features"):
                output: TemporalModelOutput = model.forward_features(
                    x, mask=active_mask, lengths=active_lengths, return_attention=return_attention
                )
                logits = output.logits
                if not isinstance(logits, Tensor) or logits.ndim != 2 or logits.shape[1] != 1:
                    raise TemporalInferenceError(
                        "temporal model must return logits shaped (B,1), got "
                        f"{getattr(logits, 'shape', None)}"
                    )
                if logits.shape[0] != batch:
                    raise TemporalInferenceError(
                        f"temporal model returned {logits.shape[0]} rows for batch {batch}"
                    )
                results = []
                for index, (clip_id, video_id, indices, timestamps) in enumerate(metadata):
                    evidence, sequence_mask = _evidence_from_output(
                        output, index=index, return_attention=return_attention
                    )
                    results.append(
                        _build_result(
                            status="SUCCESS",
                            clip_id=clip_id,
                            video_id=video_id,
                            indices=indices,
                            timestamps=timestamps,
                            valid_count=int(sum(sequence_mask)),
                            model_id=model_id,
                            model_version=model_version,
                            model_config=model_config,
                            logit=float(logits[index, 0].detach().cpu().item()),
                            fake_probability=float(
                                torch.sigmoid(logits[index, 0]).detach().cpu().item()
                            ),
                            temporal_evidence=evidence,
                            sequence_mask=sequence_mask,
                            temporal_feature_dim=dim,
                            error=None,
                        )
                    )
                return tuple(results)
            logits = (
                model(x, active_mask, active_lengths)
                if active_mask is not None or active_lengths is not None
                else model(x)
            )
            if not isinstance(logits, Tensor) or logits.ndim != 2 or logits.shape[1] != 1:
                raise TemporalInferenceError(
                    "temporal model must return logits shaped (B,1), got "
                    f"{getattr(logits, 'shape', None)}"
                )
            if logits.shape[0] != batch:
                raise TemporalInferenceError(
                    f"temporal model returned {logits.shape[0]} rows for batch {batch}"
                )
            return tuple(
                _build_result(
                    status="SUCCESS",
                    clip_id=clip_id,
                    video_id=video_id,
                    indices=indices,
                    timestamps=timestamps,
                    valid_count=length,
                    model_id=model_id,
                    model_version=model_version,
                    model_config=model_config,
                    logit=float(logits[index, 0].detach().cpu().item()),
                    fake_probability=float(
                        torch.sigmoid(logits[index, 0]).detach().cpu().item()
                    ),
                    temporal_evidence=None,
                    sequence_mask=tuple([True] * length),
                    temporal_feature_dim=dim,
                    error=None,
                )
                for index, (clip_id, video_id, indices, timestamps) in enumerate(metadata)
            )
    except (TemporalModelError, TemporalInferenceError, ValueError, TypeError) as exc:
        return tuple(
            _build_result(
                status="INVALID_INPUT",
                clip_id=clip_id,
                video_id=video_id,
                indices=indices,
                timestamps=timestamps,
                valid_count=0,
                model_id=model_id,
                model_version=model_version,
                model_config=model_config,
                temporal_feature_dim=dim,
                error=str(exc),
            )
            for clip_id, video_id, indices, timestamps in metadata
        )
    except Exception as exc:  # pragma: no cover - defensive
        return tuple(
            _build_result(
                status="ERROR",
                clip_id=clip_id,
                video_id=video_id,
                indices=indices,
                timestamps=timestamps,
                valid_count=0,
                model_id=model_id,
                model_version=model_version,
                model_config=model_config,
                temporal_feature_dim=dim,
                error=f"{type(exc).__name__}: {exc}",
            )
            for clip_id, video_id, indices, timestamps in metadata
        )


__all__ = [
    "TemporalClipInferenceResult",
    "TemporalInferenceError",
    "run_temporal_batch_inference",
    "run_temporal_clip_inference",
]
