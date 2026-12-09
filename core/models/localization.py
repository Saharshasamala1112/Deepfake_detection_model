"""Phase 3H.3 temporal localization head over Phase 3H.2 temporal embeddings.

The head consumes per-frame temporal embeddings ``(B, T, D)`` and produces one
raw localization logit per frame ``(B, T, 1)`` where a higher value means
stronger FAKE-related evidence. It never replaces the Phase 3H.2 clip-level
classifier and never produces calibrated probabilities.

This module is distinct from Phase 3E visual localization: that contract works
in original-image pixel space with 2-D masks, while this head scores positions
along the temporal axis of a sampled video clip.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import Tensor, nn

from .temporal import TemporalModelOutput


class TemporalLocalizationError(ValueError):
    """Raised for invalid temporal localization inputs or configuration."""


FRAME_SCORE_BOUNDARY = (
    "Sigmoid outputs are uncalibrated scores, not probabilities or confidence "
    "values. Raw frame logits are not probabilities."
)


@dataclass(frozen=True)
class TemporalLocalizationConfig:
    """Explicit configuration for the per-frame localization head."""

    model_id: str = "temporal_localizer_v1"
    version: str = "1.0.0"
    embedding_dim: int = 256
    hidden_dim: int = 128
    dropout: float = 0.1
    max_sequence_length: int = 128

    def __post_init__(self) -> None:
        for name in ("model_id", "version"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        for name in ("embedding_dim", "hidden_dim", "max_sequence_length"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if (
            isinstance(self.dropout, bool)
            or not isinstance(self.dropout, (int, float))
            or not 0.0 <= float(self.dropout) < 1.0
        ):
            raise ValueError("dropout must be between 0 (inclusive) and 1 (exclusive)")
        object.__setattr__(self, "dropout", float(self.dropout))

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "embedding_dim": self.embedding_dim,
            "hidden_dim": self.hidden_dim,
            "dropout": self.dropout,
            "max_sequence_length": self.max_sequence_length,
        }


def _validate_embedding_input(
    embeddings: Tensor,
    *,
    embedding_dim: int,
    max_sequence_length: int,
    mask: Optional[Tensor] = None,
) -> Optional[Tensor]:
    if not isinstance(embeddings, Tensor):
        raise TypeError("embeddings must be a torch.Tensor")
    if not embeddings.is_floating_point():
        raise TemporalLocalizationError(
            f"embeddings must be floating-point, got dtype {embeddings.dtype}"
        )
    if embeddings.ndim != 3:
        raise TemporalLocalizationError(
            f"Expected embeddings shaped (B, T, D), got {tuple(embeddings.shape)}"
        )
    batch, length, dim = embeddings.shape
    if batch < 1 or length < 1:
        raise TemporalLocalizationError(
            "Batch and sequence length must be positive"
        )
    if dim != embedding_dim:
        raise TemporalLocalizationError(
            f"Expected embedding dim {embedding_dim}, got {dim}"
        )
    if length > max_sequence_length:
        raise TemporalLocalizationError(
            f"Sequence length {length} exceeds configured max {max_sequence_length}"
        )
    if not torch.isfinite(embeddings).all():
        raise TemporalLocalizationError(
            "embeddings contain non-finite (NaN or infinite) values"
        )
    if mask is None:
        return None
    if not isinstance(mask, Tensor):
        raise TypeError("mask must be a torch.Tensor")
    if mask.dtype != torch.bool:
        raise TemporalLocalizationError("mask must be a boolean tensor")
    if mask.shape != (batch, length):
        raise TemporalLocalizationError(
            f"mask must have shape ({batch}, {length}), got {tuple(mask.shape)}"
        )
    if torch.any(mask.sum(dim=1) < 1):
        raise TemporalLocalizationError(
            "Each sequence must have at least one valid frame"
        )
    return mask


@dataclass(frozen=True)
class TemporalLocalizationOutput:
    """Per-frame localization output plus the unchanged clip-level logits."""

    frame_logits: Tensor
    frame_scores: Tensor
    valid_frame_mask: Tensor
    clip_logits: Optional[Tensor] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "frame_logits_shape": list(self.frame_logits.shape),
            "frame_scores_shape": list(self.frame_scores.shape),
            "valid_frame_mask_shape": list(self.valid_frame_mask.shape),
            "clip_logits_shape": (
                list(self.clip_logits.shape)
                if self.clip_logits is not None
                else None
            ),
            "frame_score_boundary": FRAME_SCORE_BOUNDARY,
        }


class TemporalLocalizationHead(nn.Module):
    """Position-wise head mapping ``(B, T, D)`` embeddings to ``(B, T, 1)``.

    Every operation is point-wise along the temporal axis (LayerNorm across the
    embedding dimension, linear projections), so padded positions can never
    influence valid positions. Padded outputs are additionally zeroed.
    """

    architecture = "TemporalLocalizationHead-v1"

    def __init__(self, config: TemporalLocalizationConfig | None = None) -> None:
        super().__init__()
        active = config or TemporalLocalizationConfig()
        if not isinstance(active, TemporalLocalizationConfig):
            raise TemporalLocalizationError(
                "config must be TemporalLocalizationConfig or None"
            )
        self.config = active
        self.norm = nn.LayerNorm(active.embedding_dim)
        self.projection = nn.Sequential(
            nn.Linear(active.embedding_dim, active.hidden_dim),
            nn.GELU(),
            nn.Dropout(active.dropout),
            nn.Linear(active.hidden_dim, 1),
        )

    def forward(self, embeddings: Tensor, *, mask: Optional[Tensor] = None) -> Tensor:
        valid = _validate_embedding_input(
            embeddings,
            embedding_dim=self.config.embedding_dim,
            max_sequence_length=self.config.max_sequence_length,
            mask=mask,
        )
        logits = self.projection(self.norm(embeddings))
        if valid is not None:
            logits = logits * valid.unsqueeze(-1).to(dtype=logits.dtype)
        return logits


def _infer_encoder_embedding_dim(encoder: nn.Module) -> Optional[int]:
    config = getattr(encoder, "config", None)
    hidden = getattr(config, "hidden_dim", None)
    if isinstance(hidden, int) and not isinstance(hidden, bool) and hidden > 0:
        return hidden * (2 if getattr(config, "bidirectional", False) else 1)
    return None


class TemporalLocalizationModel(nn.Module):
    """A Phase 3H.2 encoder paired with a per-frame localization head.

    Clip-level behavior is delegated unchanged to the wrapped encoder: both
    ``forward`` and ``forward_features`` return exactly what the encoder returns.
    Localization is an independent additional output from :meth:`localize`.
    """

    architecture = "TemporalLocalization-v1"

    def __init__(
        self,
        encoder: nn.Module,
        config: TemporalLocalizationConfig | None = None,
    ) -> None:
        super().__init__()
        if not isinstance(encoder, nn.Module):
            raise TemporalLocalizationError("encoder must be a torch.nn.Module")
        if not hasattr(encoder, "forward_features"):
            raise TemporalLocalizationError(
                "encoder must implement forward_features for localization"
            )
        self.encoder = encoder
        if config is None:
            inferred = _infer_encoder_embedding_dim(encoder)
            config = (
                TemporalLocalizationConfig(embedding_dim=inferred)
                if inferred is not None
                else TemporalLocalizationConfig()
            )
        if not isinstance(config, TemporalLocalizationConfig):
            raise TemporalLocalizationError(
                "config must be TemporalLocalizationConfig or None"
            )
        self.config = config
        self.head = TemporalLocalizationHead(config)

    @property
    def feature_dim(self) -> Optional[int]:
        value = getattr(self.encoder, "feature_dim", None)
        return value if isinstance(value, int) else None

    def forward_features(
        self,
        x: Tensor,
        *,
        mask: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
        return_attention: bool = False,
    ) -> TemporalModelOutput:
        return self.encoder.forward_features(
            x, mask=mask, lengths=lengths, return_attention=return_attention
        )

    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
    ) -> Tensor:
        return self.encoder(x, mask, lengths)

    def localize(
        self,
        x: Tensor,
        *,
        mask: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
    ) -> TemporalLocalizationOutput:
        """Return per-frame localization logits without changing clip logits."""

        encoder_output = self.encoder.forward_features(
            x, mask=mask, lengths=lengths
        )
        embeddings = encoder_output.temporal_embeddings
        if embeddings.shape[-1] != self.config.embedding_dim:
            raise TemporalLocalizationError(
                f"Encoder produced embedding dim {embeddings.shape[-1]} but the "
                f"localization head expects {self.config.embedding_dim}"
            )
        frame_logits = self.head(
            embeddings, mask=encoder_output.valid_frame_mask
        )
        return TemporalLocalizationOutput(
            frame_logits=frame_logits,
            frame_scores=torch.sigmoid(frame_logits),
            valid_frame_mask=encoder_output.valid_frame_mask,
            clip_logits=encoder_output.logits,
        )

    def describe(self) -> dict[str, Any]:
        encoder_config = getattr(self.encoder, "config", None)
        return {
            "model_id": self.config.model_id,
            "version": self.config.version,
            "localizer_config": self.config.to_dict(),
            "encoder_model_id": getattr(encoder_config, "model_id", None),
            "encoder_config": (
                encoder_config.to_dict()
                if hasattr(encoder_config, "to_dict")
                else {}
            ),
            "clip_classification": (
                "delegated unchanged to the Phase 3H.2 temporal encoder"
            ),
        }


def build_temporal_localizer(
    encoder_model_id: str = "temporal_transformer_v1",
    *,
    encoder_config: Any = None,
    localization_config: TemporalLocalizationConfig | None = None,
) -> TemporalLocalizationModel:
    """Build a Phase 3H.2 encoder plus a Phase 3H.3 localization head."""

    from .temporal import build_temporal_model

    encoder = build_temporal_model(encoder_model_id, encoder_config)
    return TemporalLocalizationModel(encoder, config=localization_config)


__all__ = [
    "FRAME_SCORE_BOUNDARY",
    "TemporalLocalizationConfig",
    "TemporalLocalizationError",
    "TemporalLocalizationHead",
    "TemporalLocalizationModel",
    "TemporalLocalizationOutput",
    "build_temporal_localizer",
]
