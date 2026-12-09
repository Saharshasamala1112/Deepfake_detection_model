"""Phase 3H.2 temporal deepfake detection architectures.

The models consume frame-feature sequences ``(B, T, D)`` and produce clip-level
logits ``(B, 1)`` where higher means FAKE. They are software components only:
no training, no research claims, no pretrained weights are bundled.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

import torch
from torch import Tensor, nn

from .configs import TemporalGRUConfig, TemporalTransformerConfig


class TemporalModelError(ValueError):
    """Raised for invalid temporal model inputs or configuration."""


@dataclass(frozen=True)
class TemporalModelOutput:
    """Structured temporal model output with optional evidence."""

    logits: Tensor
    temporal_embeddings: Tensor
    pooled_embedding: Tensor
    attention_weights: Optional[Tensor]
    valid_frame_mask: Tensor

    def to_dict(self) -> dict[str, Any]:
        return {
            "logits_shape": list(self.logits.shape),
            "temporal_embeddings_shape": list(self.temporal_embeddings.shape),
            "pooled_embedding_shape": list(self.pooled_embedding.shape),
            "attention_weights_shape": (
                list(self.attention_weights.shape)
                if self.attention_weights is not None
                else None
            ),
            "valid_frame_mask_shape": list(self.valid_frame_mask.shape),
        }


class SinusoidalPositionalEncoding(nn.Module):
    """Deterministic sinusoidal positional encoding for (B, T, D) inputs."""

    def __init__(self, dim: int, max_len: int = 512) -> None:
        super().__init__()
        if dim < 1 or max_len < 1:
            raise TemporalModelError("dim and max_len must be positive")
        position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, dim, 2, dtype=torch.float32)
            * (-math.log(10000.0) / float(dim))
        )
        pe = torch.zeros(max_len, dim, dtype=torch.float32)
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term[: pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe.unsqueeze(0), persistent=False)

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 3:
            raise TemporalModelError(f"positional encoding expects (B,T,D), got {tuple(x.shape)}")
        length = x.shape[1]
        if length > self.pe.shape[1]:
            raise TemporalModelError(
                f"sequence length {length} exceeds max positional length {self.pe.shape[1]}"
            )
        return x + self.pe[:, :length, :].to(dtype=x.dtype, device=x.device)


def _validate_sequence_input(
    x: Tensor,
    *,
    feature_dim: int,
    max_sequence_length: int,
) -> None:
    if not isinstance(x, Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not x.is_floating_point():
        raise TemporalModelError(
            f"x must be a floating-point tensor, got dtype {x.dtype}"
        )
    if x.ndim != 3:
        raise TemporalModelError(
            f"Expected input shaped (B, T, D), got {tuple(x.shape)}"
        )
    batch, length, dim = x.shape
    if batch < 1 or length < 1:
        raise TemporalModelError("Batch and sequence length must be positive")
    if dim != feature_dim:
        raise TemporalModelError(
            f"Expected feature dim {feature_dim}, got {dim}"
        )
    if length > max_sequence_length:
        raise TemporalModelError(
            f"Sequence length {length} exceeds configured max {max_sequence_length}"
        )
    if not torch.isfinite(x).all():
        raise TemporalModelError("x contains non-finite (NaN or infinite) values")


def _normalize_mask(
    x: Tensor,
    mask: Optional[Tensor],
    lengths: Optional[Tensor],
) -> Tensor:
    batch, length, _ = x.shape
    if mask is not None and lengths is not None:
        raise TemporalModelError("Provide either mask or lengths, not both")
    if lengths is not None:
        if not isinstance(lengths, Tensor):
            raise TypeError("lengths must be a torch.Tensor")
        if lengths.ndim != 1 or lengths.shape[0] != batch:
            raise TemporalModelError(
                f"lengths must have shape ({batch},), got {tuple(lengths.shape)}"
            )
        if lengths.dtype not in {torch.int32, torch.int64, torch.long}:
            raise TemporalModelError("lengths must be an integer tensor")
        if torch.any(lengths < 1) or torch.any(lengths > length):
            raise TemporalModelError("lengths values must be in [1, T]")
        arange = torch.arange(length, device=x.device).unsqueeze(0)
        return arange < lengths.unsqueeze(1).to(device=x.device)
    if mask is None:
        return torch.ones((batch, length), dtype=torch.bool, device=x.device)
    if not isinstance(mask, Tensor):
        raise TypeError("mask must be a torch.Tensor")
    if mask.dtype != torch.bool:
        raise TemporalModelError("mask must be a boolean tensor")
    if mask.shape != (batch, length):
        raise TemporalModelError(
            f"mask must have shape ({batch}, {length}), got {tuple(mask.shape)}"
        )
    if torch.any(mask.sum(dim=1) < 1):
        raise TemporalModelError("Each sequence must have at least one valid frame")
    return mask


def _masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    weights = mask.unsqueeze(-1).to(dtype=x.dtype)
    denom = weights.sum(dim=1).clamp_min(1.0)
    return (x * weights).sum(dim=1) / denom


class TemporalTransformerDetector(nn.Module):
    """Temporal Transformer Encoder for clip-level deepfake detection."""

    architecture = "TemporalTransformer-v1"
    num_classes = 1

    def __init__(self, config: TemporalTransformerConfig | None = None) -> None:
        super().__init__()
        active = config or TemporalTransformerConfig()
        if not isinstance(active, TemporalTransformerConfig):
            raise TemporalModelError("config must be TemporalTransformerConfig or None")
        self.config = active
        self.feature_dim = int(active.feature_dim)
        self.max_sequence_length = int(active.max_sequence_length)
        self.input_proj = (
            nn.Identity()
            if active.feature_dim == active.hidden_dim
            else nn.Linear(active.feature_dim, active.hidden_dim)
        )
        self.positional_encoding = SinusoidalPositionalEncoding(
            active.hidden_dim, max_len=active.max_sequence_length
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=active.hidden_dim,
            nhead=active.num_heads,
            dim_feedforward=active.feedforward_dim,
            dropout=active.dropout,
            batch_first=True,
            activation="gelu",
            norm_first=True,
        )
        try:
            self.encoder = nn.TransformerEncoder(
                encoder_layer, num_layers=active.num_layers, enable_nested_tensor=False
            )
        except TypeError:
            self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=active.num_layers)
        self.norm = nn.LayerNorm(active.hidden_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(active.dropout),
            nn.Linear(active.hidden_dim, 1),
        )

    def forward_features(
        self,
        x: Tensor,
        *,
        mask: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
        return_attention: bool = False,
    ) -> TemporalModelOutput:
        _validate_sequence_input(
            x,
            feature_dim=self.config.feature_dim,
            max_sequence_length=self.config.max_sequence_length,
        )
        valid_mask = _normalize_mask(x, mask, lengths)
        projected = self.input_proj(x)
        projected = self.positional_encoding(projected)
        padding_mask = ~valid_mask  # True = ignore
        encoded = self.encoder(projected, src_key_padding_mask=padding_mask)
        encoded = self.norm(encoded)
        # Zero out padded positions before pooling to keep evidence clean.
        encoded = encoded * valid_mask.unsqueeze(-1).to(dtype=encoded.dtype)
        pooled = _masked_mean(encoded, valid_mask)
        logits = self.classifier(pooled)
        attention = None
        if return_attention:
            attention = self._last_layer_attention(projected, padding_mask, valid_mask)
        return TemporalModelOutput(
            logits=logits,
            temporal_embeddings=encoded,
            pooled_embedding=pooled,
            attention_weights=attention,
            valid_frame_mask=valid_mask,
        )

    def _last_layer_attention(
        self, projected: Tensor, padding_mask: Tensor, valid_mask: Tensor
    ) -> Tensor:
        # Best-effort attention extraction from the last encoder layer. This is
        # evidence/debugging only, never a manipulation probability.
        last_layer = self.encoder.layers[-1]
        try:
            # norm_first=True path in PyTorch transformer encoder layer.
            src = last_layer.norm1(projected)
            _, attn = last_layer.self_attn(
                src,
                src,
                src,
                key_padding_mask=padding_mask,
                need_weights=True,
                average_attn_weights=False,
            )
            # attn: (B, heads, T, T) when average_attn_weights=False
            attn = attn * valid_mask.unsqueeze(1).unsqueeze(-1)
            attn = attn * valid_mask.unsqueeze(1).unsqueeze(-2)
            return attn
        except Exception:
            # Keep the main contract stable; attention is optional evidence.
            batch, length, _ = projected.shape
            return torch.zeros(
                (batch, self.config.num_heads, length, length),
                dtype=projected.dtype,
                device=projected.device,
            )

    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
    ) -> Tensor:
        return self.forward_features(x, mask=mask, lengths=lengths).logits


class TemporalGRUDetector(nn.Module):
    """Lightweight GRU baseline for clip-level temporal detection."""

    architecture = "TemporalGRU-v1"
    num_classes = 1

    def __init__(self, config: TemporalGRUConfig | None = None) -> None:
        super().__init__()
        active = config or TemporalGRUConfig()
        if not isinstance(active, TemporalGRUConfig):
            raise TemporalModelError("config must be TemporalGRUConfig or None")
        self.config = active
        self.feature_dim = int(active.feature_dim)
        self.max_sequence_length = int(active.max_sequence_length)
        self.input_proj = (
            nn.Identity()
            if active.feature_dim == active.hidden_dim
            else nn.Linear(active.feature_dim, active.hidden_dim)
        )
        self.gru = nn.GRU(
            input_size=active.hidden_dim,
            hidden_size=active.hidden_dim,
            num_layers=active.num_layers,
            batch_first=True,
            bidirectional=active.bidirectional,
            dropout=active.dropout if active.num_layers > 1 else 0.0,
        )
        out_dim = active.hidden_dim * (2 if active.bidirectional else 1)
        self.norm = nn.LayerNorm(out_dim)
        self.classifier = nn.Sequential(
            nn.Dropout(active.dropout),
            nn.Linear(out_dim, 1),
        )

    def forward_features(
        self,
        x: Tensor,
        *,
        mask: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
        return_attention: bool = False,
    ) -> TemporalModelOutput:
        _validate_sequence_input(
            x,
            feature_dim=self.config.feature_dim,
            max_sequence_length=self.config.max_sequence_length,
        )
        valid_mask = _normalize_mask(x, mask, lengths)
        projected = self.input_proj(x)
        lengths_cpu = valid_mask.sum(dim=1).to(dtype=torch.int64).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            projected, lengths_cpu, batch_first=True, enforce_sorted=False
        )
        encoded, _ = self.gru(packed)
        encoded, _ = nn.utils.rnn.pad_packed_sequence(
            encoded, batch_first=True, total_length=x.shape[1]
        )
        encoded = self.norm(encoded)
        encoded = encoded * valid_mask.unsqueeze(-1).to(dtype=encoded.dtype)
        pooled = _masked_mean(encoded, valid_mask)
        logits = self.classifier(pooled)
        # The GRU baseline exposes no attention evidence; return_attention is
        # accepted so callers can use one uniform interface across both models.
        return TemporalModelOutput(
            logits=logits,
            temporal_embeddings=encoded,
            pooled_embedding=pooled,
            attention_weights=None,
            valid_frame_mask=valid_mask,
        )

    def forward(
        self,
        x: Tensor,
        mask: Optional[Tensor] = None,
        lengths: Optional[Tensor] = None,
    ) -> Tensor:
        return self.forward_features(x, mask=mask, lengths=lengths).logits


def build_temporal_model(
    model_id: str = "temporal_transformer_v1",
    config: TemporalTransformerConfig | TemporalGRUConfig | None = None,
) -> nn.Module:
    """Build a Phase 3H.2 temporal model from an explicit config."""

    if config is None:
        if model_id == "temporal_transformer_v1":
            config = TemporalTransformerConfig()
        elif model_id == "temporal_gru_v1":
            config = TemporalGRUConfig()
        else:
            raise TemporalModelError(f"Unknown temporal model id: {model_id}")
    if isinstance(config, TemporalTransformerConfig):
        if model_id not in {"temporal_transformer_v1", config.model_id}:
            raise TemporalModelError("model_id does not match TemporalTransformerConfig")
        return TemporalTransformerDetector(config)
    if isinstance(config, TemporalGRUConfig):
        if model_id not in {"temporal_gru_v1", config.model_id}:
            raise TemporalModelError("model_id does not match TemporalGRUConfig")
        return TemporalGRUDetector(config)
    raise TemporalModelError("config must be TemporalTransformerConfig or TemporalGRUConfig")


__all__ = [
    "TemporalGRUDetector",
    "TemporalModelError",
    "TemporalModelOutput",
    "TemporalTransformerDetector",
    "build_temporal_model",
]
