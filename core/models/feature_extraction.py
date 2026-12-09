"""Spatial feature extraction interfaces for Phase 3H.2 temporal modeling.

This module reuses existing visual backbones to produce frame embeddings for
temporal models. It does not reinterpret classification logits as embeddings,
does not download weights, and defaults to frozen feature extraction.

Weights are only ever read from an explicit, caller-supplied local file. There
is no remote path, URL or automatic download path.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor, nn

from core.model import DeepfakeModel
from .xception import XceptionStyleDetector


class FeatureExtractionError(ValueError):
    """Raised when a backbone cannot provide a stable embedding contract."""


@dataclass(frozen=True)
class SpatialFeatureExtractorConfig:
    """Explicit configuration for spatial frame feature extraction."""

    backbone_id: str = "efficientnet_b0_v1"
    trainable: bool = False
    expected_feature_dim: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.backbone_id, str) or not self.backbone_id.strip():
            raise ValueError("backbone_id must be a non-empty string")
        if not isinstance(self.trainable, bool):
            raise ValueError("trainable must be a boolean")
        if self.expected_feature_dim is not None and (
            isinstance(self.expected_feature_dim, bool)
            or not isinstance(self.expected_feature_dim, int)
            or self.expected_feature_dim < 1
        ):
            raise ValueError("expected_feature_dim must be a positive integer or None")


class SpatialFeatureExtractor(nn.Module):
    """Extract per-frame embeddings from an existing visual backbone.

    Input:  ``(B, T, C, H, W)``
    Output: ``(B, T, D)``

    The extractor uses pooled backbone features, never classifier logits.
    """

    def __init__(
        self,
        backbone: nn.Module,
        *,
        config: SpatialFeatureExtractorConfig | None = None,
    ) -> None:
        super().__init__()
        self.config = config or SpatialFeatureExtractorConfig()
        self.backbone = backbone
        self.feature_dim = _infer_feature_dim(backbone)
        if (
            self.config.expected_feature_dim is not None
            and self.config.expected_feature_dim != self.feature_dim
        ):
            raise FeatureExtractionError(
                f"expected_feature_dim {self.config.expected_feature_dim} does not match "
                f"backbone feature_dim {self.feature_dim}"
            )
        self._set_trainable(self.config.trainable)

    def _set_trainable(self, trainable: bool) -> None:
        for parameter in self.backbone.parameters():
            parameter.requires_grad = bool(trainable)
        if trainable:
            self.backbone.train()
        else:
            self.backbone.eval()

    def train(self, mode: bool = True):  # type: ignore[override]
        super().train(mode)
        # Frozen backbones stay in eval mode to avoid unintended BN/stat updates.
        if not self.config.trainable:
            self.backbone.eval()
        return self

    def forward(self, x: Tensor) -> Tensor:
        if not isinstance(x, Tensor):
            raise TypeError("x must be a torch.Tensor")
        if x.ndim != 5:
            raise ValueError(
                f"Expected input shaped (B, T, C, H, W), got {tuple(x.shape)}"
            )
        batch, frames, channels, height, width = x.shape
        if batch < 1 or frames < 1 or channels != 3 or height < 1 or width < 1:
            raise ValueError(
                f"Invalid input shape (B, T, C, H, W): {tuple(x.shape)}"
            )
        flat = x.reshape(batch * frames, channels, height, width)
        features = _extract_backbone_features(self.backbone, flat)
        if features.ndim != 2:
            raise FeatureExtractionError(
                f"Backbone features must be (N, D), got {tuple(features.shape)}"
            )
        if features.shape[0] != batch * frames:
            raise FeatureExtractionError(
                "Backbone feature batch dimension does not match flattened frames"
            )
        if features.shape[1] != self.feature_dim:
            raise FeatureExtractionError(
                f"Backbone feature dim changed from {self.feature_dim} to {features.shape[1]}"
            )
        return features.reshape(batch, frames, self.feature_dim)


def _infer_feature_dim(backbone: nn.Module) -> int:
    if isinstance(backbone, DeepfakeModel):
        classifier = backbone.model.classifier[1]
        if not isinstance(classifier, nn.Linear):
            raise FeatureExtractionError("EfficientNet classifier contract is unexpected")
        return int(classifier.in_features)
    if isinstance(backbone, XceptionStyleDetector):
        return int(backbone.output_channels)
    if hasattr(backbone, "feature_dim"):
        value = getattr(backbone, "feature_dim")
        if isinstance(value, int) and value > 0:
            return value
    raise FeatureExtractionError(
        f"Unsupported backbone for feature extraction: {type(backbone).__name__}"
    )


def _extract_backbone_features(backbone: nn.Module, x: Tensor) -> Tensor:
    if isinstance(backbone, DeepfakeModel):
        features = backbone.model.features(x)
        pooled = backbone.model.avgpool(features)
        return torch.flatten(pooled, 1)
    if isinstance(backbone, XceptionStyleDetector):
        features = backbone.features(x)
        # XceptionStyleDetector.features already ends with AdaptiveAvgPool2d((1,1)).
        if features.ndim == 4 and features.shape[-2:] == (1, 1):
            return torch.flatten(features, 1)
        pooled = torch.nn.functional.adaptive_avg_pool2d(features, (1, 1))
        return torch.flatten(pooled, 1)
    if hasattr(backbone, "extract_features"):
        result = backbone.extract_features(x)
        if not isinstance(result, Tensor):
            raise FeatureExtractionError("extract_features must return a torch.Tensor")
        return result
    raise FeatureExtractionError(
        f"Unsupported backbone for feature extraction: {type(backbone).__name__}"
    )


def load_backbone_checkpoint(
    backbone: nn.Module,
    path: str,
    *,
    expected_architecture: str | None = None,
) -> dict[str, Any]:
    """Strictly load an explicit local checkpoint into an existing backbone.

    The file must already exist locally; no remote location or automatic
    download is supported. An incompatible state dict raises before the model is
    mutated, so a failed load never leaves partially applied weights.
    """

    # Imported lazily to avoid a module import cycle: the catalog imports the
    # temporal models, which is a sibling of this module.
    from .catalog import load_pretrained_weights_safely

    return load_pretrained_weights_safely(
        backbone, path, expected_architecture=expected_architecture
    )


def build_spatial_feature_extractor(
    backbone: nn.Module,
    *,
    backbone_id: str | None = None,
    trainable: bool = False,
    expected_feature_dim: int | None = None,
    checkpoint_path: str | None = None,
    expected_architecture: str | None = None,
) -> SpatialFeatureExtractor:
    """Build a spatial feature extractor over an existing backbone instance.

    ``checkpoint_path`` is optional and must point to an existing local file;
    supplying it performs a strict, validated state-dict load (see
    :func:`load_backbone_checkpoint`). It is never treated as a URL.
    """

    if checkpoint_path is not None:
        load_backbone_checkpoint(
            backbone, checkpoint_path, expected_architecture=expected_architecture
        )
    config = SpatialFeatureExtractorConfig(
        backbone_id=backbone_id or type(backbone).__name__,
        trainable=trainable,
        expected_feature_dim=expected_feature_dim,
    )
    return SpatialFeatureExtractor(backbone, config=config)


__all__ = [
    "FeatureExtractionError",
    "SpatialFeatureExtractor",
    "SpatialFeatureExtractorConfig",
    "build_spatial_feature_extractor",
    "load_backbone_checkpoint",
]
