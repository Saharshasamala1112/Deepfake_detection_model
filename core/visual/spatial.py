"""Spatial artifact descriptors with explicit non-localization boundaries.

These features summarize texture, boundary, resampling and compression-related
statistics. They are not a trained detector and do not identify where or how an
image was manipulated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from torch import Tensor
from torch.nn import functional as F


SPATIAL_FEATURES = (
    "texture_inconsistency",
    "boundary_artifact",
    "resampling_pattern",
    "compression_artifact",
)


@dataclass(frozen=True)
class SpatialArtifactConfig:
    features: tuple[str, ...] = SPATIAL_FEATURES
    patch_size: int = 8
    block_size: int = 8
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if isinstance(self.features, str):
            raise ValueError("features must be a sequence of feature names")
        features = tuple(self.features)
        if not features:
            raise ValueError("at least one spatial feature is required")
        unknown = [name for name in features if name not in SPATIAL_FEATURES]
        if unknown:
            raise ValueError(
                "unknown spatial feature(s): " + ", ".join(sorted(set(unknown)))
            )
        if len(set(features)) != len(features):
            raise ValueError("spatial features must be unique")
        object.__setattr__(self, "features", features)
        for name in ("patch_size", "block_size"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 4:
                raise ValueError(f"{name} must be an integer of at least 4")
        if (
            isinstance(self.epsilon, bool)
            or not isinstance(self.epsilon, (int, float))
            or not 0.0 < float(self.epsilon) < 1.0
        ):
            raise ValueError("epsilon must be between 0 and 1")
        object.__setattr__(self, "epsilon", float(self.epsilon))

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "patch_size": self.patch_size,
            "block_size": self.block_size,
            "epsilon": self.epsilon,
        }


@dataclass(frozen=True)
class SpatialArtifactFeatures:
    feature_vector: Tensor
    summary: dict[str, Any]
    maps: dict[str, Tensor]

    def to_dict(self, *, include_maps: bool = False) -> dict[str, Any]:
        payload = dict(self.summary)
        payload["feature_vector_shape"] = list(self.feature_vector.shape)
        if include_maps:
            for name, tensor in self.maps.items():
                payload[name] = tensor.detach().cpu().tolist()
        return payload


def _validate_images(images: Tensor) -> Tensor:
    if not isinstance(images, Tensor):
        raise TypeError("images must be a torch.Tensor")
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(
            f"Expected images shaped (B, 3, H, W), got {tuple(images.shape)}"
        )
    if images.shape[2] < 16 or images.shape[3] < 16:
        raise ValueError("Spatial features require H,W >= 16")
    if not torch.isfinite(images).all():
        raise ValueError("images must contain only finite values")
    return images.float()


def _grayscale(images: Tensor) -> Tensor:
    weights = images.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (images * weights).sum(dim=1, keepdim=True)


def _round_list(values: Tensor) -> list[float]:
    return [round(float(value), 8) for value in values]


def _texture_inconsistency(gray: Tensor, patch_size: int) -> tuple[Tensor, Tensor]:
    height, width = gray.shape[-2], gray.shape[-1]
    if patch_size > min(height, width):
        raise ValueError(
            f"patch_size {patch_size} exceeds image size {(height, width)}"
        )
    patches = F.unfold(
        gray, kernel_size=patch_size, stride=patch_size
    )  # (B, patch_size^2, N)
    patch_std = patches.std(dim=1, unbiased=False)
    return patch_std.mean(dim=1), patch_std.std(dim=1, unbiased=False)


def _boundary_artifact(gray: Tensor, epsilon: float) -> tuple[Tensor, Tensor]:
    dx = gray[:, :, 1:, :] - gray[:, :, :-1, :]
    dy = gray[:, :, :, 1:] - gray[:, :, :, :-1]
    gx = F.pad(dx, (0, 0, 0, 1))
    gy = F.pad(dy, (0, 1, 0, 0))
    magnitude = torch.sqrt(gx * gx + gy * gy + epsilon)
    flattened = magnitude.reshape(magnitude.shape[0], -1)
    high = torch.quantile(flattened, 0.95, dim=1)
    return magnitude.mean(dim=(-2, -1)).squeeze(1), high


def _resampling_pattern(gray: Tensor) -> tuple[Tensor, Tensor]:
    height, width = gray.shape[-2], gray.shape[-1]
    small = F.interpolate(
        gray, size=(max(1, height // 2), max(1, width // 2)),
        mode="bilinear", align_corners=False,
    )
    reconstructed = F.interpolate(
        small, size=(height, width), mode="bilinear", align_corners=False
    )
    residual = (gray - reconstructed).abs()
    return (
        residual.mean(dim=(-2, -1)).squeeze(1),
        residual.std(dim=(-2, -1), unbiased=False).squeeze(1),
    )


def _compression_artifact(
    gray: Tensor, block_size: int, epsilon: float
) -> tuple[Tensor, Tensor]:
    column_diff = (gray[:, :, :, 1:] - gray[:, :, :, :-1]).abs()
    row_diff = (gray[:, :, 1:, :] - gray[:, :, :-1, :]).abs()
    column_positions = torch.arange(1, gray.shape[-1], device=gray.device)
    row_positions = torch.arange(1, gray.shape[-2], device=gray.device)
    column_boundary = column_positions % block_size == 0
    row_boundary = row_positions % block_size == 0

    boundary_values = []
    within_values = []
    if bool(column_boundary.any()):
        boundary_values.append(column_diff[:, :, :, column_boundary])
    if bool((~column_boundary).any()):
        within_values.append(column_diff[:, :, :, ~column_boundary])
    if bool(row_boundary.any()):
        boundary_values.append(row_diff[:, :, row_boundary, :])
    if bool((~row_boundary).any()):
        within_values.append(row_diff[:, :, ~row_boundary, :])

    if not boundary_values or not within_values:
        raise ValueError("image is too small for block-boundary statistics")
    boundary_mean = torch.stack(
        [value.mean(dim=(-2, -1)) for value in boundary_values], dim=0
    ).mean(dim=0).squeeze(-1)
    within_mean = torch.stack(
        [value.mean(dim=(-2, -1)) for value in within_values], dim=0
    ).mean(dim=0).squeeze(-1)
    ratio = boundary_mean / within_mean.clamp_min(epsilon)
    return ratio, boundary_mean


def extract_spatial_artifact_features(
    images: Tensor,
    *,
    config: SpatialArtifactConfig | None = None,
) -> SpatialArtifactFeatures:
    """Extract deterministic spatial descriptor vectors from a float batch."""

    active = config or SpatialArtifactConfig()
    if not isinstance(active, SpatialArtifactConfig):
        raise ValueError("config must be a SpatialArtifactConfig or None")
    batch = _validate_images(images)
    gray = _grayscale(batch)

    vectors: dict[str, tuple[Tensor, ...]] = {}
    maps: dict[str, Tensor] = {}
    summary: dict[str, Any] = {
        "status": "COMPLETED",
        "config": active.to_dict(),
        "descriptors": {},
        "claim_boundary": (
            "Descriptors are statistical summaries only. They are not proof of "
            "manipulation, exact localization or a specific manipulation method."
        ),
    }

    for feature in active.features:
        if feature == "texture_inconsistency":
            mean, std = _texture_inconsistency(gray, active.patch_size)
            vectors[feature] = (mean, std)
            summary["descriptors"][feature] = {
                "mean": _round_list(mean),
                "std": _round_list(std),
            }
        elif feature == "boundary_artifact":
            mean, high = _boundary_artifact(gray, active.epsilon)
            vectors[feature] = (mean, high)
            summary["descriptors"][feature] = {
                "mean": _round_list(mean),
                "p95": _round_list(high),
            }
        elif feature == "resampling_pattern":
            mean, std = _resampling_pattern(gray)
            vectors[feature] = (mean, std)
            summary["descriptors"][feature] = {
                "mean": _round_list(mean),
                "std": _round_list(std),
            }
        elif feature == "compression_artifact":
            ratio, boundary_mean = _compression_artifact(
                gray, active.block_size, active.epsilon
            )
            vectors[feature] = (ratio, boundary_mean)
            summary["descriptors"][feature] = {
                "boundary_ratio": _round_list(ratio),
                "boundary_mean": _round_list(boundary_mean),
            }

    columns = [value for feature in active.features for value in vectors[feature]]
    feature_vector = torch.stack(columns, dim=1)
    return SpatialArtifactFeatures(
        feature_vector=feature_vector,
        summary=summary,
        maps=maps,
    )


def spatial_feature_names(config: SpatialArtifactConfig | None = None) -> tuple[str, ...]:
    """Return deterministic column names for ``feature_vector``."""

    active = config or SpatialArtifactConfig()
    mapping = {
        "texture_inconsistency": ("texture_mean", "texture_std"),
        "boundary_artifact": ("boundary_mean", "boundary_p95"),
        "resampling_pattern": ("resampling_mean", "resampling_std"),
        "compression_artifact": ("compression_ratio", "compression_boundary_mean"),
    }
    return tuple(name for feature in active.features for name in mapping[feature])


__all__ = [
    "SPATIAL_FEATURES",
    "SpatialArtifactConfig",
    "SpatialArtifactFeatures",
    "extract_spatial_artifact_features",
    "spatial_feature_names",
]
