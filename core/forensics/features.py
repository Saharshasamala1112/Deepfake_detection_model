"""Deterministic frequency-spatial forensic feature analysis.

This module organizes two levels of analysis:

1. whole-image FFT/DCT and spatial descriptors from the existing Phase 3B
   ``core.visual`` extractors;
2. small deterministic descriptors for individual pixel patches.

Every value is a statistical descriptor. Nothing here is a trained detector, a
REAL/FAKE probability, a manipulation mask or proof of manipulation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import numpy as np
from torch import Tensor

from core.visual import (
    FrequencyFeatureConfig,
    SpatialArtifactConfig,
    extract_frequency_features,
    extract_spatial_artifact_features,
    frequency_feature_names,
    spatial_feature_names,
)

FORENSIC_PREPROCESSING_PROFILE = (
    "core.forensics: uint8 RGB/grayscale -> grayscale float64 in [0,1]; "
    "no resize; coordinates remain in original pixel space"
)

FORENSIC_FEATURES = (
    "texture_inconsistency",
    "boundary_artifact",
    "resampling_artifact",
    "frequency_anomaly",
    "compression_inconsistency",
    "local_discontinuity",
)

FEATURE_KEYS: Mapping[str, tuple[str, ...]] = {
    "texture_inconsistency": ("texture_mean", "texture_std"),
    "boundary_artifact": ("boundary_ratio", "boundary_mean"),
    "resampling_artifact": ("resampling_mean", "resampling_std"),
    "frequency_anomaly": ("high_frequency_ratio", "spectral_spread"),
    "compression_inconsistency": ("compression_ratio", "compression_boundary_mean"),
    "local_discontinuity": ("local_discontinuity_ratio", "max_mean_jump"),
}

CLAIM_BOUNDARY = (
    "Forensic descriptors are heuristic statistical summaries. They are not "
    "model predictions, calibrated uncertainty, verified manipulation evidence, "
    "learned localization masks or proof of a specific manipulation method."
)


@dataclass(frozen=True)
class ForensicFeatureConfig:
    """Configuration for deterministic per-patch forensic descriptors."""

    features: tuple[str, ...] = FORENSIC_FEATURES
    block_size: int = 8
    high_frequency_cutoff: float = 0.25
    epsilon: float = 1e-6
    round_digits: int = 8
    frequency_config: FrequencyFeatureConfig = field(
        default_factory=FrequencyFeatureConfig
    )
    spatial_config: SpatialArtifactConfig = field(default_factory=SpatialArtifactConfig)

    def __post_init__(self) -> None:
        if isinstance(self.features, str):
            raise ValueError("features must be a sequence of feature names")
        features = tuple(self.features)
        if not features:
            raise ValueError("at least one forensic feature is required")
        unknown = [name for name in features if name not in FORENSIC_FEATURES]
        if unknown:
            raise ValueError(
                "unknown forensic feature(s): " + ", ".join(sorted(set(unknown)))
            )
        if len(set(features)) != len(features):
            raise ValueError("forensic features must be unique")
        object.__setattr__(self, "features", features)

        if isinstance(self.block_size, bool) or not isinstance(self.block_size, int):
            raise ValueError("block_size must be an integer")
        if self.block_size < 2:
            raise ValueError("block_size must be at least 2")
        for name in ("high_frequency_cutoff", "epsilon"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a positive number")
            if not math.isfinite(float(value)) or not 0.0 < float(value) < 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
            object.__setattr__(self, name, float(value))
        if isinstance(self.round_digits, bool) or not isinstance(self.round_digits, int):
            raise ValueError("round_digits must be an integer")
        if not 0 <= self.round_digits <= 12:
            raise ValueError("round_digits must be between 0 and 12")
        if not isinstance(self.frequency_config, FrequencyFeatureConfig):
            raise ValueError("frequency_config must be a FrequencyFeatureConfig")
        if not isinstance(self.spatial_config, SpatialArtifactConfig):
            raise ValueError("spatial_config must be a SpatialArtifactConfig")

    def to_dict(self) -> dict[str, Any]:
        return {
            "features": list(self.features),
            "block_size": self.block_size,
            "high_frequency_cutoff": self.high_frequency_cutoff,
            "epsilon": self.epsilon,
            "round_digits": self.round_digits,
            "preprocessing_profile": FORENSIC_PREPROCESSING_PROFILE,
            "frequency_config": self.frequency_config.to_dict(),
            "spatial_config": self.spatial_config.to_dict(),
        }


def feature_keys(config: ForensicFeatureConfig | None = None) -> tuple[str, ...]:
    """Return deterministic descriptor keys for the configured features."""

    active = config or ForensicFeatureConfig()
    return tuple(key for feature in active.features for key in FEATURE_KEYS[feature])


def as_grayscale_float(image: np.ndarray) -> np.ndarray:
    """Validate an image and return grayscale float64 in ``[0, 1]``.

    Accepted inputs are ``uint8`` arrays shaped ``(H, W)`` or ``(H, W, 3)``.
    No resize, interpolation or label inference occurs.
    """

    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image pixels must be uint8")
    if image.ndim == 2:
        gray = image
    elif image.ndim == 3 and image.shape[2] == 3:
        weights = np.asarray([0.299, 0.587, 0.114], dtype=np.float64)
        gray = np.tensordot(image.astype(np.float64), weights, axes=([2], [0]))
    else:
        raise ValueError("image must be shaped (H, W) or (H, W, 3)")
    if gray.shape[0] < 4 or gray.shape[1] < 4:
        raise ValueError("forensic features require an image of at least 4x4 pixels")
    return np.clip(gray / 255.0, 0.0, 1.0)


def _round(value: float, digits: int) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("descriptor produced a non-finite value")
    return round(number, digits)


def _gradient_magnitude(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, ((1, 1), (1, 1)), mode="edge")
    dx = padded[1:-1, 2:] - padded[1:-1, :-2]
    dy = padded[2:, 1:-1] - padded[:-2, 1:-1]
    return np.sqrt(dx * dx + dy * dy)


def _laplacian_magnitude(gray: np.ndarray) -> np.ndarray:
    padded = np.pad(gray, 1, mode="edge")
    laplacian = (
        padded[:-2, 1:-1]
        + padded[2:, 1:-1]
        + padded[1:-1, :-2]
        + padded[1:-1, 2:]
        - 4.0 * gray
    )
    return np.abs(laplacian)


def _texture_inconsistency(gray: np.ndarray) -> tuple[float, float]:
    values = _laplacian_magnitude(gray)
    return float(values.mean()), float(values.std())


def _boundary_artifact(gray: np.ndarray, epsilon: float) -> tuple[float, float]:
    gradient = _gradient_magnitude(gray)
    height, width = gradient.shape
    band = np.zeros_like(gradient, dtype=bool)
    band[:2, :] = True
    band[-2:, :] = True
    band[:, :2] = True
    band[:, -2:] = True
    boundary = float(gradient[band].mean())
    interior = float(gradient[~band].mean()) if bool((~band).any()) else 0.0
    return boundary / max(interior, epsilon), boundary


def _resampling_artifact(gray: np.ndarray) -> tuple[float, float]:
    even_h = gray.shape[0] - gray.shape[0] % 2
    even_w = gray.shape[1] - gray.shape[1] % 2
    cropped = gray[:even_h, :even_w]
    small = cropped.reshape(even_h // 2, 2, even_w // 2, 2).mean(axis=(1, 3))
    reconstructed = np.repeat(np.repeat(small, 2, axis=0), 2, axis=1)
    residual = np.abs(cropped - reconstructed)
    return float(residual.mean()), float(residual.std())


def _frequency_anomaly(gray: np.ndarray, cutoff: float, epsilon: float) -> tuple[float, float]:
    spectrum = np.fft.fftshift(np.fft.fft2(gray, norm="ortho"))
    magnitude = np.abs(spectrum)
    rows = np.arange(gray.shape[0]) - gray.shape[0] // 2
    cols = np.arange(gray.shape[1]) - gray.shape[1] // 2
    radius = np.sqrt(rows[:, None] ** 2 + cols[None, :] ** 2)
    high = radius > cutoff * float(max(gray.shape))
    high_energy = float(magnitude[high].mean())
    total_energy = float(magnitude.mean())
    spread = float(magnitude.std() / max(total_energy, epsilon))
    return high_energy / max(total_energy, epsilon), spread


def _compression_inconsistency(
    gray: np.ndarray, block_size: int, epsilon: float
) -> tuple[float, float]:
    gradient = _gradient_magnitude(gray)
    columns = np.arange(gradient.shape[1])
    rows = np.arange(gradient.shape[0])
    # The central-difference map has the same shape as the image. A boundary
    # after pixel i is represented at index i, so select i where i+1 is a
    # multiple of block_size. This keeps 8x8 patches valid with block_size=8.
    column_boundary = (columns + 1) % block_size == 0
    row_boundary = (rows + 1) % block_size == 0
    values: list[float] = []
    within: list[float] = []
    if bool(column_boundary.any()):
        values.append(float(gradient[:, column_boundary].mean()))
    if bool((~column_boundary).any()):
        within.append(float(gradient[:, ~column_boundary].mean()))
    if bool(row_boundary.any()):
        values.append(float(gradient[row_boundary, :].mean()))
    if bool((~row_boundary).any()):
        within.append(float(gradient[~row_boundary, :].mean()))
    if not values or not within:
        raise ValueError("image is too small for block-boundary statistics")
    boundary_mean = float(np.mean(values))
    return boundary_mean / max(float(np.mean(within)), epsilon), boundary_mean


def _local_discontinuity(gray: np.ndarray, epsilon: float) -> tuple[float, float]:
    row_means = gray.mean(axis=1)
    column_means = gray.mean(axis=0)
    jumps = np.abs(np.diff(gray, axis=0)).mean(axis=1)
    column_jumps = np.abs(np.diff(gray, axis=1)).mean(axis=0)
    all_jumps = np.concatenate([jumps, column_jumps])
    maximum = float(max(float(np.max(np.abs(np.diff(row_means)))),
                        float(np.max(np.abs(np.diff(column_means))))))
    return maximum / max(float(all_jumps.mean()), epsilon), maximum


def extract_patch_descriptors(
    image: np.ndarray,
    *,
    config: ForensicFeatureConfig | None = None,
) -> dict[str, float]:
    """Compute deterministic descriptors for one RGB/gray pixel patch."""

    active = config or ForensicFeatureConfig()
    gray = as_grayscale_float(image)
    values: dict[str, float] = {}
    for feature in active.features:
        if feature == "texture_inconsistency":
            pair = _texture_inconsistency(gray)
        elif feature == "boundary_artifact":
            pair = _boundary_artifact(gray, active.epsilon)
        elif feature == "resampling_artifact":
            pair = _resampling_artifact(gray)
        elif feature == "frequency_anomaly":
            pair = _frequency_anomaly(gray, active.high_frequency_cutoff, active.epsilon)
        elif feature == "compression_inconsistency":
            pair = _compression_inconsistency(gray, active.block_size, active.epsilon)
        else:
            pair = _local_discontinuity(gray, active.epsilon)
        for key, value in zip(FEATURE_KEYS[feature], pair):
            values[key] = _round(value, active.round_digits)
    return values


def summarize_patch_descriptors(
    descriptors: Sequence[Mapping[str, float]],
    *,
    config: ForensicFeatureConfig | None = None,
) -> dict[str, Any]:
    """Aggregate per-patch descriptors without turning them into decisions."""

    active = config or ForensicFeatureConfig()
    keys = feature_keys(active)
    summary: dict[str, Any] = {
        "status": "COMPLETED",
        "patch_count": len(descriptors),
        "features": {},
        "claim_boundary": CLAIM_BOUNDARY,
    }
    if not descriptors:
        summary["status"] = "BLOCKED"
        summary["reason"] = "No patches were supplied"
        return summary
    for key in keys:
        column = [float(item[key]) for item in descriptors]
        summary["features"][key] = {
            "mean": _round(float(np.mean(column)), active.round_digits),
            "std": _round(float(np.std(column)), active.round_digits),
            "min": _round(float(np.min(column)), active.round_digits),
            "max": _round(float(np.max(column)), active.round_digits),
        }
    return summary


def batch_forensic_descriptors(
    images: Tensor,
    *,
    frequency_config: FrequencyFeatureConfig | None = None,
    spatial_config: SpatialArtifactConfig | None = None,
) -> dict[str, Any]:
    """Organize existing whole-image frequency and spatial descriptors."""

    frequency = extract_frequency_features(images, config=frequency_config)
    spatial = extract_spatial_artifact_features(images, config=spatial_config)
    return {
        "status": "COMPLETED",
        "analysis_kind": "frequency_spatial_forensic_descriptors",
        "frequency": frequency.to_dict(),
        "spatial": spatial.to_dict(),
        "feature_names": {
            "frequency": list(frequency_feature_names(frequency_config)),
            "spatial": list(spatial_feature_names(spatial_config)),
        },
        "claim_boundary": CLAIM_BOUNDARY,
    }


__all__ = [
    "CLAIM_BOUNDARY",
    "FEATURE_KEYS",
    "FORENSIC_FEATURES",
    "FORENSIC_PREPROCESSING_PROFILE",
    "ForensicFeatureConfig",
    "as_grayscale_float",
    "batch_forensic_descriptors",
    "extract_patch_descriptors",
    "feature_keys",
    "summarize_patch_descriptors",
]
