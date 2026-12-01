"""Deterministic suspicious-region analysis with explicit claim boundaries.

This module divides an image into a fixed pixel-coordinate grid and computes
descriptors for each patch. A resulting ``heuristic_anomaly_score`` is only a
ranking signal for human triage. It is not a manipulation probability, a model
prediction, a validated localization mask or evidence of a specific edit.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from core.interfaces.contracts import EvidenceItem

from .features import (
    CLAIM_BOUNDARY as DESCRIPTOR_CLAIM_BOUNDARY,
    FORENSIC_PREPROCESSING_PROFILE,
    ForensicFeatureConfig,
    as_grayscale_float,
    extract_patch_descriptors,
    feature_keys,
    summarize_patch_descriptors,
)

SUSPICIOUS_REGION_CLAIM_BOUNDARY = (
    "Suspicious regions are deterministic heuristic rankings over patch "
    "descriptors. They are not model-generated localization masks, calibrated "
    "manipulation probabilities, ground-truth annotations or proof of tampering."
)

HEURISTIC_PROVENANCE = "core.forensics.regions:heuristic_patch_grid"

SCORE_METHOD = (
    "per-descriptor min-max normalization across the emitted patch grid, "
    "arithmetic mean over descriptor keys, rounded to 6 decimals"
)


@dataclass(frozen=True)
class PixelRegion:
    """A half-open pixel rectangle ``[x1, x2) x [y1, y2)``."""

    x1: int
    y1: int
    x2: int
    y2: int

    def __post_init__(self) -> None:
        for name in ("x1", "y1", "x2", "y2"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer pixel coordinate")
            if value < 0:
                raise ValueError(f"{name} must be non-negative")
        if self.x2 <= self.x1 or self.y2 <= self.y1:
            raise ValueError("PixelRegion requires x2 > x1 and y2 > y1")

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    def normalized(self, image_width: int, image_height: int) -> tuple[float, float, float, float]:
        """Return ``(x1, y1, x2, y2)`` in ``[0, 1]`` image-relative space."""

        if isinstance(image_width, bool) or not isinstance(image_width, int) or image_width <= 0:
            raise ValueError("image_width must be a positive integer")
        if isinstance(image_height, bool) or not isinstance(image_height, int) or image_height <= 0:
            raise ValueError("image_height must be a positive integer")
        if self.x2 > image_width or self.y2 > image_height:
            raise ValueError("PixelRegion exceeds supplied image boundaries")
        return (
            round(self.x1 / image_width, 8),
            round(self.y1 / image_height, 8),
            round(self.x2 / image_width, 8),
            round(self.y2 / image_height, 8),
        )

    def to_dict(
        self,
        *,
        image_width: int | None = None,
        image_height: int | None = None,
    ) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "x1": self.x1,
            "y1": self.y1,
            "x2": self.x2,
            "y2": self.y2,
            "width": self.width,
            "height": self.height,
            "coordinate_space": "original_pixel",
        }
        if image_width is not None and image_height is not None:
            payload["normalized"] = list(
                self.normalized(image_width, image_height)
            )
        return payload

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "PixelRegion":
        try:
            return cls(
                x1=int(value["x1"]),
                y1=int(value["y1"]),
                x2=int(value["x2"]),
                y2=int(value["y2"]),
            )
        except KeyError as exc:
            raise ValueError(f"region mapping is missing {exc.args[0]}") from exc


@dataclass(frozen=True)
class PatchGridConfig:
    """Deterministic grid and ranking configuration for patch analysis."""

    patch_size: int = 16
    stride: int = 8
    max_regions: int = 256
    top_k: int = 8
    include_partial: bool = False

    def __post_init__(self) -> None:
        for name in ("patch_size", "stride", "max_regions", "top_k"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"{name} must be an integer")
        if self.patch_size < 4:
            raise ValueError("patch_size must be at least 4 pixels")
        if self.stride < 1:
            raise ValueError("stride must be at least 1 pixel")
        if self.stride > self.patch_size:
            raise ValueError("stride must not exceed patch_size")
        if self.max_regions < 1:
            raise ValueError("max_regions must be at least 1")
        if self.top_k < 1:
            raise ValueError("top_k must be at least 1")
        if not isinstance(self.include_partial, bool):
            raise ValueError("include_partial must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "patch_size": self.patch_size,
            "stride": self.stride,
            "max_regions": self.max_regions,
            "top_k": self.top_k,
            "include_partial": self.include_partial,
            "score_method": SCORE_METHOD,
            "provenance": HEURISTIC_PROVENANCE,
        }


def generate_patch_regions(
    height: int,
    width: int,
    config: PatchGridConfig | None = None,
) -> tuple[tuple[PixelRegion, ...], bool]:
    """Return row-major pixel regions and whether ``max_regions`` truncated them."""

    active = config or PatchGridConfig()
    if not isinstance(active, PatchGridConfig):
        raise ValueError("config must be a PatchGridConfig or None")
    if isinstance(height, bool) or not isinstance(height, int) or height <= 0:
        raise ValueError("height must be a positive integer")
    if isinstance(width, bool) or not isinstance(width, int) or width <= 0:
        raise ValueError("width must be a positive integer")

    if not active.include_partial:
        if height < active.patch_size or width < active.patch_size:
            return (), False
        y_starts = range(0, height - active.patch_size + 1, active.stride)
        x_starts = range(0, width - active.patch_size + 1, active.stride)
    else:
        y_starts = range(0, height, active.stride)
        x_starts = range(0, width, active.stride)

    regions: list[PixelRegion] = []
    for y1 in y_starts:
        for x1 in x_starts:
            x2 = min(x1 + active.patch_size, width)
            y2 = min(y1 + active.patch_size, height)
            if x2 - x1 < 4 or y2 - y1 < 4:
                continue
            regions.append(PixelRegion(x1=x1, y1=y1, x2=x2, y2=y2))

    truncated = len(regions) > active.max_regions
    return tuple(regions[: active.max_regions]), truncated


def _normalize_scores(
    descriptors: Sequence[Mapping[str, float]],
    keys: Sequence[str],
) -> list[float]:
    if not descriptors:
        return []
    columns: dict[str, list[float]] = {
        key: [float(item[key]) for item in descriptors] for key in keys
    }
    normalized = np.zeros((len(descriptors), len(keys)), dtype=np.float64)
    for index, key in enumerate(keys):
        values = np.asarray(columns[key], dtype=np.float64)
        minimum = float(values.min())
        maximum = float(values.max())
        spread = maximum - minimum
        if spread > 0.0 and math.isfinite(spread):
            normalized[:, index] = (values - minimum) / spread
    scores = normalized.mean(axis=1)
    return [round(float(value), 6) for value in scores]


def analyze_suspicious_regions(
    image: np.ndarray,
    *,
    grid_config: PatchGridConfig | None = None,
    feature_config: ForensicFeatureConfig | None = None,
) -> dict[str, Any]:
    """Analyze one uint8 RGB/grayscale image on a deterministic patch grid."""

    grid = grid_config or PatchGridConfig()
    features = feature_config or ForensicFeatureConfig()
    gray = as_grayscale_float(image)  # shared validation; coordinates stay original
    height, width = gray.shape

    regions, truncated = generate_patch_regions(height, width, grid)
    result: dict[str, Any] = {
        "status": "COMPLETED",
        "analysis_kind": "heuristic_suspicious_region_analysis",
        "image_height": height,
        "image_width": width,
        "coordinate_space": "original_pixel",
        "preprocessing_profile": FORENSIC_PREPROCESSING_PROFILE,
        "grid_config": grid.to_dict(),
        "feature_config": features.to_dict(),
        "claim_boundary": SUSPICIOUS_REGION_CLAIM_BOUNDARY,
        "descriptor_claim_boundary": DESCRIPTOR_CLAIM_BOUNDARY,
        "provenance": HEURISTIC_PROVENANCE,
        "suspicious_regions": [],
        "patch_descriptor_summary": {},
    }
    if not regions:
        result["status"] = "BLOCKED"
        result["reason"] = (
            "No full patches of at least 4x4 pixels exist for the configured grid."
        )
        return result

    descriptor_list: list[dict[str, float]] = []
    for region in regions:
        patch = image[region.y1 : region.y2, region.x1 : region.x2]
        descriptor_list.append(extract_patch_descriptors(patch, config=features))
    keys = feature_keys(features)
    scores = _normalize_scores(descriptor_list, keys)

    analyses: list[dict[str, Any]] = []
    for index, (region, descriptors, score) in enumerate(
        zip(regions, descriptor_list, scores)
    ):
        analyses.append(
            {
                "patch_id": f"patch_{index:04d}",
                "region": region.to_dict(image_width=width, image_height=height),
                "descriptors": dict(descriptors),
                "heuristic_anomaly_score": score,
                "score_kind": "heuristic_anomaly_score",
                "provenance": HEURISTIC_PROVENANCE,
                "claim_boundary": SUSPICIOUS_REGION_CLAIM_BOUNDARY,
            }
        )

    ranked = sorted(
        analyses,
        key=lambda item: (-float(item["heuristic_anomaly_score"]), item["patch_id"]),
    )
    result["patch_count"] = len(analyses)
    result["grid_truncated"] = truncated
    result["suspicious_regions"] = ranked[: grid.top_k]
    result["patch_descriptor_summary"] = summarize_patch_descriptors(
        descriptor_list, config=features
    )
    return result


def evidence_from_suspicious_regions(
    analysis: Mapping[str, Any],
) -> tuple[EvidenceItem, ...]:
    """Convert heuristic regions into explicitly provenanced evidence items.

    The evidence score remains a heuristic ranking value. ``EvidenceItem`` is
    reused only as the existing typed serialization container; no model or
    ground-truth localization is implied.
    """

    if analysis.get("status") != "COMPLETED":
        return ()
    try:
        width = int(analysis["image_width"])
        height = int(analysis["image_height"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("analysis must contain integer image dimensions") from exc

    items: list[EvidenceItem] = []
    for region_payload in analysis.get("suspicious_regions", ()):
        if not isinstance(region_payload, Mapping):
            raise ValueError("suspicious_regions entries must be mappings")
        region_info = region_payload.get("region")
        if not isinstance(region_info, Mapping):
            raise ValueError("suspicious region entry is missing its region mapping")
        region = PixelRegion.from_mapping(region_info)
        score = float(region_payload["heuristic_anomaly_score"])
        if not 0.0 <= score <= 1.0:
            raise ValueError("heuristic_anomaly_score must be between 0 and 1")
        normalized = region.normalized(width, height)
        items.append(
            EvidenceItem(
                kind="suspicious_region",
                modality="image",
                description=(
                    "Heuristic patch anomaly ranking for review; not a model-generated "
                    "mask, manipulation probability or validated localization."
                ),
                score=score,
                region=normalized,
                provenance=HEURISTIC_PROVENANCE,
            )
        )
    return tuple(items)


__all__ = [
    "HEURISTIC_PROVENANCE",
    "SCORE_METHOD",
    "SUSPICIOUS_REGION_CLAIM_BOUNDARY",
    "PatchGridConfig",
    "PixelRegion",
    "analyze_suspicious_regions",
    "evidence_from_suspicious_regions",
    "generate_patch_regions",
]
