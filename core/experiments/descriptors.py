"""Descriptive analysis of frequency and spatial forensic features.

These functions report distributions and single-feature separation for caller-
supplied tensors and labels. They do not train a classifier, do not emit a
detection decision and do not establish manipulation evidence.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor

from core.metrics import binary_metrics, roc_auc_score
from core.visual import (
    FrequencyFeatureConfig,
    SpatialArtifactConfig,
    extract_frequency_features,
    extract_spatial_artifact_features,
    frequency_feature_names,
    spatial_feature_names,
)

_DESCRIPTOR_BOUNDARY = (
    "Descriptors are statistical summaries of caller-supplied tensors. They are "
    "not trained classifiers, predictions, proof of manipulation, localization "
    "or validated robustness results."
)


def _prepare(
    features: Tensor, labels: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    if not isinstance(features, Tensor):
        raise TypeError("features must be a torch.Tensor")
    if features.ndim != 2 or features.shape[0] == 0 or features.shape[1] == 0:
        raise ValueError("features must have shape (samples, features)")
    if not torch.isfinite(features).all():
        raise ValueError("features must contain only finite values")
    y = np.asarray(list(labels), dtype=np.int64)
    if y.size != features.shape[0]:
        raise ValueError("labels and features must have the same sample count")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("labels must be binary 0 (real) or 1 (fake)")
    return features.detach().cpu().numpy().astype(np.float64), y


def analyze_descriptor_features(
    features: Tensor,
    labels: Sequence[int],
    *,
    feature_names: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Report per-descriptor distributions and single-feature rank separation."""

    matrix, y = _prepare(features, labels)
    count, width = matrix.shape
    names = tuple(str(name) for name in feature_names) if feature_names else tuple(
        f"feature_{index}" for index in range(width)
    )
    if len(names) != width:
        raise ValueError("feature_names length must match feature columns")

    results: list[dict[str, Any]] = []
    for index in range(width):
        column = matrix[:, index]
        real = column[y == 0]
        fake = column[y == 1]
        real_mean = float(real.mean()) if real.size else None
        fake_mean = float(fake.mean()) if fake.size else None
        real_std = float(real.std()) if real.size > 1 else 0.0
        fake_std = float(fake.std()) if fake.size > 1 else 0.0
        pooled = ((real_std**2 + fake_std**2) / 2.0) ** 0.5
        difference = (
            (fake_mean - real_mean) / pooled
            if real_mean is not None and fake_mean is not None and pooled > 0.0
            else None
        )
        minimum = float(column.min())
        maximum = float(column.max())
        if maximum > minimum:
            normalized = (column - minimum) / (maximum - minimum)
            auc = roc_auc_score(y.tolist(), normalized.tolist())
        else:
            auc = None
        results.append(
            {
                "name": names[index],
                "real_count": int(real.size),
                "fake_count": int(fake.size),
                "real_mean": None if real_mean is None else round(real_mean, 8),
                "fake_mean": None if fake_mean is None else round(fake_mean, 8),
                "real_std": round(real_std, 8),
                "fake_std": round(fake_std, 8),
                "standardized_mean_difference": (
                    None if difference is None else round(difference, 8)
                ),
                "single_feature_roc_auc": None if auc is None else round(auc, 8),
                "distinct_value_count": int(np.unique(column).size),
            }
        )

    return {
        "status": "COMPLETED",
        "analysis_kind": "descriptor_distribution",
        "sample_count": int(count),
        "feature_count": int(width),
        "features": results,
        "claim_boundary": _DESCRIPTOR_BOUNDARY,
    }


def frequency_descriptor_report(
    images: Tensor,
    labels: Sequence[int],
    *,
    config: FrequencyFeatureConfig | None = None,
) -> dict[str, Any]:
    """Analyze FFT/DCT/high-frequency descriptors for supplied labels."""

    features = extract_frequency_features(images, config=config)
    report = analyze_descriptor_features(
        features.feature_vector,
        labels,
        feature_names=frequency_feature_names(config),
    )
    report["analysis_kind"] = "frequency_descriptor_distribution"
    report["extractor_summary"] = features.summary
    return report


def spatial_descriptor_report(
    images: Tensor,
    labels: Sequence[int],
    *,
    config: SpatialArtifactConfig | None = None,
) -> dict[str, Any]:
    """Analyze texture/boundary/resampling/compression descriptors."""

    features = extract_spatial_artifact_features(images, config=config)
    report = analyze_descriptor_features(
        features.feature_vector,
        labels,
        feature_names=spatial_feature_names(config),
    )
    report["analysis_kind"] = "spatial_descriptor_distribution"
    report["extractor_summary"] = features.summary
    return report


def score_delta_report(
    reference_scores: Sequence[float],
    perturbed_scores: Sequence[float],
    labels: Sequence[int],
    *,
    perturbation: str,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compare supplied score sets under one named perturbation.

    No perturbation is generated here: both score sets must come from the
    caller's own controlled experiment.
    """

    if not isinstance(perturbation, str) or not perturbation.strip():
        raise ValueError("perturbation must be a named non-empty string")
    if len(list(reference_scores)) != len(list(perturbed_scores)):
        raise ValueError("reference and perturbed score counts must match")
    reference = binary_metrics(labels, reference_scores, threshold=threshold)
    perturbed = binary_metrics(labels, perturbed_scores, threshold=threshold)
    return {
        "status": "COMPLETED",
        "analysis_kind": "score_delta",
        "perturbation": perturbation,
        "threshold": float(threshold),
        "reference": reference,
        "perturbed": perturbed,
        "accuracy_delta": round(
            float(perturbed["accuracy"]) - float(reference["accuracy"]), 8
        ),
        "roc_auc_delta": (
            None
            if reference["roc_auc"] is None or perturbed["roc_auc"] is None
            else round(float(perturbed["roc_auc"]) - float(reference["roc_auc"]), 8)
        ),
        "claim_boundary": (
            "A single supplied score comparison is descriptive. Robustness, "
            "compression sensitivity and resize sensitivity require repeated "
            "controlled experiments on eligible data before any claim."
        ),
    }


__all__ = [
    "analyze_descriptor_features",
    "frequency_descriptor_report",
    "score_delta_report",
    "spatial_descriptor_report",
]
