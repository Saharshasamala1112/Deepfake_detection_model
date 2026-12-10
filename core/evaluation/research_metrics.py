"""Phase 3K binary classification metrics for research evaluation.

This module extends, without changing, the legacy helpers in ``core.metrics``
and ``core.evaluation.metrics``. Unlike the legacy report, undefined metrics are
returned as ``None`` with an explicit status instead of being coerced to 0.0.

Labels are binary: ``1`` = FAKE (positive class), ``0`` = REAL. Scores are
probabilities in ``[0, 1]``; raw logits must be converted explicitly with
:func:`logits_to_probabilities`.
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from core.evaluation.metrics import pr_auc_score
from core.metrics import roc_auc_score

METRIC_DEFINITIONS_VERSION = "indicdeepguard_metrics_v1"

METRIC_CLAIM_BOUNDARY = (
    "Metrics describe caller-supplied labels and scores for one evaluation set. "
    "They are not evidence of generalization, and a metric is never replaced by "
    "zero when it is undefined."
)

THRESHOLD_METRICS = (
    "accuracy",
    "balanced_accuracy",
    "precision",
    "recall",
    "specificity",
    "negative_predictive_value",
    "f1_score",
    "false_positive_rate",
    "false_negative_rate",
    "matthews_corrcoef",
    "cohens_kappa",
)

RANKING_METRICS = ("roc_auc", "pr_auc")


class MetricError(ValueError):
    """Raised when metric inputs are invalid."""


def logits_to_probabilities(logits: Sequence[float]) -> np.ndarray:
    """Numerically stable sigmoid conversion from raw logits."""

    values = np.asarray(list(logits), dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise MetricError("logits is empty")
    if not np.isfinite(values).all():
        raise MetricError("logits contains non-finite values")
    output = np.empty_like(values)
    positive = values >= 0.0
    output[positive] = 1.0 / (1.0 + np.exp(-values[positive]))
    exp_values = np.exp(values[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return output


def _validate_binary(
    labels: Sequence[int], scores: Sequence[float]
) -> tuple[np.ndarray, np.ndarray]:
    y = np.asarray(list(labels), dtype=np.float64).reshape(-1)
    p = np.asarray(list(scores), dtype=np.float64).reshape(-1)
    if y.size == 0:
        raise MetricError("labels is empty")
    if y.shape != p.shape:
        raise MetricError("labels and scores must have the same length")
    if not np.isin(y, (0.0, 1.0)).all():
        raise MetricError("labels must be binary 0/1 values")
    if not np.isfinite(p).all():
        raise MetricError("scores contains non-finite values")
    if (p < 0.0).any() or (p > 1.0).any():
        raise MetricError(
            "scores must be probabilities in [0, 1]; convert logits explicitly"
        )
    return y, p


def _ratio(numerator: float, denominator: float) -> Optional[float]:
    if denominator == 0:
        return None
    return float(numerator) / float(denominator)


def _rounded(value: Optional[float]) -> Optional[float]:
    return None if value is None else round(float(value), 8)


def matthews_corrcoef(
    labels: Sequence[int], predictions: Sequence[int]
) -> Optional[float]:
    """Matthews correlation coefficient, or None when it is undefined."""

    y, p = _validate_binary(labels, predictions)
    tp = float(np.sum((p == 1) & (y == 1)))
    tn = float(np.sum((p == 0) & (y == 0)))
    fp = float(np.sum((p == 1) & (y == 0)))
    fn = float(np.sum((p == 0) & (y == 1)))
    denominator = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    if denominator == 0.0:
        return None
    return (tp * tn - fp * fn) / denominator


def cohens_kappa(
    labels: Sequence[int], predictions: Sequence[int]
) -> Optional[float]:
    """Cohen's kappa between labels and predictions, or None if undefined."""

    y, p = _validate_binary(labels, predictions)
    total = float(y.size)
    observed = float(np.mean(y == p))
    label_pos = float(np.mean(y == 1))
    pred_pos = float(np.mean(p == 1))
    expected = label_pos * pred_pos + (1.0 - label_pos) * (1.0 - pred_pos)
    if expected >= 1.0:
        return None
    return (observed - expected) / (1.0 - expected)


def binary_classification_metrics(
    labels: Sequence[int],
    scores: Sequence[float],
    *,
    threshold: float = 0.5,
) -> dict[str, Any]:
    """Compute the full Phase 3K binary metric set with explicit undefinedness."""

    if not 0.0 <= float(threshold) <= 1.0:
        raise MetricError("threshold must be in [0, 1]")
    y, p = _validate_binary(labels, scores)
    predictions = (p >= threshold).astype(np.float64)
    tp = int(np.sum((predictions == 1) & (y == 1)))
    tn = int(np.sum((predictions == 0) & (y == 0)))
    fp = int(np.sum((predictions == 1) & (y == 0)))
    fn = int(np.sum((predictions == 0) & (y == 1)))
    positives = int(np.sum(y == 1))
    negatives = int(np.sum(y == 0))

    accuracy = _ratio(tp + tn, y.size)
    sensitivity = _ratio(tp, tp + fn)
    specificity = _ratio(tn, tn + fp)
    precision = _ratio(tp, tp + fp)
    negative_predictive_value = _ratio(tn, tn + fn)
    f1 = (
        _ratio(2.0 * precision * sensitivity, precision + sensitivity)
        if precision is not None and sensitivity is not None
        else None
    )
    balanced_accuracy = (
        (sensitivity + specificity) / 2.0
        if sensitivity is not None and specificity is not None
        else None
    )
    values: dict[str, Optional[float]] = {
        "accuracy": accuracy,
        "balanced_accuracy": balanced_accuracy,
        "precision": precision,
        "recall": sensitivity,
        "specificity": specificity,
        "negative_predictive_value": negative_predictive_value,
        "f1_score": f1,
        "false_positive_rate": _ratio(fp, fp + tn),
        "false_negative_rate": _ratio(fn, fn + tp),
        "matthews_corrcoef": matthews_corrcoef(y, predictions),
        "cohens_kappa": cohens_kappa(y, predictions),
        "roc_auc": roc_auc_score(y, p),
        "pr_auc": pr_auc_score(y, p),
    }
    metrics = {name: _rounded(value) for name, value in values.items()}
    status = {
        name: ("DEFINED" if value is not None else "UNDEFINED")
        for name, value in metrics.items()
    }
    undefined = sorted(name for name, state in status.items() if state == "UNDEFINED")
    return {
        "schema": "indicdeepguard_binary_metrics_v1",
        "metric_definitions_version": METRIC_DEFINITIONS_VERSION,
        "positive_class": "fake (label 1)",
        "threshold": float(threshold),
        "sample_count": int(y.size),
        "class_distribution": {"real": negatives, "fake": positives},
        "confusion_matrix": {
            "true_positive": tp,
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
        },
        "metrics": metrics,
        "metric_status": status,
        "undefined_metrics": undefined,
        "undefined_reasons": {
            name: (
                "A denominator is zero (missing class or no predicted positives)."
                if name in THRESHOLD_METRICS
                else "Both classes are required for ranking metrics."
            )
            for name in undefined
        },
        "threshold_metrics": list(THRESHOLD_METRICS),
        "ranking_metrics": list(RANKING_METRICS),
        "threshold_policy": "caller-supplied; no optimisation on held-out labels",
        "claim_boundary": METRIC_CLAIM_BOUNDARY,
    }


def metric_definitions() -> Mapping[str, str]:
    """Return the metric-definition version and its semantics."""

    return {
        "version": METRIC_DEFINITIONS_VERSION,
        "positive_class": "fake (label 1); higher score means stronger FAKE evidence",
        "threshold_metrics": ", ".join(THRESHOLD_METRICS),
        "ranking_metrics": ", ".join(RANKING_METRICS),
        "undefined_policy": "None with an explicit UNDEFINED status; never 0.0",
        "input_policy": "probabilities in [0,1]; logits must be converted explicitly",
    }


__all__ = [
    "METRIC_CLAIM_BOUNDARY",
    "METRIC_DEFINITIONS_VERSION",
    "RANKING_METRICS",
    "THRESHOLD_METRICS",
    "MetricError",
    "binary_classification_metrics",
    "cohens_kappa",
    "logits_to_probabilities",
    "matthews_corrcoef",
    "metric_definitions",
]
