"""Dependency-free binary classification metrics."""

from __future__ import annotations

from typing import Dict, Iterable, Optional, Sequence

import numpy as np


def _to_1d_float(values: Iterable[float], name: str) -> np.ndarray:
    array = np.asarray(list(values), dtype=np.float64).reshape(-1)
    if array.size == 0:
        raise ValueError(f"{name} is empty")
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains non-finite values")
    return array


def roc_auc_score(labels: Sequence[int], probabilities: Sequence[float]) -> Optional[float]:
    """Compute binary ROC-AUC with average ranks for ties.

    Returns None when one of the classes is absent, because ROC-AUC is not
    defined in that case.
    """

    y = _to_1d_float(labels, "labels")
    scores = _to_1d_float(probabilities, "probabilities")
    if y.shape != scores.shape:
        raise ValueError("labels and probabilities must have the same length")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be binary 0/1 values")
    if (scores < 0.0).any() or (scores > 1.0).any():
        raise ValueError("probabilities must be between 0 and 1")

    n_positive = int(np.sum(y == 1.0))
    n_negative = int(np.sum(y == 0.0))
    if n_positive == 0 or n_negative == 0:
        return None

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(scores.size, dtype=np.float64)
    start = 0
    while start < scores.size:
        end = start + 1
        while end < scores.size and sorted_scores[end] == sorted_scores[start]:
            end += 1
        average_rank = (start + 1 + end) / 2.0
        ranks[order[start:end]] = average_rank
        start = end

    positive_rank_sum = float(np.sum(ranks[y == 1.0]))
    auc = (
        positive_rank_sum - n_positive * (n_positive + 1) / 2.0
    ) / (n_positive * n_negative)
    return float(auc)


def binary_metrics(
    labels: Sequence[int],
    fake_probabilities: Sequence[float],
    threshold: float = 0.5,
) -> Dict[str, object]:
    """Compute a complete, JSON-safe binary classification report."""

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")

    y = _to_1d_float(labels, "labels")
    probs = _to_1d_float(fake_probabilities, "fake_probabilities")
    if y.shape != probs.shape:
        raise ValueError("labels and fake_probabilities must have the same length")
    if not np.isin(y, (0.0, 1.0)).all():
        raise ValueError("labels must be binary 0/1 values")
    if (probs < 0.0).any() or (probs > 1.0).any():
        raise ValueError("fake_probabilities must be between 0 and 1")

    predictions = (probs >= threshold).astype(np.float64)
    tp = int(np.sum((predictions == 1.0) & (y == 1.0)))
    tn = int(np.sum((predictions == 0.0) & (y == 0.0)))
    fp = int(np.sum((predictions == 1.0) & (y == 0.0)))
    fn = int(np.sum((predictions == 0.0) & (y == 1.0)))

    accuracy = (tp + tn) / y.size
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    specificity = tn / (tn + fp) if (tn + fp) else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if (precision + recall) > 0
        else 0.0
    )

    return {
        "sample_count": int(y.size),
        "threshold": float(threshold),
        "class_distribution": {
            "real": int(np.sum(y == 0.0)),
            "fake": int(np.sum(y == 1.0)),
        },
        "confusion_matrix": {
            "true_negative": tn,
            "false_positive": fp,
            "false_negative": fn,
            "true_positive": tp,
        },
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "sensitivity": float(recall),
        "specificity": float(specificity),
        "f1_score": float(f1),
        "roc_auc": roc_auc_score(y, probs),
    }


__all__ = ["binary_metrics", "roc_auc_score"]
