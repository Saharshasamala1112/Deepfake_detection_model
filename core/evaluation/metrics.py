"""Research-evaluation metrics with explicit software/test separation.

All functions operate on caller-supplied labels and probabilities. No metric is
produced from synthetic fixtures unless the caller explicitly marks the report
as a software test.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from core.metrics import binary_metrics


@dataclass(frozen=True)
class EvaluationSample:
    sample_id: str
    label: int
    fake_probability: float
    manipulation_type: str = "UNKNOWN"
    dataset_source: str = "UNKNOWN"

    def __post_init__(self) -> None:
        if not isinstance(self.sample_id, str) or not self.sample_id.strip():
            raise ValueError("sample_id must be a non-empty string")
        if isinstance(self.label, bool) or self.label not in (0, 1):
            raise ValueError("label must be 0 (real) or 1 (fake)")
        if (
            isinstance(self.fake_probability, bool)
            or not isinstance(self.fake_probability, (int, float))
            or not math.isfinite(float(self.fake_probability))
            or not 0.0 <= float(self.fake_probability) <= 1.0
        ):
            raise ValueError("fake_probability must be a finite number between 0 and 1")
        object.__setattr__(self, "fake_probability", float(self.fake_probability))
        for name in ("manipulation_type", "dataset_source"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "sample_id": self.sample_id,
            "label": self.label,
            "fake_probability": self.fake_probability,
            "manipulation_type": self.manipulation_type,
            "dataset_source": self.dataset_source,
        }


def _arrays(samples: Sequence[EvaluationSample]) -> tuple[np.ndarray, np.ndarray]:
    for sample in samples:
        if not isinstance(sample, EvaluationSample):
            raise TypeError("samples must contain EvaluationSample instances")
    labels = np.asarray([sample.label for sample in samples], dtype=np.int64)
    probabilities = np.asarray(
        [sample.fake_probability for sample in samples], dtype=np.float64
    )
    return labels, probabilities


def pr_auc_score(labels: Sequence[int], probabilities: Sequence[float]) -> float | None:
    """Compute PR-AUC with a simple deterministic threshold sweep.

    Returns None when the positive class is absent because PR-AUC is undefined
    in that case.
    """

    y = np.asarray(list(labels), dtype=np.int64)
    scores = np.asarray(list(probabilities), dtype=np.float64)
    if y.shape != scores.shape:
        raise ValueError("labels and probabilities must have the same length")
    positives = int(np.sum(y == 1))
    if positives == 0:
        return None

    order = np.argsort(-scores, kind="mergesort")
    sorted_scores = scores[order]
    sorted_labels = y[order]
    thresholds = np.unique(sorted_scores)[::-1]

    curve: list[tuple[float, float]] = []
    for threshold in thresholds:
        selected = sorted_scores >= threshold
        true_positive = int(np.sum(sorted_labels[selected] == 1))
        false_positive = int(np.sum(sorted_labels[selected] == 0))
        precision = (
            true_positive / (true_positive + false_positive)
            if (true_positive + false_positive)
            else 0.0
        )
        curve.append((true_positive / positives, precision))

    # Use the non-increasing precision envelope so extra negatives at the same
    # recall cannot lower a perfect ranking's PR-AUC.
    envelope: list[tuple[float, float]] = []
    best_precision = 0.0
    for recall, precision in sorted(curve, key=lambda point: point[0]):
        best_precision = max(best_precision, precision)
        envelope.append((recall, best_precision))

    recalls = np.asarray([0.0] + [point[0] for point in envelope], dtype=np.float64)
    precisions = np.asarray([1.0] + [point[1] for point in envelope], dtype=np.float64)
    integrate = getattr(np, "trapezoid", None) or np.trapz
    return float(integrate(precisions, recalls))


def calibration_analysis(
    labels: Sequence[int], probabilities: Sequence[float], bins: int = 10
) -> dict[str, Any]:
    """Compute Brier score and equal-width expected calibration error."""

    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 2:
        raise ValueError("bins must be an integer of at least 2")
    y = np.asarray(list(labels), dtype=np.float64)
    scores = np.asarray(list(probabilities), dtype=np.float64)
    if y.shape != scores.shape:
        raise ValueError("labels and probabilities must have the same length")
    if scores.size == 0:
        raise ValueError("calibration analysis requires at least one sample")

    brier = float(np.mean((scores - y) ** 2))
    edges = np.linspace(0.0, 1.0, bins + 1)
    total = float(scores.size)
    expected_error = 0.0
    bin_details: list[dict[str, Any]] = []
    for index in range(bins):
        lower = edges[index]
        upper = edges[index + 1]
        mask = (scores >= lower) & (scores < upper if index < bins - 1 else scores <= upper)
        count = int(np.sum(mask))
        if count == 0:
            bin_details.append(
                {"bin": index, "count": 0, "mean_prediction": None, "observed_rate": None}
            )
            continue
        mean_prediction = float(np.mean(scores[mask]))
        observed_rate = float(np.mean(y[mask]))
        expected_error += (count / total) * abs(mean_prediction - observed_rate)
        bin_details.append(
            {
                "bin": index,
                "count": count,
                "mean_prediction": round(mean_prediction, 8),
                "observed_rate": round(observed_rate, 8),
            }
        )
    return {
        "brier_score": round(brier, 8),
        "expected_calibration_error": round(float(expected_error), 8),
        "mean_predicted_probability": round(float(np.mean(scores)), 8),
        "observed_positive_rate": round(float(np.mean(y)), 8),
        "bins": bin_details,
        "claim_boundary": "Raw sigmoid outputs are not calibrated probabilities.",
    }


def threshold_analysis(samples: Sequence[EvaluationSample]) -> dict[str, Any]:
    """Describe operating points without selecting a test-set threshold."""

    labels = [sample.label for sample in samples]
    probabilities = [sample.fake_probability for sample in samples]
    candidates = sorted(
        set([round(value, 8) for value in probabilities] + [0.0, 0.25, 0.5, 0.75, 1.0])
    )
    observations: list[dict[str, Any]] = []
    for threshold in candidates:
        metrics = binary_metrics(labels, probabilities, threshold=threshold)
        observations.append(
            {
                "threshold": threshold,
                "accuracy": metrics["accuracy"],
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1_score": metrics["f1_score"],
                "false_positive": metrics["confusion_matrix"]["false_positive"],
                "false_negative": metrics["confusion_matrix"]["false_negative"],
            }
        )
    best = max(observations, key=lambda item: (item["f1_score"], -item["threshold"]))
    return {
        "observations": observations,
        "highest_descriptive_f1": best,
        "claim_boundary": (
            "Descriptive only. Choosing this threshold on the held-out test set "
            "would leak test information; thresholds must be frozen on validation data."
        ),
    }


def _group_metrics(samples: Sequence[EvaluationSample], attribute: str) -> dict[str, Any]:
    groups: dict[str, list[EvaluationSample]] = {}
    for sample in samples:
        groups.setdefault(getattr(sample, attribute), []).append(sample)
    result: dict[str, Any] = {}
    for name in sorted(groups):
        group = groups[name]
        labels = [sample.label for sample in group]
        probabilities = [sample.fake_probability for sample in group]
        metrics = binary_metrics(labels, probabilities, threshold=0.5)
        result[name] = {
            "sample_count": metrics["sample_count"],
            "class_distribution": metrics["class_distribution"],
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1_score": metrics["f1_score"],
            "roc_auc": metrics["roc_auc"],
            "pr_auc": pr_auc_score(labels, probabilities),
        }
    return result


def error_analysis(
    samples: Sequence[EvaluationSample], *, threshold: float = 0.5, limit: int = 50
) -> dict[str, Any]:
    """List opaque sample IDs for false positives and false negatives."""

    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError("limit must be a non-negative integer")
    false_positive: list[str] = []
    false_negative: list[str] = []
    by_manipulation: dict[str, dict[str, int]] = {}
    for sample in samples:
        predicted_positive = sample.fake_probability >= threshold
        is_error = predicted_positive != bool(sample.label)
        if not is_error:
            continue
        bucket = by_manipulation.setdefault(
            sample.manipulation_type, {"false_positive": 0, "false_negative": 0}
        )
        if predicted_positive:
            false_positive.append(sample.sample_id)
            bucket["false_positive"] += 1
        else:
            false_negative.append(sample.sample_id)
            bucket["false_negative"] += 1
    return {
        "false_positive_count": len(false_positive),
        "false_negative_count": len(false_negative),
        "false_positive_sample_ids": false_positive[:limit],
        "false_negative_sample_ids": false_negative[:limit],
        "by_manipulation": dict(sorted(by_manipulation.items())),
        "claim_boundary": "Sample IDs are opaque tokens; no raw personal data is reported.",
    }


def compute_visual_metrics(
    samples: Sequence[EvaluationSample], *, threshold: float = 0.5
) -> dict[str, Any]:
    """Compute the complete metric set for a non-empty sample collection."""

    if not samples:
        raise ValueError("compute_visual_metrics requires at least one sample")
    labels, probabilities = _arrays(samples)
    base = binary_metrics(labels.tolist(), probabilities.tolist(), threshold=threshold)
    base["pr_auc"] = pr_auc_score(labels, probabilities)
    base["calibration"] = calibration_analysis(labels, probabilities)
    base["confusion_matrix"] = dict(base["confusion_matrix"])
    return base


def build_evaluation_report(
    samples: Sequence[EvaluationSample],
    *,
    experiment_id: str,
    model_id: str,
    checkpoint_path: str | None,
    split_name: str,
    threshold: float = 0.5,
    software_test: bool = False,
) -> dict[str, Any]:
    """Assemble a JSON-safe report with explicit claim boundaries."""

    if not isinstance(experiment_id, str) or not experiment_id.strip():
        raise ValueError("experiment_id must be a non-empty string")
    if not isinstance(model_id, str) or not model_id.strip():
        raise ValueError("model_id must be a non-empty string")
    if not isinstance(split_name, str) or not split_name.strip():
        raise ValueError("split_name must be a non-empty string")
    if not isinstance(software_test, bool):
        raise ValueError("software_test must be a boolean")

    if not samples:
        return {
            "status": "BLOCKED",
            "experiment_id": experiment_id,
            "reason": "No evaluation samples were supplied; no metrics were produced.",
            "claim_boundary": "No research result is reported without a protected holdout.",
        }

    metrics = compute_visual_metrics(samples, threshold=threshold)
    labels = [sample.label for sample in samples]
    probabilities = [sample.fake_probability for sample in samples]
    return {
        "status": "COMPLETED",
        "schema": "indicdeepguard_visual_evaluation_v1",
        "experiment_id": experiment_id,
        "model_id": model_id,
        "checkpoint_path": checkpoint_path,
        "split_name": split_name,
        "software_test": software_test,
        "sample_count": len(samples),
        "metrics": metrics,
        "threshold_analysis": threshold_analysis(samples),
        "per_manipulation": _group_metrics(samples, "manipulation_type"),
        "per_dataset": _group_metrics(samples, "dataset_source"),
        "error_analysis": error_analysis(samples, threshold=threshold),
        "claim_boundary": (
            "This report describes only the supplied labels and scores. Software "
            "tests verify metric calculations and never constitute research "
            "evidence, accuracy, calibration, cross-dataset generalization or "
            "Indic-language detection."
        ),
    }


def collect_dataset_scores(
    model: nn.Module,
    dataset: Any,
    *,
    batch_size: int = 8,
    device: torch.device | str | None = None,
    threshold: float = 0.5,
) -> list[EvaluationSample]:
    """Run one-logit inference over a dataset and wrap declared metadata only."""

    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer")
    active_device = (
        torch.device(device)
        if device is not None
        else torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    metadata: Sequence[Mapping[str, Any]] | None = getattr(dataset, "metadata", None)
    if metadata is not None and len(metadata) != len(dataset):
        raise ValueError("dataset metadata length does not match dataset length")

    model.to(active_device)
    was_training = model.training
    model.eval()
    samples: list[EvaluationSample] = []
    try:
        with torch.inference_mode():
            offset = 0
            for images, labels in loader:
                images = images.to(active_device)
                logits = model(images)
                if logits.ndim != 2 or logits.shape[1] != 1:
                    raise ValueError(
                        "Evaluation requires a one-logit model; "
                        f"got shape {tuple(logits.shape)}"
                    )
                probabilities = torch.sigmoid(logits[:, 0]).cpu().tolist()
                for index, (label, probability) in enumerate(
                    zip(labels.tolist(), probabilities)
                ):
                    position = offset + index
                    record = metadata[position] if metadata is not None else {}
                    sample_id = str(record.get("sample_id", f"INDEX_{position}"))
                    manipulation = str(record.get("manipulation_type", "UNKNOWN"))
                    source = str(record.get("dataset_source", "UNKNOWN"))
                    samples.append(
                        EvaluationSample(
                            sample_id=sample_id,
                            label=int(label),
                            fake_probability=float(probability),
                            manipulation_type=manipulation,
                            dataset_source=source,
                        )
                    )
                offset += len(labels)
    finally:
        model.train(was_training)
    return samples


def write_evaluation_report(report: Mapping[str, Any], path: str | Path) -> Path:
    """Write a JSON evaluation report without overwriting an existing file."""

    import json

    destination = Path(path).expanduser()
    if destination.exists():
        raise FileExistsError(f"Evaluation report already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination


__all__ = [
    "EvaluationSample",
    "build_evaluation_report",
    "calibration_analysis",
    "collect_dataset_scores",
    "compute_visual_metrics",
    "error_analysis",
    "pr_auc_score",
    "threshold_analysis",
    "write_evaluation_report",
]
