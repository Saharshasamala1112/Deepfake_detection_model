"""Phase 3K calibration and uncertainty framework.

Calibration parameters may only be fitted on an approved calibration or
validation split. Held-out test labels never influence calibration, threshold
selection or checkpoint selection. Raw sigmoid scores are not probabilities of
authenticity, and calibration cannot make an untrained or unvalidated model
research eligible.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np

CALIBRATION_ARTIFACT_SCHEMA = "indicdeepguard_calibration_artifact_v1"
CALIBRATION_ARTIFACT_VERSION = "1.0"

APPROVED_FIT_SPLITS = ("calibration", "validation")

CALIBRATION_CLAIM_BOUNDARY = (
    "Calibration maps uncalibrated scores to fitted probabilities on one "
    "declared split. It does not establish detection accuracy, generalization "
    "or research validity, and it never makes an untrained model eligible."
)

ECE_LIMITATION = (
    "ECE and MCE are binning-dependent and dataset-dependent summaries. They "
    "can be low for a poorly calibrated model and do not prove calibration."
)


class CalibrationError(ValueError):
    """Raised for invalid calibration inputs or incompatible artifacts."""


def _validate(
    probabilities: Sequence[float], labels: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    p = np.asarray(list(probabilities), dtype=np.float64).reshape(-1)
    y = np.asarray(list(labels), dtype=np.float64).reshape(-1)
    if p.size == 0:
        raise CalibrationError("probabilities is empty")
    if p.shape != y.shape:
        raise CalibrationError("probabilities and labels must have the same length")
    if not np.isfinite(p).all() or (p < 0.0).any() or (p > 1.0).any():
        raise CalibrationError("probabilities must be finite values in [0, 1]")
    if not np.isin(y, (0.0, 1.0)).all():
        raise CalibrationError("labels must be binary 0/1 values")
    return p, y


def _validate_bins(bins: int) -> int:
    if isinstance(bins, bool) or not isinstance(bins, int) or bins < 1:
        raise CalibrationError("bins must be a positive integer")
    return bins


def brier_score(probabilities: Sequence[float], labels: Sequence[int]) -> float:
    p, y = _validate(probabilities, labels)
    return round(float(np.mean((p - y) ** 2)), 8)


def negative_log_likelihood(
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    epsilon: float = 1e-12,
) -> float:
    """Mean binary NLL with explicit clipping (clipped count is reported separately)."""

    p, y = _validate(probabilities, labels)
    if not 0.0 < float(epsilon) < 0.5:
        raise CalibrationError("epsilon must be in (0, 0.5)")
    clipped = int(np.sum((p <= epsilon) | (p >= 1.0 - epsilon)))
    p = np.clip(p, epsilon, 1.0 - epsilon)
    return round(float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), 8)


def reliability_bins(
    probabilities: Sequence[float], labels: Sequence[int], *, bins: int = 10
) -> tuple[dict[str, Any], ...]:
    """Equal-width reliability bins with counts and observed frequencies."""

    p, y = _validate(probabilities, labels)
    count = _validate_bins(bins)
    edges = np.linspace(0.0, 1.0, count + 1)
    result: list[dict[str, Any]] = []
    for index in range(count):
        lower, upper = float(edges[index]), float(edges[index + 1])
        if index == count - 1:
            selected = (p >= lower) & (p <= upper)
        else:
            selected = (p >= lower) & (p < upper)
        n = int(np.sum(selected))
        result.append(
            {
                "bin_index": index,
                "lower": round(lower, 6),
                "upper": round(upper, 6),
                "count": n,
                "mean_score": round(float(np.mean(p[selected])), 8) if n else None,
                "positive_rate": round(float(np.mean(y[selected])), 8) if n else None,
            }
        )
    return tuple(result)


def expected_calibration_error(
    probabilities: Sequence[float], labels: Sequence[int], *, bins: int = 10
) -> float:
    p, _ = _validate(probabilities, labels)
    entries = reliability_bins(p, labels, bins=bins)
    total = p.size
    error = sum(
        entry["count"] / total * abs(entry["positive_rate"] - entry["mean_score"])
        for entry in entries
        if entry["count"]
    )
    return round(float(error), 8)


def maximum_calibration_error(
    probabilities: Sequence[float], labels: Sequence[int], *, bins: int = 10
) -> float:
    entries = reliability_bins(probabilities, labels, bins=bins)
    return round(
        max(
            (
                abs(entry["positive_rate"] - entry["mean_score"])
                for entry in entries
                if entry["count"]
            ),
            default=0.0,
        ),
        8,
    )


def calibration_summary(
    probabilities: Sequence[float], labels: Sequence[int], *, bins: int = 10
) -> dict[str, Any]:
    """All calibration summaries with their explicit limitations."""

    p, y = _validate(probabilities, labels)
    return {
        "schema": "indicdeepguard_calibration_summary_v1",
        "sample_count": int(p.size),
        "class_distribution": {
            "real": int(np.sum(y == 0)),
            "fake": int(np.sum(y == 1)),
        },
        "bins": int(bins),
        "brier_score": brier_score(p, y),
        "negative_log_likelihood": negative_log_likelihood(p, y),
        "expected_calibration_error": expected_calibration_error(p, y, bins=bins),
        "maximum_calibration_error": maximum_calibration_error(p, y, bins=bins),
        "reliability_bins": [dict(entry) for entry in reliability_bins(p, y, bins=bins)],
        "score_semantics": "uncalibrated_sigmoid_scores_unless_declared_calibrated",
        "ece_limitation": ECE_LIMITATION,
        "claim_boundary": CALIBRATION_CLAIM_BOUNDARY,
    }


def temperature_scale(logits: Sequence[float], temperature: float) -> np.ndarray:
    """Apply temperature scaling to raw logits: sigmoid(logit / T)."""

    values = np.asarray(list(logits), dtype=np.float64).reshape(-1)
    if values.size == 0:
        raise CalibrationError("logits is empty")
    if not np.isfinite(values).all():
        raise CalibrationError("logits contains non-finite values")
    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or float(temperature) <= 0.0
    ):
        raise CalibrationError("temperature must be a finite positive number")
    t = float(temperature)
    scaled = values / t
    output = np.empty_like(scaled)
    positive = scaled >= 0.0
    output[positive] = 1.0 / (1.0 + np.exp(-scaled[positive]))
    exp_values = np.exp(scaled[~positive])
    output[~positive] = exp_values / (1.0 + exp_values)
    return output


def _nll(probabilities: np.ndarray, labels: np.ndarray, epsilon: float = 1e-12) -> float:
    p = np.clip(probabilities, epsilon, 1.0 - epsilon)
    return float(-np.mean(labels * np.log(p) + (1 - labels) * np.log(1 - p)))


@dataclass(frozen=True)
class CalibrationArtifact:
    """A fitted temperature with explicit provenance and split isolation."""

    temperature: float
    fitted_on_split: str
    sample_count: int
    positive_count: int
    model_id: str
    checkpoint_sha256: str
    pre_calibration: Mapping[str, Any]
    post_calibration: Mapping[str, Any]
    schema: str = CALIBRATION_ARTIFACT_SCHEMA
    schema_version: str = CALIBRATION_ARTIFACT_VERSION
    created_by: str = "core.evaluation.calibration"
    claim_boundary: str = CALIBRATION_CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if self.schema != CALIBRATION_ARTIFACT_SCHEMA:
            raise CalibrationError(f"incompatible calibration schema: {self.schema!r}")
        if self.schema_version != CALIBRATION_ARTIFACT_VERSION:
            raise CalibrationError(
                f"incompatible calibration version: {self.schema_version!r}"
            )
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(float(self.temperature))
            or float(self.temperature) <= 0.0
        ):
            raise CalibrationError("temperature must be a finite positive number")
        object.__setattr__(self, "temperature", float(self.temperature))
        if self.fitted_on_split not in APPROVED_FIT_SPLITS:
            raise CalibrationError(
                "calibration must be fitted on an approved calibration or "
                f"validation split, got {self.fitted_on_split!r}"
            )
        if (
            isinstance(self.checkpoint_sha256, str)
            and len(self.checkpoint_sha256) == 64
            and all(c in "0123456789abcdef" for c in self.checkpoint_sha256)
        ) is False:
            raise CalibrationError(
                "calibration requires the SHA-256 identity of the model checkpoint"
            )
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise CalibrationError("model_id must be a non-empty string")
        for name in ("sample_count", "positive_count"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise CalibrationError(f"{name} must be a non-negative integer")
        if self.positive_count > self.sample_count:
            raise CalibrationError("positive_count cannot exceed sample_count")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "created_by": self.created_by,
            "temperature": self.temperature,
            "fitted_on_split": self.fitted_on_split,
            "sample_count": self.sample_count,
            "positive_count": self.positive_count,
            "model_id": self.model_id,
            "checkpoint_sha256": self.checkpoint_sha256,
            "pre_calibration": dict(self.pre_calibration),
            "post_calibration": dict(self.post_calibration),
            "claim_boundary": self.claim_boundary,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "CalibrationArtifact":
        if not isinstance(payload, Mapping):
            raise CalibrationError("calibration artifact must be a mapping")
        if payload.get("schema") != CALIBRATION_ARTIFACT_SCHEMA:
            raise CalibrationError("incompatible calibration artifact schema")
        if payload.get("schema_version") != CALIBRATION_ARTIFACT_VERSION:
            raise CalibrationError("incompatible calibration artifact version")
        for field in (
            "temperature",
            "fitted_on_split",
            "sample_count",
            "positive_count",
            "model_id",
            "checkpoint_sha256",
        ):
            if field not in payload:
                raise CalibrationError(f"calibration artifact is missing {field}")
        return cls(
            temperature=payload["temperature"],
            fitted_on_split=payload["fitted_on_split"],
            sample_count=payload["sample_count"],
            positive_count=payload["positive_count"],
            model_id=payload["model_id"],
            checkpoint_sha256=payload["checkpoint_sha256"],
            pre_calibration=payload.get("pre_calibration", {}),
            post_calibration=payload.get("post_calibration", {}),
        )


def fit_temperature(
    logits: Sequence[float],
    labels: Sequence[int],
    *,
    split_role: str,
    checkpoint_sha256: str,
    model_id: str,
) -> CalibrationArtifact:
    """Fit one temperature by deterministic coarse-to-fine NLL minimization.

    ``split_role`` must be ``calibration`` or ``validation``. Fitting on the
    held-out test split is rejected before any computation.
    """

    if split_role not in APPROVED_FIT_SPLITS:
        raise CalibrationError(
            "temperature must be fitted on an approved calibration or validation "
            f"split, never {split_role!r} (held-out test data must stay untouched)"
        )
    values = np.asarray(list(logits), dtype=np.float64).reshape(-1)
    y = np.asarray(list(labels), dtype=np.float64).reshape(-1)
    if values.size == 0 or values.shape != y.shape:
        raise CalibrationError("logits and labels must be non-empty and equal length")
    if not np.isfinite(values).all():
        raise CalibrationError("logits contains non-finite values")
    if not np.isin(y, (0.0, 1.0)).all():
        raise CalibrationError("labels must be binary 0/1 values")
    if not isinstance(checkpoint_sha256, str) or len(checkpoint_sha256) != 64:
        raise CalibrationError(
            "calibration requires the SHA-256 identity of the model checkpoint"
        )

    pre = temperature_scale(values, 1.0)
    best_log = 0.0
    best_loss = _nll(pre, y)
    for log_temperature in np.linspace(-3.0, 3.0, 601):
        loss = _nll(temperature_scale(values, math.exp(float(log_temperature))), y)
        if loss < best_loss:
            best_loss = loss
            best_log = float(log_temperature)
    step = 6.0 / 600.0
    for _ in range(4):
        step /= 10.0
        for log_temperature in (
            best_log - step,
            best_log,
            best_log + step,
        ):
            loss = _nll(temperature_scale(values, math.exp(log_temperature)), y)
            if loss < best_loss:
                best_loss = loss
                best_log = log_temperature
    temperature = math.exp(best_log)
    post = temperature_scale(values, temperature)
    return CalibrationArtifact(
        temperature=round(temperature, 8),
        fitted_on_split=split_role,
        sample_count=int(values.size),
        positive_count=int(np.sum(y == 1)),
        model_id=model_id,
        checkpoint_sha256=checkpoint_sha256,
        pre_calibration={
            "brier_score": brier_score(pre, y),
            "negative_log_likelihood": round(_nll(pre, y), 8),
            "expected_calibration_error": expected_calibration_error(pre, y),
        },
        post_calibration={
            "brier_score": brier_score(post, y),
            "negative_log_likelihood": round(_nll(post, y), 8),
            "expected_calibration_error": expected_calibration_error(post, y),
        },
    )


def apply_calibration(
    logits: Sequence[float], artifact: CalibrationArtifact
) -> np.ndarray:
    """Apply a validated artifact; incompatible artifacts are rejected."""

    if not isinstance(artifact, CalibrationArtifact):
        raise CalibrationError("artifact must be a CalibrationArtifact")
    return temperature_scale(logits, artifact.temperature)


def coverage_risk_curve(
    probabilities: Sequence[float], labels: Sequence[int]
) -> tuple[dict[str, Any], ...]:
    """Selective-prediction coverage/risk curve over unique confidence levels.

    Confidence is ``max(p, 1-p)`` for each sample. A sample is accepted when its
    confidence is at least the threshold. Risk is the error rate among accepted
    samples. No threshold is selected automatically.
    """

    p, y = _validate(probabilities, labels)
    confidence = np.maximum(p, 1.0 - p)
    correct = (p >= 0.5) == (y == 1)
    rows: list[dict[str, Any]] = []
    for threshold in sorted({float(value) for value in confidence}, reverse=True):
        accepted = confidence >= threshold
        count = int(np.sum(accepted))
        errors = int(np.sum(~correct[accepted]))
        rows.append(
            {
                "confidence_threshold": round(threshold, 8),
                "accepted_count": count,
                "coverage": round(count / p.size, 8),
                "error_count": errors,
                "risk": round(errors / count, 8) if count else None,
            }
        )
    return tuple(rows)


def selective_prediction_summary(
    probabilities: Sequence[float],
    labels: Sequence[int],
    *,
    confidence_threshold: float,
) -> dict[str, Any]:
    """Coverage, risk and abstention counts at one explicit threshold."""

    if not 0.5 <= float(confidence_threshold) <= 1.0:
        raise CalibrationError("confidence_threshold must be in [0.5, 1]")
    p, y = _validate(probabilities, labels)
    confidence = np.maximum(p, 1.0 - p)
    correct = (p >= 0.5) == (y == 1)
    accepted = confidence >= float(confidence_threshold)
    count = int(np.sum(accepted))
    if count == 0:
        raise CalibrationError("no samples meet the confidence threshold")
    errors = int(np.sum(~correct[accepted]))
    return {
        "schema": "indicdeepguard_selective_prediction_v1",
        "confidence_threshold": float(confidence_threshold),
        "accepted_count": count,
        "abstained_count": int(p.size - count),
        "coverage": round(count / p.size, 8),
        "error_count": errors,
        "risk": round(errors / count, 8),
        "score_semantics": "uncalibrated_unless_a_validated_artifact_is_applied",
        "claim_boundary": CALIBRATION_CLAIM_BOUNDARY,
    }


__all__ = [
    "APPROVED_FIT_SPLITS",
    "CALIBRATION_ARTIFACT_SCHEMA",
    "CALIBRATION_ARTIFACT_VERSION",
    "CALIBRATION_CLAIM_BOUNDARY",
    "ECE_LIMITATION",
    "CalibrationArtifact",
    "CalibrationError",
    "apply_calibration",
    "brier_score",
    "calibration_summary",
    "coverage_risk_curve",
    "expected_calibration_error",
    "fit_temperature",
    "maximum_calibration_error",
    "negative_log_likelihood",
    "reliability_bins",
    "selective_prediction_summary",
    "temperature_scale",
]
