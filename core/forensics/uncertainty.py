"""Explicit, non-calibrated uncertainty reporting for visual predictions.

Confidence is the existing classifier's own score. Uncertainty here is a
deterministic distance-to-threshold review signal; it is not a calibrated
probability, not a confidence interval and not evidence of correctness.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

UNCERTAINTY_PROVENANCE = "core.forensics.uncertainty:heuristic_margin"

UNCERTAINTY_OUTCOMES = (
    "DECIDABLE",
    "REVIEW_RECOMMENDED",
    "INCONCLUSIVE",
    "UNAVAILABLE",
)

UNCERTAINTY_CLAIM_BOUNDARY = (
    "This assessment is a deterministic review heuristic derived from a "
    "classifier score and threshold. It is not calibrated uncertainty, a "
    "confidence interval, a correctness estimate or a change to the model's "
    "REAL/FAKE decision."
)


def _is_unit_interval(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number between 0 and 1")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return number


@dataclass(frozen=True)
class UncertaintyConfig:
    """Thresholds for a non-calibrated, explicitly inconclusive outcome."""

    inconclusive_band: float = 0.05
    low_confidence_threshold: float = 0.60
    enable_inconclusive: bool = True

    def __post_init__(self) -> None:
        band = _is_unit_interval(self.inconclusive_band, "inconclusive_band")
        if band <= 0.0:
            raise ValueError("inconclusive_band must be greater than 0")
        object.__setattr__(self, "inconclusive_band", band)
        object.__setattr__(
            self,
            "low_confidence_threshold",
            _is_unit_interval(self.low_confidence_threshold, "low_confidence_threshold"),
        )
        if not isinstance(self.enable_inconclusive, bool):
            raise ValueError("enable_inconclusive must be a boolean")

    def to_dict(self) -> dict[str, Any]:
        return {
            "inconclusive_band": self.inconclusive_band,
            "low_confidence_threshold": self.low_confidence_threshold,
            "enable_inconclusive": self.enable_inconclusive,
            "provenance": UNCERTAINTY_PROVENANCE,
            "claim_boundary": UNCERTAINTY_CLAIM_BOUNDARY,
        }


@dataclass(frozen=True)
class UncertaintyAssessment:
    """Separate classifier confidence from a review-only uncertainty signal."""

    outcome: str
    fake_probability: float | None = None
    threshold: float | None = None
    classification_confidence: float | None = None
    heuristic_uncertainty: float | None = None
    reasons: tuple[str, ...] = ()
    config: UncertaintyConfig | None = None

    def __post_init__(self) -> None:
        if self.outcome not in UNCERTAINTY_OUTCOMES:
            raise ValueError(f"unknown uncertainty outcome: {self.outcome}")
        for name in (
            "fake_probability",
            "threshold",
            "classification_confidence",
            "heuristic_uncertainty",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(self, name, _is_unit_interval(value, name))
        if self.outcome == "UNAVAILABLE" and any(
            value is not None
            for value in (
                self.fake_probability,
                self.threshold,
                self.classification_confidence,
                self.heuristic_uncertainty,
            )
        ):
            raise ValueError("UNAVAILABLE assessments must not carry scores")
        if self.config is not None and not isinstance(self.config, UncertaintyConfig):
            raise ValueError("config must be an UncertaintyConfig or None")
        cleaned: list[str] = []
        for reason in self.reasons:
            if not isinstance(reason, str) or not reason.strip():
                raise ValueError("reasons entries must be non-empty strings")
            cleaned.append(reason.strip())
        object.__setattr__(self, "reasons", tuple(cleaned))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "indicdeepguard_uncertainty_v1",
            "outcome": self.outcome,
            "fake_probability": self.fake_probability,
            "threshold": self.threshold,
            "classification_confidence": self.classification_confidence,
            "heuristic_uncertainty": self.heuristic_uncertainty,
            "uncertainty_kind": (
                None if self.heuristic_uncertainty is None else "heuristic_margin"
            ),
            "calibrated": False,
            "calibration_status": "NOT IMPLEMENTED",
            "reasons": list(self.reasons),
            "config": self.config.to_dict() if self.config else None,
            "provenance": UNCERTAINTY_PROVENANCE,
            "claim_boundary": UNCERTAINTY_CLAIM_BOUNDARY,
        }


def assess_prediction_uncertainty(
    fake_probability: float,
    *,
    threshold: float = 0.5,
    config: UncertaintyConfig | None = None,
) -> UncertaintyAssessment:
    """Derive a review outcome without altering the supplied prediction."""

    active = config or UncertaintyConfig()
    if not isinstance(active, UncertaintyConfig):
        raise ValueError("config must be an UncertaintyConfig or None")
    probability = _is_unit_interval(fake_probability, "fake_probability")
    decision_threshold = _is_unit_interval(threshold, "threshold")
    confidence = max(probability, 1.0 - probability)
    margin = abs(probability - decision_threshold)
    heuristic = round(
        max(0.0, 1.0 - min(1.0, margin / active.inconclusive_band)), 6
    )

    reasons = [
        "Confidence is the classifier's own score and is distinct from uncertainty.",
        "Uncertainty is a deterministic distance-to-threshold review signal.",
    ]
    if active.enable_inconclusive and margin <= active.inconclusive_band:
        outcome = "INCONCLUSIVE"
        reasons.append(
            "fake_probability is inside the configured inconclusive band around the threshold."
        )
    elif confidence < active.low_confidence_threshold:
        outcome = "REVIEW_RECOMMENDED"
        reasons.append("classification_confidence is below the configured review threshold.")
    else:
        outcome = "DECIDABLE"
        reasons.append("No configured review condition was triggered.")
    return UncertaintyAssessment(
        outcome=outcome,
        fake_probability=probability,
        threshold=decision_threshold,
        classification_confidence=round(confidence, 6),
        heuristic_uncertainty=heuristic,
        reasons=tuple(reasons),
        config=active,
    )


def unavailable_uncertainty(reason: str) -> UncertaintyAssessment:
    """Return an explicit no-score assessment when a prediction is unavailable."""

    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("reason must be a non-empty string")
    return UncertaintyAssessment(
        outcome="UNAVAILABLE",
        reasons=(
            reason.strip(),
            "No classifier score was available; no uncertainty value was inferred.",
        ),
    )


def uncertainty_capability_report() -> dict[str, Any]:
    return {
        "schema": "indicdeepguard_uncertainty_capability_v1",
        "heuristic_margin_assessment": {
            "implementation_status": "IMPLEMENTED AND TESTED",
            "runtime_status": "SUCCESS",
            "description": (
                "Deterministic review outcomes that distinguish classifier "
                "confidence from an explicitly non-calibrated uncertainty signal."
            ),
            "claim_boundary": UNCERTAINTY_CLAIM_BOUNDARY,
        },
        "calibrated_uncertainty": {
            "implementation_status": "NOT IMPLEMENTED",
            "runtime_status": "UNAVAILABLE",
            "description": (
                "No calibration data, reliability diagram validation or confidence "
                "interval estimation was performed."
            ),
        },
    }


__all__ = [
    "UNCERTAINTY_CLAIM_BOUNDARY",
    "UNCERTAINTY_OUTCOMES",
    "UNCERTAINTY_PROVENANCE",
    "UncertaintyAssessment",
    "UncertaintyConfig",
    "assess_prediction_uncertainty",
    "unavailable_uncertainty",
    "uncertainty_capability_report",
]
