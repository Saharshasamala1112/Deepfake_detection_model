"""Deterministic fusion interface with no fabricated multimodal score.

This interface routes declared modality results. It may pass through exactly
one successful modality result for software compatibility, but it never
combines, averages or reweights model scores. A validated multimodal fusion
model does not exist in this checkout.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Iterable, Mapping

from core.interfaces.contracts import (
    ModalityResult,
    require_valid_modality_result,
)

FUSION_STATUSES = ("SUCCESS", "NO_EVIDENCE", "NOT_SUPPORTED", "INVALID_INPUT")


@dataclass(frozen=True)
class ExcludedModality:
    modality: str
    status: str
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "status": self.status,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class FusionResult:
    status: str
    strategy: str
    prediction: str | None
    fake_probability: float | None
    confidence: float | None
    included_modalities: tuple[str, ...]
    excluded_modalities: tuple[ExcludedModality, ...]
    reasons: tuple[str, ...]
    limitations: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.status not in FUSION_STATUSES:
            raise ValueError(f"unknown fusion status: {self.status}")
        if self.status != "SUCCESS" and (
            self.prediction is not None
            or self.fake_probability is not None
            or self.confidence is not None
        ):
            raise ValueError("non-SUCCESS fusion must not expose a prediction or score")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "strategy": self.strategy,
            "prediction": self.prediction,
            "fake_probability": self.fake_probability,
            "confidence": self.confidence,
            "included_modalities": list(self.included_modalities),
            "excluded_modalities": [item.to_dict() for item in self.excluded_modalities],
            "reasons": list(self.reasons),
            "limitations": list(self.limitations),
            "claim_boundary": (
                "Single-modality passthrough only. No multimodal detection or "
                "score combination is claimed."
            ),
        }


def _normalize_inputs(
    results: Mapping[str, ModalityResult] | Iterable[ModalityResult],
) -> list[ModalityResult]:
    if isinstance(results, Mapping):
        items: list[ModalityResult] = []
        for key, value in results.items():
            if not isinstance(key, str) or key != value.modality:
                raise ValueError("fusion mapping keys must equal each result modality")
            items.append(value)
    else:
        items = list(results)

    if any(not isinstance(item, ModalityResult) for item in items):
        raise ValueError("fusion inputs must be ModalityResult instances")
    validated = [require_valid_modality_result(item) for item in items]
    modalities = [item.modality for item in validated]
    if len(modalities) != len(set(modalities)):
        raise ValueError("duplicate modality results are not allowed")
    return validated


def fuse_modalities(
    results: Mapping[str, ModalityResult] | Iterable[ModalityResult],
    *,
    min_reliability: float = 0.0,
    require_reliability_for_combination: bool = True,
) -> FusionResult:
    """Route declared modality results without inventing a fused score."""

    if not 0.0 <= min_reliability <= 1.0:
        raise ValueError("min_reliability must be between 0 and 1")

    validated = _normalize_inputs(results)
    included: list[ModalityResult] = []
    excluded: list[ExcludedModality] = []

    for result in validated:
        if result.status != "SUCCESS":
            reason = result.reasons[0] if result.reasons else "no successful model output"
            excluded.append(ExcludedModality(result.modality, result.status, reason))
            continue
        reliability = result.reliability
        if reliability is None and min_reliability > 0.0:
            excluded.append(
                ExcludedModality(
                    result.modality,
                    "INVALID",
                    "reliability was not supplied and min_reliability > 0",
                )
            )
            continue
        if reliability is not None and reliability < min_reliability:
            excluded.append(
                ExcludedModality(
                    result.modality,
                    "INVALID",
                    f"reliability {reliability} is below min_reliability {min_reliability}",
                )
            )
            continue
        included.append(result)

    if len(included) == 1:
        result = included[0]
        limitations = list(result.limitations)
        if result.reliability is None:
            limitations.append(
                "Reliability was not supplied; result is single-modality passthrough only."
            )
        limitations.append("No multimodal fusion was performed.")
        return FusionResult(
            status="SUCCESS",
            strategy="single_modality_passthrough",
            prediction=result.prediction,
            fake_probability=result.fake_probability,
            confidence=result.confidence,
            included_modalities=(result.modality,),
            excluded_modalities=tuple(excluded),
            reasons=("Exactly one successful modality result was supplied.",),
            limitations=tuple(limitations),
        )

    if len(included) > 1:
        missing_reliability = [
            result.modality for result in included if result.reliability is None
        ]
        reasons = []
        if require_reliability_for_combination and missing_reliability:
            reasons.append(
                "Reliability is required for every successful modality before "
                "combination: " + ", ".join(sorted(missing_reliability))
            )
        reasons.append(
            "No trained, calibrated multimodal fusion model is implemented; "
            "scores were not combined."
        )
        return FusionResult(
            status="NOT_SUPPORTED",
            strategy="no_validated_fusion_model",
            prediction=None,
            fake_probability=None,
            confidence=None,
            included_modalities=tuple(sorted(result.modality for result in included)),
            excluded_modalities=tuple(excluded),
            reasons=tuple(reasons),
            limitations=(
                "Unavailable, missing and unreliable modality outputs are never "
                "treated as genuine evidence.",
            ),
        )

    reasons = []
    if any(item.status == "NOT_SUPPORTED" for item in excluded):
        reasons.append("All supplied modalities were explicitly unsupported.")
    else:
        reasons.append("No successful modality result was available for fusion.")
    return FusionResult(
        status="NO_EVIDENCE" if not any(item.status == "NOT_SUPPORTED" for item in excluded) else "NOT_SUPPORTED",
        strategy="no_successful_modality_output",
        prediction=None,
        fake_probability=None,
        confidence=None,
        included_modalities=(),
        excluded_modalities=tuple(excluded),
        reasons=tuple(reasons),
        limitations=("No prediction is produced without a real model output.",),
    )


__all__ = [
    "FUSION_STATUSES",
    "ExcludedModality",
    "FusionResult",
    "fuse_modalities",
]
