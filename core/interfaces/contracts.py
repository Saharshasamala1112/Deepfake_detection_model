"""Typed, dependency-light contracts for Phase 3A components.

This module deliberately contains no model inference. A ``ModalityResult`` is
only a declaration of what a caller actually produced; unsupported or missing
outputs must carry ``status != SUCCESS`` and no prediction/probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Iterable, Literal, Optional

Modality = Literal["image", "video", "audio", "multimodal"]
Prediction = Literal["REAL", "FAKE"]

MODALITIES = ("image", "video", "audio", "multimodal")
PREDICTIONS = ("REAL", "FAKE")

# Runtime statuses describe one analysis result. They are intentionally
# separate from the five phase-level implementation statuses used in reports.
RUNTIME_STATUSES = (
    "SUCCESS",
    "NOT_SUPPORTED",
    "UNAVAILABLE",
    "INVALID",
    "MISSING",
)

IMPLEMENTATION_STATUSES = (
    "IMPLEMENTED AND TESTED",
    "IMPLEMENTED BUT NOT TESTED",
    "PARTIALLY IMPLEMENTED",
    "BLOCKED",
    "NOT IMPLEMENTED",
)

EVIDENCE_KINDS = (
    "prediction",
    "suspicious_region",
    "frame_timestamp",
    "audio_interval",
    "modality_confidence",
    "limitation",
)


def _finite_unit_interval(value: Any, name: str) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a number between 0 and 1 or None")
    number = float(value)
    if not math.isfinite(number) or not 0.0 <= number <= 1.0:
        raise ValueError(f"{name} must be a finite number between 0 and 1")
    return number


def _tuple_of_strings(values: Iterable[Any], name: str) -> tuple[str, ...]:
    result: list[str] = []
    for item in values:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"{name} entries must be non-empty strings")
        result.append(item.strip())
    return tuple(result)


@dataclass(frozen=True)
class EvidenceItem:
    """One auditable forensic observation.

    Localization fields are optional. A caller must supply a real region,
    timestamp or interval; this class never invents one from a scalar score.
    """

    kind: str
    modality: str
    description: str
    score: Optional[float] = None
    frame_index: Optional[int] = None
    timestamp_seconds: Optional[float] = None
    region: Optional[tuple[float, float, float, float]] = None
    interval: Optional[tuple[float, float]] = None
    artifact_path: Optional[str] = None
    provenance: str = "caller_supplied"

    def __post_init__(self) -> None:
        errors = validate_evidence_item(self)
        if errors:
            raise ValueError("; ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "modality": self.modality,
            "description": self.description,
            "score": self.score,
            "frame_index": self.frame_index,
            "timestamp_seconds": self.timestamp_seconds,
            "region": list(self.region) if self.region is not None else None,
            "interval": list(self.interval) if self.interval is not None else None,
            "artifact_path": self.artifact_path,
            "provenance": self.provenance,
        }


def validate_evidence_item(item: EvidenceItem) -> list[str]:
    """Return validation errors for an evidence item without raising."""

    errors: list[str] = []
    if item.kind not in EVIDENCE_KINDS:
        errors.append(f"unknown evidence kind: {item.kind}")
    if item.modality not in MODALITIES:
        errors.append(f"unknown evidence modality: {item.modality}")
    if not isinstance(item.description, str) or not item.description.strip():
        errors.append("evidence description must be a non-empty string")
    if not isinstance(item.provenance, str) or not item.provenance.strip():
        errors.append("evidence provenance must be a non-empty string")
    try:
        score = _finite_unit_interval(item.score, "evidence score")
        object.__setattr__(item, "score", score)
    except ValueError as exc:
        errors.append(str(exc))

    if item.frame_index is not None:
        if isinstance(item.frame_index, bool) or not isinstance(item.frame_index, int):
            errors.append("frame_index must be an integer or None")
        elif item.frame_index < 0:
            errors.append("frame_index must be non-negative")
    if item.timestamp_seconds is not None:
        if isinstance(item.timestamp_seconds, bool) or not isinstance(
            item.timestamp_seconds, (int, float)
        ):
            errors.append("timestamp_seconds must be a number or None")
        elif not math.isfinite(float(item.timestamp_seconds)) or item.timestamp_seconds < 0:
            errors.append("timestamp_seconds must be finite and non-negative")

    if item.region is not None:
        region = tuple(item.region)
        if len(region) != 4:
            errors.append("region must contain x1, y1, x2, y2")
        else:
            try:
                coords = tuple(
                    _finite_unit_interval(value, f"region coordinate {index}")
                    for index, value in enumerate(region)
                )
                object.__setattr__(item, "region", coords)  # type: ignore[arg-type]
                if not (coords[0] < coords[2] and coords[1] < coords[3]):
                    errors.append("region must satisfy x1 < x2 and y1 < y2")
            except ValueError as exc:
                errors.append(str(exc))

    if item.interval is not None:
        interval = tuple(item.interval)
        if len(interval) != 2:
            errors.append("interval must contain start_seconds and end_seconds")
        else:
            start, end = interval
            for name, value in (("interval start", start), ("interval end", end)):
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    errors.append(f"{name} must be a number")
                elif not math.isfinite(float(value)) or value < 0:
                    errors.append(f"{name} must be finite and non-negative")
            if not errors:
                if not start < end:  # type: ignore[operator]
                    errors.append("interval must satisfy start_seconds < end_seconds")

    if item.artifact_path is not None and (
        not isinstance(item.artifact_path, str) or not item.artifact_path.strip()
    ):
        errors.append("artifact_path must be a non-empty string or None")
    return errors


@dataclass(frozen=True)
class ModalityResult:
    """A single modality's declared analysis output."""

    modality: str
    status: str
    prediction: Optional[str] = None
    fake_probability: Optional[float] = None
    confidence: Optional[float] = None
    reliability: Optional[float] = None
    model_name: Optional[str] = None
    evidence: tuple[EvidenceItem, ...] = field(default_factory=tuple)
    reasons: tuple[str, ...] = field(default_factory=tuple)
    limitations: tuple[str, ...] = field(default_factory=tuple)

    def __post_init__(self) -> None:
        errors = validate_modality_result(self)
        if errors:
            raise ValueError("; ".join(errors))

    def to_dict(self) -> dict[str, Any]:
        return {
            "modality": self.modality,
            "status": self.status,
            "prediction": self.prediction,
            "fake_probability": self.fake_probability,
            "confidence": self.confidence,
            "reliability": self.reliability,
            "model_name": self.model_name,
            "evidence": [item.to_dict() for item in self.evidence],
            "reasons": list(self.reasons),
            "limitations": list(self.limitations),
        }


def validate_modality_result(result: ModalityResult) -> list[str]:
    """Return validation errors for a modality result without raising."""

    errors: list[str] = []
    if result.modality not in MODALITIES:
        errors.append(f"unknown modality: {result.modality}")
    if result.status not in RUNTIME_STATUSES:
        errors.append(f"unknown runtime status: {result.status}")

    if result.prediction is not None and result.prediction not in PREDICTIONS:
        errors.append(f"prediction must be REAL, FAKE or None, got {result.prediction!r}")

    converted: dict[str, Optional[float]] = {}
    for name in ("fake_probability", "confidence", "reliability"):
        try:
            converted[name] = _finite_unit_interval(getattr(result, name), name)
            object.__setattr__(result, name, converted[name])
        except ValueError as exc:
            errors.append(str(exc))

    try:
        object.__setattr__(result, "reasons", _tuple_of_strings(result.reasons, "reasons"))
        object.__setattr__(
            result, "limitations", _tuple_of_strings(result.limitations, "limitations")
        )
    except ValueError as exc:
        errors.append(str(exc))

    for item in result.evidence:
        if not isinstance(item, EvidenceItem):
            errors.append("evidence entries must be EvidenceItem instances")
            continue
        errors.extend(f"evidence: {error}" for error in validate_evidence_item(item))

    if result.status == "SUCCESS":
        if result.prediction is None:
            errors.append("SUCCESS requires an explicit REAL or FAKE prediction")
        if result.fake_probability is None:
            errors.append("SUCCESS requires fake_probability")
        if result.confidence is None:
            errors.append("SUCCESS requires confidence")
    else:
        for name in ("prediction", "fake_probability", "confidence"):
            if getattr(result, name) is not None:
                errors.append(f"{name} must be None when status is {result.status}")
    return errors


def require_valid_modality_result(result: ModalityResult) -> ModalityResult:
    """Validate a result and raise a single explicit error when invalid."""

    errors = validate_modality_result(result)
    if errors:
        raise ValueError("invalid ModalityResult: " + "; ".join(errors))
    return result


def no_evidence_result(
    modality: str,
    status: str,
    *,
    reason: str,
) -> ModalityResult:
    """Build an explicit non-SUCCESS result with no fake/real evidence."""

    if status not in {"NOT_SUPPORTED", "UNAVAILABLE", "INVALID", "MISSING"}:
        raise ValueError(f"{status} is not a no-evidence runtime status")
    return ModalityResult(
        modality=modality,
        status=status,
        reasons=(reason,),
        limitations=("No model output was produced for this modality.",),
    )


__all__ = [
    "EVIDENCE_KINDS",
    "IMPLEMENTATION_STATUSES",
    "MODALITIES",
    "PREDICTIONS",
    "RUNTIME_STATUSES",
    "EvidenceItem",
    "ModalityResult",
    "no_evidence_result",
    "require_valid_modality_result",
    "validate_evidence_item",
    "validate_modality_result",
]
