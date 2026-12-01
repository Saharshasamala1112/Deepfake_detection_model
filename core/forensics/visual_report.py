"""Unified, deterministic serialization of Phase 3E visual forensic evidence.

This report joins caller-supplied prediction results with deterministic
descriptors, heuristic suspicious regions, optional Grad-CAM artifacts, a
non-calibrated uncertainty assessment and explicit component availability. It
never converts a descriptor or heuristic score into a model prediction.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from core.interfaces.contracts import (
    EVIDENCE_KINDS,
    PREDICTIONS,
    RUNTIME_STATUSES,
    EvidenceItem,
)
from core.models import VISUAL_MODEL_SPECS

from .localization import localization_capability_report
from .regions import SUSPICIOUS_REGION_CLAIM_BOUNDARY
from .robustness import robustness_capability_report
from .uncertainty import UncertaintyAssessment, uncertainty_capability_report

VISUAL_REPORT_SCHEMA = "indicdeepguard_visual_forensics_v1"

VISUAL_REPORT_CLAIM_BOUNDARY = (
    "This report serializes evidence and explicitly labelled heuristics. Model "
    "predictions come only from the declared classifier result; descriptors, "
    "heuristic regions, overlays and uncertainty reviews are not predictions, "
    "validated localization or calibrated confidence."
)

_FORBIDDEN_DESCRIPTOR_KEYS = {
    "prediction",
    "fake_probability",
    "real_probability",
    "confidence",
    "manipulation_probability",
}


def _non_empty_string(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value.strip()


def _recursive_forbidden_keys(payload: Any, path: str = "descriptors") -> None:
    if isinstance(payload, Mapping):
        for key, value in payload.items():
            if isinstance(key, str) and key in _FORBIDDEN_DESCRIPTOR_KEYS:
                raise ValueError(
                    f"{path} must not contain decision key {key!r}; descriptors are separate from predictions"
                )
            _recursive_forbidden_keys(value, f"{path}.{key}")
    elif isinstance(payload, (list, tuple)):
        for index, value in enumerate(payload):
            _recursive_forbidden_keys(value, f"{path}[{index}]")


@dataclass(frozen=True)
class ModelIdentity:
    """Declared model identifier, version and optional checkpoint provenance."""

    model_id: str
    version: str
    display_name: str | None = None
    checkpoint: str | None = None
    prediction_source: str = "existing_image_classifier"

    def __post_init__(self) -> None:
        _non_empty_string(self.model_id, "model_id")
        _non_empty_string(self.version, "version")
        _non_empty_string(self.prediction_source, "prediction_source")
        for name in ("display_name", "checkpoint"):
            value = getattr(self, name)
            if value is not None and (not isinstance(value, str) or not value.strip()):
                raise ValueError(f"{name} must be a non-empty string or None")

    def to_dict(self) -> dict[str, Any]:
        spec = VISUAL_MODEL_SPECS.get(self.model_id)
        return {
            "model_id": self.model_id,
            "version": self.version,
            "display_name": self.display_name or (spec.display_name if spec else None),
            "checkpoint": self.checkpoint,
            "prediction_source": self.prediction_source,
            "catalog_known": spec is not None,
        }


@dataclass(frozen=True)
class PredictionRecord:
    """A status-bearing prediction record from the existing classifier path."""

    status: str
    prediction: str | None = None
    fake_probability: float | None = None
    confidence: float | None = None
    threshold: float | None = None
    source: str = "existing_image_classifier"

    def __post_init__(self) -> None:
        if self.status not in RUNTIME_STATUSES:
            raise ValueError(f"unknown runtime status: {self.status}")
        _non_empty_string(self.source, "source")
        if self.prediction is not None and self.prediction not in PREDICTIONS:
            raise ValueError("prediction must be REAL, FAKE or None")
        for name in ("fake_probability", "confidence", "threshold"):
            value = getattr(self, name)
            if value is not None:
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise ValueError(f"{name} must be a number or None")
                number = float(value)
                if not 0.0 <= number <= 1.0:
                    raise ValueError(f"{name} must be between 0 and 1")
                object.__setattr__(self, name, number)
        if self.status == "SUCCESS":
            if self.prediction is None or self.fake_probability is None:
                raise ValueError("SUCCESS requires prediction and fake_probability")
        elif any(
            value is not None for value in (self.prediction, self.fake_probability)
        ):
            raise ValueError(
                "non-SUCCESS predictions must not carry a prediction or fake_probability"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "prediction": self.prediction,
            "fake_probability": self.fake_probability,
            "confidence": self.confidence,
            "threshold": self.threshold,
            "source": self.source,
        }

    @classmethod
    def from_image_result(cls, result: Mapping[str, Any]) -> "PredictionRecord":
        """Convert a pipeline result without changing its decision semantics."""

        if not isinstance(result, Mapping):
            raise ValueError("result must be a mapping")
        raw_status = result.get("status")
        if raw_status == "success":
            status = "SUCCESS"
        elif result.get("error_type") == "not_supported":
            status = "NOT_SUPPORTED"
        else:
            status = "UNAVAILABLE"
        return cls(
            status=status,
            prediction=result.get("prediction") if status == "SUCCESS" else None,
            fake_probability=result.get("fake_probability") if status == "SUCCESS" else None,
            confidence=result.get("confidence") if status == "SUCCESS" else None,
            threshold=result.get("threshold") if status == "SUCCESS" else None,
        )


@dataclass(frozen=True)
class VisualForensicReport:
    """Serialized visual forensic evidence with explicit claim boundaries."""

    input_metadata: Mapping[str, Any]
    model_identity: ModelIdentity
    prediction: PredictionRecord
    suspicious_regions: tuple[Mapping[str, Any], ...] = ()
    descriptors: Mapping[str, Any] | None = None
    gradcam: Mapping[str, Any] | None = None
    uncertainty: Mapping[str, Any] | None = None
    processing_config: Mapping[str, Any] | None = None
    provenance: Mapping[str, Any] | None = None
    limitations: tuple[str, ...] = ()
    component_availability: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _validate_input_metadata(self.input_metadata)
        if not isinstance(self.model_identity, ModelIdentity):
            raise ValueError("model_identity must be a ModelIdentity")
        if not isinstance(self.prediction, PredictionRecord):
            raise ValueError("prediction must be a PredictionRecord")

        converted_regions: list[Mapping[str, Any]] = []
        for item in self.suspicious_regions:
            if isinstance(item, EvidenceItem):
                converted = item.to_dict()
            elif isinstance(item, Mapping):
                converted = dict(item)
                kind = converted.get("kind", "suspicious_region")
                if kind not in EVIDENCE_KINDS:
                    raise ValueError("suspicious region kind must be suspicious_region")
                if "heuristic_anomaly_score" not in converted and "score" not in converted:
                    raise ValueError(
                        "suspicious regions require an explicit heuristic_anomaly_score or score"
                    )
                converted.setdefault("kind", "suspicious_region")
                converted.setdefault("provenance", "core.forensics.regions")
            else:
                raise ValueError("suspicious_regions entries must be mappings or EvidenceItem")
            description = str(converted.get("description", "")).lower()
            if "heuristic" not in description and not str(
                converted.get("score_kind", "")
            ).startswith("heuristic"):
                raise ValueError(
                    "suspicious regions must be explicitly labelled as heuristic"
                )
            converted_regions.append(converted)
        object.__setattr__(self, "suspicious_regions", tuple(converted_regions))

        for name in ("descriptors", "gradcam", "processing_config", "provenance", "component_availability"):
            value = getattr(self, name)
            if value is not None and not isinstance(value, Mapping):
                raise ValueError(f"{name} must be a mapping or None")
        _recursive_forbidden_keys(self.descriptors or {})

        uncertainty = self.uncertainty
        if isinstance(uncertainty, UncertaintyAssessment):
            uncertainty = uncertainty.to_dict()
            object.__setattr__(self, "uncertainty", uncertainty)
        if uncertainty is not None:
            if not isinstance(uncertainty, Mapping):
                raise ValueError("uncertainty must be an Assessment, mapping or None")
            if uncertainty.get("calibrated") is True:
                raise ValueError("uncertainty must not be declared calibrated")

        cleaned: list[str] = []
        for limitation in self.limitations:
            if not isinstance(limitation, str) or not limitation.strip():
                raise ValueError("limitations entries must be non-empty strings")
            cleaned.append(limitation.strip())
        object.__setattr__(self, "limitations", tuple(cleaned))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": VISUAL_REPORT_SCHEMA,
            "status": self.prediction.status,
            "input_metadata": dict(self.input_metadata),
            "model_identity": self.model_identity.to_dict(),
            "prediction": self.prediction.to_dict(),
            "suspicious_regions": [dict(item) for item in self.suspicious_regions],
            "descriptors": dict(self.descriptors) if self.descriptors else None,
            "gradcam": dict(self.gradcam) if self.gradcam else None,
            "uncertainty": dict(self.uncertainty) if self.uncertainty else None,
            "processing_config": (
                dict(self.processing_config) if self.processing_config else None
            ),
            "provenance": dict(self.provenance) if self.provenance else None,
            "limitations": list(self.limitations),
            "component_availability": (
                dict(self.component_availability) if self.component_availability else None
            ),
            "claim_boundary": VISUAL_REPORT_CLAIM_BOUNDARY,
            "suspicious_region_claim_boundary": SUSPICIOUS_REGION_CLAIM_BOUNDARY,
        }


def _validate_input_metadata(value: Any) -> None:
    if not isinstance(value, Mapping):
        raise ValueError("input_metadata must be a mapping")
    _non_empty_string(value.get("source_reference"), "input_metadata.source_reference")
    for name in ("height", "width"):
        item = value.get(name)
        if isinstance(item, bool) or not isinstance(item, int) or item <= 0:
            raise ValueError(f"input_metadata.{name} must be a positive integer")


def input_metadata_from_image(
    image: np.ndarray,
    *,
    source_reference: str,
    color_order: str = "RGB",
) -> dict[str, Any]:
    """Build original-image metadata without modifying or resizing the array."""

    if not isinstance(image, np.ndarray):
        raise TypeError("image must be a NumPy array")
    if image.dtype != np.uint8:
        raise ValueError("image pixels must be uint8")
    if image.ndim == 2:
        channels = 1
    elif image.ndim == 3 and image.shape[2] == 3:
        channels = 3
    else:
        raise ValueError("image must be shaped (H, W) or (H, W, 3)")
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError("image dimensions must be positive")
    return {
        "source_reference": _non_empty_string(source_reference, "source_reference"),
        "height": int(image.shape[0]),
        "width": int(image.shape[1]),
        "channels": channels,
        "dtype": str(image.dtype),
        "color_order": color_order if channels == 3 else "GRAY",
        "sha256": hashlib.sha256(np.ascontiguousarray(image).tobytes()).hexdigest(),
        "coordinate_space": "original_pixel",
    }


def phase3e_component_availability() -> dict[str, Any]:
    """Merge existing capability declarations with Phase 3E software status."""

    return {
        "schema": "indicdeepguard_phase3e_component_availability_v1",
        "image_classifier": {
            "implementation_status": "IMPLEMENTED AND TESTED",
            "runtime_status": "SUCCESS",
            "claim_boundary": "Existing one-logit EfficientNet-B0; no research accuracy claim.",
        },
        "gradcam": {
            "implementation_status": "IMPLEMENTED AND TESTED",
            "runtime_status": "SUCCESS",
            "claim_boundary": "A heatmap is not validated localization or causal evidence.",
        },
        "frequency_spatial_descriptors": {
            "implementation_status": "IMPLEMENTED AND TESTED",
            "runtime_status": "SUCCESS",
            "claim_boundary": "Descriptors are not predictions or manipulation proof.",
        },
        "suspicious_region_heuristics": {
            "implementation_status": "IMPLEMENTED AND TESTED",
            "runtime_status": "SUCCESS",
            "claim_boundary": SUSPICIOUS_REGION_CLAIM_BOUNDARY,
        },
        "localization": localization_capability_report(),
        "robustness": robustness_capability_report(),
        "uncertainty": uncertainty_capability_report(),
    }


def model_identity_from_image_result(
    result: Mapping[str, Any],
    *,
    model_id: str | None = None,
) -> ModelIdentity:
    """Derive declared model identity from an existing inference result."""

    if not isinstance(result, Mapping):
        raise ValueError("result must be a mapping")
    identifier = model_id or str(result.get("model_id") or "")
    if not identifier:
        displayed = str(result.get("model") or "")
        identifier = "efficientnet_b0_v1" if displayed == "EfficientNet-B0" else displayed
    if not identifier:
        raise ValueError("result has no model identity")
    spec = VISUAL_MODEL_SPECS.get(identifier)
    checkpoint = result.get("checkpoint")
    return ModelIdentity(
        model_id=identifier,
        version=(spec.version if spec else "UNKNOWN"),
        display_name=result.get("model") if result.get("model") else None,
        checkpoint=str(checkpoint) if checkpoint else None,
    )


def build_visual_forensic_report(
    *,
    input_metadata: Mapping[str, Any],
    model_identity: ModelIdentity,
    prediction: PredictionRecord,
    suspicious_regions: Iterable[Mapping[str, Any] | EvidenceItem] = (),
    descriptors: Mapping[str, Any] | None = None,
    gradcam: Mapping[str, Any] | None = None,
    uncertainty: UncertaintyAssessment | Mapping[str, Any] | None = None,
    processing_config: Mapping[str, Any] | None = None,
    provenance: Mapping[str, Any] | None = None,
    limitations: Iterable[str] = (),
    component_availability: Mapping[str, Any] | None = None,
) -> VisualForensicReport:
    """Validate and assemble a deterministic visual forensic report."""

    default_provenance: dict[str, Any] = {
        "report_generator": "core.forensics.visual_report.build_visual_forensic_report",
        "prediction_source": "existing_image_classifier_result",
        "descriptor_source": "core.visual deterministic extractors",
        "suspicious_region_source": "core.forensics.regions heuristic patch grid",
        "localization_source": "explicitly declared binary masks or heuristic overlays only",
        "external_upload": False,
        "source_file_modified": False,
        "claim_boundary": VISUAL_REPORT_CLAIM_BOUNDARY,
    }
    if provenance is not None:
        default_provenance.update(dict(provenance))
    availability = phase3e_component_availability()
    if component_availability is not None:
        availability.update(dict(component_availability))
    return VisualForensicReport(
        input_metadata=input_metadata,
        model_identity=model_identity,
        prediction=prediction,
        suspicious_regions=tuple(suspicious_regions),
        descriptors=descriptors,
        gradcam=gradcam,
        uncertainty=uncertainty,
        processing_config=processing_config,
        provenance=default_provenance,
        limitations=tuple(limitations),
        component_availability=availability,
    )


def write_visual_forensic_report(
    report: VisualForensicReport,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write deterministic JSON without overwriting an existing report."""

    if not isinstance(report, VisualForensicReport):
        raise ValueError("report must be a VisualForensicReport")
    destination = Path(path).expanduser()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Visual forensic report already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


__all__ = [
    "VISUAL_REPORT_CLAIM_BOUNDARY",
    "VISUAL_REPORT_SCHEMA",
    "ModelIdentity",
    "PredictionRecord",
    "VisualForensicReport",
    "build_visual_forensic_report",
    "input_metadata_from_image",
    "model_identity_from_image_result",
    "phase3e_component_availability",
    "write_visual_forensic_report",
]
