"""Explicit capability declarations for Phase 3A.

A capability declaration is not a performance claim. It states which runtime
behavior exists in this checkout and which claims remain unverified.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from .contracts import (
    IMPLEMENTATION_STATUSES,
    MODALITIES,
    EvidenceItem,
    ModalityResult,
)


@dataclass(frozen=True)
class CapabilityDeclaration:
    capability_id: str
    modality: str
    implementation_status: str
    runtime_status: str
    description: str
    required_artifacts: tuple[str, ...]
    claim_boundary: str

    def __post_init__(self) -> None:
        if self.modality not in MODALITIES:
            raise ValueError(f"unknown capability modality: {self.modality}")
        if self.implementation_status not in IMPLEMENTATION_STATUSES:
            raise ValueError(
                f"invalid implementation status: {self.implementation_status}"
            )
        if not self.capability_id or not self.description or not self.claim_boundary:
            raise ValueError("capability declarations require non-empty descriptive fields")

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "modality": self.modality,
            "implementation_status": self.implementation_status,
            "runtime_status": self.runtime_status,
            "description": self.description,
            "required_artifacts": list(self.required_artifacts),
            "claim_boundary": self.claim_boundary,
        }


CAPABILITIES: Mapping[str, CapabilityDeclaration] = {
    declaration.capability_id: declaration
    for declaration in (
        CapabilityDeclaration(
            capability_id="image_classification",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="SUCCESS",
            description="Existing EfficientNet-B0 one-logit image classifier and shared preprocessing.",
            required_artifacts=("core/model.py", "core/preprocessing.py", "best_model.pth"),
            claim_boundary="No research accuracy, calibration, Indic-language or cross-dataset claim.",
        ),
        CapabilityDeclaration(
            capability_id="image_gradcam_heatmap",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="SUCCESS",
            description="Pure-PyTorch Grad-CAM artifact for the existing image model.",
            required_artifacts=("core/gradcam.py",),
            claim_boundary="A heatmap is not a validated forensic localization or causal explanation.",
        ),
        CapabilityDeclaration(
            capability_id="video_frame_scoring",
            modality="video",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="SUCCESS",
            description="Experimental frame-by-frame scoring using the image model.",
            required_artifacts=("pipelines/video_pipeline.py",),
            claim_boundary="Frame-level scoring is not temporal deepfake detection.",
        ),
        CapabilityDeclaration(
            capability_id="video_temporal_model",
            modality="video",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="NOT_SUPPORTED",
            description=(
                "Phase 3H.2 temporal architecture software: transformer/GRU sequence "
                "models, feature extraction, masking and clip inference interfaces."
            ),
            required_artifacts=("core/models/temporal.py", "core/temporal/inference.py"),
            claim_boundary=(
                "Architecture software only. No trained temporal weights, no real-data "
                "evaluation, and no temporal detection accuracy claim is permitted."
            ),
        ),
        CapabilityDeclaration(
            capability_id="audio_spoof_detection",
            modality="audio",
            implementation_status="NOT IMPLEMENTED",
            runtime_status="NOT_SUPPORTED",
            description="No log-Mel/LFCC/CQCC CNN, audio embedding classifier or spoof detector exists.",
            required_artifacts=(),
            claim_boundary="Audio energy, duration and spectrogram-through-image-model are not classifiers.",
        ),
        CapabilityDeclaration(
            capability_id="audio_video_consistency",
            modality="multimodal",
            implementation_status="NOT IMPLEMENTED",
            runtime_status="NOT_SUPPORTED",
            description="No synchronization, lip-motion or cross-modal alignment model exists.",
            required_artifacts=(),
            claim_boundary="Pair provenance checks are not evidence of audio-video consistency.",
        ),
        CapabilityDeclaration(
            capability_id="fusion_interface",
            modality="multimodal",
            implementation_status="PARTIALLY IMPLEMENTED",
            runtime_status="NOT_SUPPORTED",
            description="Software-tested contract that routes declared modality results and refuses unvalidated combination.",
            required_artifacts=("core/fusion/interface.py", "core/interfaces/contracts.py"),
            claim_boundary="This is a fusion interface, not a scientifically validated fusion model.",
        ),
        CapabilityDeclaration(
            capability_id="validated_multimodal_fusion_model",
            modality="multimodal",
            implementation_status="NOT IMPLEMENTED",
            runtime_status="NOT_SUPPORTED",
            description="No trained or calibrated multimodal fusion model exists.",
            required_artifacts=(),
            claim_boundary="No multimodal detection or reliability-weighted combination is claimed.",
        ),
        CapabilityDeclaration(
            capability_id="forensic_evidence_report",
            modality="multimodal",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="SUCCESS",
            description="Serializes only caller-supplied evidence and explicit claim boundaries.",
            required_artifacts=("core/explainability/evidence.py", "core/forensics/report.py"),
            claim_boundary="The report format does not create localization, timestamp or interval evidence.",
        ),
        CapabilityDeclaration(
            capability_id="visual_xception_forward",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="SUCCESS",
            description="Modular from-scratch Xception-style forward pass with one FAKE logit.",
            required_artifacts=("core/models/xception.py", "core/models/configs.py"),
            claim_boundary="Software forward pass only; no pretrained or researched weights are supplied.",
        ),
        CapabilityDeclaration(
            capability_id="visual_frequency_features",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="SUCCESS",
            description="Deterministic FFT, DCT and high-frequency descriptor extraction.",
            required_artifacts=("core/visual/frequency.py",),
            claim_boundary="Features are not predictions and frequency anomalies are not proof of manipulation.",
        ),
        CapabilityDeclaration(
            capability_id="visual_spatial_artifact_features",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="SUCCESS",
            description="Texture, boundary, resampling and compression-related descriptors.",
            required_artifacts=("core/visual/spatial.py",),
            claim_boundary="Descriptors are not exact manipulation localization or method attribution.",
        ),
        CapabilityDeclaration(
            capability_id="visual_training_infrastructure",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="BLOCKED",
            description="Gated, reproducible experiment config, seed control, optimizer/scheduler and history.",
            required_artifacts=("core/training/",),
            claim_boundary="Training requires dataset gate evidence and explicit scoped approval; no real run was performed.",
        ),
        CapabilityDeclaration(
            capability_id="visual_evaluation_framework",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="SUCCESS",
            description="Metric calculations, threshold/calibration analysis and grouped reports.",
            required_artifacts=("core/evaluation/",),
            claim_boundary="Software metric verification is not research evaluation or a benchmark result.",
        ),
        CapabilityDeclaration(
            capability_id="visual_experiment_runner",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="BLOCKED",
            description=(
                "Versioned, gated runner with validation-based checkpoint selection, "
                "held-out isolation and machine-readable artifacts."
            ),
            required_artifacts=("core/experiments/",),
            claim_boundary=(
                "Infrastructure only. No real-data experiment ran without an eligible "
                "dataset and scoped approval."
            ),
        ),
        CapabilityDeclaration(
            capability_id="visual_benchmark_protocol",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="BLOCKED",
            description=(
                "Documented protocol for fair EfficientNet/Xception comparison using "
                "identical splits and frozen thresholds."
            ),
            required_artifacts=("docs/PHASE_3C_EXPERIMENT_PROTOCOL.md",),
            claim_boundary="A protocol is not a benchmark result or superiority evidence.",
        ),
        CapabilityDeclaration(
            capability_id="descriptor_distribution_analysis",
            modality="image",
            implementation_status="IMPLEMENTED AND TESTED",
            runtime_status="SUCCESS",
            description=(
                "Per-descriptor distributions and single-feature rank separation for "
                "caller-supplied frequency/spatial features and labels."
            ),
            required_artifacts=("core/experiments/descriptors.py",),
            claim_boundary=(
                "Descriptors are not trained detectors, predictions or manipulation "
                "evidence."
            ),
        ),
        CapabilityDeclaration(
            capability_id="validated_visual_benchmark",
            modality="image",
            implementation_status="NOT IMPLEMENTED",
            runtime_status="NOT_SUPPORTED",
            description=(
                "No authorised, trained and independently evaluated visual model "
                "comparison exists."
            ),
            required_artifacts=(),
            claim_boundary="No accuracy, robustness or architecture-superiority claim is permitted.",
        ),
        CapabilityDeclaration(
            capability_id="descriptor_based_classifier",
            modality="image",
            implementation_status="NOT IMPLEMENTED",
            runtime_status="NOT_SUPPORTED",
            description=(
                "No frequency/spatial descriptor classifier was trained or evaluated "
                "as a separate experimental model."
            ),
            required_artifacts=(),
            claim_boundary="Descriptor summaries must not be presented as detection decisions.",
        ),
        CapabilityDeclaration(
            capability_id="validated_visual_research_model",
            modality="image",
            implementation_status="NOT IMPLEMENTED",
            runtime_status="NOT_SUPPORTED",
            description="No authorised real-data trained and independently evaluated visual model exists.",
            required_artifacts=(),
            claim_boundary="No accuracy, generalization, Telugu/Indic or production claim is permitted.",
        ),
    )
}


def get_capability(capability_id: str) -> CapabilityDeclaration:
    """Return a capability declaration or raise an explicit error."""

    try:
        return CAPABILITIES[capability_id]
    except KeyError as exc:
        raise KeyError(f"Unknown capability id: {capability_id}") from exc


def capability_report() -> dict[str, Any]:
    """Return a deterministic JSON-safe capability snapshot."""

    return {
        "status_counts": {
            status: sum(
                declaration.implementation_status == status
                for declaration in CAPABILITIES.values()
            )
            for status in IMPLEMENTATION_STATUSES
        },
        "capabilities": {
            capability_id: declaration.to_dict()
            for capability_id, declaration in sorted(CAPABILITIES.items())
        },
        "claim_boundary": (
            "Capability declarations describe software behavior only. No detection "
            "accuracy, trained temporal detection, audio detection, multimodal detection or "
            "Indic-language result is claimed."
        ),
    }


def unsupported_modality_result(
    modality: str,
    *,
    capability_id: str | None = None,
    reason: str | None = None,
) -> ModalityResult:
    """Build a uniform NOT_SUPPORTED result for an unimplemented capability."""

    declaration = get_capability(capability_id) if capability_id else None
    reasons = [reason] if reason else []
    if declaration is not None:
        reasons.append(f"{declaration.capability_id}: {declaration.description}")
    limitations = [declaration.claim_boundary] if declaration else []
    if not reasons:
        reasons.append(f"{modality} analysis is not implemented in this checkout")
    return ModalityResult(
        modality=modality,
        status="NOT_SUPPORTED",
        model_name=None,
        evidence=(),
        reasons=tuple(reasons),
        limitations=tuple(limitations) or ("No result was produced by a trained model.",),
    )


__all__ = [
    "CAPABILITIES",
    "CapabilityDeclaration",
    "capability_report",
    "get_capability",
    "unsupported_modality_result",
]
