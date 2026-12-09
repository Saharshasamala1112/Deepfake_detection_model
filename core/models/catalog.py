"""Visual architecture catalog with honest implementation boundaries.

The catalog distinguishes the verified Phase 0 baseline from Phase 3B software
that is implemented and unit-tested but not research-validated. It is not a
leaderboard: no accuracy, generalization or production claim is encoded here.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any, Mapping

from core.checkpoint import CheckpointError, load_safely, validate_state_dict
from core.interfaces.contracts import IMPLEMENTATION_STATUSES
from core.model import ARCHITECTURE_NAME, DeepfakeModel

from .configs import (
    PRETRAINED_PATH_REQUIRED,
    EfficientNetConfig,
    TemporalGRUConfig,
    TemporalTransformerConfig,
    XceptionConfig,
    config_from_mapping,
)
from .temporal import TemporalGRUDetector, TemporalTransformerDetector, build_temporal_model
from .xception import XceptionStyleDetector, build_xception_model


class UnsupportedArchitectureError(ValueError):
    """Raised when a catalog entry cannot be built in this checkout."""


@dataclass(frozen=True)
class VisualArchitecture:
    architecture_id: str
    display_name: str
    implementation_status: str
    local_artifact: str | None
    requires_downloaded_weights: bool
    trainable_in_phase_3a: bool
    rationale: str

    def __post_init__(self) -> None:
        if self.implementation_status not in IMPLEMENTATION_STATUSES:
            raise ValueError(
                f"invalid implementation status: {self.implementation_status}"
            )
        if not self.architecture_id or not self.display_name or not self.rationale:
            raise ValueError("architecture entries require non-empty descriptive fields")

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture_id": self.architecture_id,
            "display_name": self.display_name,
            "implementation_status": self.implementation_status,
            "local_artifact": self.local_artifact,
            "requires_downloaded_weights": self.requires_downloaded_weights,
            "trainable_in_phase_3a": self.trainable_in_phase_3a,
            "rationale": self.rationale,
        }


# Phase 3A catalog is preserved unchanged for backward compatibility. New
# identifiers are added in VISUAL_MODEL_SPECS below rather than silently
# redefining what "xception_style" meant in earlier tests and reports.
VISUAL_ARCHITECTURES: Mapping[str, VisualArchitecture] = {
    entry.architecture_id: entry
    for entry in (
        VisualArchitecture(
            architecture_id="efficientnet_b0",
            display_name=ARCHITECTURE_NAME,
            implementation_status="IMPLEMENTED AND TESTED",
            local_artifact="core/model.py + best_model.pth",
            requires_downloaded_weights=False,
            trainable_in_phase_3a=False,
            rationale=(
                "Verified one-logit baseline with a compatible local checkpoint and "
                "centralized preprocessing; retained as the control model."
            ),
        ),
        VisualArchitecture(
            architecture_id="xception_style",
            display_name="Xception-style deepfake detector",
            implementation_status="NOT IMPLEMENTED",
            local_artifact=None,
            requires_downloaded_weights=True,
            trainable_in_phase_3a=False,
            rationale=(
                "Widely used forensic backbone candidate, but no local weights, "
                "authorized data or validated implementation exists here."
            ),
        ),
        VisualArchitecture(
            architecture_id="vision_transformer",
            display_name="Vision Transformer",
            implementation_status="NOT IMPLEMENTED",
            local_artifact=None,
            requires_downloaded_weights=True,
            trainable_in_phase_3a=False,
            rationale=(
                "Global-context candidate with higher data/compute demand; not "
                "justified before a leakage-safe authorized dataset exists."
            ),
        ),
        VisualArchitecture(
            architecture_id="frequency_domain",
            display_name="Frequency-domain forensic branch",
            implementation_status="NOT IMPLEMENTED",
            local_artifact=None,
            requires_downloaded_weights=False,
            trainable_in_phase_3a=False,
            rationale=(
                "Potential compression/upsampling cue branch; input transforms and "
                "evaluation protocol must be designed and validated before use."
            ),
        ),
        VisualArchitecture(
            architecture_id="spatial_artifact",
            display_name="Spatial artifact / boundary analysis",
            implementation_status="NOT IMPLEMENTED",
            local_artifact=None,
            requires_downloaded_weights=False,
            trainable_in_phase_3a=False,
            rationale=(
                "Grad-CAM exists as a heatmap utility, but no trained artifact or "
                "manipulation-boundary detector exists."
            ),
        ),
    )
}


@dataclass(frozen=True)
class VisualModelSpec:
    """Explicit identifier, version and behavior contract for Phase 3B."""

    model_id: str
    version: str
    display_name: str
    implementation_status: str
    kind: str
    input_contract: str
    output_contract: str
    pretrained_policy: str
    claim_boundary: str

    def __post_init__(self) -> None:
        if self.implementation_status not in IMPLEMENTATION_STATUSES:
            raise ValueError(
                f"invalid implementation status: {self.implementation_status}"
            )
        if self.kind not in {
            "classifier",
            "feature_extractor",
            "temporal_classifier",
            "unavailable",
        }:
            raise ValueError(f"invalid model kind: {self.kind}")
        if not all(
            isinstance(value, str) and value.strip()
            for value in (
                self.model_id,
                self.version,
                self.display_name,
                self.input_contract,
                self.output_contract,
                self.pretrained_policy,
                self.claim_boundary,
            )
        ):
            raise ValueError("visual model specs require non-empty descriptive fields")

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_id": self.model_id,
            "version": self.version,
            "display_name": self.display_name,
            "implementation_status": self.implementation_status,
            "kind": self.kind,
            "input_contract": self.input_contract,
            "output_contract": self.output_contract,
            "pretrained_policy": self.pretrained_policy,
            "claim_boundary": self.claim_boundary,
        }


VISUAL_MODEL_SPECS: Mapping[str, VisualModelSpec] = {
    spec.model_id: spec
    for spec in (
        VisualModelSpec(
            model_id="efficientnet_b0_v1",
            version="1.0.0",
            display_name=ARCHITECTURE_NAME,
            implementation_status="IMPLEMENTED AND TESTED",
            kind="classifier",
            input_contract="Normalized float tensor (B, 3, 128, 128) from core.preprocessing.",
            output_contract="One logit per image (B, 1); higher logit means FAKE.",
            pretrained_policy=(
                "Default is from-scratch with no download. Existing compatible local "
                "checkpoints load through core.checkpoint with weights_only=True."
            ),
            claim_boundary=(
                "Preserved baseline software only; no research accuracy or "
                "Indic-language claim is made."
            ),
        ),
        VisualModelSpec(
            model_id="xception_v1",
            version="1.0.0",
            display_name="Xception-style visual detector v1",
            implementation_status="IMPLEMENTED AND TESTED",
            kind="classifier",
            input_contract="Normalized float tensor (B, 3, H, W), H,W >= 64.",
            output_contract="One logit per image (B, 1); higher logit means FAKE.",
            pretrained_policy=(
                "Default is from-scratch. pretrained=True requires an explicit local "
                "verified checkpoint path; no automatic weight download exists."
            ),
            claim_boundary=(
                "Forward pass and configuration are software-tested. It is untrained "
                "unless a separately approved run produces a new checkpoint."
            ),
        ),
        VisualModelSpec(
            model_id="frequency_features_v1",
            version="1.0.0",
            display_name="Frequency artifact feature extractor v1",
            implementation_status="IMPLEMENTED AND TESTED",
            kind="feature_extractor",
            input_contract="Float tensor (B, 3, H, W), H,W >= 16.",
            output_contract="Normalized FFT/DCT/high-frequency maps and descriptive summaries.",
            pretrained_policy="No weights or downloads are used.",
            claim_boundary=(
                "Features are not predictions. Frequency anomalies are not proof of manipulation."
            ),
        ),
        VisualModelSpec(
            model_id="spatial_artifact_features_v1",
            version="1.0.0",
            display_name="Spatial artifact feature extractor v1",
            implementation_status="IMPLEMENTED AND TESTED",
            kind="feature_extractor",
            input_contract="Float tensor (B, 3, H, W), H,W >= 16.",
            output_contract="Descriptive texture/boundary/resampling/compression summaries.",
            pretrained_policy="No weights or downloads are used.",
            claim_boundary=(
                "Descriptors are not manipulation localization and do not prove fakery."
            ),
        ),
        VisualModelSpec(
            model_id="temporal_transformer_v1",
            version="1.0.0",
            display_name="Temporal Transformer deepfake detector v1",
            implementation_status="IMPLEMENTED AND TESTED",
            kind="temporal_classifier",
            input_contract="Feature sequence tensor (B, T, D), T>=1, with optional boolean mask (B, T).",
            output_contract="One logit per clip (B, 1); higher logit means FAKE.",
            pretrained_policy=(
                "Default is from-scratch. pretrained=True requires an explicit local "
                "verified checkpoint path; no automatic weight download exists."
            ),
            claim_boundary=(
                "Software architecture only; no real-data training, accuracy, or "
                "generalization claim is made."
            ),
        ),
        VisualModelSpec(
            model_id="temporal_gru_v1",
            version="1.0.0",
            display_name="Temporal GRU deepfake detector baseline v1",
            implementation_status="IMPLEMENTED AND TESTED",
            kind="temporal_classifier",
            input_contract="Feature sequence tensor (B, T, D), T>=1, with optional boolean mask (B, T).",
            output_contract="One logit per clip (B, 1); higher logit means FAKE.",
            pretrained_policy=(
                "Default is from-scratch. pretrained=True requires an explicit local "
                "verified checkpoint path; no automatic weight download exists."
            ),
            claim_boundary=(
                "Lightweight software baseline only; no real-data training, accuracy, or "
                "generalization claim is made."
            ),
        ),
        VisualModelSpec(
            model_id="vision_transformer_v1",
            version="0.0.0",
            display_name="Vision Transformer",
            implementation_status="NOT IMPLEMENTED",
            kind="unavailable",
            input_contract="Not defined.",
            output_contract="Not defined.",
            pretrained_policy="No weights may be downloaded.",
            claim_boundary="No ViT model or research result exists in this checkout.",
        ),
    )
}


def build_image_model(
    architecture_id: str = "efficientnet_b0",
    *,
    pretrained: bool = False,
) -> DeepfakeModel:
    """Build only a locally verifiable image model.

    ``pretrained=True`` is refused because Phase 3A forbids weight downloads.
    """

    if pretrained:
        raise UnsupportedArchitectureError(
            "Pretrained weight downloads are forbidden in Phase 3A"
        )
    entry = VISUAL_ARCHITECTURES.get(architecture_id)
    if entry is None:
        raise UnsupportedArchitectureError(f"Unknown architecture: {architecture_id}")
    if entry.architecture_id != "efficientnet_b0":
        raise UnsupportedArchitectureError(
            f"{entry.display_name} is {entry.implementation_status}; no local model was built"
        )
    return DeepfakeModel(pretrained=False)


def load_pretrained_weights_safely(
    model: Any,
    path: str,
    *,
    expected_architecture: str | None = None,
) -> dict[str, Any]:
    """Strictly load caller-supplied local weights without pickle fallback."""

    payload = load_safely(path)
    if isinstance(payload, Mapping):
        state = payload.get("model_state_dict", payload.get("state_dict"))
        if state is None:
            state = payload
    else:
        state = payload
    if not isinstance(state, Mapping) or not all(
        hasattr(value, "shape") for value in state.values()
    ):
        raise CheckpointError(f"No tensor state dict found in {path}")
    errors = validate_state_dict(model, state)
    if errors:
        raise CheckpointError(
            "Incompatible pretrained weights were not loaded: " + "; ".join(errors)
        )
    model.load_state_dict(state, strict=True)
    metadata = {
        key: value
        for key, value in payload.items()
        if isinstance(key, str)
        and isinstance(value, (str, int, float, bool, type(None)))
    } if isinstance(payload, Mapping) else {}
    if expected_architecture and metadata.get("architecture") not in {
        None,
        expected_architecture,
    }:
        raise CheckpointError(
            "Checkpoint architecture "
            f"{metadata.get('architecture')!r} does not match {expected_architecture!r}"
        )
    return metadata


def build_visual_model(
    model_id: str | None = None,
    *,
    config: (
        EfficientNetConfig
        | XceptionConfig
        | TemporalTransformerConfig
        | TemporalGRUConfig
        | Mapping[str, Any]
        | None
    ) = None,
    pretrained: bool | None = None,
    pretrained_weights_path: str | None = None,
) -> Any:
    """Build a phase-3B/3H.2 visual or temporal model from an explicit identifier."""

    if config is not None and isinstance(
        config,
        (EfficientNetConfig, XceptionConfig, TemporalTransformerConfig, TemporalGRUConfig),
    ):
        active_id = config.model_id
        active_config: Any = config
    elif isinstance(config, Mapping):
        active_id = str(config.get("model_id", model_id or "efficientnet_b0_v1"))
        active_config = None
    else:
        active_id = model_id or "efficientnet_b0_v1"
        active_config = None

    if model_id is not None and model_id != active_id and not (
        model_id == "efficientnet_b0" and active_id == "efficientnet_b0_v1"
    ):
        raise UnsupportedArchitectureError(
            f"model_id {model_id!r} conflicts with config model_id {active_id!r}"
        )

    spec = VISUAL_MODEL_SPECS.get(active_id)
    if spec is None:
        raise UnsupportedArchitectureError(
            f"Unknown model id {active_id!r}; supported ids: "
            + ", ".join(sorted(VISUAL_MODEL_SPECS))
        )
    if spec.implementation_status == "NOT IMPLEMENTED":
        raise UnsupportedArchitectureError(
            f"{spec.display_name} is {spec.implementation_status}; no model was built"
        )
    if spec.kind not in {"classifier", "temporal_classifier"}:
        raise UnsupportedArchitectureError(
            f"{active_id} is a {spec.kind}, not a classifier. "
            "Use the dedicated feature extractor API."
        )

    if active_config is None:
        active_config = config_from_mapping(
            active_id, config if isinstance(config, Mapping) else {}
        )

    if active_config.version != spec.version:
        raise UnsupportedArchitectureError(
            f"Unsupported version {active_config.version!r} for {active_id}; "
            f"expected {spec.version!r}"
        )

    if pretrained is not None or pretrained_weights_path is not None:
        payload = active_config.to_dict()
        if pretrained is not None:
            payload["pretrained"] = pretrained
        if pretrained_weights_path is not None:
            payload["pretrained_weights_path"] = pretrained_weights_path
        active_config = config_from_mapping(active_id, payload)

    if isinstance(active_config, EfficientNetConfig):
        model = DeepfakeModel(pretrained=False)
        expected_architecture = ARCHITECTURE_NAME
    elif isinstance(active_config, XceptionConfig):
        model = build_xception_model(active_config)
        expected_architecture = XceptionStyleDetector.architecture
    elif isinstance(active_config, TemporalTransformerConfig):
        model = build_temporal_model(active_config.model_id, active_config)
        expected_architecture = TemporalTransformerDetector.architecture
    elif isinstance(active_config, TemporalGRUConfig):
        model = build_temporal_model(active_config.model_id, active_config)
        expected_architecture = TemporalGRUDetector.architecture
    else:
        raise UnsupportedArchitectureError(
            f"No factory is registered for config type {type(active_config).__name__}"
        )

    if active_config.pretrained:
        if not active_config.pretrained_weights_path:
            raise UnsupportedArchitectureError(PRETRAINED_PATH_REQUIRED)
        load_pretrained_weights_safely(
            model,
            active_config.pretrained_weights_path,
            expected_architecture=expected_architecture,
        )
    return model


def visual_architecture_report() -> dict[str, Any]:
    """Return the Phase 3A catalog as a deterministic JSON-safe report."""

    return {
        "catalog_scope": "software availability only; not a performance ranking",
        "entries": {
            key: entry.to_dict() for key, entry in sorted(VISUAL_ARCHITECTURES.items())
        },
        "recommended_first_research_implementation": (
            "Retain EfficientNet-B0 as the control and add an ablatable frequency/"
            "artifact branch only after authorized data and governance approval."
        ),
        "claim_boundary": (
            "No architecture in this catalog is reported as accurate, generalizable "
            "or production ready."
        ),
    }


def visual_model_catalog_report() -> dict[str, Any]:
    """Return the explicit Phase 3B identifier/version catalog."""

    return {
        "catalog_scope": (
            "Explicit identifiers, versions and software contracts; not a benchmark"
        ),
        "entries": {
            key: spec.to_dict() for key, spec in sorted(VISUAL_MODEL_SPECS.items())
        },
        "legacy_aliases": {
            "efficientnet_b0": "efficientnet_b0_v1",
            "xception_style_v1": "xception_v1",
        },
        "claim_boundary": (
            "No entry is research-validated. Feature extractors are not classifiers, "
            "and classifiers are untrained unless a separately approved checkpoint exists."
        ),
    }


__all__ = [
    "PRETRAINED_PATH_REQUIRED",
    "VISUAL_ARCHITECTURES",
    "VISUAL_MODEL_SPECS",
    "UnsupportedArchitectureError",
    "VisualArchitecture",
    "VisualModelSpec",
    "build_image_model",
    "build_temporal_model",
    "build_visual_model",
    "load_pretrained_weights_safely",
    "visual_architecture_report",
    "visual_model_catalog_report",
]
