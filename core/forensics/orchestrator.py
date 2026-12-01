"""End-to-end image forensics orchestration.

This module connects the existing classifier pipeline with Phase 3E forensic
components. It deliberately does not create a second report schema, a second
model loader or a heuristic-to-probability conversion.

The classifier result remains authoritative for REAL/FAKE. Descriptors,
suspicious-region rankings, Grad-CAM, localization overlays and uncertainty
reviews are separately labelled evidence with their own claim boundaries.
"""

from __future__ import annotations

import hashlib
import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
import torch

from core.config import Settings, get_settings
from core.forensics.features import (
    FORENSIC_PREPROCESSING_PROFILE,
    ForensicFeatureConfig,
    batch_forensic_descriptors,
)
from core.forensics.localization import localization_capability_report
from core.forensics.regions import (
    PatchGridConfig,
    analyze_suspicious_regions,
)
from core.forensics.robustness import (
    TRANSFORM_NAMES,
    RobustnessResult,
    TransformSpec,
    apply_robustness_pipeline,
    robustness_capability_report,
)
from core.forensics.uncertainty import (
    UncertaintyConfig,
    assess_prediction_uncertainty,
    unavailable_uncertainty,
    uncertainty_capability_report,
)
from core.forensics.visual_report import (
    VISUAL_REPORT_CLAIM_BOUNDARY,
    ModelIdentity,
    PredictionRecord,
    VisualForensicReport,
    build_visual_forensic_report,
    input_metadata_from_image,
    model_identity_from_image_result,
    phase3e_component_availability,
)
from core.interfaces.capabilities import capability_report
from core.interfaces.contracts import RUNTIME_STATUSES
from core.models import VISUAL_MODEL_SPECS
from core.preprocessing import IMAGE_SIZE, bgr_to_rgb, validate_rgb_image

LOG = logging.getLogger(__name__)

# Pipeline imports are deliberately deferred. `core/__init__.py` imports the
# forensics package eagerly, while `pipelines.model_cache` imports
# `core.checkpoint`; importing pipelines at module load time would create an
# import cycle for callers that enter through `system.inference` or the CLI.
process_image: Any | None = None
get_device: Any | None = None
load_model: Any | None = None


def _ensure_pipeline_dependencies() -> None:
    """Bind the canonical pipeline functions on first analysis run."""

    global process_image, get_device, load_model
    if process_image is None:
        from pipelines.image_pipeline import process_image as _process_image
        from pipelines.model_cache import get_device as _get_device
        from pipelines.model_cache import load_model as _load_model

        process_image = _process_image
        get_device = _get_device
        load_model = _load_model

ORCHESTRATOR_PROVENANCE = (
    "core.forensics.orchestrator:end_to_end_image_analysis_pipeline"
)

ORCHESTRATOR_LIMITATIONS = (
    "The classifier score is sigmoid(logit) and is not calibrated.",
    "Suspicious regions are deterministic heuristics, not verified manipulation masks or probabilities.",
    "Grad-CAM illustrates model attention and is not localization ground truth or causal evidence.",
    "Frequency and spatial descriptors are forensic features, not classification probabilities.",
    "No trained localization model exists in this checkout; no model-generated mask was produced.",
    "Robustness previews are exploratory transforms, not accuracy or degradation measurements.",
)

ROBUSTNESS_COMPARISON_BOUNDARY = (
    "Original versus transformed predictions are an exploratory preprocessing "
    "comparison. They are not a validated robustness benchmark, accuracy "
    "measurement or degradation estimate."
)


class ForensicAnalysisError(ValueError):
    """A safe, typed failure from the forensic orchestration layer."""

    def __init__(
        self,
        message: str,
        *,
        error_type: str = "invalid_image",
        components: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.error_type = error_type
        self.components = dict(components or {})


@dataclass(frozen=True)
class ImageValidationConfig:
    """Bounds applied to caller-supplied images before any processing."""

    min_width: int = 16
    min_height: int = 16
    max_width: int = 4096
    max_height: int = 4096
    max_pixels: int = 8_000_000

    def __post_init__(self) -> None:
        for name in ("min_width", "min_height", "max_width", "max_height", "max_pixels"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.min_width > self.max_width or self.min_height > self.max_height:
            raise ValueError("minimum image dimensions must not exceed maximum dimensions")

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_width": self.min_width,
            "min_height": self.min_height,
            "max_width": self.max_width,
            "max_height": self.max_height,
            "max_pixels": self.max_pixels,
            "coordinate_space": "original_pixel",
        }


@dataclass(frozen=True)
class ForensicAnalysisOptions:
    """Caller-controlled forensic components and processing parameters."""

    include_suspicious_regions: bool = True
    include_descriptors: bool = True
    include_gradcam: bool = True
    include_uncertainty: bool = True
    include_localization: bool = False
    include_robustness: bool = False
    compare_transformed_prediction: bool = False
    robustness_specs: tuple[TransformSpec, ...] = ()
    grid_config: PatchGridConfig = PatchGridConfig()
    feature_config: ForensicFeatureConfig = ForensicFeatureConfig()
    uncertainty_config: UncertaintyConfig = UncertaintyConfig()
    image_validation: ImageValidationConfig | None = None
    model_id: str = "efficientnet_b0_v1"
    threshold: float | None = None
    output_dir: Path | None = None
    artifact_url_prefix: str | None = "/artifacts"

    def __post_init__(self) -> None:
        for name in (
            "include_suspicious_regions",
            "include_descriptors",
            "include_gradcam",
            "include_uncertainty",
            "include_localization",
            "include_robustness",
            "compare_transformed_prediction",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ValueError(f"{name} must be a boolean")
        if not isinstance(self.grid_config, PatchGridConfig):
            raise ValueError("grid_config must be a PatchGridConfig")
        if not isinstance(self.feature_config, ForensicFeatureConfig):
            raise ValueError("feature_config must be a ForensicFeatureConfig")
        if not isinstance(self.uncertainty_config, UncertaintyConfig):
            raise ValueError("uncertainty_config must be an UncertaintyConfig")
        if self.image_validation is not None and not isinstance(
            self.image_validation, ImageValidationConfig
        ):
            raise ValueError("image_validation must be an ImageValidationConfig or None")
        if not isinstance(self.model_id, str) or not self.model_id:
            raise ValueError("model_id must be a non-empty string")
        if self.model_id not in VISUAL_MODEL_SPECS:
            raise ValueError("model_id is not present in the visual model catalog")
        spec = VISUAL_MODEL_SPECS[self.model_id]
        if spec.kind != "classifier" or spec.implementation_status != "IMPLEMENTED AND TESTED":
            raise ValueError("selected model is not a supported classifier")
        # The existing cached inference path loads the verified Phase 0
        # EfficientNet-B0 checkpoint. Other catalog entries are software-only
        # and would require a separately authorized checkpoint and pipeline.
        if self.model_id != "efficientnet_b0_v1":
            raise ValueError(
                "only efficientnet_b0_v1 is supported by the cached inference pipeline"
            )
        if self.threshold is not None:
            value = float(self.threshold)
            if not 0.0 <= value <= 1.0:
                raise ValueError("threshold must be between 0 and 1")
            object.__setattr__(self, "threshold", value)
        specs = tuple(self.robustness_specs)
        if not all(isinstance(item, TransformSpec) for item in specs):
            raise ValueError("robustness_specs must contain TransformSpec instances")
        object.__setattr__(self, "robustness_specs", specs)
        if self.output_dir is not None and not isinstance(self.output_dir, (str, Path)):
            raise ValueError("output_dir must be a path or None")
        if self.output_dir is not None:
            object.__setattr__(self, "output_dir", Path(self.output_dir))
        if self.compare_transformed_prediction and not self.include_robustness:
            raise ValueError(
                "compare_transformed_prediction requires include_robustness"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "include_suspicious_regions": self.include_suspicious_regions,
            "include_descriptors": self.include_descriptors,
            "include_gradcam": self.include_gradcam,
            "include_uncertainty": self.include_uncertainty,
            "include_localization": self.include_localization,
            "include_robustness": self.include_robustness,
            "compare_transformed_prediction": self.compare_transformed_prediction,
            "model_id": self.model_id,
            "threshold": self.threshold,
            "patch_grid": self.grid_config.to_dict(),
            "forensic_features": self.feature_config.to_dict(),
            "uncertainty": self.uncertainty_config.to_dict(),
            "image_validation": (
                self.image_validation.to_dict()
                if self.image_validation is not None
                else None
            ),
            "robustness_transforms": [item.to_dict() for item in self.robustness_specs],
        }


@dataclass(frozen=True)
class ComponentExecution:
    """One component's actual runtime state, separate from implementation status."""

    name: str
    status: str
    implementation_status: str
    reason: str = ""
    details: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("component name must be a non-empty string")
        if self.status not in RUNTIME_STATUSES:
            raise ValueError(f"unknown runtime status: {self.status}")
        if not isinstance(self.reason, str):
            raise ValueError("reason must be a string")
        if self.details is not None and not isinstance(self.details, Mapping):
            raise ValueError("details must be a mapping or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": self.status,
            "implementation_status": self.implementation_status,
            "reason": self.reason,
            "details": dict(self.details) if self.details else None,
        }


@dataclass(frozen=True)
class OrchestratedForensicAnalysis:
    """A classifier result plus separately serialized forensic evidence."""

    prediction: Mapping[str, Any]
    report: VisualForensicReport
    components: tuple[ComponentExecution, ...]
    robustness_preview: Mapping[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        payload = dict(self.prediction)
        payload["forensics"] = self.report.to_dict()
        payload["components"] = {
            component.name: component.to_dict() for component in self.components
        }
        payload["processing"] = dict(self.report.to_dict().get("processing_config") or {})
        payload["limitations"] = list(self.report.limitations)
        payload["provenance"] = dict(self.report.to_dict().get("provenance") or {})
        if self.robustness_preview is not None:
            payload["robustness_preview"] = dict(self.robustness_preview)
        return payload


def _is_int(value: Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def validate_image_array(
    image: np.ndarray, config: ImageValidationConfig | None = None
) -> dict[str, Any]:
    """Validate dimensions and return safe original-image metadata."""

    active = config or ImageValidationConfig()
    if not isinstance(active, ImageValidationConfig):
        raise ValueError("config must be an ImageValidationConfig or None")
    rgb = validate_rgb_image(image)
    height, width = rgb.shape[:2]
    if width < active.min_width or height < active.min_height:
        raise ValueError(
            f"Image must be at least {active.min_width}x{active.min_height} pixels"
        )
    if width > active.max_width or height > active.max_height:
        raise ValueError(
            f"Image dimensions exceed the {active.max_width}x{active.max_height} limit"
        )
    pixels = height * width
    if pixels > active.max_pixels:
        raise ValueError(f"Image exceeds the {active.max_pixels} pixel limit")
    return {
        "height": height,
        "width": width,
        "channels": 3,
        "pixel_count": pixels,
        "dtype": str(rgb.dtype),
        "coordinate_space": "original_pixel",
    }


def load_validated_rgb(
    path: str | Path, config: ImageValidationConfig | None = None
) -> np.ndarray:
    """Read one image from disk and validate it before analysis."""

    source = Path(path).expanduser()
    if not source.is_file():
        raise ForensicAnalysisError("Image not found", error_type="not_found")
    image_bgr = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise ForensicAnalysisError(
            "Image could not be decoded by OpenCV", error_type="invalid_image"
        )
    try:
        rgb = bgr_to_rgb(image_bgr)
        validate_image_array(rgb, config)
    except (TypeError, ValueError) as exc:
        raise ForensicAnalysisError(str(exc), error_type="invalid_image") from exc
    return rgb


def _safe_checkpoint_name(checkpoint: Any) -> str | None:
    if not checkpoint:
        return None
    return Path(str(checkpoint)).name


def _sanitized_model_identity(
    result: Mapping[str, Any], model_id: str
) -> ModelIdentity:
    derived = model_identity_from_image_result(result, model_id=model_id)
    return ModelIdentity(
        model_id=derived.model_id,
        version=derived.version,
        display_name=derived.display_name,
        checkpoint=_safe_checkpoint_name(result.get("checkpoint")),
        prediction_source=derived.prediction_source,
    )


def _safe_artifact_stem(source_name: str, suffix: str) -> str:
    digest = hashlib.sha256(f"{source_name}:{suffix}".encode("utf-8")).hexdigest()[:10]
    clean = "".join(char if char.isalnum() or char in "-_" else "_" for char in source_name)
    return f"{clean[:48] or 'image'}_{digest}"


def _write_preview_image(
    rgb: np.ndarray,
    *,
    output_dir: Path,
    source_name: str,
    tag: str,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    destination = output_dir / f"{_safe_artifact_stem(source_name, tag)}_preview.png"
    if not destination.exists():
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        if not cv2.imwrite(str(destination), bgr):
            raise ForensicAnalysisError(
                "Could not write the transformed preview", error_type="preprocessing_error"
            )
    return destination


def build_transform_spec(
    name: str | None,
    *,
    value: float | None = None,
    seed: int = 0,
) -> TransformSpec | None:
    """Build one allowlisted deterministic transform from API-style inputs."""

    if name is None or not str(name).strip():
        return None
    active_name = str(name).strip().lower()
    if active_name not in TRANSFORM_NAMES:
        raise ValueError("unsupported robustness transform")
    if not _is_int(seed) or not 0 <= seed <= 2**32 - 1:
        raise ValueError("seed must be an integer between 0 and 2^32-1")
    numeric = None if value is None else float(value)
    if numeric is not None and not np.isfinite(numeric):
        raise ValueError("transform value must be finite")

    if active_name == "jpeg":
        quality = 85 if numeric is None else int(round(numeric))
        return TransformSpec("jpeg", quality=quality, seed=seed)
    if active_name == "resize":
        return TransformSpec("resize", scale=1.0 if numeric is None else numeric, seed=seed)
    if active_name == "downscale":
        return TransformSpec("downscale", scale=0.5 if numeric is None else numeric, seed=seed)
    if active_name == "upscale":
        return TransformSpec("upscale", scale=2.0 if numeric is None else numeric, seed=seed)
    if active_name == "blur":
        return TransformSpec("blur", sigma=1.2 if numeric is None else numeric, seed=seed)
    if active_name == "noise":
        return TransformSpec("noise", noise_std=5.0 if numeric is None else numeric, seed=seed)
    if active_name == "brightness":
        return TransformSpec("brightness", brightness_delta=10.0 if numeric is None else numeric, seed=seed)
    if active_name == "contrast":
        return TransformSpec("contrast", contrast_factor=1.1 if numeric is None else numeric, seed=seed)
    return TransformSpec("sharpen", sharpen_strength=0.5 if numeric is None else numeric, seed=seed)


def _transformed_prediction(
    preview_path: Path,
    *,
    model: torch.nn.Module,
    device: torch.device,
    output_dir: Path,
    threshold: float,
) -> dict[str, Any]:
    result = process_image(
        preview_path,
        model=model,
        device=device,
        output_dir=output_dir,
        artifact_url_prefix=None,
        generate_gradcam=False,
        threshold=threshold,
    )
    if result.get("status") != "success":
        return {
            "status": "UNAVAILABLE",
            "reason": "Transformed-image inference did not complete.",
        }
    return {
        "status": "SUCCESS",
        "prediction": result.get("prediction"),
        "fake_probability": result.get("fake_probability"),
        "threshold": result.get("threshold"),
    }


def _run_robustness_preview(
    rgb: np.ndarray,
    *,
    options: ForensicAnalysisOptions,
    settings: Settings,
    source_name: str,
    model: torch.nn.Module,
    device: torch.device,
    threshold: float,
) -> tuple[Mapping[str, Any], ComponentExecution]:
    if not options.include_robustness:
        return (
            {
                "status": "NOT_SUPPORTED",
                "reason": "Robustness preview was not requested.",
                "claim_boundary": ROBUSTNESS_COMPARISON_BOUNDARY,
            },
            ComponentExecution(
                "robustness_preview",
                "NOT_SUPPORTED",
                "IMPLEMENTED AND TESTED",
                "Robustness preview was not requested.",
            ),
        )
    if not options.robustness_specs:
        return (
            {
                "status": "NOT_SUPPORTED",
                "reason": "No supported transform was selected.",
                "claim_boundary": ROBUSTNESS_COMPARISON_BOUNDARY,
            },
            ComponentExecution(
                "robustness_preview",
                "NOT_SUPPORTED",
                "IMPLEMENTED AND TESTED",
                "No supported transform was selected.",
            ),
        )

    try:
        result: RobustnessResult = apply_robustness_pipeline(rgb, options.robustness_specs)
        if result.status != "COMPLETED":
            raise ValueError("Robustness pipeline returned no transforms")
        output_dir = options.output_dir or settings.output_dir
        preview_path = _write_preview_image(
            result.final_image,
            output_dir=output_dir,
            source_name=source_name,
            tag="robust",
        )
        url = None
        if options.artifact_url_prefix:
            url = (
                f"{options.artifact_url_prefix.rstrip('/')}/{preview_path.name}"
            )
        comparison = None
        if options.compare_transformed_prediction:
            comparison = {
                "status": "COMPLETED",
                "kind": "exploratory_prediction_comparison",
                "original": {
                    "prediction": None,
                    "fake_probability": None,
                },
                "transformed": _transformed_prediction(
                    preview_path,
                    model=model,
                    device=device,
                    output_dir=output_dir,
                    threshold=threshold,
                ),
                "threshold": threshold,
                "claim_boundary": ROBUSTNESS_COMPARISON_BOUNDARY,
            }
        serialized = result.to_dict()
        payload = {
            "status": "SUCCESS",
            "preview_url": url,
            "source_immutable": True,
            "transform_count": serialized["transform_count"],
            "transforms": [
                {"name": item.name, **dict(item.to_dict())}
                for item in result.transforms
            ],
            "before_shape": list(result.source_shape),
            "after_shape": list(result.final_shape),
            "before_sha256": result.source_sha256,
            "after_sha256": serialized["final_sha256"],
            "comparison": comparison,
            "claim_boundary": ROBUSTNESS_COMPARISON_BOUNDARY,
        }
        return (
            payload,
            ComponentExecution(
                "robustness_preview",
                "SUCCESS",
                "IMPLEMENTED AND TESTED",
                "Deterministic transforms were applied in memory.",
                {
                    "transform_count": serialized["transform_count"],
                    "before_shape": list(result.source_shape),
                    "after_shape": list(result.final_shape),
                },
            ),
        )
    except Exception:
        LOG.exception("Robustness preview failed")
        return (
            {
                "status": "UNAVAILABLE",
                "reason": "Robustness transforms could not be completed.",
                "claim_boundary": ROBUSTNESS_COMPARISON_BOUNDARY,
            },
            ComponentExecution(
                "robustness_preview",
                "UNAVAILABLE",
                "IMPLEMENTED AND TESTED",
                "Robustness transforms could not be completed.",
            ),
        )


def _component_execution_from_analysis(
    analysis: Mapping[str, Any], enabled: bool
) -> tuple[list[Mapping[str, Any]], ComponentExecution]:
    if not enabled:
        return (
            [],
            ComponentExecution(
                "suspicious_regions",
                "NOT_SUPPORTED",
                "IMPLEMENTED AND TESTED",
                "Suspicious-region analysis was not requested.",
            ),
        )
    if analysis.get("status") == "COMPLETED":
        regions = list(analysis.get("suspicious_regions") or [])
        return (
            regions,
            ComponentExecution(
                "suspicious_regions",
                "SUCCESS",
                "IMPLEMENTED AND TESTED",
                "Deterministic heuristic patch ranking completed.",
                {
                    "patch_count": analysis.get("patch_count"),
                    "reported_region_count": len(regions),
                },
            ),
        )
    return (
        [],
        ComponentExecution(
            "suspicious_regions",
            "NOT_SUPPORTED",
            "IMPLEMENTED AND TESTED",
            str(analysis.get("reason") or "No valid patch grid was available."),
        ),
    )


def run_visual_forensics(
    image_path: str | Path,
    *,
    options: ForensicAnalysisOptions | None = None,
    settings: Settings | None = None,
) -> OrchestratedForensicAnalysis:
    """Run classifier-backed image analysis with optional forensic components.

    The model is resolved once from the existing thread-safe cache and reused
    for inference and optional transformed-image comparison. Every optional
    component records its own runtime status and cannot alter the classifier
    result.
    """

    active = options or ForensicAnalysisOptions()
    if not isinstance(active, ForensicAnalysisOptions):
        raise ValueError("options must be a ForensicAnalysisOptions or None")
    _ensure_pipeline_dependencies()
    active_settings = settings or get_settings()
    validation = active.image_validation or ImageValidationConfig(
        max_width=active_settings.max_image_width,
        max_height=active_settings.max_image_height,
        max_pixels=active_settings.max_image_pixels,
    )
    if validation is not active.image_validation:
        active = replace(active, image_validation=validation)
    source_path = Path(image_path).expanduser()
    source_name = source_path.name or "upload"

    if source_path.suffix.lower() not in active_settings.allowed_image_extensions:
        raise ForensicAnalysisError(
            "Unsupported image extension", error_type="unsupported_format"
        )
    rgb = load_validated_rgb(source_path, validation)
    validation_metadata = validate_image_array(rgb, validation)

    device = get_device(force_cpu=active_settings.force_cpu)
    try:
        model = load_model(device=device)
    except Exception:
        raise ForensicAnalysisError(
            "The visual classifier could not be loaded",
            error_type="model_unavailable",
            components={
                "image_validation": ComponentExecution(
                    "image_validation",
                    "SUCCESS",
                    "IMPLEMENTED AND TESTED",
                    "Image geometry passed validation.",
                    validation_metadata,
                ).to_dict(),
                "classifier": ComponentExecution(
                    "classifier", "UNAVAILABLE", "IMPLEMENTED AND TESTED",
                    "The cached classifier could not be loaded.",
                ).to_dict(),
            },
        ) from None

    output_dir = active.output_dir or active_settings.output_dir
    prediction_result = process_image(
        source_path,
        model=model,
        device=device,
        output_dir=output_dir,
        artifact_url_prefix=active.artifact_url_prefix,
        generate_gradcam=active.include_gradcam,
        threshold=active.threshold,
    )
    if prediction_result.get("status") != "success":
        raise ForensicAnalysisError(
            str(prediction_result.get("error") or "Image classification failed"),
            error_type=str(prediction_result.get("error_type") or "inference_error"),
            components={
                "image_validation": ComponentExecution(
                    "image_validation",
                    "SUCCESS",
                    "IMPLEMENTED AND TESTED",
                    "Image geometry passed validation.",
                    validation_metadata,
                ).to_dict(),
                "classifier": ComponentExecution(
                    "classifier",
                    "UNAVAILABLE",
                    "IMPLEMENTED AND TESTED",
                    str(prediction_result.get("error") or "Classification failed."),
                ).to_dict(),
            },
        )

    components: list[ComponentExecution] = [
        ComponentExecution(
            "image_validation",
            "SUCCESS",
            "IMPLEMENTED AND TESTED",
            "Image geometry passed validation.",
            validation_metadata,
        ),
        ComponentExecution(
            "classifier",
            "SUCCESS",
            "IMPLEMENTED AND TESTED",
            "Cached EfficientNet-B0 classifier produced a one-logit prediction.",
            {
                "prediction": prediction_result.get("prediction"),
                "fake_probability": prediction_result.get("fake_probability"),
                "threshold": prediction_result.get("threshold"),
            },
        ),
    ]

    regions: list[Mapping[str, Any]] = []
    if active.include_suspicious_regions:
        try:
            region_analysis = analyze_suspicious_regions(
                rgb,
                grid_config=active.grid_config,
                feature_config=active.feature_config,
            )
            regions, region_component = _component_execution_from_analysis(
                region_analysis, enabled=True
            )
        except Exception:
            region_component = ComponentExecution(
                "suspicious_regions",
                "UNAVAILABLE",
                "IMPLEMENTED AND TESTED",
                "Suspicious-region analysis could not be completed.",
            )
    else:
        region_component = _component_execution_from_analysis({}, enabled=False)[1]
    components.append(region_component)

    descriptors_payload: dict[str, Any] | None = None
    if active.include_descriptors:
        try:
            tensor = torch.from_numpy(
                np.ascontiguousarray(rgb.transpose(2, 0, 1))
            ).unsqueeze(0).float().div(255.0)
            descriptors_payload = batch_forensic_descriptors(
                tensor,
                frequency_config=active.feature_config.frequency_config,
                spatial_config=active.feature_config.spatial_config,
            )
            if descriptors_payload.get("status") == "COMPLETED":
                descriptor_component = ComponentExecution(
                    "frequency_spatial_descriptors",
                    "SUCCESS",
                    "IMPLEMENTED AND TESTED",
                    "Whole-image deterministic descriptors were extracted.",
                )
            else:
                descriptors_payload = None
                descriptor_component = ComponentExecution(
                    "frequency_spatial_descriptors",
                    "UNAVAILABLE",
                    "IMPLEMENTED AND TESTED",
                    "Descriptor extraction did not complete.",
                )
        except Exception:
            descriptors_payload = None
            descriptor_component = ComponentExecution(
                "frequency_spatial_descriptors",
                "UNAVAILABLE",
                "IMPLEMENTED AND TESTED",
                "Descriptor extraction could not be completed.",
            )
    else:
        descriptor_component = ComponentExecution(
            "frequency_spatial_descriptors",
            "NOT_SUPPORTED",
            "IMPLEMENTED AND TESTED",
            "Descriptor extraction was not requested.",
        )
    components.append(descriptor_component)

    gradcam_payload: dict[str, Any] | None = None
    if active.include_gradcam:
        artifact = prediction_result.get("artifacts", {}).get("gradcam")
        if prediction_result.get("explanation_status") == "generated" and artifact:
            gradcam_payload = {
                "status": "SUCCESS",
                "url": artifact.get("url"),
                "local_path_disclosed": False,
                "claim_boundary": (
                    "Grad-CAM is a model-attention visualization, not manipulation "
                    "ground truth or validated localization."
                ),
            }
            gradcam_component = ComponentExecution(
                "gradcam",
                "SUCCESS",
                "IMPLEMENTED AND TESTED",
                "Grad-CAM artifact was generated by the existing inference pipeline.",
            )
        else:
            gradcam_payload = {
                "status": "UNAVAILABLE",
                "url": None,
                "reason": "Grad-CAM was unavailable for this run.",
            }
            gradcam_component = ComponentExecution(
                "gradcam",
                "UNAVAILABLE",
                "IMPLEMENTED AND TESTED",
                "Grad-CAM was unavailable for this run.",
            )
    else:
        gradcam_component = ComponentExecution(
            "gradcam",
            "NOT_SUPPORTED",
            "IMPLEMENTED AND TESTED",
            "Grad-CAM was not requested.",
        )
    components.append(gradcam_component)

    threshold = float(prediction_result["threshold"])
    fake_probability = float(prediction_result["fake_probability"])
    if active.include_uncertainty:
        assessment = assess_prediction_uncertainty(
            fake_probability,
            threshold=threshold,
            config=active.uncertainty_config,
        )
        uncertainty_payload: Mapping[str, Any] | None = assessment.to_dict()
        uncertainty_component = ComponentExecution(
            "uncertainty_review",
            "SUCCESS",
            "IMPLEMENTED AND TESTED",
            "Non-calibrated review signal computed from the classifier score.",
            {"outcome": assessment.outcome},
        )
    else:
        assessment = unavailable_uncertainty("Uncertainty review was not requested.")
        uncertainty_payload = assessment.to_dict()
        uncertainty_component = ComponentExecution(
            "uncertainty_review",
            "NOT_SUPPORTED",
            "IMPLEMENTED AND TESTED",
            "Uncertainty review was not requested.",
        )
    components.append(uncertainty_component)

    localization_status = "UNAVAILABLE" if active.include_localization else "NOT_SUPPORTED"
    localization_reason = (
        "No trained localization model exists in this checkout; no mask was generated."
    )
    components.append(
        ComponentExecution(
            "model_localization",
            localization_status,
            "NOT IMPLEMENTED",
            localization_reason,
        )
    )

    robustness_preview, robustness_component = _run_robustness_preview(
        rgb,
        options=active,
        settings=active_settings,
        source_name=source_name,
        model=model,
        device=device,
        threshold=threshold,
    )
    components.append(robustness_component)

    identity = _sanitized_model_identity(prediction_result, active.model_id)
    prediction_record = PredictionRecord.from_image_result(prediction_result)
    input_metadata = input_metadata_from_image(
        rgb, source_reference=source_name, color_order="RGB"
    )
    processing_config: dict[str, Any] = {
        "classifier_preprocessing": "core.preprocessing: RGB, 128x128 resize, ImageNet normalization",
        "classifier_input_size": list(IMAGE_SIZE),
        "threshold": threshold,
        "forensic_preprocessing_profile": FORENSIC_PREPROCESSING_PROFILE,
        "validation": active.image_validation.to_dict(),
        "options": active.to_dict(),
        "model_loaded_from_shared_cache": True,
        "source_file_modified": False,
    }
    provenance: dict[str, Any] = {
        "orchestrator": ORCHESTRATOR_PROVENANCE,
        "prediction_source": "pipelines.image_pipeline.process_image",
        "descriptor_source": "core.visual extractors via core.forensics.features",
        "suspicious_region_source": "core.forensics.regions:heuristic_patch_grid",
        "gradcam_source": "core.gradcam",
        "localization_source": "none; model localization is not implemented",
        "external_upload": False,
        "source_file_modified": False,
        "claim_boundary": VISUAL_REPORT_CLAIM_BOUNDARY,
    }
    availability: dict[str, Any] = phase3e_component_availability()
    availability["execution"] = {
        component.name: component.to_dict() for component in components
    }
    availability["existing_capability_declarations"] = capability_report()
    availability["localization_contract"] = localization_capability_report()
    availability["robustness_contract"] = robustness_capability_report()
    availability["uncertainty_contract"] = uncertainty_capability_report()

    report = build_visual_forensic_report(
        input_metadata=input_metadata,
        model_identity=identity,
        prediction=prediction_record,
        suspicious_regions=regions,
        descriptors=descriptors_payload,
        gradcam=gradcam_payload,
        uncertainty=uncertainty_payload,
        processing_config=processing_config,
        provenance=provenance,
        limitations=ORCHESTRATOR_LIMITATIONS,
        component_availability=availability,
    )
    return OrchestratedForensicAnalysis(
        prediction=prediction_result,
        report=report,
        components=tuple(components),
        robustness_preview=robustness_preview,
    )


def orchestration_capability_report() -> dict[str, Any]:
    """Describe the integration layer without making a research claim."""

    return {
        "schema": "indicdeepguard_phase3f_orchestration_capability_v1",
        "end_to_end_image_forensics": {
            "implementation_status": "IMPLEMENTED AND TESTED",
            "runtime_status": "SUCCESS",
            "description": (
                "Classifier inference, deterministic forensic components and the "
                "Phase 3E report are assembled by one orchestrator."
            ),
            "claim_boundary": VISUAL_REPORT_CLAIM_BOUNDARY,
        },
        "component_failure_isolation": {
            "implementation_status": "IMPLEMENTED AND TESTED",
            "runtime_status": "SUCCESS",
            "description": (
                "Optional forensic components report their own runtime status and "
                "never replace or alter the classifier prediction."
            ),
        },
        "model_generated_localization": {
            "implementation_status": "NOT IMPLEMENTED",
            "runtime_status": "UNAVAILABLE",
        },
        "robustness_metrics": {
            "implementation_status": "NOT IMPLEMENTED",
            "runtime_status": "UNAVAILABLE",
        },
    }


__all__ = [
    "ORCHESTRATOR_PROVENANCE",
    "ORCHESTRATOR_LIMITATIONS",
    "ROBUSTNESS_COMPARISON_BOUNDARY",
    "ComponentExecution",
    "ForensicAnalysisError",
    "ForensicAnalysisOptions",
    "ImageValidationConfig",
    "OrchestratedForensicAnalysis",
    "build_transform_spec",
    "load_validated_rgb",
    "orchestration_capability_report",
    "run_visual_forensics",
    "validate_image_array",
]
