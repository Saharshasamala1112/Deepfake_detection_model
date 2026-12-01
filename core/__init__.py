"""Canonical IndicDeepGuard Phase 0 core package.

Modules:
    config        - environment-backed configuration helpers
    preprocessing - shared visual preprocessing (RGB, resize, normalize)
    model         - EfficientNet-B0 binary classifier
    dataset       - folder-based real/fake image dataset
    checkpoint    - safe checkpoint inspection and loading
    metrics       - dependency-free binary classification metrics
    gradcam       - pure-PyTorch Grad-CAM for the visual model
    interfaces    - Phase 3A typed contracts and capability declarations
    models        - visual architecture catalog over the canonical model
    modalities    - image adapter and explicit video/audio capability stubs
    temporal      - frame sampling and caller-supplied score aggregation
    fusion        - software-tested fusion interface, not a fusion model
    explainability - evidence helpers that never invent localization
    forensics     - forensic reports, heuristics, localization contracts and robustness probes
    visual        - frequency and spatial artifact feature extractors
    training      - gated, reproducible Phase 3B training infrastructure
    evaluation    - Phase 3B metrics and evaluation reports
    experiments   - Phase 3C gated, reproducible visual benchmarking runner
"""

from .checkpoint import CheckpointError, load_model_checkpoint
from .dataset import DeepfakeDataset, ManifestImageDataset
from .evaluation import (
    EvaluationSample,
    build_evaluation_report,
    compute_visual_metrics,
)
from .experiments import (
    ExperimentGateReport,
    ExperimentSplitSet,
    VisualExperimentConfig,
    VisualExperimentRunner,
    build_experiment_model,
    check_experiment_gate,
)
from .explainability import evidence_from_modality_result
from .forensics import (
    ForensicFeatureConfig,
    ForensicReport,
    ModelIdentity,
    PatchGridConfig,
    PredictionRecord,
    TransformSpec,
    UncertaintyAssessment,
    UncertaintyConfig,
    VisualForensicReport,
    analyze_suspicious_regions,
    apply_robustness_pipeline,
    assess_prediction_uncertainty,
    build_forensic_report,
    build_visual_forensic_report,
    localization_capability_report,
    unavailable_localization,
)
from .fusion import FusionResult, fuse_modalities
from .interfaces import (
    CAPABILITIES,
    EvidenceItem,
    ModalityResult,
    capability_report,
    no_evidence_result,
)
from .metrics import binary_metrics
from .model import DeepfakeModel, logits_to_fake_probability
from .models import (
    XceptionConfig,
    XceptionStyleDetector,
    build_image_model,
    build_visual_model,
    visual_architecture_report,
    visual_model_catalog_report,
)
from .modalities import (
    audio_detection_result,
    image_result_from_model,
    temporal_video_result,
)
from .preprocessing import bgr_to_rgb, build_eval_transform, build_train_transform
from .temporal import FrameSamplingConfig, plan_frame_indices
from .training import (
    TrainingAuthorization,
    TrainingConfig,
    VisualTrainer,
    check_dataset_gate,
    set_seed,
)
from .visual import (
    FrequencyFeatureConfig,
    SpatialArtifactConfig,
    extract_frequency_features,
    extract_spatial_artifact_features,
)

__all__ = [
    "CAPABILITIES",
    "CheckpointError",
    "DeepfakeDataset",
    "DeepfakeModel",
    "EvaluationSample",
    "EvidenceItem",
    "ExperimentGateReport",
    "ForensicFeatureConfig",
    "ExperimentSplitSet",
    "ForensicReport",
    "FrequencyFeatureConfig",
    "FusionResult",
    "ManifestImageDataset",
    "ModelIdentity",
    "ModalityResult",
    "PatchGridConfig",
    "PredictionRecord",
    "SpatialArtifactConfig",
    "TransformSpec",
    "UncertaintyAssessment",
    "UncertaintyConfig",
    "VisualForensicReport",
    "TrainingAuthorization",
    "TrainingConfig",
    "VisualExperimentConfig",
    "VisualExperimentRunner",
    "VisualTrainer",
    "XceptionConfig",
    "XceptionStyleDetector",
    "analyze_suspicious_regions",
    "apply_robustness_pipeline",
    "assess_prediction_uncertainty",
    "audio_detection_result",
    "binary_metrics",
    "build_experiment_model",
    "bgr_to_rgb",
    "build_eval_transform",
    "build_evaluation_report",
    "build_image_model",
    "build_forensic_report",
    "build_visual_forensic_report",
    "build_train_transform",
    "build_visual_model",
    "capability_report",
    "check_dataset_gate",
    "check_experiment_gate",
    "compute_visual_metrics",
    "evidence_from_modality_result",
    "extract_frequency_features",
    "extract_spatial_artifact_features",
    "fuse_modalities",
    "image_result_from_model",
    "load_model_checkpoint",
    "localization_capability_report",
    "logits_to_fake_probability",
    "no_evidence_result",
    "plan_frame_indices",
    "set_seed",
    "temporal_video_result",
    "unavailable_localization",
    "visual_architecture_report",
    "visual_model_catalog_report",
]
