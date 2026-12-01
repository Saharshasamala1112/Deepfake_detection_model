"""Phase 3C reproducible visual experiment infrastructure."""

from __future__ import annotations

from .config import (
    EXPERIMENT_SCHEMA_VERSION,
    GROUP_POLICIES,
    PREPROCESSING_PROFILE,
    TEST_ACCESS_POLICY,
    VisualExperimentConfig,
)
from .data import (
    ExperimentDataError,
    check_governance_eligibility,
    check_manifest_supports_splits,
    load_manifest_records,
)
from .descriptors import (
    analyze_descriptor_features,
    frequency_descriptor_report,
    score_delta_report,
    spatial_descriptor_report,
)
from .gate import (
    REQUIRED_INFORMATION,
    ExperimentGateReport,
    check_experiment_gate,
)
from .runner import ExperimentResult, VisualExperimentRunner, build_experiment_model
from .splits import ExperimentSplitSet, load_split_set

__all__ = [
    "EXPERIMENT_SCHEMA_VERSION",
    "GROUP_POLICIES",
    "PREPROCESSING_PROFILE",
    "REQUIRED_INFORMATION",
    "TEST_ACCESS_POLICY",
    "ExperimentDataError",
    "ExperimentGateReport",
    "ExperimentResult",
    "ExperimentSplitSet",
    "VisualExperimentConfig",
    "VisualExperimentRunner",
    "analyze_descriptor_features",
    "build_experiment_model",
    "check_experiment_gate",
    "check_governance_eligibility",
    "check_manifest_supports_splits",
    "frequency_descriptor_report",
    "load_manifest_records",
    "load_split_set",
    "score_delta_report",
    "spatial_descriptor_report",
]
