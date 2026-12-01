"""Dataset engineering utilities for IndicDeepGuard through Phase 3G.4.

The manifest, adapter, registry, governance, protocol and readiness modules are
stdlib-only. The optional ``video_frames`` module requires OpenCV for bounded
local frame extraction. Nothing here infers labels, consent, identity, speaker
or language from file names or folders. No component downloads data or trains a
model.
"""

from __future__ import annotations

from .dfdc_preview_onboarding import (
    DATASET_ID as DFDC_PREVIEW_DATASET_ID,
    build_experiment_readiness as build_dfdc_experiment_readiness,
    build_inventory as build_dfdc_inventory,
    build_onboarding_audit as build_dfdc_onboarding_audit,
    build_training_readiness as build_dfdc_training_readiness,
    discover_dataset as discover_dfdc_preview_dataset,
)
from .faceforensics_onboarding import (
    DATASET_ID,
    build_inventory,
    build_onboarding_audit,
    build_training_readiness,
    discover_dataset,
)
from .forgerynet_onboarding import (
    DATASET_ID as FORGERYNET_DATASET_ID,
    build_experiment_readiness as build_forgerynet_experiment_readiness,
    build_inventory as build_forgerynet_inventory,
    build_onboarding_audit as build_forgerynet_onboarding_audit,
    build_training_readiness as build_forgerynet_training_readiness,
    discover_dataset as discover_forgerynet_dataset,
)
from .governance import validate_governance
from .manifest import (
    MANIFEST_FIELDS,
    SCHEMA_VERSION,
    ManifestValidationError,
    compute_file_hash,
    load_manifest,
    read_manifest,
    resolve_file_path,
    validate_record,
    validate_records,
    write_manifest,
)
from .protocols import SCENARIO_SPECS, prepare_split_scenario, validate_audio_video_pairs
from .readiness import training_readiness_report
from .registry import FINAL_STATUSES, load_registry
from .research_report import build_research_readiness_report

__all__ = [
    "DATASET_ID",
    "DFDC_PREVIEW_DATASET_ID",
    "FINAL_STATUSES",
    "FORGERYNET_DATASET_ID",
    "MANIFEST_FIELDS",
    "SCENARIO_SPECS",
    "SCHEMA_VERSION",
    "ManifestValidationError",
    "build_dfdc_experiment_readiness",
    "build_dfdc_inventory",
    "build_dfdc_onboarding_audit",
    "build_dfdc_training_readiness",
    "build_forgerynet_experiment_readiness",
    "build_forgerynet_inventory",
    "build_forgerynet_onboarding_audit",
    "build_forgerynet_training_readiness",
    "build_inventory",
    "build_onboarding_audit",
    "build_research_readiness_report",
    "build_training_readiness",
    "discover_dfdc_preview_dataset",
    "discover_dataset",
    "discover_forgerynet_dataset",
    "compute_file_hash",
    "load_manifest",
    "load_registry",
    "prepare_split_scenario",
    "read_manifest",
    "resolve_file_path",
    "training_readiness_report",
    "validate_record",
    "validate_records",
    "validate_audio_video_pairs",
    "validate_governance",
    "write_manifest",
]
