"""Phase 3B visual feature extractors.

These modules produce descriptors only. They never emit a prediction or claim
that a feature is proof of manipulation.
"""

from __future__ import annotations

from .frequency import (
    FEATURE_METHODS,
    FrequencyFeatureConfig,
    FrequencyFeatures,
    extract_frequency_features,
    frequency_feature_names,
)
from .spatial import (
    SPATIAL_FEATURES,
    SpatialArtifactConfig,
    SpatialArtifactFeatures,
    extract_spatial_artifact_features,
    spatial_feature_names,
)

__all__ = [
    "FEATURE_METHODS",
    "SPATIAL_FEATURES",
    "FrequencyFeatureConfig",
    "FrequencyFeatures",
    "SpatialArtifactConfig",
    "SpatialArtifactFeatures",
    "extract_frequency_features",
    "extract_spatial_artifact_features",
    "frequency_feature_names",
    "spatial_feature_names",
]
