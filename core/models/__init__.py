"""Model catalog and factories layered over the canonical Phase 0 model.

The canonical implementation remains :mod:`core.model`; this package records
explicit identifiers/versions and refuses unsupported substitutions.
"""

from __future__ import annotations

from .catalog import (
    PRETRAINED_PATH_REQUIRED,
    VISUAL_ARCHITECTURES,
    VISUAL_MODEL_SPECS,
    UnsupportedArchitectureError,
    VisualArchitecture,
    VisualModelSpec,
    build_image_model,
    build_visual_model,
    load_pretrained_weights_safely,
    visual_architecture_report,
    visual_model_catalog_report,
)
from .configs import (
    EfficientNetConfig,
    XceptionConfig,
    config_from_mapping,
)
from .xception import (
    DepthwiseSeparableConv,
    XceptionStyleDetector,
    build_xception_model,
)

__all__ = [
    "PRETRAINED_PATH_REQUIRED",
    "VISUAL_ARCHITECTURES",
    "VISUAL_MODEL_SPECS",
    "UnsupportedArchitectureError",
    "VisualArchitecture",
    "VisualModelSpec",
    "XceptionConfig",
    "EfficientNetConfig",
    "DepthwiseSeparableConv",
    "XceptionStyleDetector",
    "build_image_model",
    "build_visual_model",
    "build_xception_model",
    "config_from_mapping",
    "load_pretrained_weights_safely",
    "visual_architecture_report",
    "visual_model_catalog_report",
]
