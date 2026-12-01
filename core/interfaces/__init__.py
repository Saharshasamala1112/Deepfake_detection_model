"""Typed contracts shared by Phase 3A architecture components.

These modules contain no inference logic. They define the vocabulary used by
modality adapters, fusion, explainability and forensic reporting so that an
unimplemented capability cannot silently look like a working detector.
"""

from __future__ import annotations

from .capabilities import (
    CAPABILITIES,
    CapabilityDeclaration,
    capability_report,
    get_capability,
    unsupported_modality_result,
)
from .contracts import (
    EVIDENCE_KINDS,
    IMPLEMENTATION_STATUSES,
    MODALITIES,
    RUNTIME_STATUSES,
    EvidenceItem,
    ModalityResult,
    no_evidence_result,
    require_valid_modality_result,
    validate_evidence_item,
    validate_modality_result,
)

__all__ = [
    "CAPABILITIES",
    "EVIDENCE_KINDS",
    "IMPLEMENTATION_STATUSES",
    "MODALITIES",
    "RUNTIME_STATUSES",
    "CapabilityDeclaration",
    "EvidenceItem",
    "ModalityResult",
    "capability_report",
    "get_capability",
    "no_evidence_result",
    "require_valid_modality_result",
    "unsupported_modality_result",
    "validate_evidence_item",
    "validate_modality_result",
]
