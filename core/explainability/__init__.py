"""Explainability helpers that never manufacture localization evidence."""

from __future__ import annotations

from .evidence import evidence_from_modality_result, validate_evidence_collection

__all__ = ["evidence_from_modality_result", "validate_evidence_collection"]
