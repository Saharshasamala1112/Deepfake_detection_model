"""Helpers for constructing evidence from declared modality outputs."""

from __future__ import annotations

from typing import Iterable

from core.interfaces.contracts import (
    EvidenceItem,
    ModalityResult,
    validate_evidence_item,
    validate_modality_result,
)


def evidence_from_modality_result(
    result: ModalityResult,
    *,
    sample_id: str | None = None,
) -> tuple[EvidenceItem, ...]:
    """Pass through supplied evidence and record modality confidence.

    This function never creates a suspicious region, frame timestamp or audio
    interval. Those require a real model or annotation to supply them.
    """

    errors = validate_modality_result(result)
    if errors:
        raise ValueError("invalid ModalityResult: " + "; ".join(errors))

    evidence = list(result.evidence)
    if result.status == "SUCCESS" and result.confidence is not None:
        if not any(item.kind == "modality_confidence" for item in evidence):
            suffix = f" for {sample_id}" if sample_id else ""
            evidence.append(
                EvidenceItem(
                    kind="modality_confidence",
                    modality=result.modality,
                    description=f"Declared modality confidence{suffix}",
                    score=result.confidence,
                    provenance=result.model_name or "caller_supplied_model_result",
                )
            )
    return tuple(evidence)


def validate_evidence_collection(items: Iterable[EvidenceItem]) -> list[str]:
    """Validate a collection of evidence items without raising."""

    errors: list[str] = []
    for index, item in enumerate(items):
        if not isinstance(item, EvidenceItem):
            errors.append(f"item {index} is not an EvidenceItem")
            continue
        for error in validate_evidence_item(item):
            errors.append(f"item {index}: {error}")
    return errors


__all__ = ["evidence_from_modality_result", "validate_evidence_collection"]
