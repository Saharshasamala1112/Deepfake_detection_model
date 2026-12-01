"""Forensic report generation from declared results only.

The report format supports image predictions, suspicious regions, frame
timestamps, audio intervals, modality confidence and limitations. It does not
generate any of those observations itself.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Mapping

from core.explainability.evidence import validate_evidence_collection
from core.fusion.interface import FusionResult
from core.interfaces.contracts import (
    EvidenceItem,
    ModalityResult,
    require_valid_modality_result,
)


@dataclass(frozen=True)
class ForensicReport:
    fusion: FusionResult
    modality_results: tuple[ModalityResult, ...]
    evidence: tuple[EvidenceItem, ...]
    limitations: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "indicdeepguard_forensic_evidence_v1",
            "status": self.fusion.status,
            "fusion": self.fusion.to_dict(),
            "modality_results": [result.to_dict() for result in self.modality_results],
            "evidence": [item.to_dict() for item in self.evidence],
            "limitations": list(self.limitations),
            "claim_boundary": (
                "Evidence is serialized only when supplied by a caller or a real "
                "model adapter. No localization, timestamp or interval is inferred."
            ),
        }


def build_forensic_report(
    fusion: FusionResult,
    modality_results: Iterable[ModalityResult],
    evidence: Iterable[EvidenceItem] = (),
    *,
    limitations: Iterable[str] = (),
) -> ForensicReport:
    """Validate inputs and assemble a deterministic forensic report."""

    if not isinstance(fusion, FusionResult):
        raise ValueError("fusion must be a FusionResult")

    results = tuple(require_valid_modality_result(item) for item in modality_results)
    modalities = [item.modality for item in results]
    if len(modalities) != len(set(modalities)):
        raise ValueError("duplicate modality results are not allowed in a forensic report")

    evidence_items = tuple(evidence)
    evidence_errors = validate_evidence_collection(evidence_items)
    if evidence_errors:
        raise ValueError("invalid evidence: " + "; ".join(evidence_errors))

    raw_limitations = list(limitations)
    extra_limitations = tuple(
        value.strip()
        for value in raw_limitations
        if isinstance(value, str) and value.strip()
    )
    if len(extra_limitations) != len(raw_limitations):
        raise ValueError("limitations must be non-empty strings")

    combined_limitations = tuple(
        dict.fromkeys(
            list(fusion.limitations)
            + [item for result in results for item in result.limitations]
            + list(extra_limitations)
        )
    )
    return ForensicReport(
        fusion=fusion,
        modality_results=results,
        evidence=evidence_items,
        limitations=combined_limitations,
    )


def write_forensic_report(
    report: ForensicReport,
    path: str | Path,
    *,
    overwrite: bool = False,
) -> Path:
    """Write a deterministic JSON report without overwriting by default."""

    if not isinstance(report, ForensicReport):
        raise ValueError("report must be a ForensicReport")
    destination = Path(path).expanduser()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Forensic report already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report.to_dict(), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return destination


__all__ = [
    "ForensicReport",
    "build_forensic_report",
    "write_forensic_report",
]
