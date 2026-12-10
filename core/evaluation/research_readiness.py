"""Phase 3K research-claim readiness gates and evaluation report structure.

A model is RESEARCH_READY only when authorized data, verified governance,
approved annotations, leakage-safe splits, a trained checkpoint with a hash, a
reproducible configuration, independent evaluation, calibration methodology and
responsible approval all exist. Synthetic fixtures can never satisfy a gate.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

READINESS_CLAIM_BOUNDARY = (
    "Readiness statuses describe documentation and evidence state only. "
    "RESEARCH_READY would still not establish accuracy or generalization; it "
    "means the evidence prerequisites are recorded."
)

DATA_ORIGINS = ("real_authorized", "synthetic_fixture", "none")

MODEL_READINESS_STATES = (
    "EXPERIMENTAL_UNTRAINED",
    "LOCAL_CHECKPOINT_LOADED",
    "TRAINED_UNVALIDATED",
    "VALIDATED",
)

# Ordered by precedence: the first unsatisfied prerequisite names the status.
RESEARCH_CLAIM_STATUSES = (
    "SOFTWARE_TEST_ONLY",
    "DATA_BLOCKED",
    "ANNOTATION_BLOCKED",
    "SPLIT_BLOCKED",
    "EXPERIMENTAL_UNTRAINED",
    "LOCAL_CHECKPOINT_UNVALIDATED",
    "EVALUATION_BLOCKED",
    "INDEPENDENT_VALIDATION_PENDING",
    "CALIBRATION_BLOCKED",
    "RESEARCH_READY",
)

REPORT_SECTION_STATUSES = (
    "COMPLETED",
    "BLOCKED",
    "NOT_RUN",
    "UNAVAILABLE",
    "UNDEFINED",
)

EVALUATION_REPORT_SCHEMA = "indicdeepguard_evaluation_report_v1"
EVALUATION_REPORT_VERSION = "1.0"


class ReadinessError(ValueError):
    """Raised for invalid readiness evidence or report structure."""


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


@dataclass(frozen=True)
class ResearchClaimEvidence:
    """Evidence prerequisites for one research claim."""

    data_origin: str = "none"
    authorized_dataset: bool = False
    governance_verified: bool = False
    annotations_approved: bool = False
    leakage_safe_split: bool = False
    model_readiness: str = "EXPERIMENTAL_UNTRAINED"
    trained_checkpoint_sha256: Optional[str] = None
    reproducible_config: bool = False
    independent_evaluation: bool = False
    calibration_satisfied: bool = False
    responsible_approval: bool = False

    def __post_init__(self) -> None:
        if self.data_origin not in DATA_ORIGINS:
            raise ReadinessError(f"data_origin must be one of {DATA_ORIGINS}")
        if self.model_readiness not in MODEL_READINESS_STATES:
            raise ReadinessError(
                f"model_readiness must be one of {MODEL_READINESS_STATES}"
            )
        for name in (
            "authorized_dataset",
            "governance_verified",
            "annotations_approved",
            "leakage_safe_split",
            "reproducible_config",
            "independent_evaluation",
            "calibration_satisfied",
            "responsible_approval",
        ):
            if not isinstance(getattr(self, name), bool):
                raise ReadinessError(f"{name} must be a boolean")
        if self.trained_checkpoint_sha256 is not None and not _is_sha256(
            self.trained_checkpoint_sha256
        ):
            raise ReadinessError(
                "trained_checkpoint_sha256 must be a SHA-256 hex digest or None"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "data_origin": self.data_origin,
            "authorized_dataset": self.authorized_dataset,
            "governance_verified": self.governance_verified,
            "annotations_approved": self.annotations_approved,
            "leakage_safe_split": self.leakage_safe_split,
            "model_readiness": self.model_readiness,
            "trained_checkpoint_sha256": self.trained_checkpoint_sha256,
            "reproducible_config": self.reproducible_config,
            "independent_evaluation": self.independent_evaluation,
            "calibration_satisfied": self.calibration_satisfied,
            "responsible_approval": self.responsible_approval,
        }


@dataclass(frozen=True)
class ResearchClaimAssessment:
    status: str
    research_ready: bool
    blockers: tuple[str, ...]
    evidence: ResearchClaimEvidence
    claim_boundary: str = READINESS_CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if self.status not in RESEARCH_CLAIM_STATUSES:
            raise ReadinessError(f"unknown research claim status: {self.status}")
        if self.research_ready != (self.status == "RESEARCH_READY"):
            raise ReadinessError("research_ready must agree with the status")

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "research_ready": self.research_ready,
            "blockers": list(self.blockers),
            "evidence": self.evidence.to_dict(),
            "claim_boundary": self.claim_boundary,
        }


def assess_research_claim(
    evidence: ResearchClaimEvidence,
) -> ResearchClaimAssessment:
    """Return the first unsatisfied prerequisite while listing every blocker."""

    if not isinstance(evidence, ResearchClaimEvidence):
        raise ReadinessError("evidence must be a ResearchClaimEvidence")
    blockers: list[str] = []

    if evidence.data_origin == "synthetic_fixture":
        blockers.append("synthetic fixtures are software tests, never research data")
        return ResearchClaimAssessment(
            status="SOFTWARE_TEST_ONLY",
            research_ready=False,
            blockers=tuple(blockers),
            evidence=evidence,
        )
    if evidence.data_origin != "real_authorized":
        blockers.append("no authorized real dataset is available")
    if not evidence.authorized_dataset:
        blockers.append("authorized dataset evidence is missing")
    if not evidence.governance_verified:
        blockers.append("licence/provenance/consent/authorization are not verified")
    if blockers:
        return ResearchClaimAssessment(
            status="DATA_BLOCKED",
            research_ready=False,
            blockers=tuple(blockers),
            evidence=evidence,
        )
    if not evidence.annotations_approved:
        return ResearchClaimAssessment(
            status="ANNOTATION_BLOCKED",
            research_ready=False,
            blockers=("annotations are not valid, reviewed and approved",),
            evidence=evidence,
        )
    if not evidence.leakage_safe_split:
        return ResearchClaimAssessment(
            status="SPLIT_BLOCKED",
            research_ready=False,
            blockers=("no leakage-safe group-aware split exists",),
            evidence=evidence,
        )
    if evidence.model_readiness == "EXPERIMENTAL_UNTRAINED":
        if evidence.trained_checkpoint_sha256 is not None:
            raise ReadinessError(
                "an untrained model cannot carry a trained checkpoint identity"
            )
        return ResearchClaimAssessment(
            status="EXPERIMENTAL_UNTRAINED",
            research_ready=False,
            blockers=("the model is untrained (architecture only)",),
            evidence=evidence,
        )
    if evidence.model_readiness == "LOCAL_CHECKPOINT_LOADED":
        return ResearchClaimAssessment(
            status="LOCAL_CHECKPOINT_UNVALIDATED",
            research_ready=False,
            blockers=(
                "a local checkpoint is loaded but is not trained or independently validated",
            ),
            evidence=evidence,
        )
    if evidence.trained_checkpoint_sha256 is None:
        return ResearchClaimAssessment(
            status="EVALUATION_BLOCKED",
            research_ready=False,
            blockers=("no checkpoint SHA-256 identity is recorded",),
            evidence=evidence,
        )
    if not evidence.reproducible_config:
        return ResearchClaimAssessment(
            status="EVALUATION_BLOCKED",
            research_ready=False,
            blockers=("the evaluation configuration is not reproducible",),
            evidence=evidence,
        )
    if not evidence.independent_evaluation:
        return ResearchClaimAssessment(
            status="INDEPENDENT_VALIDATION_PENDING",
            research_ready=False,
            blockers=("independent evaluation has not been completed",),
            evidence=evidence,
        )
    if not evidence.calibration_satisfied:
        return ResearchClaimAssessment(
            status="CALIBRATION_BLOCKED",
            research_ready=False,
            blockers=(
                "calibration methodology is not satisfied where probabilities are claimed",
            ),
            evidence=evidence,
        )
    if not evidence.responsible_approval:
        return ResearchClaimAssessment(
            status="EVALUATION_BLOCKED",
            research_ready=False,
            blockers=("no responsible approval record exists",),
            evidence=evidence,
        )
    return ResearchClaimAssessment(
        status="RESEARCH_READY",
        research_ready=True,
        blockers=(),
        evidence=evidence,
    )


def current_research_status() -> ResearchClaimAssessment:
    """The repository's current claim state from the default (empty) evidence.

    Phase 3J remains authoritative: no real dataset is locally available.
    """

    return assess_research_claim(ResearchClaimEvidence())


@dataclass(frozen=True)
class EvaluationReport:
    """Deterministic report whose sections cannot hide a missing result."""

    report_id: str
    research_claim: ResearchClaimAssessment
    sections: Mapping[str, Mapping[str, Any]]
    protocol_fingerprint: Optional[str] = None
    created_at: str = "UNSPECIFIED"
    schema: str = EVALUATION_REPORT_SCHEMA
    schema_version: str = EVALUATION_REPORT_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.report_id, str) or not self.report_id.strip():
            raise ReadinessError("report_id must be a non-empty string")
        if not isinstance(self.research_claim, ResearchClaimAssessment):
            raise ReadinessError("research_claim must be a ResearchClaimAssessment")
        if not isinstance(self.sections, Mapping) or not self.sections:
            raise ReadinessError("sections must be a non-empty mapping")
        for name, section in self.sections.items():
            if not isinstance(name, str) or not name.strip():
                raise ReadinessError("section names must be non-empty strings")
            if not isinstance(section, Mapping):
                raise ReadinessError(f"section {name} must be a mapping")
            status = section.get("status")
            if status not in REPORT_SECTION_STATUSES:
                raise ReadinessError(
                    f"section {name} has invalid status {status!r}; use one of "
                    f"{REPORT_SECTION_STATUSES}"
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "report_id": self.report_id,
            "created_at": self.created_at,
            "protocol_fingerprint": self.protocol_fingerprint,
            "research_claim": self.research_claim.to_dict(),
            "sections": {
                name: dict(section)
                for name, section in sorted(self.sections.items())
            },
            "claim_boundary": READINESS_CLAIM_BOUNDARY,
        }


def build_research_evaluation_report(
    report_id: str,
    research_claim: ResearchClaimAssessment,
    sections: Mapping[str, Mapping[str, Any]],
    *,
    protocol_fingerprint: Optional[str] = None,
    created_at: str = "UNSPECIFIED",
) -> EvaluationReport:
    return EvaluationReport(
        report_id=report_id,
        research_claim=research_claim,
        sections=sections,
        protocol_fingerprint=protocol_fingerprint,
        created_at=created_at,
    )


__all__ = [
    "DATA_ORIGINS",
    "EVALUATION_REPORT_SCHEMA",
    "EVALUATION_REPORT_VERSION",
    "MODEL_READINESS_STATES",
    "READINESS_CLAIM_BOUNDARY",
    "REPORT_SECTION_STATUSES",
    "RESEARCH_CLAIM_STATUSES",
    "EvaluationReport",
    "ReadinessError",
    "ResearchClaimAssessment",
    "ResearchClaimEvidence",
    "assess_research_claim",
    "build_research_evaluation_report",
    "current_research_status",
]
