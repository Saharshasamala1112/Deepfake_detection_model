"""Phase 3I annotation governance evidence and temporal readiness gates.

Governance evidence is documentation, not authorization by itself. Public
availability is never treated as research authorization, a software licence is
never treated as a data licence, and annotator approval is never treated as
speaker consent.

Readiness stages are cumulative gates A-I. A stage passes only with explicit
evidence; absent evidence yields BLOCKED or UNKNOWN and is never converted
into a pass.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

from .temporal_annotations import (
    IDENTIFIER_PATTERN,
    AnnotationValidationResult,
    validate_annotation_document,
)
from .temporal_leakage import (
    AnnotationLeakageReport,
    LeakageError,
    detect_annotation_leakage,
)

GOVERNANCE_SCHEMA = "indicdeepguard_annotation_governance_v1"
GOVERNANCE_SCHEMA_VERSION = "1.0"
ANNOTATION_BUNDLE_SCHEMA = "indicdeepguard_annotation_bundle_v1"
READINESS_REPORT_SCHEMA = "indicdeepguard_temporal_annotation_readiness_v1"

GOVERNANCE_STATUSES = (
    "VERIFIED",
    "UNVERIFIED",
    "MISSING",
    "DENIED",
    "NOT_APPLICABLE",
)

GOVERNANCE_ITEM_IDS = (
    "dataset_source",
    "dataset_version",
    "acquisition_reference",
    "file_checksum",
    "file_provenance",
    "licence",
    "licence_terms",
    "commercial_use",
    "consent",
    "speaker_authorization",
    "annotation_authorization",
    "research_purpose",
    "access_approval",
    "retention",
    "redistribution",
    "evidence_review",
    "responsible_approval",
)

BASE_REQUIRED_ITEMS = (
    "dataset_source",
    "dataset_version",
    "acquisition_reference",
    "file_checksum",
    "file_provenance",
    "licence",
    "licence_terms",
    "annotation_authorization",
    "research_purpose",
    "access_approval",
    "evidence_review",
    "responsible_approval",
)

NOT_APPLICABLE_ALLOWED = frozenset(
    {"commercial_use", "consent", "speaker_authorization", "redistribution"}
)

PROVENANCE_ITEMS = (
    "dataset_source",
    "dataset_version",
    "acquisition_reference",
    "file_checksum",
    "file_provenance",
    "evidence_review",
    "responsible_approval",
)
LICENCE_ITEMS = ("licence", "licence_terms")
AUTHORIZATION_ITEMS = (
    "annotation_authorization",
    "research_purpose",
    "access_approval",
)

SOFTWARE_TEST_REFERENCE_TOKENS = ("SOFTWARE_TEST", "SYNTHETIC", "FIXTURE")

GOVERNANCE_CLAIM_BOUNDARY = (
    "Governance items record declared documentation only. VERIFIED means a "
    "caller-supplied reference was declared, not that this repository "
    "independently authenticated it. No dataset becomes research eligible "
    "because a JSON document says so."
)

READINESS_CLAIM_BOUNDARY = (
    "Readiness stages evaluate documentation and software evidence only. A "
    "READY status would not establish model accuracy, annotation correctness, "
    "calibration or generalization."
)

READINESS_STAGES = (
    "A_SCHEMA_VALID",
    "B_ANNOTATION_COMPLETE",
    "C_PROVENANCE_VERIFIED",
    "D_LICENCE_VERIFIED",
    "E_CONSENT_AUTHORIZATION_VERIFIED",
    "F_ANNOTATION_REVIEWED",
    "G_LEAKAGE_SAFE",
    "H_SPLIT_READY",
    "I_EXPERIMENT_READY",
)

STAGE_STATUSES = ("PASSED", "BLOCKED", "UNKNOWN")


@dataclass(frozen=True)
class GovernanceFinding:
    severity: str
    code: str
    message: str
    item_id: Optional[str] = None

    def __post_init__(self) -> None:
        if self.severity not in {"error", "warning", "info"}:
            raise ValueError(f"unknown severity: {self.severity}")
        for name in ("code", "message"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "item_id": self.item_id,
        }


@dataclass(frozen=True)
class GovernanceItem:
    item_id: str
    status: str
    reference: Optional[str] = None
    note: str = ""

    def __post_init__(self) -> None:
        if self.item_id not in GOVERNANCE_ITEM_IDS:
            raise ValueError(f"unknown governance item: {self.item_id}")
        if self.status not in GOVERNANCE_STATUSES:
            raise ValueError(f"unknown governance status: {self.status}")
        if self.reference is not None and (
            not isinstance(self.reference, str) or not self.reference.strip()
        ):
            raise ValueError("reference must be a non-empty string or None")
        if not isinstance(self.note, str):
            raise ValueError("note must be a string")

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "status": self.status,
            "reference": self.reference,
            "note": self.note,
        }


@dataclass(frozen=True)
class GovernanceValidationResult:
    dataset_id: str
    items: tuple[GovernanceItem, ...]
    findings: tuple[GovernanceFinding, ...]
    blocked_reasons: tuple[str, ...]
    requirements: dict[str, Any]

    @property
    def valid(self) -> bool:
        return not self.blocked_reasons

    def item_status(self, item_id: str) -> Optional[str]:
        for item in self.items:
            if item.item_id == item_id:
                return item.status
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "valid": self.valid,
            "requirements": dict(self.requirements),
            "items": [item.to_dict() for item in self.items],
            "findings": [finding.to_dict() for finding in self.findings],
            "blocked_reasons": list(self.blocked_reasons),
            "claim_boundary": GOVERNANCE_CLAIM_BOUNDARY,
        }


def _governance_finding(
    severity: str, code: str, message: str, item_id: Optional[str] = None
) -> GovernanceFinding:
    return GovernanceFinding(
        severity=severity, code=code, message=message, item_id=item_id
    )


def validate_governance_evidence(
    document: Mapping[str, Any],
    *,
    requires_consent: bool = False,
    requires_speaker_authorization: bool = False,
    redistribution_planned: bool = False,
    commercial_use_planned: bool = False,
) -> GovernanceValidationResult:
    """Validate declared provenance/licence/consent/authorization evidence."""

    if not isinstance(document, Mapping):
        raise ValueError("governance evidence must be a mapping")
    findings: list[GovernanceFinding] = []
    blocked: set[str] = set()
    dataset_id = document.get("dataset_id")
    if not isinstance(dataset_id, str) or not IDENTIFIER_PATTERN.match(dataset_id):
        dataset_id = "UNIDENTIFIED"
        findings.append(
            _governance_finding(
                "error",
                "invalid_identifier",
                "dataset_id must match the opaque identifier convention",
            )
        )
    if document.get("schema") != GOVERNANCE_SCHEMA:
        findings.append(
            _governance_finding(
                "error",
                "unsupported_schema",
                f"schema must be {GOVERNANCE_SCHEMA!r}",
            )
        )
    if document.get("schema_version") != GOVERNANCE_SCHEMA_VERSION:
        findings.append(
            _governance_finding(
                "error",
                "unsupported_schema_version",
                f"schema_version must be {GOVERNANCE_SCHEMA_VERSION!r}",
            )
        )
    raw_items = document.get("items")
    items: list[GovernanceItem] = []
    if not isinstance(raw_items, Mapping):
        findings.append(
            _governance_finding(
                "error", "invalid_type", "items must be a mapping of item_id to evidence"
            )
        )
        raw_items = {}
    for item_id, raw in raw_items.items():
        if item_id not in GOVERNANCE_ITEM_IDS:
            findings.append(
                _governance_finding(
                    "error",
                    "unknown_governance_item",
                    f"unknown governance item: {item_id}",
                    str(item_id),
                )
            )
            continue
        if isinstance(raw, str):
            status, reference, note = raw, None, ""
        elif isinstance(raw, Mapping):
            status = raw.get("status")
            reference = raw.get("reference")
            note = raw.get("note", "")
        else:
            findings.append(
                _governance_finding(
                    "error",
                    "invalid_type",
                    f"items.{item_id} must be a status string or a mapping",
                    item_id,
                )
            )
            continue
        if status not in GOVERNANCE_STATUSES:
            findings.append(
                _governance_finding(
                    "error",
                    "invalid_governance_status",
                    f"items.{item_id} has invalid status {status!r}",
                    item_id,
                )
            )
            continue
        try:
            item = GovernanceItem(
                item_id=item_id,
                status=status,
                reference=reference,
                note=note if isinstance(note, str) else "",
            )
        except ValueError as exc:
            findings.append(
                _governance_finding(
                    "error", "invalid_governance_item", str(exc), item_id
                )
            )
            continue
        items.append(item)

    statuses = {item.item_id: item.status for item in items}
    required = list(BASE_REQUIRED_ITEMS)
    if requires_consent:
        required.append("consent")
    if requires_speaker_authorization:
        required.append("speaker_authorization")
    if redistribution_planned:
        required.append("redistribution")
    if commercial_use_planned:
        required.append("commercial_use")

    for item_id in required:
        status = statuses.get(item_id)
        if status is None:
            blocked.add(f"missing:{item_id}")
            findings.append(
                _governance_finding(
                    "error",
                    "missing_governance_item",
                    f"required governance item {item_id} was not supplied",
                    item_id,
                )
            )
        elif status == "DENIED":
            blocked.add(f"denied:{item_id}")
            findings.append(
                _governance_finding(
                    "error",
                    "access_denied",
                    f"governance item {item_id} is explicitly DENIED",
                    item_id,
                )
            )
        elif status == "NOT_APPLICABLE":
            blocked.add(f"not_applicable:{item_id}")
            findings.append(
                _governance_finding(
                    "error",
                    "not_applicable_not_allowed",
                    f"required governance item {item_id} cannot be NOT_APPLICABLE",
                    item_id,
                )
            )
        elif status in {"MISSING", "UNVERIFIED"}:
            blocked.add(f"unverified:{item_id}")
            findings.append(
                _governance_finding(
                    "error",
                    "unverified_governance_item",
                    f"governance item {item_id} is {status}",
                    item_id,
                )
            )

    for item in items:
        if item.status == "DENIED":
            blocked.add(f"denied:{item.item_id}")
        if (
            item.status == "NOT_APPLICABLE"
            and item.item_id not in NOT_APPLICABLE_ALLOWED
        ):
            blocked.add(f"not_applicable:{item.item_id}")
            findings.append(
                _governance_finding(
                    "error",
                    "not_applicable_not_allowed",
                    f"{item.item_id} cannot be NOT_APPLICABLE",
                    item.item_id,
                )
            )
        reference = (item.reference or "").upper()
        if item.status == "VERIFIED" and any(
            token in reference for token in SOFTWARE_TEST_REFERENCE_TOKENS
        ):
            blocked.add(f"software_test_evidence:{item.item_id}")
            findings.append(
                _governance_finding(
                    "error",
                    "software_test_evidence",
                    f"{item.item_id} cites synthetic/software-test evidence, which "
                    "cannot establish research authorization",
                    item.item_id,
                )
            )
        if item.status == "VERIFIED" and item.reference is None:
            findings.append(
                _governance_finding(
                    "warning",
                    "verified_without_reference",
                    f"{item.item_id} is VERIFIED without an evidence reference",
                    item.item_id,
                )
            )
    if statuses.get("retention") is None:
        findings.append(
            _governance_finding(
                "warning",
                "missing_retention",
                "no data-retention requirement is recorded",
                "retention",
            )
        )

    requirements = {
        "requires_consent": bool(requires_consent),
        "requires_speaker_authorization": bool(requires_speaker_authorization),
        "redistribution_planned": bool(redistribution_planned),
        "commercial_use_planned": bool(commercial_use_planned),
        "required_items": sorted(required),
    }
    return GovernanceValidationResult(
        dataset_id=dataset_id,
        items=tuple(items),
        findings=tuple(findings),
        blocked_reasons=tuple(sorted(blocked)),
        requirements=requirements,
    )


@dataclass(frozen=True)
class StageAssessment:
    stage: str
    status: str
    reasons: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.stage not in READINESS_STAGES:
            raise ValueError(f"unknown readiness stage: {self.stage}")
        if self.status not in STAGE_STATUSES:
            raise ValueError(f"unknown stage status: {self.status}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "stage": self.stage,
            "status": self.status,
            "reasons": list(self.reasons),
            "evidence": list(self.evidence),
        }


@dataclass(frozen=True)
class TemporalAnnotationReadinessReport:
    dataset_id: str
    stages: tuple[StageAssessment, ...]
    overall_status: str
    research_eligible: bool
    claim_boundary: str = READINESS_CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if self.overall_status not in {"READY", "BLOCKED"}:
            raise ValueError("overall_status must be READY or BLOCKED")
        if self.research_eligible != (self.overall_status == "READY"):
            raise ValueError("research_eligible must agree with overall_status")

    def stage(self, stage: str) -> StageAssessment:
        for assessment in self.stages:
            if assessment.stage == stage:
                return assessment
        raise KeyError(stage)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "overall_status": self.overall_status,
            "research_eligible": self.research_eligible,
            "stages": [assessment.to_dict() for assessment in self.stages],
            "claim_boundary": self.claim_boundary,
        }


def _stage(
    stage: str,
    status: str,
    reasons: Sequence[str] = (),
    evidence: Sequence[str] = (),
) -> StageAssessment:
    return StageAssessment(
        stage=stage,
        status=status,
        reasons=tuple(reasons),
        evidence=tuple(evidence),
    )


def _unverified_items(
    governance: GovernanceValidationResult, item_ids: Sequence[str]
) -> list[str]:
    blocked = set(governance.blocked_reasons)
    return [
        item_id
        for item_id in item_ids
        if governance.item_status(item_id) != "VERIFIED"
        or f"software_test_evidence:{item_id}" in blocked
    ]


def _missing_review_reasons(
    results: Sequence[AnnotationValidationResult],
) -> list[str]:
    reasons: list[str] = []
    for result in results:
        status = result.summary.get("review_status")
        if status != "approved":
            reasons.append(f"{result.annotation_id}: document review_status={status!r}")
        for interval_id, interval_status in result.summary.get(
            "interval_review_statuses", []
        ):
            if interval_status is not None and interval_status != "approved":
                reasons.append(
                    f"{result.annotation_id}/{interval_id}: interval "
                    f"review_status={interval_status!r}"
                )
    return reasons


def assess_temporal_annotation_readiness(
    *,
    annotation_results: Sequence[AnnotationValidationResult],
    governance_result: Optional[GovernanceValidationResult],
    leakage_report: Optional[AnnotationLeakageReport],
    experiment_gate: Optional[Mapping[str, Any]] = None,
    extra_blockers: Sequence[str] = (),
) -> TemporalAnnotationReadinessReport:
    """Evaluate the cumulative readiness stages A-I without weakening gates."""

    results = tuple(annotation_results)
    stages: list[StageAssessment] = []

    # A. Schema-valid
    reasons: list[str] = []
    if not results:
        reasons.append("no annotation documents were supplied")
    reasons.extend(
        f"invalid annotation: {result.annotation_id}"
        for result in results
        if not result.valid
    )
    reasons.extend(extra_blockers)
    stage_a = _stage(
        "A_SCHEMA_VALID", "BLOCKED" if reasons else "PASSED", reasons
    )
    stages.append(stage_a)

    # B. Annotation-complete (requires A)
    if stage_a.status != "PASSED":
        stages.append(
            _stage(
                "B_ANNOTATION_COMPLETE",
                "BLOCKED",
                ("schema validation must pass first",),
            )
        )
    else:
        incomplete = [
            result.annotation_id
            for result in results
            if not result.summary.get("complete", False)
        ]
        stages.append(
            _stage(
                "B_ANNOTATION_COMPLETE",
                "BLOCKED" if incomplete else "PASSED",
                tuple(f"incomplete annotation: {value}" for value in incomplete),
            )
        )

    # C. Provenance verified
    if governance_result is None:
        stages.append(
            _stage(
                "C_PROVENANCE_VERIFIED", "BLOCKED", ("no governance evidence supplied",)
            )
        )
    else:
        missing = _unverified_items(governance_result, PROVENANCE_ITEMS)
        stages.append(
            _stage(
                "C_PROVENANCE_VERIFIED",
                "BLOCKED" if missing else "PASSED",
                tuple(f"not VERIFIED: {value}" for value in missing),
                tuple(PROVENANCE_ITEMS),
            )
        )

    # D. Licence verified
    if governance_result is None:
        stages.append(
            _stage("D_LICENCE_VERIFIED", "BLOCKED", ("no governance evidence supplied",))
        )
    else:
        required = list(LICENCE_ITEMS)
        if governance_result.requirements.get("commercial_use_planned"):
            required.append("commercial_use")
        if governance_result.requirements.get("redistribution_planned"):
            required.append("redistribution")
        missing = _unverified_items(governance_result, required)
        stages.append(
            _stage(
                "D_LICENCE_VERIFIED",
                "BLOCKED" if missing else "PASSED",
                tuple(f"not VERIFIED: {value}" for value in missing),
                tuple(required),
            )
        )

    # E. Consent / authorization verified
    if governance_result is None:
        stages.append(
            _stage(
                "E_CONSENT_AUTHORIZATION_VERIFIED",
                "BLOCKED",
                ("no governance evidence supplied",),
            )
        )
    else:
        required = list(AUTHORIZATION_ITEMS)
        if governance_result.requirements.get("requires_consent"):
            required.append("consent")
        if governance_result.requirements.get("requires_speaker_authorization"):
            required.append("speaker_authorization")
        missing = _unverified_items(governance_result, required)
        stages.append(
            _stage(
                "E_CONSENT_AUTHORIZATION_VERIFIED",
                "BLOCKED" if missing else "PASSED",
                tuple(f"not VERIFIED: {value}" for value in missing),
                tuple(required),
            )
        )

    # F. Annotations reviewed and approved
    if stage_a.status != "PASSED":
        stages.append(
            _stage(
                "F_ANNOTATION_REVIEWED",
                "BLOCKED",
                ("schema validation must pass first",),
            )
        )
    else:
        review_reasons = _missing_review_reasons(results)
        stages.append(
            _stage(
                "F_ANNOTATION_REVIEWED",
                "BLOCKED" if review_reasons else "PASSED",
                tuple(review_reasons),
            )
        )

    # G. Leakage-safe
    if leakage_report is None:
        stages.append(
            _stage("G_LEAKAGE_SAFE", "BLOCKED", ("no leakage report supplied",))
        )
    else:
        leakage_reasons = [
            finding.message
            for finding in leakage_report.errors
        ]
        if (
            leakage_report.group_policy == "identity"
            and leakage_report.unknown_identity_annotation_ids
        ):
            leakage_reasons.append(
                f"{len(leakage_report.unknown_identity_annotation_ids)} annotation(s) "
                "have unresolved identity mappings"
            )
        stages.append(
            _stage(
                "G_LEAKAGE_SAFE",
                "BLOCKED" if leakage_reasons else "PASSED",
                tuple(leakage_reasons),
            )
        )

    # H. Split-ready
    stage_g = stages[-1]
    if stage_g.status != "PASSED":
        stages.append(
            _stage(
                "H_SPLIT_READY",
                "BLOCKED",
                ("leakage safety must pass first",),
            )
        )
    elif leakage_report is None or not leakage_report.split_ready:
        details: list[str] = []
        if leakage_report is not None:
            details.extend(
                f"unassigned annotation: {value}"
                for value in leakage_report.unassigned_annotation_ids
            )
        stages.append(
            _stage(
                "H_SPLIT_READY",
                "BLOCKED",
                tuple(details) or ("no verified split assignment was supplied",),
            )
        )
    else:
        stages.append(_stage("H_SPLIT_READY", "PASSED"))

    # I. Experiment-ready (requires an existing Phase 3C gate report)
    stage_h = stages[-1]
    if stage_h.status != "PASSED":
        stages.append(
            _stage(
                "I_EXPERIMENT_READY",
                "BLOCKED",
                ("split readiness must pass first",),
            )
        )
    elif not isinstance(experiment_gate, Mapping):
        stages.append(
            _stage(
                "I_EXPERIMENT_READY",
                "BLOCKED",
                ("no Phase 3C experiment gate report supplied",),
            )
        )
    else:
        gate_status = experiment_gate.get("status")
        if gate_status in {"READY", "PASSED"}:
            stages.append(
                _stage(
                    "I_EXPERIMENT_READY",
                    "PASSED",
                    evidence=(f"experiment gate status: {gate_status}",),
                )
            )
        else:
            blockers = experiment_gate.get("blockers") or []
            stages.append(
                _stage(
                    "I_EXPERIMENT_READY",
                    "BLOCKED",
                    (f"experiment gate status: {gate_status!r}",)
                    + tuple(str(value) for value in blockers[:10]),
                )
            )

    research_eligible = all(stage.status == "PASSED" for stage in stages)
    dataset_id = governance_result.dataset_id if governance_result is not None else "UNIDENTIFIED"
    return TemporalAnnotationReadinessReport(
        dataset_id=dataset_id,
        stages=tuple(stages),
        overall_status="READY" if research_eligible else "BLOCKED",
        research_eligible=research_eligible,
    )


def load_annotation_bundle(path: str | Path) -> dict[str, Any]:
    """Read one annotation bundle from an explicit local JSON file."""

    source = Path(path).expanduser()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"could not read annotation bundle {source}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError("annotation bundle must be a JSON object")
    return payload


def assess_annotation_bundle(bundle: Mapping[str, Any]) -> dict[str, Any]:
    """Validate annotations, governance, leakage and readiness for one bundle."""

    if not isinstance(bundle, Mapping):
        raise ValueError("annotation bundle must be a mapping")
    if bundle.get("schema") != ANNOTATION_BUNDLE_SCHEMA:
        raise ValueError(
            f"annotation bundle schema must be {ANNOTATION_BUNDLE_SCHEMA!r}"
        )
    dataset_id = bundle.get("dataset_id")
    if not isinstance(dataset_id, str) or not IDENTIFIER_PATTERN.match(dataset_id):
        raise ValueError("annotation bundle dataset_id must be a valid identifier")
    raw_annotations = bundle.get("annotations")
    if not isinstance(raw_annotations, list) or not raw_annotations:
        raise ValueError("annotation bundle must supply a non-empty annotations list")
    for document in raw_annotations:
        if not isinstance(document, Mapping) or not isinstance(
            document.get("annotation_id"), str
        ) or not isinstance(document.get("source_video_id"), str):
            raise ValueError(
                "every bundle annotation must declare annotation_id and source_video_id"
            )
    require_uncertainty = bool(bundle.get("require_uncertainty", False))
    annotation_results = tuple(
        validate_annotation_document(
            document, require_uncertainty=require_uncertainty
        )
        for document in raw_annotations
    )
    identifiers = [result.annotation_id for result in annotation_results]
    duplicates = sorted(
        {value for value in identifiers if identifiers.count(value) > 1}
    )
    extra_blockers = tuple(
        f"duplicate annotation_id in bundle: {value}" for value in duplicates
    )

    governance_document = bundle.get("governance")
    governance = (
        validate_governance_evidence(
            governance_document,
            requires_consent=bool(bundle.get("requires_consent", False)),
            requires_speaker_authorization=bool(
                bundle.get("requires_speaker_authorization", False)
            ),
            redistribution_planned=bool(bundle.get("redistribution_planned", False)),
            commercial_use_planned=bool(bundle.get("commercial_use_planned", False)),
        )
        if governance_document is not None
        else None
    )

    leakage: Optional[AnnotationLeakageReport]
    try:
        leakage = detect_annotation_leakage(
            raw_annotations,
            splits=bundle.get("splits"),
            group_policy=str(bundle.get("group_policy", "identity")),
            allow_unknown_groups=bool(bundle.get("allow_unknown_groups", False)),
        )
    except LeakageError as exc:
        leakage = None
        extra_blockers += (f"leakage audit could not run: {exc}",)

    readiness = assess_temporal_annotation_readiness(
        annotation_results=annotation_results,
        governance_result=governance,
        leakage_report=leakage,
        experiment_gate=bundle.get("experiment_gate"),
        extra_blockers=extra_blockers,
    )
    return {
        "schema": READINESS_REPORT_SCHEMA,
        "dataset_id": dataset_id,
        "annotations": [result.to_dict() for result in annotation_results],
        "governance": governance.to_dict() if governance is not None else None,
        "leakage": leakage.to_dict() if leakage is not None else None,
        "readiness": readiness.to_dict(),
        "claim_boundary": READINESS_CLAIM_BOUNDARY,
    }


__all__ = [
    "ANNOTATION_BUNDLE_SCHEMA",
    "AUTHORIZATION_ITEMS",
    "BASE_REQUIRED_ITEMS",
    "GOVERNANCE_CLAIM_BOUNDARY",
    "GOVERNANCE_ITEM_IDS",
    "GOVERNANCE_SCHEMA",
    "GOVERNANCE_SCHEMA_VERSION",
    "GOVERNANCE_STATUSES",
    "LICENCE_ITEMS",
    "PROVENANCE_ITEMS",
    "READINESS_CLAIM_BOUNDARY",
    "READINESS_REPORT_SCHEMA",
    "READINESS_STAGES",
    "STAGE_STATUSES",
    "GovernanceFinding",
    "GovernanceItem",
    "GovernanceValidationResult",
    "StageAssessment",
    "TemporalAnnotationReadinessReport",
    "assess_annotation_bundle",
    "assess_temporal_annotation_readiness",
    "load_annotation_bundle",
    "validate_governance_evidence",
]
