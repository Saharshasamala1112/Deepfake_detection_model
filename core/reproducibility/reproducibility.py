"""Phase 3L read-only reproducibility auditor.

A schema-valid provenance JSON is never enough: the experiment must also have
verified dataset readiness, split isolation, checkpoint identity, calibration
compatibility and software/Git provenance before it can be marked reproducible.

The auditor never executes training or evaluation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

from .checkpoints import CheckpointAudit
from .provenance import (
    SENTINELS,
    ExperimentProvenanceManifest,
    validate_provenance_payload,
)

REPRODUCIBILITY_STATUSES = (
    "REPRODUCIBLE",
    "REPRODUCIBLE_WITH_WARNINGS",
    "INCOMPLETE_PROVENANCE",
    "ARTIFACT_MISMATCH",
    "DATASET_BLOCKED",
    "SPLIT_BLOCKED",
    "CHECKPOINT_UNVERIFIED",
    "SCHEMA_INVALID",
)

CHECK_STATUSES = ("PASS", "FAIL", "UNKNOWN", "NOT_APPLICABLE")

REPRODUCIBILITY_CLAIM_BOUNDARY = (
    "A reproducibility audit verifies declared evidence and artifact identity. "
    "It does not authenticate documents, establish that a model is trained or "
    "accurate, or authorize research use."
)

_ACCEPTED_SPLIT_STATUSES = frozenset({"PASS", "PASSED", "READY", "CLEAN", "COMPLETED"})
_ACCEPTED_ANNOTATION_STATUSES = frozenset({"APPROVED", "READY", "PASS"})
_REJECTED_ANNOTATION_STATUSES = frozenset({"BLOCKED", "REJECTED", "PENDING", "UNKNOWN"})


@dataclass(frozen=True)
class ReproducibilityReport:
    experiment_id: str
    status: str
    checks: Mapping[str, str]
    findings: tuple[str, ...]
    warnings: tuple[str, ...]
    claim_boundary: str = REPRODUCIBILITY_CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if self.status not in REPRODUCIBILITY_STATUSES:
            raise ValueError(f"unknown reproducibility status: {self.status}")
        for name, value in self.checks.items():
            if value not in CHECK_STATUSES:
                raise ValueError(f"check {name} has invalid status {value!r}")

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "indicdeepguard_reproducibility_audit_v1",
            "schema_version": "1.0",
            "experiment_id": self.experiment_id,
            "status": self.status,
            "checks": dict(self.checks),
            "findings": list(self.findings),
            "warnings": list(self.warnings),
            "claim_boundary": self.claim_boundary,
        }


def audit_reproducibility(
    manifest: ExperimentProvenanceManifest | Mapping[str, Any],
    *,
    checkpoint_audits: Sequence[CheckpointAudit] = (),
    dataset_readiness: Optional[Mapping[str, str]] = None,
    split_evidence: Optional[Mapping[str, Any]] = None,
    annotation_status: Optional[str] = None,
    software_fingerprint: Optional[str] = None,
    current_git_commit: Optional[str] = None,
) -> ReproducibilityReport:
    """Verify declared evidence and return one explicit reproducibility status."""

    if not isinstance(manifest, ExperimentProvenanceManifest):
        if not isinstance(manifest, Mapping):
            raise TypeError("manifest must be a provenance manifest or mapping")
        validation = validate_provenance_payload(manifest)
        if not validation.valid or validation.manifest is None:
            return ReproducibilityReport(
                experiment_id=validation.experiment_id,
                status="SCHEMA_INVALID",
                checks={},
                findings=validation.errors,
                warnings=(),
            )
        manifest = validation.manifest

    checks: dict[str, str] = {"manifest_schema": "PASS"}
    findings: list[str] = []
    warnings: list[str] = []
    failed_groups: set[str] = set()

    # Dataset readiness and authorization references.
    if dataset_readiness is None:
        checks["dataset_evidence"] = "UNKNOWN"
        findings.append("no dataset readiness evidence was supplied")
    else:
        dataset_states = {
            item.dataset_id: dataset_readiness.get(item.dataset_id, "UNKNOWN")
            for item in manifest.datasets
        }
        if all(state == "READY" for state in dataset_states.values()):
            checks["dataset_evidence"] = "PASS"
        else:
            checks["dataset_evidence"] = "FAIL"
            failed_groups.add("dataset")
            findings.append(
                "datasets are not READY: "
                + ", ".join(
                    f"{name}={state}" for name, state in sorted(dataset_states.items())
                )
            )
        for item in manifest.datasets:
            if item.authorization_evidence_reference in SENTINELS:
                warnings.append(
                    f"dataset {item.dataset_id} has no authorization evidence reference"
                )

    # Split manifest and group-isolation evidence.
    if split_evidence is None:
        checks["split_evidence"] = "UNKNOWN"
        findings.append("no split manifest evidence was supplied")
    else:
        state = str(split_evidence.get("status", "UNKNOWN"))
        if state.upper() in _ACCEPTED_SPLIT_STATUSES:
            checks["split_evidence"] = "PASS"
        else:
            checks["split_evidence"] = "FAIL"
            failed_groups.add("split")
            findings.append(f"split evidence status is {state!r}")
    if manifest.group_isolation_evidence_reference in SENTINELS:
        warnings.append("no group-isolation evidence reference is recorded")

    # Annotation approval.
    resolved_annotation = annotation_status
    if resolved_annotation is None:
        if manifest.annotations and all(
            item.approval_status == "APPROVED" for item in manifest.annotations
        ):
            resolved_annotation = "APPROVED"
        elif any(item.approval_status == "REJECTED" for item in manifest.annotations):
            resolved_annotation = "REJECTED"
        else:
            resolved_annotation = "UNKNOWN"
    if resolved_annotation in _ACCEPTED_ANNOTATION_STATUSES:
        checks["annotation_approval"] = "PASS"
    elif resolved_annotation in _REJECTED_ANNOTATION_STATUSES:
        checks["annotation_approval"] = "FAIL" if resolved_annotation != "UNKNOWN" else "UNKNOWN"
        if resolved_annotation == "UNKNOWN":
            findings.append("annotation approval evidence is unavailable")
        else:
            findings.append(f"annotation status is {resolved_annotation!r}")
    else:
        checks["annotation_approval"] = "UNKNOWN"
        findings.append(f"annotation status {resolved_annotation!r} is not recognized")

    # Checkpoint identity and calibration compatibility.
    audits = tuple(checkpoint_audits)
    if not audits:
        checks["checkpoint_identity"] = "UNKNOWN"
        findings.append("no checkpoint audit was supplied")
    else:
        if any(
            audit.protected_artifact
            and audit.integrity_status == "PROTECTED_HASH_MISMATCH"
            for audit in audits
        ):
            checks["checkpoint_identity"] = "FAIL"
            failed_groups.add("checkpoint")
            findings.append("a protected checkpoint hash does not match its baseline")
        elif any(audit.sha256 == manifest.checkpoint_sha256 for audit in audits):
            checks["checkpoint_identity"] = "PASS"
        else:
            checks["checkpoint_identity"] = "FAIL"
            failed_groups.add("checkpoint")
            findings.append(
                "no audited checkpoint matches the manifest checkpoint SHA-256"
            )
    if manifest.calibration_artifact_identity is None:
        checks["calibration_compatibility"] = "NOT_APPLICABLE"
    else:
        states = {audit.calibration_compatibility for audit in audits}
        if "INCOMPATIBLE" in states:
            checks["calibration_compatibility"] = "FAIL"
            failed_groups.add("checkpoint")
            findings.append("calibration artifact is incompatible with the checkpoint")
        elif "COMPATIBLE" in states:
            checks["calibration_compatibility"] = "PASS"
        else:
            checks["calibration_compatibility"] = "UNKNOWN"
            findings.append("calibration compatibility could not be verified")

    # Software and Git provenance.
    checks["software_provenance"] = "PASS"
    if software_fingerprint is not None:
        if software_fingerprint != manifest.dependency_fingerprint:
            checks["software_provenance"] = "FAIL"
            failed_groups.add("provenance")
            findings.append(
                "current dependency fingerprint does not match the manifest"
            )
    if manifest.git_commit is None:
        checks["git_provenance"] = "UNKNOWN"
        findings.append("no Git commit identifier is recorded")
    elif current_git_commit is None:
        checks["git_provenance"] = "UNKNOWN"
        findings.append("current Git commit was not supplied for comparison")
    elif current_git_commit != manifest.git_commit:
        checks["git_provenance"] = "FAIL"
        failed_groups.add("provenance")
        findings.append("current Git commit does not match the manifest")
    else:
        checks["git_provenance"] = "PASS"

    if manifest.working_tree_dirty is None:
        checks["working_tree_state"] = "UNKNOWN"
        findings.append("working-tree state is unknown")
    elif manifest.working_tree_dirty:
        checks["working_tree_state"] = "FAIL"
        warnings.append(
            "the working tree was dirty: this is never a reproducible release"
        )
    else:
        checks["working_tree_state"] = "PASS"

    # Explicit precedence.
    if "dataset" in failed_groups:
        status = "DATASET_BLOCKED"
    elif "split" in failed_groups:
        status = "SPLIT_BLOCKED"
    elif "checkpoint" in failed_groups:
        status = "ARTIFACT_MISMATCH"
    elif checks.get("checkpoint_identity") == "UNKNOWN":
        status = "CHECKPOINT_UNVERIFIED"
    elif "provenance" in failed_groups:
        status = "INCOMPLETE_PROVENANCE"
    elif "UNKNOWN" in {
        checks.get("dataset_evidence"),
        checks.get("split_evidence"),
        checks.get("annotation_approval"),
        checks.get("git_provenance"),
        checks.get("working_tree_state"),
    }:
        status = "INCOMPLETE_PROVENANCE"
    elif checks.get("working_tree_state") == "FAIL" or warnings:
        status = "REPRODUCIBLE_WITH_WARNINGS"
    else:
        status = "REPRODUCIBLE"

    return ReproducibilityReport(
        experiment_id=manifest.experiment_id,
        status=status,
        checks=checks,
        findings=tuple(findings),
        warnings=tuple(warnings),
    )


__all__ = [
    "CHECK_STATUSES",
    "REPRODUCIBILITY_CLAIM_BOUNDARY",
    "REPRODUCIBILITY_STATUSES",
    "ReproducibilityReport",
    "audit_reproducibility",
]
