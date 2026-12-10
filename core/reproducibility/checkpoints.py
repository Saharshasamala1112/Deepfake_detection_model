"""Phase 3L read-only checkpoint and artifact provenance audit.

Checkpoints are inspected by hashing their bytes only. They are never
deserialized, modified, overwritten or deleted, and the presence of a file is
never treated as evidence that a model was trained or validated.

Hash integrity is distinct from model validity: this module can verify that a
file matches a recorded hash, not that the model is trained, accurate or safe.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional

from core.evaluation.calibration import CalibrationArtifact

CHECKPOINT_AUDIT_SCHEMA = "indicdeepguard_checkpoint_audit_v1"
CHECKPOINT_AUDIT_VERSION = "1.0"

INTEGRITY_STATUSES = (
    "HASH_VERIFIED",
    "PROTECTED_HASH_MATCH",
    "PROTECTED_HASH_MISMATCH",
)

CALIBRATION_COMPATIBILITY = (
    "NOT_APPLICABLE",
    "COMPATIBLE",
    "INCOMPATIBLE",
    "UNVERIFIABLE",
)

CHECKPOINT_CLAIM_BOUNDARY = (
    "A checkpoint audit records file identity and hash integrity only. It does "
    "not establish that a model was trained, validated or accurate, and it "
    "never deserializes the checkpoint."
)


class CheckpointAuditError(ValueError):
    """Raised when a checkpoint cannot be audited safely."""


def _sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def _relative_artifact_id(path: Path, base_dir: Optional[Path]) -> str:
    if base_dir is None:
        return path.name
    try:
        return str(path.resolve().relative_to(base_dir.resolve()))
    except ValueError:
        return path.name


@dataclass(frozen=True)
class CheckpointAudit:
    """One checkpoint's read-only provenance record."""

    artifact_id: str
    sha256: str
    file_size_bytes: int
    integrity_status: str
    protected_artifact: bool
    calibration_compatibility: str
    validation_status: str
    architecture_id: Optional[str] = None
    model_configuration_identity: Optional[str] = None
    creation_metadata: str = "UNAVAILABLE"
    training_provenance_reference: Optional[str] = None
    model_validity: str = "NOT_ASSESSED"
    trained_status: str = "NOT_INFERRED"
    deserialized: bool = False
    schema: str = CHECKPOINT_AUDIT_SCHEMA
    schema_version: str = CHECKPOINT_AUDIT_VERSION
    claim_boundary: str = CHECKPOINT_CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        if self.schema != CHECKPOINT_AUDIT_SCHEMA:
            raise CheckpointAuditError("unsupported checkpoint audit schema")
        if self.schema_version != CHECKPOINT_AUDIT_VERSION:
            raise CheckpointAuditError("unsupported checkpoint audit version")
        if not isinstance(self.artifact_id, str) or not self.artifact_id.strip():
            raise CheckpointAuditError("artifact_id must be non-empty")
        if Path(self.artifact_id).is_absolute():
            raise CheckpointAuditError(
                "artifact_id must be relative, never an absolute path"
            )
        if (
            not isinstance(self.sha256, str)
            or len(self.sha256) != 64
            or any(c not in "0123456789abcdef" for c in self.sha256)
        ):
            raise CheckpointAuditError("sha256 must be 64 lowercase hex characters")
        if self.file_size_bytes < 0:
            raise CheckpointAuditError("file_size_bytes must be non-negative")
        if self.integrity_status not in INTEGRITY_STATUSES:
            raise CheckpointAuditError("unknown integrity_status")
        if self.calibration_compatibility not in CALIBRATION_COMPATIBILITY:
            raise CheckpointAuditError("unknown calibration_compatibility")
        if not isinstance(self.protected_artifact, bool):
            raise CheckpointAuditError("protected_artifact must be a boolean")
        if self.deserialized:
            raise CheckpointAuditError(
                "checkpoints are audited without deserialization"
            )
        if self.model_validity != "NOT_ASSESSED":
            raise CheckpointAuditError(
                "this audit cannot assess model validity"
            )
        if self.trained_status != "NOT_INFERRED":
            raise CheckpointAuditError(
                "file presence or hashing cannot establish training"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "artifact_id": self.artifact_id,
            "sha256": self.sha256,
            "file_size_bytes": self.file_size_bytes,
            "architecture_id": self.architecture_id,
            "model_configuration_identity": self.model_configuration_identity,
            "creation_metadata": self.creation_metadata,
            "training_provenance_reference": self.training_provenance_reference,
            "integrity_status": self.integrity_status,
            "validation_status": self.validation_status,
            "calibration_compatibility": self.calibration_compatibility,
            "protected_artifact": self.protected_artifact,
            "model_validity": self.model_validity,
            "trained_status": self.trained_status,
            "deserialized": self.deserialized,
            "claim_boundary": self.claim_boundary,
        }


def audit_checkpoint(
    path: str | Path,
    *,
    base_dir: Optional[str | Path] = None,
    protected_hashes: Optional[Mapping[str, str]] = None,
    architecture_id: Optional[str] = None,
    model_configuration_identity: Optional[str] = None,
    training_provenance_reference: Optional[str] = None,
    calibration_artifact: Optional[CalibrationArtifact] = None,
    creation_metadata: Optional[str] = None,
) -> CheckpointAudit:
    """Hash one checkpoint read-only and record what can and cannot be known."""

    source = Path(path).expanduser()
    if not source.exists():
        raise CheckpointAuditError(f"checkpoint does not exist: {source}")
    if not source.is_file():
        raise CheckpointAuditError(f"checkpoint is not a regular file: {source}")
    active_base = Path(base_dir).expanduser() if base_dir is not None else None
    artifact_id = _relative_artifact_id(source, active_base)
    sha256 = _sha256_file(source)
    size = int(source.stat().st_size)

    protected = False
    integrity = "HASH_VERIFIED"
    if protected_hashes:
        expected = protected_hashes.get(source.name) or protected_hashes.get(
            artifact_id
        )
        if expected is not None:
            protected = True
            if not isinstance(expected, str) or len(expected) != 64:
                raise CheckpointAuditError(
                    "protected hash must be a 64-character SHA-256 value"
                )
            integrity = (
                "PROTECTED_HASH_MATCH"
                if sha256 == expected
                else "PROTECTED_HASH_MISMATCH"
            )

    if calibration_artifact is None:
        compatibility = "NOT_APPLICABLE"
        validation_status = "NOT_ASSESSED"
    elif not isinstance(calibration_artifact, CalibrationArtifact):
        compatibility = "UNVERIFIABLE"
        validation_status = "NOT_ASSESSED"
    elif calibration_artifact.checkpoint_sha256 == sha256:
        compatibility = "COMPATIBLE"
        validation_status = "CALIBRATION_COMPATIBLE"
    else:
        compatibility = "INCOMPATIBLE"
        validation_status = "CALIBRATION_INCOMPATIBLE"

    return CheckpointAudit(
        artifact_id=artifact_id,
        sha256=sha256,
        file_size_bytes=size,
        integrity_status=integrity,
        protected_artifact=protected,
        calibration_compatibility=compatibility,
        validation_status=validation_status,
        architecture_id=architecture_id,
        model_configuration_identity=model_configuration_identity,
        creation_metadata=creation_metadata or "UNAVAILABLE",
        training_provenance_reference=training_provenance_reference,
    )


__all__ = [
    "CALIBRATION_COMPATIBILITY",
    "CHECKPOINT_AUDIT_SCHEMA",
    "CHECKPOINT_AUDIT_VERSION",
    "CHECKPOINT_CLAIM_BOUNDARY",
    "INTEGRITY_STATUSES",
    "CheckpointAudit",
    "CheckpointAuditError",
    "audit_checkpoint",
]
