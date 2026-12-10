"""Phase 3L experiment provenance manifest.

The manifest records the evidence needed to trace one experiment back to
authorized datasets, approved annotations, leakage-safe splits, model and
checkpoint identity, preprocessing, evaluation, calibration and approvals.

Missing values use the repository's existing sentinels (``UNKNOWN``,
``UNAVAILABLE``, ``NOT_APPLICABLE``) and are never guessed. A manifest is a
record of declared evidence, not proof that the evidence is authentic.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Any, Mapping, Optional, Sequence

PROVENANCE_SCHEMA = "indicdeepguard_experiment_provenance_v1"
PROVENANCE_VERSION = "1.0"

UNKNOWN = "UNKNOWN"
UNAVAILABLE = "UNAVAILABLE"
NOT_APPLICABLE = "NOT_APPLICABLE"
SENTINELS = frozenset({UNKNOWN, UNAVAILABLE, NOT_APPLICABLE})

ANNOTATION_APPROVAL_STATUSES = (
    "APPROVED",
    "PENDING",
    "REJECTED",
    UNKNOWN,
)

PROVENANCE_CLAIM_BOUNDARY = (
    "The provenance manifest records caller-declared evidence. It does not "
    "authenticate documents, acquire data, train a model or establish a "
    "scientific result."
)

_IDENTIFIER = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_SHA256 = re.compile(r"^[0-9a-f]{64}$")
_GIT_COMMIT = re.compile(r"^[0-9a-f]{7,40}$")
_FORBIDDEN_REFERENCE = re.compile(
    r"(secret|token|password|credential|api[_-]?key|bearer)", re.IGNORECASE
)


class ProvenanceError(ValueError):
    """Raised for invalid or contradictory provenance evidence."""


def _identifier(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _IDENTIFIER.match(value):
        raise ProvenanceError(
            f"{name} must be an opaque identifier matching "
            "^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$"
        )
    if _FORBIDDEN_REFERENCE.search(value):
        raise ProvenanceError(f"{name} must not contain secret-like material")
    return value


def _optional_identifier(value: Any, name: str) -> Optional[str]:
    if value is None:
        return None
    return _identifier(value, name)


def _sentinel_or_identifier(value: Any, name: str) -> str:
    if isinstance(value, str) and value in SENTINELS:
        return value
    return _identifier(value, name)


def utc_timestamp(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProvenanceError(f"{name} must be a non-empty ISO-8601 string")
    try:
        parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    except ValueError as exc:
        raise ProvenanceError(f"{name} is not a valid ISO-8601 timestamp") from exc
    if parsed.tzinfo is None or parsed.utcoffset() != timedelta(0):
        raise ProvenanceError(f"{name} must include a UTC offset")
    return value


def _sha256(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _SHA256.match(value):
        raise ProvenanceError(f"{name} must be 64 lowercase hexadecimal characters")
    return value


def _json_safe(value: Any, name: str) -> Any:
    try:
        encoded = json.dumps(value, sort_keys=True, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ProvenanceError(f"{name} must be JSON-serializable finite data") from exc
    return json.loads(encoded)


@dataclass(frozen=True)
class DatasetProvenanceReference:
    """Declared identity and evidence references for one dataset."""

    dataset_id: str
    registry_version: str = UNKNOWN
    integrity_manifest_reference: str = UNKNOWN
    authorization_evidence_reference: str = UNKNOWN

    def __post_init__(self) -> None:
        _identifier(self.dataset_id, "dataset_id")
        _sentinel_or_identifier(self.registry_version, "registry_version")
        _sentinel_or_identifier(
            self.integrity_manifest_reference, "integrity_manifest_reference"
        )
        _sentinel_or_identifier(
            self.authorization_evidence_reference,
            "authorization_evidence_reference",
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset_id": self.dataset_id,
            "registry_version": self.registry_version,
            "integrity_manifest_reference": self.integrity_manifest_reference,
            "authorization_evidence_reference": self.authorization_evidence_reference,
        }


@dataclass(frozen=True)
class AnnotationProvenanceReference:
    """Declared annotation package identity and approval state."""

    annotation_package_id: str
    annotation_package_version: str
    approval_status: str = UNKNOWN

    def __post_init__(self) -> None:
        _identifier(self.annotation_package_id, "annotation_package_id")
        _sentinel_or_identifier(
            self.annotation_package_version, "annotation_package_version"
        )
        if self.approval_status not in ANNOTATION_APPROVAL_STATUSES:
            raise ProvenanceError(
                "approval_status must be one of "
                + ", ".join(ANNOTATION_APPROVAL_STATUSES)
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "annotation_package_id": self.annotation_package_id,
            "annotation_package_version": self.annotation_package_version,
            "approval_status": self.approval_status,
        }


REQUIRED_PROVENANCE_FIELDS = (
    "experiment_id",
    "created_at_utc",
    "research_protocol_id",
    "research_protocol_version",
    "datasets",
    "annotations",
    "split_manifest_reference",
    "group_isolation_evidence_reference",
    "model_architecture_id",
    "model_configuration",
    "checkpoint_sha256",
    "preprocessing_config_reference",
    "preprocessing_version",
    "training_config_reference",
    "evaluation_protocol_reference",
    "random_seeds",
    "software_version",
    "dependency_fingerprint",
    "hardware_runtime",
    "operator_reference",
    "approval_reference",
)


@dataclass(frozen=True)
class ExperimentProvenanceManifest:
    """Versioned, additive experiment provenance record."""

    experiment_id: str
    created_at_utc: str
    research_protocol_id: str
    research_protocol_version: str
    datasets: tuple[DatasetProvenanceReference, ...]
    annotations: tuple[AnnotationProvenanceReference, ...]
    split_manifest_reference: str
    group_isolation_evidence_reference: str
    model_architecture_id: str
    model_configuration: Mapping[str, Any]
    checkpoint_sha256: str
    preprocessing_config_reference: str
    preprocessing_version: str
    training_config_reference: str
    evaluation_protocol_reference: str
    random_seeds: tuple[int, ...]
    software_version: str
    dependency_fingerprint: str
    hardware_runtime: Mapping[str, Any]
    operator_reference: str
    approval_reference: str
    calibration_artifact_identity: Optional[str] = None
    git_commit: Optional[str] = None
    working_tree_dirty: Optional[bool] = None
    schema: str = PROVENANCE_SCHEMA
    schema_version: str = PROVENANCE_VERSION

    def __post_init__(self) -> None:
        if self.schema != PROVENANCE_SCHEMA:
            raise ProvenanceError(f"unsupported provenance schema: {self.schema!r}")
        if self.schema_version != PROVENANCE_VERSION:
            raise ProvenanceError(
                f"unsupported provenance schema version: {self.schema_version!r}"
            )
        _identifier(self.experiment_id, "experiment_id")
        utc_timestamp(self.created_at_utc, "created_at_utc")
        _identifier(self.research_protocol_id, "research_protocol_id")
        _identifier(self.research_protocol_version, "research_protocol_version")
        datasets = tuple(self.datasets)
        if not datasets:
            raise ProvenanceError("at least one dataset reference is required")
        if any(not isinstance(item, DatasetProvenanceReference) for item in datasets):
            raise ProvenanceError(
                "datasets must contain DatasetProvenanceReference instances"
            )
        if len({item.dataset_id for item in datasets}) != len(datasets):
            raise ProvenanceError("dataset references must be unique")
        object.__setattr__(self, "datasets", datasets)
        annotations = tuple(self.annotations)
        if any(not isinstance(item, AnnotationProvenanceReference) for item in annotations):
            raise ProvenanceError(
                "annotations must contain AnnotationProvenanceReference instances"
            )
        if len({item.annotation_package_id for item in annotations}) != len(annotations):
            raise ProvenanceError("annotation package references must be unique")
        object.__setattr__(self, "annotations", annotations)
        _sentinel_or_identifier(
            self.split_manifest_reference, "split_manifest_reference"
        )
        _sentinel_or_identifier(
            self.group_isolation_evidence_reference,
            "group_isolation_evidence_reference",
        )
        _identifier(self.model_architecture_id, "model_architecture_id")
        object.__setattr__(
            self,
            "model_configuration",
            _json_safe(dict(self.model_configuration), "model_configuration"),
        )
        _sha256(self.checkpoint_sha256, "checkpoint_sha256")
        _sentinel_or_identifier(
            self.preprocessing_config_reference, "preprocessing_config_reference"
        )
        _identifier(self.preprocessing_version, "preprocessing_version")
        _sentinel_or_identifier(
            self.training_config_reference, "training_config_reference"
        )
        _sentinel_or_identifier(
            self.evaluation_protocol_reference, "evaluation_protocol_reference"
        )
        seeds = tuple(self.random_seeds)
        if not seeds:
            raise ProvenanceError("random_seeds must not be empty")
        for seed in seeds:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ProvenanceError(
                    "random_seeds must contain non-negative integers"
                )
        object.__setattr__(self, "random_seeds", seeds)
        _identifier(self.software_version, "software_version")
        if (
            not isinstance(self.dependency_fingerprint, str)
            or not self.dependency_fingerprint.strip()
        ):
            raise ProvenanceError(
                "dependency_fingerprint must be a non-empty string"
            )
        object.__setattr__(
            self,
            "hardware_runtime",
            _json_safe(dict(self.hardware_runtime), "hardware_runtime"),
        )
        _identifier(self.operator_reference, "operator_reference")
        _identifier(self.approval_reference, "approval_reference")
        _optional_identifier(
            self.calibration_artifact_identity, "calibration_artifact_identity"
        )
        if self.git_commit is not None:
            if not isinstance(self.git_commit, str) or not _GIT_COMMIT.match(
                self.git_commit
            ):
                raise ProvenanceError(
                    "git_commit must be a 7-40 character lowercase hex identifier or None"
                )
        if self.working_tree_dirty is not None and not isinstance(
            self.working_tree_dirty, bool
        ):
            raise ProvenanceError("working_tree_dirty must be a boolean or None")
        if self.working_tree_dirty is False and self.git_commit is None:
            raise ProvenanceError(
                "a clean working tree cannot be claimed without a git commit identifier"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "created_at_utc": self.created_at_utc,
            "research_protocol_id": self.research_protocol_id,
            "research_protocol_version": self.research_protocol_version,
            "datasets": [item.to_dict() for item in self.datasets],
            "annotations": [item.to_dict() for item in self.annotations],
            "split_manifest_reference": self.split_manifest_reference,
            "group_isolation_evidence_reference": self.group_isolation_evidence_reference,
            "model_architecture_id": self.model_architecture_id,
            "model_configuration": dict(self.model_configuration),
            "checkpoint_sha256": self.checkpoint_sha256,
            "preprocessing_config_reference": self.preprocessing_config_reference,
            "preprocessing_version": self.preprocessing_version,
            "training_config_reference": self.training_config_reference,
            "evaluation_protocol_reference": self.evaluation_protocol_reference,
            "calibration_artifact_identity": self.calibration_artifact_identity,
            "random_seeds": list(self.random_seeds),
            "software_version": self.software_version,
            "dependency_fingerprint": self.dependency_fingerprint,
            "git_commit": self.git_commit,
            "working_tree_dirty": self.working_tree_dirty,
            "hardware_runtime": dict(self.hardware_runtime),
            "operator_reference": self.operator_reference,
            "approval_reference": self.approval_reference,
            "claim_boundary": PROVENANCE_CLAIM_BOUNDARY,
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "ExperimentProvenanceManifest":
        errors = validate_provenance_mapping(values)
        if errors:
            raise ProvenanceError("; ".join(errors))
        payload = dict(values)
        payload.pop("claim_boundary", None)
        payload["datasets"] = tuple(
            DatasetProvenanceReference(**item) for item in payload["datasets"]
        )
        payload["annotations"] = tuple(
            AnnotationProvenanceReference(**item) for item in payload["annotations"]
        )
        payload["random_seeds"] = tuple(payload["random_seeds"])
        return cls(**payload)


def validate_provenance_mapping(values: Any) -> list[str]:
    """Return structured errors for one provenance payload without raising."""

    errors: list[str] = []
    if not isinstance(values, Mapping):
        return ["provenance manifest must be a mapping"]
    for field in REQUIRED_PROVENANCE_FIELDS:
        if field not in values:
            errors.append(f"missing required field: {field}")
    if values.get("schema") not in (None, PROVENANCE_SCHEMA):
        errors.append(f"unsupported schema: {values.get('schema')!r}")
    if values.get("schema_version") not in (None, PROVENANCE_VERSION):
        errors.append(
            f"unsupported schema_version: {values.get('schema_version')!r}"
        )
    if errors:
        return errors
    try:
        payload = dict(values)
        payload.pop("claim_boundary", None)
        payload["datasets"] = tuple(
            DatasetProvenanceReference(**item) for item in payload["datasets"]
        )
        payload["annotations"] = tuple(
            AnnotationProvenanceReference(**item) for item in payload["annotations"]
        )
        payload["random_seeds"] = tuple(payload["random_seeds"])
        ExperimentProvenanceManifest(**payload)
    except (ProvenanceError, TypeError, KeyError) as exc:
        errors.append(str(exc))
    return errors


@dataclass(frozen=True)
class ProvenanceValidationResult:
    experiment_id: str
    valid: bool
    errors: tuple[str, ...]
    manifest: Optional[ExperimentProvenanceManifest] = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "valid": self.valid,
            "errors": list(self.errors),
            "manifest": self.manifest.to_dict() if self.manifest is not None else None,
            "claim_boundary": PROVENANCE_CLAIM_BOUNDARY,
        }


def validate_provenance_payload(values: Mapping[str, Any]) -> ProvenanceValidationResult:
    """Validate one payload and return errors plus the parsed manifest."""

    experiment_id = (
        values.get("experiment_id")
        if isinstance(values, Mapping) and isinstance(values.get("experiment_id"), str)
        else "UNIDENTIFIED"
    )
    errors = validate_provenance_mapping(values)
    manifest = None
    if not errors:
        manifest = ExperimentProvenanceManifest.from_mapping(values)
    return ProvenanceValidationResult(
        experiment_id=experiment_id,
        valid=not errors,
        errors=tuple(errors),
        manifest=manifest,
    )


__all__ = [
    "ANNOTATION_APPROVAL_STATUSES",
    "NOT_APPLICABLE",
    "PROVENANCE_CLAIM_BOUNDARY",
    "PROVENANCE_SCHEMA",
    "PROVENANCE_VERSION",
    "REQUIRED_PROVENANCE_FIELDS",
    "SENTINELS",
    "UNAVAILABLE",
    "UNKNOWN",
    "AnnotationProvenanceReference",
    "DatasetProvenanceReference",
    "ExperimentProvenanceManifest",
    "ProvenanceError",
    "ProvenanceValidationResult",
    "utc_timestamp",
    "validate_provenance_mapping",
    "validate_provenance_payload",
]
