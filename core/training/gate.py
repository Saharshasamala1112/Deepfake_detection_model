"""Explicit dataset and approval gates for real-data training."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Mapping

from .config import TrainingConfig


REQUIRED_DATASET_GATE_FIELDS = (
    "authorized_local_dataset",
    "dataset_identity",
    "dataset_version",
    "licence_verified",
    "permitted_use",
    "consent_documented",
    "provenance_documented",
    "explicit_labels",
    "manipulation_labels_traceable",
    "identity_source_disjoint_splits",
    "duplicate_leakage_checks_pass",
    "held_out_test_protected",
)

BOOLEAN_GATE_FIELDS = tuple(
    name
    for name in REQUIRED_DATASET_GATE_FIELDS
    if name not in {"dataset_identity", "dataset_version"}
)


@dataclass(frozen=True)
class DatasetGateReport:
    status: str
    checks: dict[str, Any]
    blockers: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "checks": dict(self.checks),
            "blockers": list(self.blockers),
            "claim_boundary": (
                "A passed gate records documentation checks only. It does not "
                "establish accuracy or research validity."
            ),
        }


def check_dataset_gate(values: Mapping[str, Any] | None) -> DatasetGateReport:
    """Validate caller-supplied evidence for real-data training."""

    payload = dict(values or {})
    checks: dict[str, Any] = {}
    blockers: list[str] = []

    for name in REQUIRED_DATASET_GATE_FIELDS:
        value = payload.get(name)
        checks[name] = value
        if name in {"dataset_identity", "dataset_version"}:
            if not isinstance(value, str) or not value.strip():
                blockers.append(f"{name} must be documented as a non-empty string")
        elif value is not True:
            blockers.append(f"{name} must be True before real-data training")

    if payload.get("synthetic_fixture_only") is True:
        blockers.append(
            "Synthetic fixtures are software tests only and may never be used as "
            "training evidence"
        )
    eligible = payload.get("research_eligible_samples")
    if eligible is not None and (
        isinstance(eligible, bool) or not isinstance(eligible, int) or eligible <= 0
    ):
        blockers.append("research_eligible_samples must be a positive integer when supplied")

    return DatasetGateReport(
        status="BLOCKED" if blockers else "COMPLETED",
        checks=checks,
        blockers=tuple(sorted(set(blockers))),
    )


@dataclass(frozen=True)
class TrainingAuthorization:
    """Explicit, scoped human authorization for a training run."""

    approved: bool
    approval_id: str
    approved_by: str
    timestamp_utc: str
    scope: str

    def __post_init__(self) -> None:
        if not isinstance(self.approved, bool):
            raise ValueError("approved must be a boolean")
        for name in ("approval_id", "approved_by", "timestamp_utc", "scope"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty string")
        try:
            datetime.fromisoformat(self.timestamp_utc.replace("Z", "+00:00"))
        except ValueError as exc:
            raise ValueError("timestamp_utc must be ISO-8601 formatted") from exc

    def to_dict(self) -> dict[str, Any]:
        return {
            "approved": self.approved,
            "approval_id": self.approval_id,
            "approved_by": self.approved_by,
            "timestamp_utc": self.timestamp_utc,
            "scope": self.scope,
        }

    def blockers_for(self, config: TrainingConfig) -> tuple[str, ...]:
        blockers: list[str] = []
        if not self.approved:
            blockers.append("training authorization is not approved")
        if self.approval_id != config.approval_id:
            blockers.append(
                "authorization approval_id does not match the experiment config"
            )
        if config.experiment_id not in self.scope and config.model_id not in self.scope:
            blockers.append("authorization scope does not cover this experiment")
        return tuple(blockers)


def authorization_from_mapping(values: Mapping[str, Any] | None) -> TrainingAuthorization | None:
    """Build an authorization from caller-supplied JSON values."""

    if values is None:
        return None
    if not isinstance(values, Mapping):
        raise ValueError("authorization must be a mapping or None")
    return TrainingAuthorization(**dict(values))


__all__ = [
    "BOOLEAN_GATE_FIELDS",
    "REQUIRED_DATASET_GATE_FIELDS",
    "DatasetGateReport",
    "TrainingAuthorization",
    "authorization_from_mapping",
    "check_dataset_gate",
]
