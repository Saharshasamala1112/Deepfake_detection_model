"""Phase 3L research release gates.

Three release levels are strictly separate:

* **Software release** — code-level controls (tests, API defaults, marked
  experimental outputs, documented dependencies/configuration, disclosed
  limitations).
* **Research artifact release** — authorized data, provenance, approved
  annotations, leakage-safe splits, checkpoint provenance, evaluation and
  calibration, a passing reproducibility audit and responsible approval.
* **Production release** — authentication/authorization architecture,
  independent model validation, security review, operational review, deployment
  and rollback, approved API semantics.

A READY level records checklist satisfaction only; it does not authorize a
release.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional

RELEASE_LEVELS = (
    "SOFTWARE_RELEASE",
    "RESEARCH_ARTIFACT_RELEASE",
    "PRODUCTION_RELEASE",
)

RELEASE_LEVEL_STATUSES = ("READY", "BLOCKED")
RELEASE_ITEM_STATUSES = ("PASSED", "BLOCKED", "UNKNOWN", "NOT_APPLICABLE")

SOFTWARE_RELEASE_ITEMS = (
    "tests_pass",
    "api_security_defaults_verified",
    "experimental_outputs_marked",
    "dependencies_and_configuration_documented",
    "known_software_limitations_disclosed",
)

RESEARCH_ARTIFACT_RELEASE_ITEMS = (
    "dataset_authorization_verified",
    "dataset_provenance_and_integrity_verified",
    "annotations_approved",
    "leakage_safe_split_approved",
    "checkpoint_provenance_established",
    "evaluation_and_calibration_completed",
    "reproducibility_audit_passed",
    "responsible_research_approval_recorded",
)

PRODUCTION_RELEASE_ITEMS = (
    "real_authentication_authorization_approved",
    "model_independently_validated",
    "security_review_completed",
    "operational_monitoring_and_limits_reviewed",
    "deployment_and_rollback_documented",
    "api_output_semantics_approved",
)

_ITEMS_BY_LEVEL = {
    "SOFTWARE_RELEASE": SOFTWARE_RELEASE_ITEMS,
    "RESEARCH_ARTIFACT_RELEASE": RESEARCH_ARTIFACT_RELEASE_ITEMS,
    "PRODUCTION_RELEASE": PRODUCTION_RELEASE_ITEMS,
}

RELEASE_CLAIM_BOUNDARY = (
    "READY records checklist satisfaction only. It does not authorize a "
    "release, does not establish model accuracy and does not make research or "
    "production claims. The three release levels are independent."
)


class ReleaseGateError(ValueError):
    """Raised for invalid release-gate evidence."""


@dataclass(frozen=True)
class ReleaseCheck:
    item: str
    status: str
    evidence: Optional[str] = None

    def __post_init__(self) -> None:
        if self.status not in RELEASE_ITEM_STATUSES:
            raise ReleaseGateError(f"unknown release item status: {self.status}")
        if self.evidence is not None and not isinstance(self.evidence, str):
            raise ReleaseGateError("evidence must be a string or None")

    def to_dict(self) -> dict[str, Any]:
        return {
            "item": self.item,
            "status": self.status,
            "evidence": self.evidence,
        }


@dataclass(frozen=True)
class ReleaseLevelAssessment:
    level: str
    status: str
    checks: tuple[ReleaseCheck, ...]
    blockers: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.level not in RELEASE_LEVELS:
            raise ReleaseGateError(f"unknown release level: {self.level}")
        if self.status not in RELEASE_LEVEL_STATUSES:
            raise ReleaseGateError(f"unknown release level status: {self.status}")
        expected = set(_ITEMS_BY_LEVEL[self.level])
        for check in self.checks:
            if check.item not in expected:
                raise ReleaseGateError(
                    f"release item {check.item!r} does not belong to {self.level}"
                )
        if self.status == "READY" and any(
            check.status != "PASSED" for check in self.checks
        ):
            raise ReleaseGateError("READY requires every release item to be PASSED")

    def to_dict(self) -> dict[str, Any]:
        return {
            "level": self.level,
            "status": self.status,
            "checks": [check.to_dict() for check in self.checks],
            "blockers": list(self.blockers),
        }


@dataclass(frozen=True)
class ReleaseReadinessReport:
    levels: tuple[ReleaseLevelAssessment, ...]
    claim_boundary: str = RELEASE_CLAIM_BOUNDARY

    def __post_init__(self) -> None:
        names = [level.level for level in self.levels]
        if sorted(names) != sorted(RELEASE_LEVELS):
            raise ReleaseGateError("exactly one assessment per release level is required")

    def level(self, name: str) -> ReleaseLevelAssessment:
        for assessment in self.levels:
            if assessment.level == name:
                return assessment
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "indicdeepguard_release_readiness_v1",
            "levels": [level.to_dict() for level in self.levels],
            "claim_boundary": self.claim_boundary,
        }


def _resolve(value: Any, item: str) -> tuple[str, Optional[str]]:
    if isinstance(value, bool):
        return ("PASSED" if value else "BLOCKED"), None
    if (
        isinstance(value, tuple)
        and len(value) == 2
        and isinstance(value[0], bool)
        and isinstance(value[1], str)
    ):
        return ("PASSED" if value[0] else "BLOCKED"), value[1]
    if value is None:
        return "UNKNOWN", None
    raise ReleaseGateError(
        f"evidence for {item} must be a boolean, (boolean, string) or None"
    )


def _assess_level(level: str, evidence: Mapping[str, Any]) -> ReleaseLevelAssessment:
    if not isinstance(evidence, Mapping):
        raise ReleaseGateError(f"evidence for {level} must be a mapping")
    required = _ITEMS_BY_LEVEL[level]
    unknown_items = sorted(set(evidence) - set(required))
    if unknown_items:
        raise ReleaseGateError(
            f"unknown items for {level}: {', '.join(unknown_items)}"
        )
    checks: list[ReleaseCheck] = []
    blockers: list[str] = []
    for item in required:
        status, note = _resolve(evidence.get(item), item)
        checks.append(ReleaseCheck(item=item, status=status, evidence=note))
        if status == "BLOCKED":
            blockers.append(f"blocked:{item}")
        elif status == "UNKNOWN":
            blockers.append(f"unknown:{item}")
    return ReleaseLevelAssessment(
        level=level,
        status="READY" if not blockers else "BLOCKED",
        checks=tuple(checks),
        blockers=tuple(blockers),
    )


def assess_release_readiness(
    *,
    software: Mapping[str, Any],
    research: Mapping[str, Any],
    production: Mapping[str, Any],
) -> ReleaseReadinessReport:
    """Assess the three release levels independently."""

    return ReleaseReadinessReport(
        levels=(
            _assess_level("SOFTWARE_RELEASE", software),
            _assess_level("RESEARCH_ARTIFACT_RELEASE", research),
            _assess_level("PRODUCTION_RELEASE", production),
        )
    )


def current_release_readiness() -> ReleaseReadinessReport:
    """The current repository state, with explicit evidence notes.

    Software items are backed by this phase's verification; research and
    production items are all blocked (Phase 3J found no authorized dataset and
    no validated model exists).
    """

    software = {
        "tests_pass": (True, "full pytest suite passes"),
        "api_security_defaults_verified": (
            True,
            "video API is disabled by default and bearer-token gated (Phase 3H.5)",
        ),
        "experimental_outputs_marked": (
            True,
            "video responses are experimental and never produce a verdict",
        ),
        "dependencies_and_configuration_documented": (
            True,
            "requirements.txt, core/config.py and phase documents",
        ),
        "known_software_limitations_disclosed": (
            True,
            "each phase document records its limitations",
        ),
    }
    research = {item: False for item in RESEARCH_ARTIFACT_RELEASE_ITEMS}
    production = {item: False for item in PRODUCTION_RELEASE_ITEMS}
    return assess_release_readiness(
        software=software, research=research, production=production
    )


__all__ = [
    "PRODUCTION_RELEASE_ITEMS",
    "RELEASE_CLAIM_BOUNDARY",
    "RELEASE_ITEM_STATUSES",
    "RELEASE_LEVELS",
    "RELEASE_LEVEL_STATUSES",
    "RESEARCH_ARTIFACT_RELEASE_ITEMS",
    "SOFTWARE_RELEASE_ITEMS",
    "ReleaseCheck",
    "ReleaseGateError",
    "ReleaseLevelAssessment",
    "ReleaseReadinessReport",
    "assess_release_readiness",
    "current_release_readiness",
]
