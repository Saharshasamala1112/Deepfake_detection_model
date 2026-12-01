"""Dataset eligibility and approval gate for real-data visual experiments.

The gate reads existing Phase 2 registry/governance artifacts and Phase 3B
training evidence. It never accepts a licence, downloads data, infers labels,
or treats synthetic fixtures as research data.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_engineering.registry import find_entry_for_source, load_registry

from core.training import (
    TrainingAuthorization,
    check_dataset_gate,
)

from .config import VisualExperimentConfig
from .data import (
    ExperimentDataError,
    check_governance_eligibility,
    check_manifest_supports_splits,
    load_manifest_records,
)
from .splits import ExperimentSplitSet

REQUIRED_INFORMATION = (
    "explicit dataset identity and version under a local path",
    "authoritative manifest with explicit real/fake labels, manipulation "
    "categories and valid SHA-256 file hashes",
    "caller-supplied licence/terms acceptance and provenance/consent records",
    "opaque identity/source-video group metadata with leakage-safe, disjoint "
    "train/validation/held-out-test split reference",
    "Phase 2 governance report classifying every split sample research-eligible",
    "Phase 3B dataset gate evidence with all checks True",
    "signed scoped TrainingAuthorization whose approval_id matches the config",
)


@dataclass(frozen=True)
class ExperimentGateReport:
    status: str
    blockers: tuple[str, ...]
    checks: dict[str, Any]
    required_information: tuple[str, ...] = REQUIRED_INFORMATION

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "blockers": list(self.blockers),
            "checks": dict(self.checks),
            "required_information": list(self.required_information),
            "claim_boundary": (
                "A passed gate records documentation checks only. It does not "
                "establish accuracy, research validity or generalization."
            ),
        }


def _blocked(blockers: Sequence[str], checks: Mapping[str, Any]) -> ExperimentGateReport:
    return ExperimentGateReport(
        status="BLOCKED",
        blockers=tuple(sorted(set(blockers))),
        checks=dict(checks),
    )


def check_experiment_gate(
    config: VisualExperimentConfig,
    *,
    split_set: ExperimentSplitSet | None,
    governance_report: Mapping[str, Any] | None,
    dataset_gate_evidence: Mapping[str, Any] | None,
    authorization: TrainingAuthorization | None,
    registry: Mapping[str, Any] | None = None,
    manifest_records: Sequence[Mapping[str, Any]] | None = None,
) -> ExperimentGateReport:
    """Validate all documentation prerequisites for one visual experiment."""

    blockers: list[str] = []
    checks: dict[str, Any] = {
        "schema_version": config.schema_version,
        "experiment_id": config.experiment_id,
        "model_id": config.model_id,
        "software_test": config.software_test,
        "manifest_path": config.manifest_path,
        "split_manifest_path": config.split_manifest_path,
    }

    try:
        training_config = config.training_config()
        checks["training_config_valid"] = True
        checks["explicit_training_approval"] = training_config.explicit_training_approval
        if not training_config.explicit_training_approval:
            blockers.append("explicit_training_approval is False in the experiment config")
    except ValueError as exc:
        checks["training_config_valid"] = False
        blockers.append(f"invalid training configuration: {exc}")
        training_config = None

    # Manifest and split references must be explicit and mutually consistent.
    records: Sequence[Mapping[str, Any]] | None = None
    if config.software_test:
        if manifest_records is None:
            blockers.append("software test requires explicitly supplied in-memory records")
        else:
            records = manifest_records
            checks["manifest_source"] = "in_memory_software_test"
    else:
        if not Path(config.manifest_path).expanduser().is_file():
            blockers.append(f"manifest file not found: {config.manifest_path}")
        else:
            try:
                records = load_manifest_records(config.manifest_path)
                checks["manifest_source"] = "explicit_local_file"
            except (ExperimentDataError, OSError) as exc:
                blockers.append(f"manifest could not be validated: {exc}")
        if not Path(config.split_manifest_path).expanduser().is_file():
            blockers.append(
                f"split reference file not found: {config.split_manifest_path}"
            )

    if split_set is None:
        blockers.append("no verified ExperimentSplitSet was supplied")
    else:
        checks["split_id"] = split_set.split_id
        checks["group_policy"] = split_set.group_policy
        if split_set.split_id != config.split_id:
            blockers.append("split_id does not match the experiment config")
        if split_set.group_policy != config.group_policy:
            blockers.append("group_policy does not match the experiment config")
        if split_set.seed != config.seed:
            blockers.append("split seed does not match the experiment config")
        if records is not None:
            try:
                summary = check_manifest_supports_splits(records, split_set)
                checks["manifest_check"] = summary
                sources = set(summary["dataset_sources"])
                if sources != {config.dataset_id}:
                    blockers.append(
                        "manifest dataset_source values do not match dataset_id"
                    )
            except ExperimentDataError as exc:
                blockers.append(f"manifest does not support the split: {exc}")

    # Registry and governance evidence must be supplied, never inferred.
    active_registry = registry if registry is not None else load_registry()
    entry = find_entry_for_source(active_registry, config.dataset_id)
    if entry is None:
        blockers.append("no registry entry matches the declared dataset_id")
    else:
        checks["registry_entry"] = str(entry.get("id"))
        if "synthetic" in str(entry.get("id", "")).lower() or "synthetic" in config.dataset_id.lower():
            blockers.append("synthetic fixtures are software tests and cannot be research data")
        if entry.get("research_use", {}).get("allowed") is not True:
            blockers.append("registry does not allow research use of this dataset")
        if entry.get("local_availability", {}).get("status") != "PRESENT":
            blockers.append("no registered local copy of the dataset exists")
        if entry.get("status") == "BLOCKED":
            blockers.append(
                "registry status is BLOCKED: "
                + str(entry.get("blocking_reason") or "unspecified")
            )
        licence = entry.get("licence", {})
        if str(licence.get("status", "")) in {"UNVERIFIED", ""}:
            blockers.append("dataset licence/terms are not verified")
        if licence.get("accepted") is not True:
            blockers.append(
                "dataset terms must be explicitly accepted and recorded by the data owner"
            )

    if not isinstance(governance_report, Mapping):
        blockers.append("no governance report was supplied")
    if split_set is None:
        blockers.append("governance eligibility cannot be checked without a split reference")
    elif isinstance(governance_report, Mapping):
        try:
            checks["governance_check"] = check_governance_eligibility(
                governance_report, split_set
            )
        except ExperimentDataError as exc:
            blockers.append(f"governance eligibility failed: {exc}")
    if isinstance(governance_report, Mapping) and governance_report.get(
        "research_readiness_status"
    ) not in {"PENDING_HOLDOUT", "COMPLETED"}:
        blockers.append("governance report does not confirm a protected held-out split")

    gate = check_dataset_gate(dataset_gate_evidence)
    checks["dataset_gate"] = gate.to_dict()
    blockers.extend(gate.blockers)

    if authorization is None:
        blockers.append("no scoped TrainingAuthorization was supplied")
    elif training_config is not None:
        blockers.extend(authorization.blockers_for(training_config))
        checks["authorization_id"] = authorization.approval_id
        checks["authorization_approved"] = authorization.approved

    if blockers:
        return _blocked(blockers, checks)

    checks["ready_for"] = (
        "software_test" if config.software_test else "real_data_experiment"
    )
    return ExperimentGateReport(
        status="READY_SOFTWARE_TEST" if config.software_test else "READY",
        blockers=(),
        checks=checks,
    )


__all__ = ["REQUIRED_INFORMATION", "ExperimentGateReport", "check_experiment_gate"]
