"""DFDC Preview onboarding audit and training-readiness orchestration.

All functions here are read-only with respect to source media. They reuse the
existing manifest schema 1.0, registry/governance rules, group-aware splitting
and the Phase 3B dataset/experiment gates. No licence is accepted, no dataset
is downloaded, no ``TrainingAuthorization`` object is created and no training
is started.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from .adapters.dfdc_preview import (
    DATASET_ID,
    ENV_ROOT,
    discover_dfdc_preview_root,
)
from .faceforensics_onboarding import check_split_leakage
from .governance import validate_governance
from .manifest import compute_file_hash, is_sentinel, resolve_file_path, validate_records
from .registry import get_entry, load_registry, registry_blockers
from .splitting import find_duplicate_hashes, source_video_id

OFFICIAL_SOURCES = [
    {
        "title": "Meta AI DFDC dataset page",
        "url": "https://ai.meta.com/datasets/dfdc/",
        "verification_level": "AUTHORITATIVE_PROJECT_PAGE",
        "verified_on": "2026-11-29",
        "claims": [
            "Preview is a separate 5K-video release with two facial modification algorithms.",
            "Full DFDC is a separate 124K-video release with eight algorithms used in a Kaggle competition.",
            "Dataset access prerequisites include an AWS account, IAM user and AWS account ID.",
            "Paid actors entered into an agreement to use and manipulate their likenesses.",
        ],
    },
    {
        "title": "The DFDC Preview Dataset paper",
        "url": "https://arxiv.org/abs/1910.08854",
        "verification_level": "AUTHORITATIVE_PAPER",
        "verified_on": "2026-11-29",
        "claims": [
            "The paper names two face-swap methods, method_A and method_B, without disclosing their algorithms.",
            "It reports 4,464 unique training clips and 780 unique test clips after clipping.",
            "dataset.json at the dataset root lists target/swapped identities, train/test assignment and augmentations.",
            "Swapped filenames carry swapped, target, target-video and clip identifiers.",
        ],
    },
]

REQUIRED_USER_INPUTS = (
    "personally review the official DFDC terms and record the exact permitted-use scope",
    "personally obtain the DFDC Preview release through the documented AWS/IAM process "
    "and supply its explicit local root",
    "supply an opaque dataset version for the specific local Preview copy",
    "supply authoritative dataset.json metadata plus a per-file annotation file with "
    "explicit labels, methods, target/swapped identities, source-video and clip IDs, "
    "licence, consent and provenance",
    "supply provenance and consent evidence for the specific local copy",
    "supply a protected group-disjoint split reference that keeps target/swapped "
    "identities and source videos together",
    "supply a versioned VisualExperimentConfig whose dataset, split, model and "
    "experiment identifiers match the reviewed evidence",
    "supply a scoped written TrainingAuthorization after explicit approval; this "
    "workflow never creates one",
    "update the existing dfdc-preview registry entry from BLOCKED only after independent review",
)

_LABEL_SOURCE = "owner_annotation_cross_checked_with_official_metadata"


def discover_dataset(
    explicit_root: Optional[Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Run the restricted, configurable DFDC Preview local-root discovery."""

    report = discover_dfdc_preview_root(
        explicit_root, environ=environ, registry=registry
    )
    report["environment_variable"] = ENV_ROOT
    report["dataset_source"] = "dfdc_preview"
    return report


def _nonempty_counts(values: list[str]) -> dict[str, int]:
    counts: dict[str, int] = {}
    for value in values:
        if isinstance(value, str) and value and not is_sentinel(value):
            counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def build_inventory(
    records: Any,
    *,
    base_dir: Optional[Path] = None,
    splits: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build an integrity and relationship inventory from explicit metadata."""

    normalized = validate_records(records)
    label_counts: dict[str, int] = {}
    manipulation_counts: dict[str, int] = {}
    augmentation_counts: dict[str, int] = {}
    official_split_counts: dict[str, int] = {}
    related_source_groups: dict[str, list[dict[str, str]]] = {}
    identities: list[str] = []
    swapped_identities: list[str] = []
    source_videos: list[str] = []
    dataset_versions: set[str] = set()
    identity_to_splits: dict[str, set[str]] = {}

    missing_files: list[str] = []
    hash_mismatches: list[str] = []
    contradictions: list[str] = []
    provenance_gaps: list[str] = []
    annotation_gaps: list[str] = []
    relationship_gaps: list[str] = []
    unknown_groups: list[str] = []

    for record in normalized:
        sample_id = str(record["sample_id"])
        label = str(record["label"])
        manipulation = str(record["manipulation_type"])
        metadata = record.get("metadata", {})
        identity = str(record["identity_id"])
        source_video = source_video_id(record)
        official_split = str(metadata.get("split_assignment", "UNKNOWN"))
        swapped = str(metadata.get("swapped_identity_id", "UNKNOWN"))
        target_video = str(metadata.get("target_video_id", "UNKNOWN"))
        clip_id = str(metadata.get("clip_id", "UNKNOWN"))

        label_counts[label] = label_counts.get(label, 0) + 1
        manipulation_counts[manipulation] = manipulation_counts.get(manipulation, 0) + 1
        official_split_counts[official_split] = official_split_counts.get(official_split, 0) + 1
        identities.append(identity)
        swapped_identities.append(swapped)
        source_videos.append(source_video)

        augmentation = metadata.get("augmentation")
        if isinstance(augmentation, str):
            augmentation_counts[augmentation] = augmentation_counts.get(augmentation, 0) + 1
        version = metadata.get("dataset_version")
        if isinstance(version, str) and not is_sentinel(version):
            dataset_versions.add(version)

        if any(
            is_sentinel(record.get(field))
            for field in ("dataset_source", "original_source_id", "collection_source")
        ):
            provenance_gaps.append(sample_id)
        if any(
            not isinstance(metadata.get(field), str) or is_sentinel(metadata.get(field))
            for field in ("annotation_provenance", "dataset_version", "official_filename")
        ):
            annotation_gaps.append(sample_id)
        if any(is_sentinel(value) for value in (target_video, clip_id)):
            relationship_gaps.append(sample_id)
        if any(
            is_sentinel(record.get(field))
            for field in ("identity_id", "original_source_id", "split_group")
        ) or is_sentinel(source_video):
            unknown_groups.append(sample_id)

        if label == "fake" and manipulation == "NOT_APPLICABLE":
            contradictions.append(f"{sample_id}: fake label with NOT_APPLICABLE method")
        if label == "real" and manipulation not in {"NOT_APPLICABLE", "UNKNOWN", "UNAVAILABLE"}:
            contradictions.append(f"{sample_id}: real label with manipulation {manipulation!r}")
        if metadata.get("label_source") != _LABEL_SOURCE:
            contradictions.append(f"{sample_id}: label is not traceable to official metadata")
        if label == "fake" and is_sentinel(swapped):
            contradictions.append(f"{sample_id}: fake sample has no swapped identity")
        if label == "real" and not is_sentinel(swapped):
            contradictions.append(f"{sample_id}: real sample has a swapped identity")

        if not is_sentinel(source_video):
            related_source_groups.setdefault(source_video, []).append(
                {
                    "sample_id": sample_id,
                    "label": label,
                    "manipulation_type": manipulation,
                    "identity_id": identity,
                    "swapped_identity_id": swapped,
                }
            )

        for value in (identity, swapped):
            if not is_sentinel(value):
                identity_to_splits.setdefault(str(value), set()).add(official_split)

        if base_dir is not None:
            path = resolve_file_path(record, Path(base_dir))
            if not path.is_file():
                missing_files.append(sample_id)
            elif not is_sentinel(record["file_hash"]):
                try:
                    if compute_file_hash(path) != record["file_hash"]:
                        hash_mismatches.append(sample_id)
                except OSError:
                    hash_mismatches.append(sample_id)

    official_split_overlaps = [
        {"identity_id": identity, "splits": sorted(splits_seen)}
        for identity, splits_seen in sorted(identity_to_splits.items())
        if len(splits_seen) > 1
    ]

    issues = {
        "missing_files": missing_files,
        "hash_mismatches": hash_mismatches,
        "contradictions": contradictions,
        "provenance_gaps": provenance_gaps,
        "annotation_gaps": annotation_gaps,
        "relationship_gaps": relationship_gaps,
        "unknown_groups": unknown_groups,
        "official_split_overlaps": official_split_overlaps,
        "duplicate_hashes": find_duplicate_hashes(normalized),
    }
    integrity_status = "COMPLETED" if not any(issues.values()) else "BLOCKED"

    leakage = (
        check_split_leakage(splits)
        if splits is not None
        else {"status": "NOT_CHECKED", "reason": "no split reference supplied"}
    )
    return {
        "status": "COMPLETED",
        "integrity_status": integrity_status,
        "sample_count": len(normalized),
        "file_checks_performed": base_dir is not None,
        "label_counts": dict(sorted(label_counts.items())),
        "manipulation_counts": dict(sorted(manipulation_counts.items())),
        "augmentation_counts": dict(sorted(augmentation_counts.items())),
        "official_split_counts": dict(sorted(official_split_counts.items())),
        "dataset_versions": sorted(dataset_versions),
        "identity_counts": _nonempty_counts(identities),
        "swapped_identity_counts": _nonempty_counts(swapped_identities),
        "source_video_counts": _nonempty_counts(source_videos),
        "related_source_groups": dict(sorted(related_source_groups.items())),
        "original_manipulated_pair_groups": sum(
            1
            for samples in related_source_groups.values()
            if {item["label"] for item in samples} == {"real", "fake"}
        ),
        "issues": issues,
        "split_leakage": leakage,
        "claim_boundary": (
            "Inventory checks record metadata consistency only. They do not validate "
            "scientific labels, consent, permission or model performance."
        ),
    }


def _authorization_evidence(adapter_result: Optional[Mapping[str, Any]]) -> dict[str, Any]:
    if not adapter_result:
        return {"status": "NOT_SUPPLIED"}
    details = adapter_result.get("details", {})
    evidence = details.get("authorization_evidence")
    return dict(evidence) if isinstance(evidence, Mapping) else {"status": "NOT_SUPPLIED"}


def build_training_readiness(
    records: Any,
    *,
    base_dir: Optional[Path] = None,
    discovery: Optional[Mapping[str, Any]] = None,
    adapter_result: Optional[Mapping[str, Any]] = None,
    inventory: Optional[Mapping[str, Any]] = None,
    governance: Optional[Mapping[str, Any]] = None,
    splits: Optional[Mapping[str, Any]] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build all twelve dataset-gate checks from evidence only, then call the gate."""

    active_registry = registry if registry is not None else load_registry()
    entry = get_entry(active_registry, DATASET_ID)
    normalized = validate_records(records)
    active_discovery = dict(discovery or discover_dataset(registry=active_registry))
    active_inventory = inventory or build_inventory(
        normalized, base_dir=base_dir, splits=splits
    )
    active_governance = governance or validate_governance(
        normalized, base_dir=base_dir, registry=active_registry
    )
    authorization = _authorization_evidence(adapter_result)

    root_present = active_discovery.get("status") == "PRESENT"
    registry_present = entry.get("local_availability", {}).get("status") == "PRESENT"
    versions = sorted(
        {
            str(record.get("metadata", {}).get("dataset_version"))
            for record in normalized
            if isinstance(record.get("metadata", {}).get("dataset_version"), str)
            and not is_sentinel(record["metadata"]["dataset_version"])
        }
    )
    version = versions[0] if len(versions) == 1 else ""

    all_labels_explicit = bool(normalized) and all(
        record["label"] in {"real", "fake"}
        and record.get("metadata", {}).get("label_source") == _LABEL_SOURCE
        for record in normalized
    )
    manipulation_traceable = bool(normalized) and all(
        (record["label"] == "real" and record["manipulation_type"] == "NOT_APPLICABLE")
        or (
            record["label"] == "fake"
            and record["manipulation_type"] in {"METHOD_A", "METHOD_B"}
            and not is_sentinel(record["metadata"].get("annotation_provenance"))
        )
        for record in normalized
    )
    provenance_ok = bool(normalized) and all(
        not is_sentinel(record.get(field))
        for record in normalized
        for field in ("dataset_source", "original_source_id", "collection_source")
    ) and all(
        not is_sentinel(record.get("metadata", {}).get(field))
        for record in normalized
        for field in (
            "annotation_provenance",
            "dataset_version",
            "target_video_id",
            "clip_id",
        )
    )
    consent_ok = bool(normalized) and all(
        record["consent_status"] in {"CONSENTED", "NOT_APPLICABLE"}
        for record in normalized
    )
    licence = entry.get("licence", {})
    licence_verified = (
        str(licence.get("status", "")) not in {"UNVERIFIED", ""}
        and licence.get("accepted") is True
        and authorization.get("status") not in {"INVALID", "INCOMPLETE", "NOT_SUPPLIED"}
        and authorization.get("software_test_only") is not True
    )
    permitted_use = (
        entry.get("research_use", {}).get("allowed") is True
        and licence_verified
        and not is_sentinel(authorization.get("permitted_use"))
    )
    leakage = active_inventory.get("split_leakage", {})
    official_overlaps = active_inventory.get("issues", {}).get("official_split_overlaps", [])
    split_clean = leakage.get("status") == "COMPLETED" and not official_overlaps
    duplicate_hashes = active_inventory.get("issues", {}).get("duplicate_hashes", {})
    no_unhandled_duplicates = not duplicate_hashes or split_clean

    evidence: dict[str, Any] = {
        "authorized_local_dataset": root_present and registry_present,
        "dataset_identity": (
            str(entry.get("display_name", "")) if root_present and registry_present else ""
        ),
        "dataset_version": version,
        "licence_verified": licence_verified,
        "permitted_use": permitted_use,
        "consent_documented": consent_ok,
        "provenance_documented": provenance_ok,
        "explicit_labels": all_labels_explicit,
        "manipulation_labels_traceable": manipulation_traceable,
        "identity_source_disjoint_splits": split_clean,
        "duplicate_leakage_checks_pass": no_unhandled_duplicates,
        "held_out_test_protected": bool(
            split_clean and leakage.get("split_counts", {}).get("test")
        ),
        "research_eligible_samples": int(
            active_governance.get("counts", {}).get("research_eligible", 0)
        ),
    }

    # Lazy import keeps the rest of data_engineering independent of PyTorch.
    from core.training.gate import check_dataset_gate

    gate = check_dataset_gate(evidence).to_dict()
    blockers = list(gate["blockers"])
    blockers.extend(registry_blockers(entry))
    blockers.extend(active_governance.get("global_blockers", []))
    if active_discovery.get("status") != "PRESENT":
        blockers.extend(active_discovery.get("errors", []))
    unresolved = [
        name for name, value in active_inventory.get("issues", {}).items() if value
    ]
    if unresolved:
        blockers.append(
            "DFDC Preview inventory has unresolved issues: " + ", ".join(sorted(unresolved))
        )
    if official_overlaps:
        blockers.append(
            f"{len(official_overlaps)} identity appears across official train/test assignments"
        )
    if authorization.get("status") == "SOFTWARE_TEST_ONLY":
        blockers.append("authorization evidence is SOFTWARE_TEST_ONLY and cannot permit research")
    if adapter_result and adapter_result.get("errors"):
        blockers.extend(str(item) for item in adapter_result["errors"])

    return {
        "analysis_status": "COMPLETED",
        "dataset_gate_evidence": evidence,
        "dataset_gate": gate,
        "training_status": "BLOCKED" if blockers else "PENDING_AUTHORIZATION",
        "blockers": sorted(set(blockers)),
        "authorization_evidence": authorization,
        "registry_entry_status": entry.get("status"),
        "governance_status": active_governance.get("research_readiness_status"),
        "claim_boundary": (
            "Evidence checks are documentation checks only. No TrainingAuthorization "
            "was created, no optimizer step was run and no checkpoint was written."
        ),
    }


def build_experiment_readiness(
    config: Any,
    *,
    governance_report: Mapping[str, Any],
    dataset_gate_evidence: Mapping[str, Any],
    split_reference_path: Optional[Path] = None,
    registry: Optional[Mapping[str, Any]] = None,
    manifest_records: Optional[Any] = None,
) -> dict[str, Any]:
    """Run the existing experiment gate; ``config=None`` stays explicitly blocked."""

    if config is None:
        return {
            "status": "BLOCKED",
            "blockers": ["no versioned VisualExperimentConfig was supplied"],
            "checks": {"config_supplied": False},
            "required_information": [],
            "claim_boundary": (
                "No training or held-out evaluation was run; no approval was inferred."
            ),
        }

    from core.experiments.config import VisualExperimentConfig
    from core.experiments.gate import check_experiment_gate
    from core.experiments.splits import load_split_set

    active_config = (
        config
        if isinstance(config, VisualExperimentConfig)
        else VisualExperimentConfig.from_mapping(config)
    )
    split_set = load_split_set(split_reference_path) if split_reference_path else None
    report = check_experiment_gate(
        active_config,
        split_set=split_set,
        governance_report=governance_report,
        dataset_gate_evidence=dataset_gate_evidence,
        authorization=None,
        registry=registry if registry is not None else load_registry(),
        manifest_records=manifest_records,
    )
    payload = report.to_dict()
    payload["checks"]["config_supplied"] = True
    payload["config"] = active_config.to_dict()
    return payload


def build_onboarding_audit(
    records: Any,
    *,
    base_dir: Optional[Path] = None,
    discovery: Optional[Mapping[str, Any]] = None,
    adapter_result: Optional[Mapping[str, Any]] = None,
    splits: Optional[Mapping[str, Any]] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Combine discovery, inventory, governance and gates into one readiness audit."""

    active_registry = registry if registry is not None else load_registry()
    entry = get_entry(active_registry, DATASET_ID)
    normalized = validate_records(records)
    active_discovery = dict(discovery or discover_dataset(registry=active_registry))
    inventory = build_inventory(normalized, base_dir=base_dir, splits=splits)
    governance = validate_governance(
        normalized, base_dir=base_dir, registry=active_registry
    )
    readiness = build_training_readiness(
        normalized,
        base_dir=base_dir,
        discovery=active_discovery,
        adapter_result=adapter_result,
        inventory=inventory,
        governance=governance,
        splits=splits,
        registry=active_registry,
    )
    blockers = sorted(
        set(
            list(readiness["blockers"])
            + list(governance.get("global_blockers", []))
            + list(registry_blockers(entry))
        )
    )
    return {
        "analysis_status": "COMPLETED",
        "research_status": "BLOCKED" if blockers else "PENDING_HOLDOUT",
        "dataset": {
            "id": DATASET_ID,
            "display_name": entry.get("display_name"),
            "registry_status": entry.get("status"),
            "official_sources": OFFICIAL_SOURCES,
        },
        "discovery": active_discovery,
        "adapter": dict(adapter_result or {}),
        "inventory": inventory,
        "governance": governance,
        "training_readiness": readiness,
        "blockers": blockers,
        "required_user_inputs": list(REQUIRED_USER_INPUTS),
        "claim_boundary": (
            "This audit records DFDC Preview onboarding readiness only. No dataset "
            "was authorized, no TrainingAuthorization was created, no model was "
            "trained and no performance result is claimed."
        ),
    }


__all__ = [
    "DATASET_ID",
    "ENV_ROOT",
    "OFFICIAL_SOURCES",
    "REQUIRED_USER_INPUTS",
    "build_experiment_readiness",
    "build_inventory",
    "build_onboarding_audit",
    "build_training_readiness",
    "discover_dataset",
]
