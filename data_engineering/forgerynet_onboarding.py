"""ForgeryNet onboarding audit and readiness orchestration.

All functions are read-only with respect to source media. They reuse manifest
schema 1.0, registry/governance rules, group-aware splitting and the Phase 3B
dataset and Phase 3D experiment gates. No licence is accepted, no dataset is
downloaded, no authorization is created and no training is started.

Official facts, caller-supplied evidence and unverified assumptions are kept
separate. A ``PRESENT_RESEARCH_ELIGIBLE`` discovery state means only that a
local copy's layout and caller-supplied checksums verify and the registry does
not block research use. It is not a licence acceptance, consent finding or
training approval.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from .adapters.forgerynet import (
    DATASET_ID,
    DATASET_SOURCE,
    ENV_ROOT,
    STATE_ACCESS_DENIED,
    STATE_ACCESS_PENDING,
    STATE_GOVERNANCE_BLOCKED,
    STATE_INTEGRITY_BLOCKED,
    STATE_NOT_CONFIGURED,
    STATE_NOT_PRESENT,
    STATE_RESEARCH_ELIGIBLE,
    discover_forgerynet_root,
    load_authorization_evidence,
)
from .faceforensics_onboarding import check_split_leakage
from .governance import validate_governance
from .manifest import compute_file_hash, is_sentinel, resolve_file_path, validate_records
from .registry import get_entry, load_registry, registry_blockers
from .splitting import find_duplicate_hashes

OFFICIAL_SOURCES = [
    {
        "title": "ForgeryNet official project page",
        "url": "https://yinanhe.github.io/projects/forgerynet",
        "verification_level": "AUTHORITATIVE_PROJECT_PAGE",
        "verified_on": "2026-12-01",
        "claims": [
            "The dataset reports 2.9 million images and 221,247 videos across four tasks.",
            "It reports 7 image-level and 8 video-level forgery approaches.",
            "Training, validation and public test archives are linked from the download section.",
            "The page lists MD5 values for Training.tar, Validation.tar, "
            "public_test_images.tar and public_test_videos.tar.",
        ],
    },
    {
        "title": "ForgeryNet official GitHub repository",
        "url": "https://github.com/yinanhe/ForgeryNet",
        "verification_level": "AUTHORITATIVE_REPOSITORY",
        "verified_on": "2026-12-01",
        "claims": [
            "The README states that training and validation sets were released in 05/2021.",
            "Use of the software is restricted to non-commercial research and educational purposes.",
            "The README abstract describes image, video, spatial and temporal forgery tasks.",
            "Readme.txt documents Train/images, Train/videos and Train/spatial_localize plus "
            "list files whose lines carry a filename and three classification labels.",
        ],
    },
    {
        "title": "ForgeryNet paper (arXiv:2103.05630)",
        "url": "https://arxiv.org/abs/2103.05630",
        "verification_level": "AUTHORITATIVE_PAPER",
        "verified_on": "2026-12-01",
        "claims": [
            "Original data come from CREMA-D, RAVDESS, VoxCeleb2 and AVSpeech.",
            "The paper states that all original data carry a Creative Commons Attribution "
            "licence that allows sharing and adaptation.",
            "Identities from original videos are split roughly 7:3 into training and evaluation, "
            "but AVSpeech lacks identity annotations and validation/test may share identities.",
            "Image real data are sampled from frames of the original videos.",
        ],
    },
    {
        "title": "OpenDataLab ForgeryNet catalogue entry",
        "url": "https://opendatalab.com/OpenDataLab/ForgeryNet",
        "verification_level": "CATALOGUE_ENTRY",
        "verified_on": "2026-12-01",
        "claims": [
            "A catalogue entry for ForgeryNet exists on OpenDataLab.",
            "The catalogue page content could not be read in this environment, so no mirror "
            "contents, licence or access condition is asserted from it.",
        ],
    },
]

SOURCE_CONFLICTS = (
    "The project page and Readme.txt list different MD5 values and archive names; neither "
    "set is treated as authoritative here without independent caller verification.",
    "The README abstract says 7 image-level approaches while its n-way description names "
    "real plus 15 forgery approaches; the exact label vocabulary is not inferred.",
    "The paper's CC-BY statement applies to original source datasets; it is not treated as "
    "per-file consent or as a ForgeryNet-wide licence grant.",
    "No licence file is present in the repository root; only the non-commercial research and "
    "education restriction is documented in the README.",
)

DOCUMENTED_LIMITATIONS = (
    "No per-file identity, consent or provenance annotation is documented in the public README.",
    "AVSpeech identity annotations are absent, so identity-disjointness cannot be assumed for "
    "that source.",
    "Validation and test identities may overlap according to the paper appendix.",
    "No access request form, account requirement or click-through terms are documented; this "
    "workflow performs none of those actions.",
    "The official list files are not redistributed in this checkout.",
)

REQUIRED_USER_INPUTS = (
    "personally review the official ForgeryNet sources and record the exact permitted-use scope",
    "personally obtain an authorized local copy through the documented public download route",
    "supply an explicit local root, preferably through INDICDEEPGUARD_FORGERYNET_ROOT",
    "supply a caller-verified sha256 or md5 integrity manifest for the specific local copy",
    "supply authoritative official list files plus a per-file owner annotation file naming the "
    "exact list file and line for every sample",
    "supply explicit labels, manipulation methods, opaque identities, source-video and "
    "original-source identifiers, split assignment and split group",
    "supply licence, consent, collection-source, dataset-version and annotation-provenance "
    "evidence for the specific local copy",
    "supply a protected group-disjoint split reference and leakage report",
    "supply a versioned VisualExperimentConfig whose identifiers match the reviewed evidence",
    "supply scoped written authorization after explicit approval; this workflow never creates one",
    "update the existing forgerynet registry entry from BLOCKED only after independent review",
)

_LABEL_SOURCE = "owner_annotation_traceable_to_official_list_line"


def discover_dataset(
    explicit_root: Optional[Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    registry: Optional[Mapping[str, Any]] = None,
    integrity_path: Optional[Path] = None,
    access_evidence_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Run the restricted ForgeryNet discovery state machine."""

    report = discover_forgerynet_root(
        explicit_root,
        environ=environ,
        registry=registry,
        integrity_path=integrity_path,
        access_evidence_path=access_evidence_path,
    )
    report["environment_variable"] = ENV_ROOT
    report["dataset_source"] = DATASET_SOURCE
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
    modality_counts: dict[str, int] = {}
    manipulation_counts: dict[str, int] = {}
    official_split_counts: dict[str, int] = {}
    identities: list[str] = []
    source_videos: list[str] = []
    dataset_versions: set[str] = set()
    group_to_splits: dict[str, set[str]] = {}

    missing_files: list[str] = []
    hash_mismatches: list[str] = []
    contradictions: list[str] = []
    provenance_gaps: list[str] = []
    annotation_gaps: list[str] = []
    group_gaps: list[str] = []

    for record in normalized:
        sample_id = str(record["sample_id"])
        label = str(record["label"])
        modality = str(record["modality"])
        manipulation = str(record["manipulation_type"])
        metadata = record.get("metadata", {})
        identity = str(record["identity_id"])
        source_video = str(metadata.get("source_video_id", "UNKNOWN"))
        official_split = str(metadata.get("split_assignment", "UNKNOWN"))

        label_counts[label] = label_counts.get(label, 0) + 1
        modality_counts[modality] = modality_counts.get(modality, 0) + 1
        manipulation_counts[manipulation] = manipulation_counts.get(manipulation, 0) + 1
        official_split_counts[official_split] = official_split_counts.get(official_split, 0) + 1
        identities.append(identity)
        source_videos.append(source_video)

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
            for field in ("annotation_provenance", "dataset_version", "official_annotation_file")
        ) or not isinstance(metadata.get("official_annotation_line"), int):
            annotation_gaps.append(sample_id)
        group_gap = is_sentinel(identity) or is_sentinel(record.get("split_group"))
        if modality == "video" and is_sentinel(source_video):
            group_gap = True
        if group_gap:
            group_gaps.append(sample_id)

        if label == "fake" and manipulation == "NOT_APPLICABLE":
            contradictions.append(f"{sample_id}: fake label with NOT_APPLICABLE method")
        if label == "real" and manipulation not in {"NOT_APPLICABLE", "UNKNOWN", "UNAVAILABLE"}:
            contradictions.append(f"{sample_id}: real label with manipulation {manipulation!r}")
        if label == "fake" and is_sentinel(manipulation):
            contradictions.append(f"{sample_id}: fake sample has no traceable method")
        if metadata.get("label_source") != _LABEL_SOURCE:
            contradictions.append(f"{sample_id}: label is not traceable to an official list line")

        if not is_sentinel(identity):
            group_to_splits.setdefault(f"identity:{identity}", set()).add(official_split)
        if not is_sentinel(source_video):
            group_to_splits.setdefault(f"source_video:{source_video}", set()).add(official_split)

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
        {"group": group, "splits": sorted(splits_seen)}
        for group, splits_seen in sorted(group_to_splits.items())
        if len(splits_seen) > 1
    ]

    issues = {
        "missing_files": missing_files,
        "hash_mismatches": hash_mismatches,
        "contradictions": contradictions,
        "provenance_gaps": provenance_gaps,
        "annotation_gaps": annotation_gaps,
        "group_gaps": group_gaps,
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
        "modality_counts": dict(sorted(modality_counts.items())),
        "manipulation_counts": dict(sorted(manipulation_counts.items())),
        "official_split_counts": dict(sorted(official_split_counts.items())),
        "dataset_versions": sorted(dataset_versions),
        "identity_counts": _nonempty_counts(identities),
        "source_video_counts": _nonempty_counts(source_videos),
        "issues": issues,
        "split_leakage": leakage,
        "claim_boundary": (
            "Inventory checks record metadata consistency only. They do not validate "
            "scientific labels, identity annotations, consent, permission or model performance."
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

    root_present = active_discovery.get("status") in {
        STATE_GOVERNANCE_BLOCKED,
        STATE_RESEARCH_ELIGIBLE,
    }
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
            and record["manipulation_type"] not in {"NOT_APPLICABLE", "UNKNOWN", "UNAVAILABLE"}
            and isinstance(record.get("metadata", {}).get("official_annotation_file"), str)
            and isinstance(record.get("metadata", {}).get("official_annotation_line"), int)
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
        for field in ("annotation_provenance", "dataset_version", "official_annotation_file")
    )
    consent_ok = bool(normalized) and all(
        record["consent_status"] in {"CONSENTED", "NOT_APPLICABLE"}
        for record in normalized
    )
    licence = entry.get("licence", {})
    licence_verified = (
        str(licence.get("status", "")) not in {"UNVERIFIED", ""}
        and licence.get("accepted") is True
        and authorization.get("status")
        not in {"INVALID", "INCOMPLETE", "NOT_SUPPLIED", "SOFTWARE_TEST_ONLY"}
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
    if active_discovery.get("status") not in {
        STATE_GOVERNANCE_BLOCKED,
        STATE_RESEARCH_ELIGIBLE,
    }:
        blockers.extend(active_discovery.get("errors", []))
    unresolved = [
        name for name, value in active_inventory.get("issues", {}).items() if value
    ]
    if unresolved:
        blockers.append(
            "ForgeryNet inventory has unresolved issues: " + ", ".join(sorted(unresolved))
        )
    if official_overlaps:
        blockers.append(
            f"{len(official_overlaps)} identity/source group appears across official split "
            "assignments"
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
            "source_conflicts": list(SOURCE_CONFLICTS),
            "documented_limitations": list(DOCUMENTED_LIMITATIONS),
        },
        "discovery": active_discovery,
        "adapter": dict(adapter_result or {}),
        "inventory": inventory,
        "governance": governance,
        "training_readiness": readiness,
        "blockers": blockers,
        "required_user_inputs": list(REQUIRED_USER_INPUTS),
        "claim_boundary": (
            "This audit records ForgeryNet readiness only. No dataset was authorized, "
            "no TrainingAuthorization was created, no model was trained and no "
            "performance result is claimed."
        ),
    }


__all__ = [
    "DATASET_ID",
    "DATASET_SOURCE",
    "DOCUMENTED_LIMITATIONS",
    "ENV_ROOT",
    "OFFICIAL_SOURCES",
    "REQUIRED_USER_INPUTS",
    "SOURCE_CONFLICTS",
    "build_experiment_readiness",
    "build_inventory",
    "build_onboarding_audit",
    "build_training_readiness",
    "discover_dataset",
    "load_authorization_evidence",
]
