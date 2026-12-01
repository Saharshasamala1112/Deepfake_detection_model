"""FaceForensics++ onboarding audit and training-readiness orchestration.

All functions in this module are read-only with respect to source media. They
reuse the existing manifest schema, registry/governance rules, group-aware
splitting and the Phase 3B dataset gate. No licence is accepted, no dataset is
downloaded and no training authorization is generated.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Optional

from .adapters.faceforensics import DATASET_SOURCE, ENV_ROOT, discover_faceforensics_root
from .governance import validate_governance
from .manifest import (
    SENTINELS,
    compute_file_hash,
    is_sentinel,
    resolve_file_path,
    validate_records,
)
from .registry import get_entry, load_registry, registry_blockers
from .splitting import detect_split_overlaps, find_duplicate_hashes, source_video_id

DATASET_ID = "faceforensics++"

OFFICIAL_SOURCES = [
    {
        "title": "FaceForensics++ official repository README",
        "url": "https://github.com/ondyari/FaceForensics",
        "verification_level": "AUTHORITATIVE_REPOSITORY",
        "verified_on": "2026-11-29",
        "claims": [
            "1000 original video sequences manipulated with four automated methods: "
            "Deepfakes, Face2Face, FaceSwap and NeuralTextures.",
            "FaceShifter was added later; the official README points to its dataset page.",
            "Data are released under the FaceForensics Terms of Use; code is MIT licensed.",
            "Access requires a user-submitted Google form and an emailed download script link.",
        ],
    },
    {
        "title": "FaceForensics++ official dataset directory README",
        "url": "https://github.com/ondyari/FaceForensics/blob/master/dataset/README.md",
        "verification_level": "AUTHORITATIVE_REPOSITORY",
        "verified_on": "2026-11-29",
        "claims": [
            "Directory layout uses original_sequences and manipulated_sequences with "
            "raw/c0, c23 and c40 compression levels.",
            "Manipulated filenames encode target and source sequence tokens.",
            "Official file splits are described as 720 train, 140 validation and 140 test videos.",
            "Binary manipulation masks are provided for several methods.",
        ],
    },
    {
        "title": "FaceForensics benchmark page",
        "url": "https://kaldir.vc.in.tum.de/faceforensics_benchmark/",
        "verification_level": "AUTHORITATIVE_BENCHMARK_LANDING_PAGE",
        "verified_on": "2026-11-29",
        "claims": [
            "An automated compression benchmark with 1000 images is described by the "
            "official README. No benchmark image was downloaded or used in this phase.",
        ],
    },
]

REQUIRED_USER_INPUTS = (
    "personally obtain the dataset through the official access process and supply a local root",
    "personally accept and record the FaceForensics Terms of Use and permitted-use scope",
    " supply an explicit dataset identity and release/compression version",
    " supply authoritative annotations with real/fake labels, manipulation category, "
    "target sequence, opaque identity and source-video IDs, licence, consent and provenance",
    " supply provenance/consent evidence for the specific local copy",
    " update the existing registry entry from BLOCKED only after the evidence is verified",
    " supply a protected group-disjoint split reference that keeps original and "
    "manipulated derivatives of one source video together",
    " supply a scoped written TrainingAuthorization matching a versioned experiment config",
)


def discover_dataset(
    explicit_root: Optional[Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Run the restricted, configurable local-root discovery."""

    report = discover_faceforensics_root(explicit_root, environ=environ, registry=registry)
    report["environment_variable"] = ENV_ROOT
    report["dataset_source"] = DATASET_SOURCE
    return report


def check_split_leakage(
    splits: Mapping[str, Any], *, group_policy: str = "source_video"
) -> dict[str, Any]:
    """Check group and hash overlap after assignment; no check is weakened."""

    normalized = {
        name: list(records) for name, records in splits.items() if records
    }
    overlaps = detect_split_overlaps(normalized)
    hard_overlaps = [
        item
        for item in overlaps
        if item["field"] in {"identity_id", "speaker_id", "source_video_id", "split_group", "file_hash"}
    ]
    status = "COMPLETED" if normalized and not hard_overlaps else "BLOCKED"
    return {
        "status": status,
        "group_policy": group_policy,
        "split_counts": {name: len(records) for name, records in normalized.items()},
        "all_overlaps": overlaps,
        "hard_overlaps": hard_overlaps,
        "claim_boundary": (
            "A clean overlap check is necessary but not sufficient for research validity; "
            "it does not establish labels, consent or generalization."
        ),
    }


def build_inventory(
    records: Any,
    *,
    base_dir: Optional[Path] = None,
    splits: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Create a dataset inventory and integrity report from explicit metadata."""

    normalized = validate_records(records)
    label_counts: dict[str, int] = {}
    manipulation_counts: dict[str, int] = {}
    dataset_source_counts: dict[str, int] = {}
    identity_counts: dict[str, int] = {}
    source_video_counts: dict[str, int] = {}
    compression_counts: dict[str, int] = {}
    version_values: set[str] = set()
    related_groups: dict[str, list[dict[str, str]]] = {}

    missing_files: list[str] = []
    hash_mismatches: list[str] = []
    contradictions: list[str] = []
    provenance_gaps: list[str] = []
    annotation_gaps: list[str] = []

    for record in normalized:
        sample_id = str(record["sample_id"])
        label = str(record["label"])
        manipulation = str(record["manipulation_type"])
        source = str(record["dataset_source"])
        identity = str(record["identity_id"])
        source_video = source_video_id(record)
        metadata = record.get("metadata", {})
        version = metadata.get("dataset_version")
        compression = metadata.get("compression")
        provenance = metadata.get("annotation_provenance")

        label_counts[label] = label_counts.get(label, 0) + 1
        manipulation_counts[manipulation] = manipulation_counts.get(manipulation, 0) + 1
        dataset_source_counts[source] = dataset_source_counts.get(source, 0) + 1
        identity_counts[identity] = identity_counts.get(identity, 0) + 1
        source_video_counts[source_video] = source_video_counts.get(source_video, 0) + 1
        if isinstance(compression, str) and not is_sentinel(compression):
            compression_counts[compression] = compression_counts.get(compression, 0) + 1
        if isinstance(version, str) and not is_sentinel(version):
            version_values.add(version)
        if not isinstance(provenance, str) or is_sentinel(provenance):
            annotation_gaps.append(sample_id)
        if any(
            is_sentinel(record.get(field))
            for field in ("dataset_source", "original_source_id", "collection_source")
        ):
            provenance_gaps.append(sample_id)

        if label == "fake" and manipulation == "NOT_APPLICABLE":
            contradictions.append(f"{sample_id}: fake label with NOT_APPLICABLE manipulation")
        if label == "real" and manipulation not in {"NOT_APPLICABLE", "UNKNOWN", "UNAVAILABLE"}:
            contradictions.append(f"{sample_id}: real label with manipulation {manipulation!r}")
        if not is_sentinel(source_video):
            related_groups.setdefault(source_video, []).append(
                {
                    "sample_id": sample_id,
                    "label": label,
                    "manipulation_type": manipulation,
                    "identity_id": identity,
                }
            )
        if metadata.get("label_source") != "owner_annotation_cross_checked_with_official_layout":
            contradictions.append(f"{sample_id}: label is not traceable to an explicit annotation")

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

    duplicate_hashes = find_duplicate_hashes(normalized)
    issues = {
        "missing_files": missing_files,
        "hash_mismatches": hash_mismatches,
        "contradictions": contradictions,
        "provenance_gaps": provenance_gaps,
        "annotation_provenance_gaps": annotation_gaps,
        "duplicate_hashes": duplicate_hashes,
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
        "dataset_source_counts": dict(sorted(dataset_source_counts.items())),
        "identity_group_count": len(identity_counts),
        "source_video_group_count": len(source_video_counts),
        "compression_counts": dict(sorted(compression_counts.items())),
        "dataset_versions": sorted(version_values),
        "related_source_groups": dict(sorted(related_groups.items())),
        "original_manipulated_pair_groups": sum(
            1
            for samples in related_groups.values()
            if {item["label"] for item in samples} == {"real", "fake"}
        ),
        "issues": issues,
        "split_leakage": leakage,
        "claim_boundary": (
            "Inventory and integrity checks record metadata consistency only. They do "
            "not validate scientific labels, consent or model performance."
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
    """Build dataset-gate evidence from verified artifacts only, then call the gate.

    The gate is the existing Phase 3B implementation. This function never
    supplies an authorization object and never starts training.
    """

    active_registry = registry if registry is not None else load_registry()
    entry = get_entry(active_registry, DATASET_ID)
    normalized = validate_records(records)
    active_discovery = dict(discovery or discover_dataset())
    active_inventory = inventory or build_inventory(normalized, base_dir=base_dir, splits=splits)
    active_governance = governance or validate_governance(normalized, base_dir=base_dir)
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
        and record.get("metadata", {}).get("label_source")
        == "owner_annotation_cross_checked_with_official_layout"
        for record in normalized
    )
    manipulation_traceable = bool(normalized) and all(
        (
            record["label"] == "real"
            and record["manipulation_type"] == "NOT_APPLICABLE"
        )
        or (
            record["label"] == "fake"
            and record["manipulation_type"] != "NOT_APPLICABLE"
            and not is_sentinel(record["metadata"].get("annotation_provenance"))
        )
        for record in normalized
    )
    provenance_ok = bool(normalized) and all(
        not is_sentinel(record.get(field))
        for record in normalized
        for field in ("dataset_source", "original_source_id", "collection_source")
    ) and all(
        not is_sentinel(record.get("metadata", {}).get("annotation_provenance"))
        for record in normalized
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
    split_clean = leakage.get("status") == "COMPLETED"
    duplicate_hashes = active_inventory.get("issues", {}).get("duplicate_hashes", {})
    no_unhandled_duplicates = not duplicate_hashes or split_clean

    evidence: dict[str, Any] = {
        "authorized_local_dataset": root_present and registry_present,
        "dataset_identity": str(entry.get("display_name", "")) if root_present and registry_present else "",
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
    if active_discovery.get("status") == "NOT_PRESENT":
        blockers.extend(active_discovery.get("errors", []))
    if active_inventory.get("integrity_status") == "BLOCKED":
        blockers.append("inventory integrity check reported unresolved issues")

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


def build_onboarding_audit(
    records: Any,
    *,
    base_dir: Optional[Path] = None,
    discovery: Optional[Mapping[str, Any]] = None,
    adapter_result: Optional[Mapping[str, Any]] = None,
    splits: Optional[Mapping[str, Any]] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Combine discovery, inventory, governance and gate results into one audit."""

    active_registry = registry if registry is not None else load_registry()
    entry = get_entry(active_registry, DATASET_ID)
    normalized = validate_records(records)
    active_discovery = dict(discovery or discover_dataset(registry=active_registry))
    inventory = build_inventory(normalized, base_dir=base_dir, splits=splits)
    governance = validate_governance(normalized, base_dir=base_dir, registry=active_registry)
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
            "This audit records onboarding readiness only. No dataset was authorized, "
            "no model was trained and no performance result is claimed."
        ),
    }


__all__ = [
    "DATASET_ID",
    "ENV_ROOT",
    "OFFICIAL_SOURCES",
    "REQUIRED_USER_INPUTS",
    "build_inventory",
    "build_onboarding_audit",
    "build_training_readiness",
    "check_split_leakage",
    "discover_dataset",
]
