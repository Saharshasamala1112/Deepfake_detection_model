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
from .manifest import (
    UNAVAILABLE,
    UNKNOWN,
    compute_file_hash,
    is_sentinel,
    resolve_file_path,
    validate_records,
)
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

# Phase 3G.4 section 7: the twelve-dimension governance evidence profile.
GOVERNANCE_EVIDENCE_DIMENSIONS = (
    "dataset_specific_licence",
    "software_repository_licence",
    "user_access_approval",
    "permitted_research_use",
    "educational_use_restrictions",
    "commercial_use_restrictions",
    "redistribution",
    "derived_models_and_derivatives",
    "subject_consent_and_provenance_disclosures",
    "attribution_requirements",
    "dataset_version",
    "annotation_provenance",
)

EVIDENCE_STATUSES = (
    "VERIFIED",
    "UNVERIFIED",
    "MISSING",
    "CONFLICT",
    "NOT_APPLICABLE",
)

_PROFILE_RULES = (
    "The software repository licence never governs the dataset; the README's "
    "non-commercial restriction is recorded as a software fact only.",
    "Public download availability is never treated as permission for research use.",
    "An unavailable or ambiguous dataset licence blocks research eligibility.",
    "The registry entry is never changed to approved without owner-recorded evidence.",
)

# Phase 3G.4 section 9: localization readiness is reported per annotation kind.
LOCALIZATION_CATEGORIES = (
    "spatial_manipulation_masks",
    "image_localization_annotations",
    "temporal_manipulated_segment_annotations",
    "video_frame_references",
    "timestamp_conventions",
    "original_to_manipulated_correspondence",
)

_LOCALIZATION_KEYWORDS = {
    "spatial_manipulation_masks": ("spatial", "mask"),
    "image_localization_annotations": ("localization", "localisation", "bbox", "segmentation"),
    "temporal_manipulated_segment_annotations": ("temporal", "segment", "interval"),
    "video_frame_references": ("frame",),
    "timestamp_conventions": ("timestamp", "timecode", "time_code"),
    "original_to_manipulated_correspondence": ("correspondence", "paired", "original_file"),
}

# Directory name documented by Readme.txt in the official repository.
_DOCUMENTED_SPATIAL_DIRECTORY = "spatial_localize"


def _evidence_item(
    name: str, status: str, evidence: str, notes: Optional[list[str]] = None
) -> dict[str, Any]:
    if status not in EVIDENCE_STATUSES:
        raise ValueError(f"unsupported evidence status {status!r}")
    if name not in GOVERNANCE_EVIDENCE_DIMENSIONS:
        raise ValueError(f"unsupported governance dimension {name!r}")
    return {
        "dimension": name,
        "status": status,
        "evidence": evidence,
        "notes": list(notes or []),
    }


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


def build_governance_evidence_profile(
    records: Any = None,
    *,
    registry: Optional[Mapping[str, Any]] = None,
    access_evidence: Optional[Mapping[str, Any]] = None,
    authorization_evidence: Optional[Mapping[str, Any]] = None,
    inventory: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Build the Phase 3G.4 twelve-dimension governance evidence profile.

    Every dimension is evaluated separately with one of the five evidence
    statuses. ``VERIFIED`` means evidence exists and was cross-checked by this
    workflow against a supplied source; it never means dataset-owner approval,
    licence acceptance, consent or research permission. No evidence is inferred:
    absence or ambiguity is reported as ``MISSING`` or ``CONFLICT``.
    """

    active_registry = registry if registry is not None else load_registry()
    entry = get_entry(active_registry, DATASET_ID)
    normalized = validate_records(records) if records is not None else []
    access = dict(access_evidence or {})
    authorization = dict(authorization_evidence or {})

    licence = entry.get("licence", {})
    licence_status = str(licence.get("status", ""))
    licence_accepted = licence.get("accepted") is True
    registry_access = str(entry.get("access", {}).get("status", ""))

    if licence_status in {"CONFLICT", "AMBIGUOUS"}:
        dimensions_license = _evidence_item(
            "dataset_specific_licence",
            "CONFLICT",
            f"registry licence status is {licence_status!r}",
            ["Conflicting or ambiguous dataset licence statements block research "
             "eligibility."],
        )
    elif licence_status == "VERIFIED" and licence_accepted:
        dimensions_license = _evidence_item(
            "dataset_specific_licence",
            "VERIFIED",
            "registry records a verified dataset licence with owner-recorded acceptance",
        )
    elif licence_status in {"", "UNVERIFIED"}:
        dimensions_license = _evidence_item(
            "dataset_specific_licence",
            "MISSING",
            "no dataset-specific licence evidence is recorded",
            ["The repository README restriction is a software statement and does not "
             "supply a dataset licence."],
        )
    else:
        licence_notes = [
            f"registry licence status is {licence_status!r}; a source link alone is "
            "not licence text"
        ]
        if not licence_accepted:
            licence_notes.append("owner-recorded licence acceptance is missing")
        dimensions_license = _evidence_item(
            "dataset_specific_licence",
            "UNVERIFIED",
            "only a licence source link is recorded; no licence text was supplied "
            "for the local copy",
            licence_notes,
        )

    software_licence = _evidence_item(
        "software_repository_licence",
        "VERIFIED",
        "the official repository README restricts the software to non-commercial "
        "research and educational purposes (verified 2026-12-01)",
        ["Recorded as a software fact only; it never governs the dataset."],
    )

    access_status = str(access.get("status", "NOT_RECORDED"))
    if access_status == "GRANTED":
        access_approval = _evidence_item(
            "user_access_approval",
            "UNVERIFIED",
            "caller-supplied access evidence reports GRANTED",
            ["Caller-supplied only; this workflow does not verify access against the "
             "dataset owner and creates no approval.",
             f"registry access status is {registry_access!r}"],
        )
    elif access_status == "PENDING":
        access_approval = _evidence_item(
            "user_access_approval",
            "UNVERIFIED",
            "caller-supplied access evidence reports PENDING",
            ["Approval is pending; no approval may be inferred from it.",
             f"registry access status is {registry_access!r}"],
        )
    elif access_status == "DENIED":
        access_approval = _evidence_item(
            "user_access_approval",
            "MISSING",
            "caller-supplied access evidence reports DENIED",
            ["A recorded denial is not an approval."],
        )
    else:
        access_approval = _evidence_item(
            "user_access_approval",
            "MISSING",
            "no user access approval evidence was supplied",
            [f"registry access status is {registry_access!r}"],
        )

    authorization_status = str(authorization.get("status", "NOT_SUPPLIED"))
    research_allowed = entry.get("research_use", {}).get("allowed") is True
    if authorization_status == "SUPPLIED_NOT_ACCEPTED_BY_AGENT":
        permitted_use = _evidence_item(
            "permitted_research_use",
            "UNVERIFIED",
            "owner-recorded authorization evidence supplies a permitted-use scope",
            ["Recorded as evidence only; this workflow does not verify it against the "
             "owner and never creates a TrainingAuthorization."],
        )
    elif authorization_status == "SOFTWARE_TEST_ONLY":
        permitted_use = _evidence_item(
            "permitted_research_use",
            "MISSING",
            "supplied authorization evidence is limited to SOFTWARE_TEST_ONLY",
            ["Software-test evidence can never permit research use."],
        )
    elif authorization_status in {"INVALID", "INCOMPLETE"}:
        permitted_use = _evidence_item(
            "permitted_research_use",
            "MISSING",
            f"authorization evidence is {authorization_status}",
            ["Unusable evidence is reported, never repaired or assumed."],
        )
    elif research_allowed:
        permitted_use = _evidence_item(
            "permitted_research_use",
            "MISSING",
            "no owner-recorded permitted-use evidence exists for this copy",
            ["The registry records research use as conditional; public download "
             "availability is never treated as permission."],
        )
    else:
        permitted_use = _evidence_item(
            "permitted_research_use",
            "MISSING",
            "research use is not permitted by any recorded evidence",
            [str(entry.get("research_use", {}).get("reason") or "research use is not allowed")],
        )

    educational_use = _evidence_item(
        "educational_use_restrictions",
        "VERIFIED",
        "the official repository README permits non-commercial research and "
        "educational use",
        ["Recorded from the official README; the dataset licence itself remains "
         "unverified."],
    )
    commercial_use = _evidence_item(
        "commercial_use_restrictions",
        "VERIFIED",
        "the official repository README restricts use to non-commercial purposes",
        ["A commercial-use restriction is not a research grant."],
    )
    redistribution = _evidence_item(
        "redistribution",
        "MISSING",
        "no dataset licence text records redistribution terms",
        ["The software README restriction does not establish dataset redistribution "
         "rights."],
    )
    derivatives = _evidence_item(
        "derived_models_and_derivatives",
        "MISSING",
        "no dataset licence text records derived-model or derivative terms",
        ["No derived-model right is assumed from the software repository licence."],
    )

    if not normalized:
        consent_provenance = _evidence_item(
            "subject_consent_and_provenance_disclosures",
            "MISSING",
            "no local records carry subject consent or provenance disclosures",
            ["The reviewed official sources document no per-file consent annotation "
             "for ForgeryNet."],
        )
    else:
        consent_gaps = [
            str(record["sample_id"])
            for record in normalized
            if record.get("consent_status") in {UNKNOWN, UNAVAILABLE}
        ]
        provenance_gaps = [
            str(record["sample_id"])
            for record in normalized
            if any(
                is_sentinel(record.get(field))
                for field in ("original_source_id", "collection_source")
            )
        ]
        if consent_gaps or provenance_gaps:
            consent_provenance = _evidence_item(
                "subject_consent_and_provenance_disclosures",
                "MISSING",
                f"{len(consent_gaps)} records lack consent evidence and "
                f"{len(provenance_gaps)} records lack provenance evidence",
                ["Missing evidence is reported per record and never inferred."],
            )
        else:
            consent_provenance = _evidence_item(
                "subject_consent_and_provenance_disclosures",
                "UNVERIFIED",
                f"all {len(normalized)} records carry explicit owner-declared consent "
                "and provenance values",
                ["Owner-declared only; no independent subject-consent record exists "
                 "in the reviewed official sources."],
            )

    attribution = _evidence_item(
        "attribution_requirements",
        "UNVERIFIED",
        "the paper documents Creative Commons Attribution for the original source "
        "datasets; ForgeryNet-specific attribution terms were not confirmed",
        ["Original-dataset attribution is not a ForgeryNet attribution requirement."],
    )

    versions = sorted(
        set(
            str(record.get("metadata", {}).get("dataset_version"))
            for record in normalized
            if isinstance(record.get("metadata", {}).get("dataset_version"), str)
            and not is_sentinel(record["metadata"]["dataset_version"])
        )
    )
    if inventory is not None and inventory.get("dataset_versions"):
        versions = sorted(set(versions) | set(inventory["dataset_versions"]))
    if len(versions) > 1:
        dataset_version = _evidence_item(
            "dataset_version",
            "CONFLICT",
            f"{len(versions)} conflicting dataset versions are recorded: {versions}",
            ["A single verified dataset version is required before research use."],
        )
    elif len(versions) == 1:
        dataset_version = _evidence_item(
            "dataset_version",
            "UNVERIFIED",
            f"one locally recorded opaque dataset version: {versions[0]}",
            ["Official sources publish a 05/2021 release, not a dataset version "
             "identifier, so the local value cannot be matched to an official version."],
        )
    else:
        dataset_version = _evidence_item(
            "dataset_version",
            "MISSING",
            "no dataset version is recorded for any sample",
            ["Official sources publish a 05/2021 release, not a version identifier."],
        )

    if not normalized:
        annotation_provenance = _evidence_item(
            "annotation_provenance",
            "MISSING",
            "no local records carry annotation provenance",
            ["The official list files are not present in this checkout."],
        )
    else:
        provenance_missing = [
            str(record["sample_id"])
            for record in normalized
            if is_sentinel(record.get("metadata", {}).get("annotation_provenance"))
            or not isinstance(record.get("metadata", {}).get("official_annotation_file"), str)
            or not isinstance(record.get("metadata", {}).get("official_annotation_line"), int)
            or record.get("metadata", {}).get("label_source") != _LABEL_SOURCE
        ]
        if provenance_missing:
            annotation_provenance = _evidence_item(
                "annotation_provenance",
                "MISSING",
                f"{len(provenance_missing)} records lack traceable annotation provenance",
                ["Each record must name its official list file and line."],
            )
        else:
            annotation_provenance = _evidence_item(
                "annotation_provenance",
                "VERIFIED",
                f"all {len(normalized)} records name their official list file and line "
                "and were cross-checked against that line by the adapter",
                ["The caller-supplied list file itself is not authenticated against "
                 "the dataset owner."],
            )

    dimensions = [
        dimensions_license,
        software_licence,
        access_approval,
        permitted_use,
        educational_use,
        commercial_use,
        redistribution,
        derivatives,
        consent_provenance,
        attribution,
        dataset_version,
        annotation_provenance,
    ]
    unresolved = [
        f"{item['dimension']}: {item['status']}"
        for item in dimensions
        if item["status"] in {"MISSING", "CONFLICT", "UNVERIFIED"}
    ]
    eligibility = (
        "BLOCKED"
        if dimensions_license["status"] != "VERIFIED"
        or any(item["status"] in {"MISSING", "CONFLICT"} for item in dimensions)
        else "EVIDENCE_REVIEW_PENDING"
    )
    return {
        "status": "COMPLETED",
        "dimensions": dimensions,
        "dimension_count": len(dimensions),
        "evidence_statuses": list(EVIDENCE_STATUSES),
        "observed_statuses": sorted({item["status"] for item in dimensions}),
        "research_eligibility": eligibility,
        "blockers": unresolved,
        "rules": list(_PROFILE_RULES),
        "claim_boundary": (
            "Evidence statuses record what was supplied and cross-checked in this "
            "checkout. VERIFIED never means dataset-owner approval, licence "
            "acceptance, consent or research permission, and this profile never "
            "changes the registry."
        ),
    }


def _declared_localization_keys(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    """List caller-declared localization-related metadata keys per category."""

    declared: dict[str, list[str]] = {}
    for record in records:
        metadata = record.get("metadata", {})
        if not isinstance(metadata, Mapping):
            continue
        for key in metadata:
            lowered = str(key).lower()
            for category, keywords in _LOCALIZATION_KEYWORDS.items():
                if any(keyword in lowered for keyword in keywords):
                    bucket = declared.setdefault(category, [])
                    if str(key) not in bucket:
                        bucket.append(str(key))
                    break
    return {category: sorted(keys) for category, keys in sorted(declared.items())}


def _documented_spatial_directories(root: Optional[str]) -> list[str]:
    """Find the Readme.txt-documented ``spatial_localize`` directory, if present."""

    if not root:
        return []
    base = Path(root).expanduser()
    if not base.is_dir():
        return []
    found: list[str] = []
    try:
        children = sorted(base.iterdir())
    except OSError:
        return []
    for child in children:
        if not child.is_dir():
            continue
        candidates = [child]
        try:
            candidates.extend(sorted(item for item in child.iterdir() if item.is_dir()))
        except OSError:
            pass
        for directory in candidates:
            if _DOCUMENTED_SPATIAL_DIRECTORY in directory.name.lower():
                try:
                    found.append(str(directory.relative_to(base)))
                except ValueError:
                    continue
    return sorted(set(found))


def build_localization_readiness(
    records: Any = None,
    *,
    discovery: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Report Phase 3G.4 section 9 spatial/temporal localization readiness.

    Annotation availability, parsing, validation and research eligibility are
    reported separately for every category. No mask, temporal interval or
    timestamp convention is invented, and no learned-localization performance is
    claimed. Phase 3E contracts are referenced only as capability contracts;
    they are integrated into record handling only where an inspected official
    annotation format supports them, which never happens without local files.
    """

    normalized = validate_records(records) if records is not None else []
    active_discovery = dict(discovery or {})
    root = active_discovery.get("root")
    declared = _declared_localization_keys(normalized)
    spatial_directories = _documented_spatial_directories(
        str(root) if isinstance(root, str) else None
    )

    categories: dict[str, Any] = {}
    for category in LOCALIZATION_CATEGORIES:
        evidence: list[str] = []
        declared_keys = declared.get(category, [])
        if category == "spatial_manipulation_masks" and spatial_directories:
            evidence.append(
                "locally present documented directory: " + ", ".join(spatial_directories)
            )
        if declared_keys:
            evidence.append(
                "caller-declared metadata keys: " + ", ".join(declared_keys)
            )
        available = bool(evidence)
        parsed = False
        for key in declared_keys:
            for record in normalized:
                metadata = record.get("metadata", {})
                if (
                    isinstance(metadata, Mapping)
                    and key in metadata
                    and isinstance(metadata[key], (dict, list))
                ):
                    parsed = True
                    break
            if parsed:
                break
        categories[category] = {
            "annotation_available": available,
            "annotation_parsed": parsed,
            "annotation_validated": False,
            "annotation_research_eligible": False,
            "evidence": evidence,
            "notes": [
                "Availability is a local observation (documented directory name or "
                "caller-declared metadata key), not an official-format inspection.",
                "Validation requires inspecting the actual official annotation "
                "format, which was not available in this checkout.",
            ],
        }

    from core.forensics.localization import localization_capability_report

    capability = localization_capability_report()
    return {
        "status": "COMPLETED",
        "readiness_status": "BLOCKED",
        "categories": categories,
        "local_facts": {
            "root": root,
            "documented_spatial_localize_directories": spatial_directories,
            "declared_localization_metadata": declared,
            "manifest_record_count": len(normalized),
        },
        "official_documentation": [
            "Readme.txt in the official repository documents a Train/spatial_localize "
            "directory alongside Train/images and Train/videos.",
            "arXiv:2103.05630 describes four tasks: image forgery classification, "
            "spatial forgery localization, video forgery classification and temporal "
            "forgery localization.",
            "No official mask, temporal interval, timestamp or correspondence file "
            "format was inspected in this checkout.",
        ],
        "phase3e_integration": {
            "status": "CONTRACT_REFERENCE_ONLY",
            "contract": "core.forensics.localization.localization_capability_report",
            "capability_report": capability,
            "reason": (
                "Phase 3E contracts are integrated into record handling only where "
                "the official annotation format supports them. No official "
                "localization annotation format was inspected, so no mask or "
                "temporal interval conversion was attempted."
            ),
        },
        "blockers": [
            f"{category}: annotation not validated and not research-eligible"
            for category in LOCALIZATION_CATEGORIES
        ],
        "claim_boundary": (
            "No mask, temporal interval, timestamp convention or localization "
            "performance is claimed. Nothing reported here is a learned-"
            "localization result, and synthetic fixtures are never localization "
            "evidence."
        ),
    }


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
    governance_profile = build_governance_evidence_profile(
        normalized,
        registry=active_registry,
        access_evidence=active_discovery.get("access_evidence"),
        authorization_evidence=_authorization_evidence(adapter_result),
        inventory=inventory,
    )
    localization = build_localization_readiness(
        normalized, discovery=active_discovery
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
    evidence_gaps = [
        f"governance evidence {item['dimension']}: {item['status']}"
        for item in governance_profile["dimensions"]
        if item["status"] in {"MISSING", "CONFLICT"}
    ]
    blockers = sorted(
        set(
            list(readiness["blockers"])
            + list(governance.get("global_blockers", []))
            + list(registry_blockers(entry))
            + evidence_gaps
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
        "governance_evidence_profile": governance_profile,
        "localization_readiness": localization,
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
    "EVIDENCE_STATUSES",
    "GOVERNANCE_EVIDENCE_DIMENSIONS",
    "LOCALIZATION_CATEGORIES",
    "OFFICIAL_SOURCES",
    "REQUIRED_USER_INPUTS",
    "SOURCE_CONFLICTS",
    "build_experiment_readiness",
    "build_governance_evidence_profile",
    "build_inventory",
    "build_localization_readiness",
    "build_onboarding_audit",
    "build_training_readiness",
    "discover_dataset",
    "load_authorization_evidence",
]
