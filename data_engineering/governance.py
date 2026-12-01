"""Provenance, licence, consent and research-readiness validation.

This module never repairs metadata. It classifies samples and states exact
blockers. A sample becomes research-eligible only when the manifest, registry
and governance checks all agree that its use is permitted and documented.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .manifest import (
    SENTINELS,
    ManifestValidationError,
    compute_file_hash,
    is_sentinel,
    resolve_file_path,
    validate_record,
)
from .registry import (
    find_entry_for_source,
    list_entry_summaries,
    load_registry,
    registry_blockers,
)
from .splitting import find_duplicate_hashes
from .swecha import is_swecha_record, validate_swecha_records

PRIMARY_CLASSES = (
    "research_eligible",
    "licence_review",
    "consent_review",
    "rejected",
    "technically_valid",
)

_ACCEPTED_CONSENT = {"CONSENTED", "NOT_APPLICABLE"}
_FIELD_RE = re.compile(r"^\s*-?\s*([A-Za-z_][A-Za-z0-9_.]*):")


def _schema_error_fields(exc: ManifestValidationError) -> list[str]:
    """Extract field names only, never raw values, from validation errors."""

    fields: set[str] = set()
    for line in str(exc).splitlines():
        match = _FIELD_RE.match(line)
        if match:
            fields.add(match.group(1))
        elif "unexpected top-level fields" in line:
            fields.add("top_level_fields")
        elif "missing required fields" in line:
            fields.add("required_fields")
    return sorted(fields)


def _has_group_metadata(record: Mapping[str, Any]) -> bool:
    """Return whether an appropriate opaque leakage group is explicit."""

    modality = str(record.get("modality"))
    metadata = record.get("metadata", {})
    source_video = any(
        isinstance(metadata, Mapping)
        and isinstance(metadata.get(key), str)
        and metadata[key]
        and metadata[key] not in SENTINELS
        for key in ("source_video_id", "source_video", "video_id")
    )
    visual_group = (
        record.get("identity_id") not in SENTINELS
        or source_video
        or record.get("split_group") not in SENTINELS
    )
    audio_group = (
        record.get("speaker_id") not in SENTINELS
        or record.get("split_group") not in SENTINELS
    )
    if modality in {"image", "video"}:
        return bool(visual_group)
    if modality == "audio":
        return bool(audio_group)
    if modality == "multimodal":
        return bool(visual_group and audio_group)
    return False


def _provenance_complete(record: Mapping[str, Any]) -> bool:
    return all(
        not is_sentinel(record.get(field))
        for field in ("dataset_source", "original_source_id", "collection_source")
    )


def validate_governance(
    records: Iterable[Mapping[str, Any]],
    *,
    base_dir: Optional[Path] = None,
    check_files: bool = True,
    registry_path: Optional[Path] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Classify records by technical validity and research-use eligibility."""

    active_registry = registry if registry is not None else load_registry(registry_path)
    raw_records = list(records)
    valid_records: list[dict[str, Any]] = []
    reasons: dict[str, list[str]] = {}
    primary: dict[str, str] = {}
    duplicate_hashes: dict[str, list[str]] = {}

    for index, record in enumerate(raw_records, start=1):
        fallback_id = f"LINE_{index}"
        sample_id = str(record.get("sample_id", fallback_id)) if isinstance(record, Mapping) else fallback_id
        if isinstance(record, Mapping) and isinstance(record.get("sample_id"), str):
            sample_id = record["sample_id"]
        if not isinstance(record, Mapping):
            reasons.setdefault(sample_id, []).append("schema_validation_failed:fields=[record]")
            primary[sample_id] = "rejected"
            continue
        try:
            valid_records.append(validate_record(record))
        except ManifestValidationError as exc:
            fields = _schema_error_fields(exc)
            reasons.setdefault(sample_id, []).append(
                "schema_validation_failed:fields=[" + ",".join(fields) + "]"
            )
            primary[sample_id] = "rejected"

    duplicate_hashes = find_duplicate_hashes(valid_records)
    duplicates_by_sample = {
        sample_id for sample_ids in duplicate_hashes.values() for sample_id in sample_ids
    }

    swecha_policy = validate_swecha_records(valid_records)
    swecha_blocked = {item["sample_id"]: item["reason"] for item in swecha_policy["blocked"]}

    for record in valid_records:
        sample_id = str(record["sample_id"])
        sample_reasons: list[str] = []
        reasons.setdefault(sample_id, sample_reasons)
        category = "research_eligible"

        if sample_id in swecha_blocked:
            sample_reasons.append("swecha_policy:" + swecha_blocked[sample_id])
            category = "rejected"

        if check_files:
            path = resolve_file_path(record, base_dir)
            if not path.is_file():
                sample_reasons.append("missing_file")
                category = "rejected"
            elif not is_sentinel(record.get("file_hash")):
                try:
                    actual_hash = compute_file_hash(path)
                except OSError:
                    sample_reasons.append("hash_read_failed")
                    category = "rejected"
                else:
                    if actual_hash != record["file_hash"]:
                        sample_reasons.append("hash_mismatch")
                        category = "rejected"
        elif is_sentinel(record.get("file_hash")):
            sample_reasons.append("missing_file_hash")
            if category == "research_eligible":
                category = "licence_review"

        if not _provenance_complete(record):
            sample_reasons.append("missing_provenance")
            if category == "research_eligible":
                category = "licence_review"

        entry = find_entry_for_source(active_registry, record.get("dataset_source"))
        if entry is None:
            sample_reasons.append("unregistered_dataset_source")
            if category == "research_eligible":
                category = "licence_review"
            primary.setdefault(sample_id, category)
            continue

        if entry.get("status") == "BLOCKED":
            for blocker in registry_blockers(entry):
                sample_reasons.append("registry:" + blocker)
            if category == "research_eligible":
                category = "licence_review"

        licence = str(record.get("license", ""))
        licence_status = str(entry.get("licence", {}).get("status", ""))
        if is_sentinel(licence):
            sample_reasons.append("missing_licence")
            if category == "research_eligible":
                category = "licence_review"
        elif licence_status in {"UNVERIFIED", ""}:
            sample_reasons.append("licence_unverified_in_registry")
            if category == "research_eligible":
                category = "licence_review"

        consent = str(record.get("consent_status", ""))
        if consent == "NOT_CONSENTED":
            sample_reasons.append("explicitly_not_consented")
            category = "rejected"
        elif consent not in _ACCEPTED_CONSENT:
            sample_reasons.append("consent_review_required")
            if category == "research_eligible":
                category = "consent_review"

        if is_swecha_record(record) and consent != "CONSENTED":
            sample_reasons.append("swecha_requires_consented")
            category = "rejected"

        if not _has_group_metadata(record):
            sample_reasons.append("missing_group_metadata")
            if category == "research_eligible":
                category = "technically_valid"

        if sample_id in duplicates_by_sample:
            sample_reasons.append("duplicate_hash_requires_grouping")
            if category == "research_eligible":
                category = "technically_valid"

        research_use = entry.get("research_use", {})
        if not research_use.get("allowed"):
            sample_reasons.append("research_use_not_allowed:" + str(research_use.get("reason", "")))
            if category == "research_eligible":
                category = "technically_valid"

        if entry.get("local_availability", {}).get("status") != "PRESENT":
            sample_reasons.append("registry_local_copy_not_present")
            if category == "research_eligible":
                category = "licence_review"

        primary[sample_id] = category

    counts = Counter(primary.values())
    all_ids = {str(record.get("sample_id", f"LINE_{i}")) for i, record in enumerate(raw_records, start=1)}
    for sample_id in sorted(all_ids - set(primary)):
        primary[sample_id] = "rejected"
        reasons.setdefault(sample_id, []).append("unclassified_record")

    global_blockers: list[str] = []
    for entry in active_registry.get("datasets", []):
        if entry.get("status") == "BLOCKED" and entry.get("research_use", {}).get("allowed"):
            global_blockers.append(f"{entry['id']}: {entry.get('blocking_reason')}")
    if counts.get("research_eligible", 0) == 0:
        global_blockers.append(
            "No sample is research-eligible: synthetic fixtures are software tests and all "
            "external datasets are blocked pending authorised local data."
        )

    return {
        "analysis_status": "COMPLETED",
        "research_readiness_status": "BLOCKED" if counts.get("research_eligible", 0) == 0 else "PENDING_HOLDOUT",
        "schema_version": "1.0",
        "registry_version": active_registry.get("registry_version"),
        "total_records_read": len(raw_records),
        "schema_valid_records": len(valid_records),
        "counts": {name: counts.get(name, 0) for name in PRIMARY_CLASSES},
        "technically_valid_ids": sorted(
            sample_id for sample_id, value in primary.items() if value == "technically_valid"
        ),
        "research_eligible_ids": sorted(
            sample_id for sample_id, value in primary.items() if value == "research_eligible"
        ),
        "licence_review_ids": sorted(
            sample_id for sample_id, value in primary.items() if value == "licence_review"
        ),
        "consent_review_ids": sorted(
            sample_id for sample_id, value in primary.items() if value == "consent_review"
        ),
        "rejected_ids": sorted(
            sample_id for sample_id, value in primary.items() if value == "rejected"
        ),
        "primary_classification": dict(sorted(primary.items())),
        "reasons": {key: sorted(value) for key, value in sorted(reasons.items())},
        "duplicate_hashes": dict(sorted(duplicate_hashes.items())),
        "swecha_policy": swecha_policy,
        "registry_summary": list_entry_summaries(active_registry),
        "blockers": sorted(set(global_blockers)),
        "privacy_note": (
            "Only opaque sample/source tokens and field names are reported; raw manifest "
            "values that failed validation are never copied into this report."
        ),
    }


__all__ = ["PRIMARY_CLASSES", "validate_governance"]
