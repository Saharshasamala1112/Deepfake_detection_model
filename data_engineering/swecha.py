"""Swecha-specific safeguards and a separate Telugu evaluation protocol.

Swecha community recordings are treated as authentic data only when labels and
permissions explicitly support that use. This module never creates fake
samples and never synthesizes a community member's voice or identity.
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Optional

from .manifest import SENTINELS, is_sentinel
from .splitting import detect_split_overlaps

SWECHA_SOURCE_TOKEN = "SWECHA"
TELUGU_LANGUAGE = "te"
ANNOTATED_REAL = "ANNOTATED_REAL"
ANNOTATED_FAKE = "ANNOTATED_FAKE"


class SwechaPolicyError(ValueError):
    """Raised when Swecha metadata or proposed use violates the safeguards."""


def is_swecha_record(record: Mapping[str, Any]) -> bool:
    source = str(record.get("dataset_source", "")).upper()
    return SWECHA_SOURCE_TOKEN in source


def validate_swecha_records(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Check community-data consent, label and identity safeguards."""

    blocked: list[dict[str, str]] = []
    warnings: list[dict[str, str]] = []
    eligible: list[str] = []

    for record in records:
        sample_id = str(record.get("sample_id", "<unknown>"))
        if not is_swecha_record(record):
            continue

        metadata = record.get("metadata", {})
        if not isinstance(metadata, Mapping):
            metadata = {}
        annotation = metadata.get("swecha_manipulation_label")

        risky_flags = {
            "synthetic_voice_clone",
            "generated_from_community_identity",
            "voice_conversion",
        }
        risky = sorted(key for key in risky_flags if metadata.get(key) is True)
        if risky:
            blocked.append(
                {
                    "sample_id": sample_id,
                    "reason": f"disallowed synthetic identity/voice transformation flags: {risky}",
                }
            )
            continue

        if record.get("label") == "fake":
            if annotation != ANNOTATED_FAKE:
                blocked.append(
                    {
                        "sample_id": sample_id,
                        "reason": (
                            "fake label requires an explicit "
                            "metadata.swecha_manipulation_label=ANNOTATED_FAKE"
                        ),
                    }
                )
                continue
            if is_sentinel(record.get("manipulation_type")):
                blocked.append(
                    {
                        "sample_id": sample_id,
                        "reason": "annotated fake still requires an explicit manipulation_type",
                    }
                )
                continue
        elif record.get("label") == "real":
            if annotation not in {None, ANNOTATED_REAL}:
                blocked.append(
                    {
                        "sample_id": sample_id,
                        "reason": "real label conflicts with swecha_manipulation_label",
                    }
                )
                continue
            if record.get("manipulation_type") != "NOT_APPLICABLE":
                blocked.append(
                    {
                        "sample_id": sample_id,
                        "reason": "authentic recordings must use manipulation_type=NOT_APPLICABLE",
                    }
                )
                continue
        else:
            blocked.append(
                {"sample_id": sample_id, "reason": "label must be explicitly real or fake"}
            )
            continue

        if record.get("consent_status") != "CONSENTED":
            blocked.append(
                {
                    "sample_id": sample_id,
                    "reason": "Swecha community data requires consent_status=CONSENTED",
                }
            )
            continue

        language = record.get("language")
        if language != TELUGU_LANGUAGE:
            warnings.append(
                {
                    "sample_id": sample_id,
                    "reason": f"language is {language!r}; Telugu protocol requires 'te'",
                }
            )
        if is_sentinel(record.get("dialect")):
            warnings.append(
                {"sample_id": sample_id, "reason": "dialect metadata is not available"}
            )
        if is_sentinel(record.get("identity_id")) and is_sentinel(record.get("speaker_id")):
            warnings.append(
                {
                    "sample_id": sample_id,
                    "reason": "no opaque identity or speaker token for group-disjoint evaluation",
                }
            )
        eligible.append(sample_id)

    return {
        "status": "COMPLETED" if not blocked else "BLOCKED",
        "eligible_sample_ids": eligible,
        "blocked": blocked,
        "warnings": warnings,
        "rules": [
            "Authentic contributions are real; they are never labelled fake without annotation.",
            "No synthetic voice or identity generation from community members is permitted.",
            "Consent, licence, language and dialect must be explicit.",
            "Only opaque identity/speaker tokens are retained in reports.",
        ],
    }


def build_telugu_evaluation_protocol(
    records: Iterable[Mapping[str, Any]],
    *,
    split_plan: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Create a separate Telugu evaluation plan; no model metrics are produced."""

    records = list(records)
    policy = validate_swecha_records(records)
    blocked_ids = {item["sample_id"] for item in policy["blocked"]}

    eligible: list[dict[str, Any]] = []
    exclusions: list[dict[str, str]] = []
    for record in records:
        sample_id = str(record.get("sample_id", "<unknown>"))
        if sample_id in blocked_ids:
            continue
        if record.get("language") != TELUGU_LANGUAGE:
            exclusions.append(
                {"sample_id": sample_id, "reason": "not Telugu (language != 'te')"}
            )
            continue
        if is_swecha_record(record):
            if is_sentinel(record.get("license")):
                exclusions.append(
                    {"sample_id": sample_id, "reason": "Swecha licence is UNKNOWN"}
                )
                continue
        eligible.append(record)

    split_overlaps: list[dict[str, Any]] = []
    split_counts: dict[str, int] = {}
    if split_plan is not None:
        splits = split_plan.get("splits") or split_plan
        eligible_ids = {str(record["sample_id"]) for record in eligible}
        filtered_splits: dict[str, list[dict[str, Any]]] = {}
        for name, split_records in splits.items():
            kept = [
                record
                for record in split_records
                if str(record.get("sample_id")) in eligible_ids
            ]
            split_counts[name] = len(kept)
            if kept:
                filtered_splits[name] = kept
        split_overlaps = detect_split_overlaps(filtered_splits)

    return {
        "status": "COMPLETED" if eligible else "BLOCKED",
        "protocol_name": "telugu_group_disjoint_holdout",
        "language": TELUGU_LANGUAGE,
        "eligible_sample_count": len(eligible),
        "eligible_sample_ids": [str(record["sample_id"]) for record in eligible],
        "excluded": exclusions,
        "swecha_policy": policy,
        "split_counts": split_counts,
        "split_overlaps": split_overlaps,
        "requirements": [
            "Evaluate only on an untouched group-disjoint Telugu holdout.",
            "Report aggregate metrics only; do not publish raw community identifiers.",
            "Keep identity/speaker/source-video groups disjoint across splits.",
            "Do not mix Telugu results into non-Indic aggregate claims.",
            "Do not train on samples without documented consent and licence.",
        ],
        "metrics": None,
        "metrics_note": "This protocol builder does not compute or fabricate accuracy metrics.",
    }


__all__ = [
    "ANNOTATED_FAKE",
    "ANNOTATED_REAL",
    "SWECHA_SOURCE_TOKEN",
    "TELUGU_LANGUAGE",
    "SwechaPolicyError",
    "build_telugu_evaluation_protocol",
    "is_swecha_record",
    "validate_swecha_records",
]
