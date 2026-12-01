"""Read-only manifest and governance checks for experiment references.

Nothing in this module repairs metadata, invents labels or creates a manifest.
All records come from an explicitly supplied path or from an in-memory caller
that has declared the software-test context.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping, Sequence

from data_engineering.manifest import ManifestValidationError, validate_records

from .splits import ExperimentSplitSet

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")


class ExperimentDataError(ValueError):
    """Raised when supplied experiment data is invalid or unusable."""


def load_manifest_records(path: str | Path) -> list[dict[str, Any]]:
    """Load and strictly validate a versioned JSONL manifest.

    Error messages report line numbers and problem counts only; raw record
    values are never copied into an error or a report.
    """

    location = Path(path).expanduser()
    if not location.is_file():
        raise FileNotFoundError(f"Manifest not found: {location}")
    try:
        text = location.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ExperimentDataError(f"Manifest is not valid UTF-8: {location}") from exc

    records: list[dict[str, Any]] = []
    invalid_lines: list[int] = []
    for line_number, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            payload = json.loads(line)
        except json.JSONDecodeError:
            invalid_lines.append(line_number)
            continue
        if not isinstance(payload, Mapping):
            invalid_lines.append(line_number)
            continue
        try:
            records.extend(validate_records([payload]))
        except ManifestValidationError as exc:
            invalid_lines.append(line_number)
            del exc
    if invalid_lines:
        raise ExperimentDataError(
            f"Manifest validation failed on {len(invalid_lines)} line(s): "
            + ", ".join(str(number) for number in invalid_lines[:10])
        )
    if not records:
        raise ExperimentDataError(f"Manifest contains no valid records: {location}")
    return records


def _split_membership(split_set: ExperimentSplitSet) -> dict[str, str]:
    membership: dict[str, str] = {}
    for name, ids in (
        ("train", split_set.train_ids),
        ("val", split_set.val_ids),
        ("test", split_set.test_ids),
    ):
        for sample_id in ids:
            membership[sample_id] = name
    return membership


def check_manifest_supports_splits(
    records: Sequence[Mapping[str, Any]],
    split_set: ExperimentSplitSet,
    *,
    require_hashes: bool = True,
) -> dict[str, Any]:
    """Verify that declared split ids have usable labels and no hash leakage."""

    if not isinstance(records, Sequence) or isinstance(records, (str, bytes)):
        raise ExperimentDataError("records must be a sequence of manifest mappings")

    by_id: dict[str, Mapping[str, Any]] = {}
    for record in records:
        sample_id = str(record.get("sample_id", ""))
        if sample_id in by_id:
            raise ExperimentDataError(f"duplicate sample_id in manifest: {sample_id}")
        by_id[sample_id] = record

    membership = _split_membership(split_set)
    missing = sorted(set(membership) - set(by_id))
    if missing:
        raise ExperimentDataError(
            "split references samples absent from the manifest: "
            + ", ".join(missing[:8])
        )

    bad_labels: list[str] = []
    bad_hashes: list[str] = []
    sources: set[str] = set()
    hash_splits: dict[str, set[str]] = {}
    for sample_id, split_name in membership.items():
        record = by_id[sample_id]
        if record.get("label") not in {"real", "fake"}:
            bad_labels.append(sample_id)
        sources.add(str(record.get("dataset_source", "")))
        file_hash = str(record.get("file_hash", ""))
        if require_hashes and not _SHA256_RE.fullmatch(file_hash):
            bad_hashes.append(sample_id)
        if _SHA256_RE.fullmatch(file_hash):
            hash_splits.setdefault(file_hash, set()).add(split_name)

    if bad_labels:
        raise ExperimentDataError(
            "split samples require explicit real/fake labels: "
            + ", ".join(sorted(bad_labels)[:8])
        )
    if bad_hashes:
        raise ExperimentDataError(
            "split samples require valid SHA-256 file hashes: "
            + ", ".join(sorted(bad_hashes)[:8])
        )
    leaked_hashes = sorted(
        file_hash for file_hash, names in hash_splits.items() if len(names) > 1
    )
    if leaked_hashes:
        raise ExperimentDataError(
            f"duplicate file hashes cross split boundaries ({len(leaked_hashes)} found)"
        )

    return {
        "manifest_record_count": len(by_id),
        "split_sample_count": len(membership),
        "dataset_sources": sorted(sources),
        "hash_cross_split_leakage": 0,
    }


def check_governance_eligibility(
    governance_report: Mapping[str, Any] | None,
    split_set: ExperimentSplitSet,
) -> dict[str, Any]:
    """Require explicit research-eligible classification for every split id."""

    if not isinstance(governance_report, Mapping):
        raise ExperimentDataError("no governance report was supplied")
    eligible = governance_report.get("research_eligible_ids")
    if not isinstance(eligible, Sequence) or isinstance(eligible, (str, bytes)):
        raise ExperimentDataError("governance report has no research_eligible_ids list")
    eligible_ids = set(str(item) for item in eligible)
    missing = sorted(set(split_set.all_ids) - eligible_ids)
    if missing:
        raise ExperimentDataError(
            "split samples are not research-eligible under the supplied governance "
            "report: " + ", ".join(missing[:8])
        )
    return {
        "research_eligible_count": len(eligible_ids),
        "split_ids_covered": len(split_set.all_ids),
        "governance_status": governance_report.get("research_readiness_status"),
    }


__all__ = [
    "ExperimentDataError",
    "check_governance_eligibility",
    "check_manifest_supports_splits",
    "load_manifest_records",
]
