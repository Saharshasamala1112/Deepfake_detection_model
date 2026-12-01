"""Machine-readable and human-readable dataset quality reports."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .adapters import SUPPORTED_MEDIA_EXTENSIONS
from .manifest import (
    SENTINELS,
    ManifestValidationError,
    compute_file_hash,
    is_sentinel,
    resolve_file_path,
    validate_record,
)
from .splitting import detect_split_overlaps, find_duplicate_hashes


def record_split(record: Mapping[str, Any]) -> Optional[str]:
    """Return an explicit split assignment from metadata, if supplied."""

    metadata = record.get("metadata", {})
    if isinstance(metadata, Mapping):
        value = metadata.get("split")
        if isinstance(value, str) and value and value not in SENTINELS:
            return value
    return None


def _compact_issue(exc: ManifestValidationError) -> str:
    return str(exc).replace("\n", " ").replace("  - ", "; ").strip()


def audit_manifest(
    records: Iterable[Mapping[str, Any]],
    *,
    base_dir: Optional[Path] = None,
    check_files: bool = True,
) -> dict[str, Any]:
    """Build a quality report. Invalid records are reported, never repaired."""

    records = list(records)
    schema_issues: list[str] = []
    valid_records: list[dict[str, Any]] = []
    for index, record in enumerate(records, start=1):
        try:
            valid_records.append(validate_record(record))
        except ManifestValidationError as exc:
            schema_issues.append(f"line {index}: {_compact_issue(exc)}")

    label_counts: Counter[str] = Counter()
    modality_counts: Counter[str] = Counter()
    source_counts: Counter[str] = Counter()
    language_counts: Counter[str] = Counter()
    missing_files: list[dict[str, str]] = []
    hash_mismatches: list[dict[str, str]] = []
    missing_labels: list[str] = []
    missing_provenance: list[str] = []
    missing_license: list[str] = []
    missing_consent: list[str] = []
    not_consented: list[str] = []
    unsupported_formats: list[dict[str, str]] = []

    for record in valid_records:
        sample_id = str(record["sample_id"])
        label_counts[str(record["label"])] += 1
        modality_counts[str(record["modality"])] += 1
        source_counts[str(record["dataset_source"])] += 1
        language_counts[str(record["language"])] += 1

        if record["label"] == "UNKNOWN":
            missing_labels.append(sample_id)
        if any(is_sentinel(record[field]) for field in (
            "dataset_source", "original_source_id", "collection_source"
        )):
            missing_provenance.append(sample_id)
        if is_sentinel(record["license"]):
            missing_license.append(sample_id)
        if record["consent_status"] in {"UNKNOWN", "UNAVAILABLE", "PENDING", "NOT_APPLICABLE"}:
            missing_consent.append(sample_id)
        if record["consent_status"] == "NOT_CONSENTED":
            not_consented.append(sample_id)

        extension = Path(str(record["file_path"])).suffix.lower()
        allowed_extensions = SUPPORTED_MEDIA_EXTENSIONS.get(
            str(record["modality"]), set()
        )
        if extension not in allowed_extensions:
            unsupported_formats.append(
                {"sample_id": sample_id, "extension": extension or "(none)"}
            )

        if not check_files:
            continue
        path = resolve_file_path(record, base_dir)
        if not path.is_file():
            missing_files.append(
                {"sample_id": sample_id, "file_path": str(record["file_path"])}
            )
            continue
        if record["file_hash"] not in SENTINELS:
            try:
                actual_hash = compute_file_hash(path)
            except OSError as exc:
                hash_mismatches.append(
                    {"sample_id": sample_id, "reason": f"hash read failed: {exc}"}
                )
                continue
            if actual_hash != record["file_hash"]:
                hash_mismatches.append(
                    {
                        "sample_id": sample_id,
                        "expected": str(record["file_hash"]),
                        "actual": actual_hash,
                    }
                )

    split_records = [record for record in valid_records if record_split(record)]
    splits: dict[str, list[dict[str, Any]]] = {}
    for record in split_records:
        splits.setdefault(str(record_split(record)), []).append(record)
    overlaps = detect_split_overlaps(splits) if splits else []

    report: dict[str, Any] = {
        "status": "completed",
        "schema_version_audited": "1.0",
        "total_records_read": len(records),
        "valid_records": len(valid_records),
        "invalid_records": len(schema_issues),
        "schema_issues": schema_issues,
        "label_distribution": dict(sorted(label_counts.items())),
        "modality_distribution": dict(sorted(modality_counts.items())),
        "dataset_source_distribution": dict(sorted(source_counts.items())),
        "language_distribution": dict(sorted(language_counts.items())),
        "missing_files": missing_files,
        "duplicate_files": [
            {"file_hash": file_hash, "sample_ids": sample_ids}
            for file_hash, sample_ids in sorted(find_duplicate_hashes(valid_records).items())
        ],
        "hash_mismatches": hash_mismatches,
        "missing_labels": missing_labels,
        "missing_provenance": missing_provenance,
        "missing_license": missing_license,
        "missing_consent": missing_consent,
        "not_consented": not_consented,
        "unsupported_formats": unsupported_formats,
        "split_overlap_warnings": overlaps,
        "privacy_note": (
            "Reports contain pseudonymous sample/identity tokens and no raw names, "
            "phone numbers, emails or addresses."
        ),
    }
    return report


def write_json_report(report: Mapping[str, Any], path: Path, *, overwrite: bool = False) -> Path:
    destination = Path(path).expanduser()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Report already exists: {destination}. Use --force to replace it.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8"
    )
    return destination


def _number(value: Any) -> int:
    return value if isinstance(value, int) else 0


def write_markdown_report(report: Mapping[str, Any], path: Path, *, overwrite: bool = False) -> Path:
    """Render the audit report as readable Markdown without raw PII."""

    destination = Path(path).expanduser()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Report already exists: {destination}. Use --force to replace it.")
    destination.parent.mkdir(parents=True, exist_ok=True)

    def distribution(title: str, data: Mapping[str, Any]) -> list[str]:
        lines = [f"## {title}", ""]
        if not data:
            lines.extend(["_None reported._", ""])
            return lines
        lines.extend(["| Value | Count |", "|---|---:|"])
        lines.extend(f"| `{key}` | {value} |" for key, value in sorted(data.items()))
        lines.append("")
        return lines

    lines: list[str] = [
        "# IndicDeepGuard dataset quality report",
        "",
        f"- Records read: {_number(report.get('total_records_read'))}",
        f"- Schema-valid records: {_number(report.get('valid_records'))}",
        f"- Invalid records: {_number(report.get('invalid_records'))}",
        "",
    ]
    lines.extend(distribution("Label distribution", report.get("label_distribution", {})))
    lines.extend(distribution("Modality distribution", report.get("modality_distribution", {})))
    lines.extend(
        distribution("Dataset source distribution", report.get("dataset_source_distribution", {}))
    )
    lines.extend(distribution("Language distribution", report.get("language_distribution", {})))

    sections = [
        ("Missing files", report.get("missing_files", [])),
        ("Duplicate files", report.get("duplicate_files", [])),
        ("Hash mismatches", report.get("hash_mismatches", [])),
        ("Missing labels", report.get("missing_labels", [])),
        ("Missing provenance", report.get("missing_provenance", [])),
        ("Missing licence", report.get("missing_license", [])),
        ("Missing consent", report.get("missing_consent", [])),
        ("Not consented", report.get("not_consented", [])),
        ("Unsupported formats", report.get("unsupported_formats", [])),
        ("Split overlap warnings", report.get("split_overlap_warnings", [])),
        ("Schema issues", report.get("schema_issues", [])),
    ]
    for title, items in sections:
        lines.extend([f"## {title}", ""])
        if not items:
            lines.extend(["_None reported._", ""])
            continue
        lines.extend(f"- `{json.dumps(item, sort_keys=True)}`" for item in items)
        lines.append("")

    lines.extend(
        [
            "## Privacy note",
            "",
            str(
                report.get(
                    "privacy_note",
                    "No raw personally identifying values are included in this report.",
                )
            ),
            "",
        ]
    )
    destination.write_text("\n".join(lines), encoding="utf-8")
    return destination


__all__ = [
    "audit_manifest",
    "record_split",
    "write_json_report",
    "write_markdown_report",
]
