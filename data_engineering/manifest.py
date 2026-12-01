"""Versioned JSONL dataset manifest and strict validation.

Every record must state its provenance explicitly. Unknown, unavailable and
not-applicable values use fixed sentinels instead of empty strings or guesses.
No field is inferred from a path, filename or folder name.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

SCHEMA_VERSION = "1.0"

UNKNOWN = "UNKNOWN"
UNAVAILABLE = "UNAVAILABLE"
NOT_APPLICABLE = "NOT_APPLICABLE"
SENTINELS = frozenset({UNKNOWN, UNAVAILABLE, NOT_APPLICABLE})

MANIFEST_FIELDS = (
    "schema_version",
    "sample_id",
    "file_path",
    "modality",
    "label",
    "manipulation_type",
    "dataset_source",
    "original_source_id",
    "identity_id",
    "speaker_id",
    "language",
    "dialect",
    "license",
    "consent_status",
    "collection_source",
    "split_group",
    "file_hash",
    "metadata",
)

MODALITIES = frozenset({"image", "video", "audio", "document", "multimodal"})
LABELS = frozenset({"real", "fake", UNKNOWN})
CONSENT_STATUSES = frozenset(
    {
        "CONSENTED",
        "NOT_CONSENTED",
        "PENDING",
        "NOT_APPLICABLE",
        "UNKNOWN",
        "UNAVAILABLE",
    }
)

_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")
_LANGUAGE_RE = re.compile(r"^[a-z]{2,3}(?:[-_][A-Za-z]{2,8})?$")
_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")

# Keys that must never appear in metadata: manifests should carry pseudonymous
# identifiers only, not raw personally identifying values or secrets.
_FORBIDDEN_METADATA_KEYS = re.compile(
    r"(^|_)(name|full_name|email|phone|mobile|address|aadhaar|passport|"
    r"password|secret|token|api_key)(_|$)",
    re.IGNORECASE,
)


class ManifestValidationError(ValueError):
    """Raised when one or more manifest records violate the schema."""


def is_sentinel(value: Any) -> bool:
    return isinstance(value, str) and value in SENTINELS


def opaque_id(value: Any) -> bool:
    return isinstance(value, str) and bool(_ID_RE.fullmatch(value))


def compute_file_hash(path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Return the SHA-256 hash of a file without loading it fully into memory."""

    file_path = Path(path).expanduser()
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def resolve_file_path(record: Mapping[str, Any], base_dir: Optional[Path]) -> Path:
    """Resolve a record's file path against a manifest/dataset base directory."""

    value = str(record["file_path"])
    path = Path(value).expanduser()
    if path.is_absolute() or base_dir is None:
        return path
    return Path(base_dir).expanduser() / path


def _require_nonempty_string(record: Mapping[str, Any], field: str, errors: list[str]) -> None:
    value = record.get(field)
    if not isinstance(value, str) or not value.strip():
        errors.append(f"{field}: expected a non-empty string, got {value!r}")
        return
    if "\x00" in value:
        errors.append(f"{field}: contains a null byte")


def _validate_metadata(metadata: Any, errors: list[str]) -> None:
    if not isinstance(metadata, dict):
        errors.append(f"metadata: expected an object, got {type(metadata).__name__}")
        return
    for key, value in metadata.items():
        if not isinstance(key, str) or not key.strip():
            errors.append(f"metadata: keys must be non-empty strings, got {key!r}")
            continue
        if _FORBIDDEN_METADATA_KEYS.search(key):
            errors.append(
                f"metadata.{key}: personally identifying or secret keys are not permitted"
            )
        try:
            json.dumps(value, allow_nan=False)
        except (TypeError, ValueError):
            errors.append(f"metadata.{key}: value is not JSON-serializable")


def validate_record(
    record: Mapping[str, Any], *, require_schema_version: bool = True
) -> dict[str, Any]:
    """Validate and return a normalized copy of one manifest record.

    Raises ``ManifestValidationError`` with all problems found in the record.
    """

    errors: list[str] = []

    if not isinstance(record, Mapping):
        raise ManifestValidationError(f"record must be a JSON object, got {type(record).__name__}")

    extra = sorted(set(record) - set(MANIFEST_FIELDS))
    if extra:
        errors.append(f"unexpected top-level fields: {extra}; put custom values in metadata")

    missing = [field for field in MANIFEST_FIELDS if field not in record]
    if missing:
        errors.append(f"missing required fields: {missing}")

    if require_schema_version and record.get("schema_version") != SCHEMA_VERSION:
        errors.append(
            f"schema_version: expected {SCHEMA_VERSION!r}, got {record.get('schema_version')!r}"
        )

    string_fields = [
        "sample_id",
        "file_path",
        "modality",
        "label",
        "manipulation_type",
        "dataset_source",
        "original_source_id",
        "identity_id",
        "speaker_id",
        "language",
        "dialect",
        "license",
        "consent_status",
        "collection_source",
        "split_group",
        "file_hash",
    ]
    for field in string_fields:
        if field in record:
            _require_nonempty_string(record, field, errors)

    if "sample_id" in record and not opaque_id(record.get("sample_id")):
        errors.append("sample_id: must be an opaque token matching [A-Za-z0-9_.:-]")

    if "modality" in record and record["modality"] not in MODALITIES:
        errors.append(
            f"modality: expected one of {sorted(MODALITIES)}, got {record['modality']!r}"
        )

    if "label" in record and record["label"] not in LABELS:
        errors.append(f"label: expected one of {sorted(LABELS)}, got {record['label']!r}")

    label = record.get("label")
    manipulation = record.get("manipulation_type")
    if label == "fake" and manipulation == NOT_APPLICABLE:
        errors.append("manipulation_type: cannot be NOT_APPLICABLE for a fake label")
    if label == "real" and manipulation not in {NOT_APPLICABLE, UNKNOWN, UNAVAILABLE}:
        errors.append(
            "manipulation_type: real samples must use NOT_APPLICABLE/UNKNOWN/UNAVAILABLE"
        )

    if "consent_status" in record and record["consent_status"] not in CONSENT_STATUSES:
        errors.append(
            "consent_status: expected one of "
            f"{sorted(CONSENT_STATUSES)}, got {record['consent_status']!r}"
        )

    for field in ("identity_id", "speaker_id"):
        value = record.get(field)
        if field in record and not is_sentinel(value) and not opaque_id(value):
            errors.append(
                f"{field}: use UNKNOWN/UNAVAILABLE/NOT_APPLICABLE or an opaque token; "
                "raw personal identifiers are not permitted"
            )

    for field in ("split_group", "original_source_id"):
        value = record.get(field)
        if field in record and not is_sentinel(value) and not opaque_id(value):
            errors.append(f"{field}: must be an opaque token or an explicit sentinel")

    language = record.get("language")
    if "language" in record and not is_sentinel(language):
        if not isinstance(language, str) or not _LANGUAGE_RE.fullmatch(language):
            errors.append(
                f"language: expected a lowercase language code or explicit sentinel, got {language!r}"
            )

    file_hash = record.get("file_hash")
    if "file_hash" in record and not is_sentinel(file_hash):
        if not isinstance(file_hash, str) or not _SHA256_RE.fullmatch(file_hash):
            errors.append("file_hash: expected a lowercase 64-character SHA-256 or explicit sentinel")

    if "metadata" in record:
        _validate_metadata(record["metadata"], errors)

    if errors:
        sample_id = record.get("sample_id", "<unknown>")
        joined = "\n  - ".join(errors)
        raise ManifestValidationError(f"Invalid manifest record {sample_id!r}:\n  - {joined}")

    return dict(record)


def validate_records(
    records: Iterable[Mapping[str, Any]], *, require_unique_sample_ids: bool = True
) -> list[dict[str, Any]]:
    """Validate all records and optionally enforce unique sample IDs."""

    normalized: list[dict[str, Any]] = []
    seen: dict[str, int] = {}
    for index, record in enumerate(records, start=1):
        try:
            normalized.append(validate_record(record))
        except ManifestValidationError as exc:
            raise ManifestValidationError(f"Record {index}: {exc}") from exc
        sample_id = record["sample_id"]
        if require_unique_sample_ids and sample_id in seen:
            raise ManifestValidationError(
                f"Duplicate sample_id {sample_id!r} at records {seen[sample_id]} and {index}"
            )
        seen[sample_id] = index
    return normalized


def read_manifest(path: Path) -> list[dict[str, Any]]:
    """Read JSONL without validation (useful for reporting invalid records)."""

    manifest_path = Path(path).expanduser()
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    records: list[dict[str, Any]] = []
    with manifest_path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                parsed = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ManifestValidationError(
                    f"{manifest_path}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(parsed, dict):
                raise ManifestValidationError(
                    f"{manifest_path}:{line_number}: each line must be a JSON object"
                )
            records.append(parsed)
    return records


def load_manifest(path: Path, *, base_dir: Optional[Path] = None) -> list[dict[str, Any]]:
    """Read and strictly validate a manifest; optionally verify file existence."""

    manifest_path = Path(path).expanduser()
    records = validate_records(read_manifest(manifest_path))
    active_base = base_dir if base_dir is not None else manifest_path.parent
    missing: list[str] = []
    for record in records:
        if not resolve_file_path(record, active_base).is_file():
            missing.append(str(record["sample_id"]))
    if missing:
        raise FileNotFoundError(f"Manifest references missing files: {missing[:10]}")
    return records


def write_manifest(
    records: Iterable[Mapping[str, Any]], path: Path, *, overwrite: bool = False
) -> Path:
    """Validate and write a versioned JSONL manifest atomically-ish."""

    normalized = validate_records(records)
    destination = Path(path).expanduser()
    if destination.exists() and not overwrite:
        raise FileExistsError(f"Manifest already exists: {destination}. Use --force to replace it.")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        for record in normalized:
            handle.write(json.dumps(record, sort_keys=True, ensure_ascii=False) + "\n")
    temporary.replace(destination)
    return destination


__all__ = [
    "CONSENT_STATUSES",
    "LABELS",
    "MANIFEST_FIELDS",
    "MODALITIES",
    "NOT_APPLICABLE",
    "SCHEMA_VERSION",
    "SENTINELS",
    "UNAVAILABLE",
    "UNKNOWN",
    "ManifestValidationError",
    "compute_file_hash",
    "is_sentinel",
    "load_manifest",
    "opaque_id",
    "read_manifest",
    "resolve_file_path",
    "validate_record",
    "validate_records",
    "write_manifest",
]
