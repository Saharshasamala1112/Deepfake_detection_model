"""Read-only ForgeryNet discovery and annotation adapter.

ForgeryNet is a large image/video face-forgery benchmark documented by its
official project page, GitHub repository, paper (arXiv:2103.05630) and the
OpenDataLab catalogue entry. This module never downloads data, accepts terms,
creates accounts, contacts owners, infers consent or manufactures labels.

The adapter only maps a local copy when the caller supplies:

* an explicit local root, an environment variable or registry path;
* a caller-supplied checksum manifest that verifies the files in that root;
* explicit owner annotations that reference the official annotation list line
  for every sample; and
* a version, licence, consent and provenance statement for every sample.

Absence or ambiguity is reported as a blocker, never repaired.
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any, Mapping, Optional

from ..manifest import (
    NOT_APPLICABLE,
    UNKNOWN,
    ManifestValidationError,
    compute_file_hash,
    is_sentinel,
    opaque_id,
    validate_record,
)
from ..registry import find_entry_for_source, get_entry, load_registry
from . import AdapterResult, AdapterSpec, DatasetAdapter, StubDatasetAdapter

ENV_ROOT = "INDICDEEPGUARD_FORGERYNET_ROOT"
DATASET_SOURCE = "forgerynet"
DATASET_ID = "forgerynet"
SCHEMA_VERSION = "1.0"

STATE_NOT_CONFIGURED = "NOT_CONFIGURED"
STATE_NOT_PRESENT = "NOT_PRESENT"
STATE_GOVERNANCE_BLOCKED = "PRESENT_GOVERNANCE_BLOCKED"
STATE_INTEGRITY_BLOCKED = "PRESENT_INTEGRITY_BLOCKED"
STATE_RESEARCH_ELIGIBLE = "PRESENT_RESEARCH_ELIGIBLE"
STATE_ACCESS_PENDING = "ACCESS_PENDING"
STATE_ACCESS_DENIED = "ACCESS_DENIED"

# Reported whenever no local dataset exists: no configured root, an absent
# configured path, or access evidence recorded without any local copy.
DATASET_NOT_PRESENT_FINDING = "BLOCKED — DATASET_NOT_PRESENT"

DISCOVERY_STATES = frozenset(
    {
        STATE_NOT_CONFIGURED,
        STATE_NOT_PRESENT,
        STATE_GOVERNANCE_BLOCKED,
        STATE_INTEGRITY_BLOCKED,
        STATE_RESEARCH_ELIGIBLE,
        STATE_ACCESS_PENDING,
        STATE_ACCESS_DENIED,
    }
)

SPLIT_DIRECTORY_ALIASES = {
    "train": ("train", "training"),
    "val": ("val", "validation", "valid"),
    "test": ("test", "public_test", "publictest"),
}
MEDIA_DIRECTORIES = ("images", "videos")
LIST_SUFFIXES = {".txt", ".csv", ".json", ".jsonl"}

_ACCESS_STATUSES = frozenset({"PENDING", "DENIED", "GRANTED"})
_ACCESS_FIELDS = frozenset(
    {
        "status",
        "evidence_id",
        "source_url",
        "recorded_by",
        "recorded_at_utc",
        "permitted_use",
        "notes",
    }
)

_OFFICIAL_URLS = frozenset(
    {
        "https://yinanhe.github.io/projects/forgerynet",
        "https://github.com/yinanhe/ForgeryNet",
        "https://opendatalab.com/OpenDataLab/ForgeryNet",
        "https://arxiv.org/abs/2103.05630",
    }
)

_ALLOWED_ANNOTATION_FIELDS = frozenset(
    {
        "file_path",
        "relative_path",
        "modality",
        "label",
        "official_binary_label",
        "official_triple_label",
        "official_16cls_label",
        "manipulation_type",
        "identity_id",
        "source_video_id",
        "original_source_id",
        "split_assignment",
        "split_group",
        "license",
        "consent_status",
        "collection_source",
        "dataset_version",
        "annotation_provenance",
        "official_annotation_file",
        "official_annotation_line",
        "official_filename",
        "metadata",
    }
)
_REQUIRED_ANNOTATION_FIELDS = (
    "modality",
    "label",
    "official_binary_label",
    "official_triple_label",
    "official_16cls_label",
    "manipulation_type",
    "identity_id",
    "original_source_id",
    "split_assignment",
    "split_group",
    "license",
    "consent_status",
    "collection_source",
    "dataset_version",
    "annotation_provenance",
    "official_annotation_file",
    "official_annotation_line",
)

_LABEL_SOURCE = "owner_annotation_traceable_to_official_list_line"

_ALLOWED_AUTHORIZATION_FIELDS = frozenset(
    {
        "evidence_id",
        "source_url",
        "terms_url",
        "accepted_by",
        "accepted_at_utc",
        "permitted_use",
        "local_copy_recorded",
        "software_test_only",
        "notes",
    }
)

FORGERYNET_SPEC = AdapterSpec(
    name=DATASET_ID,
    modality="image/video",
    expected_layout=(
        "<root>/<Train|Training|Validation|Test>/<images|videos>/... plus official "
        "train/val/test list files and a caller-supplied sha256/md5 integrity manifest"
    ),
    access_notes=(
        "Official sources describe public training/validation downloads and restrict "
        "use to non-commercial research and education. This adapter performs no "
        "download, account creation, terms acceptance or owner contact."
    ),
    required_metadata=_REQUIRED_ANNOTATION_FIELDS,
)


def _candidate_roots(
    explicit_root: Optional[Path],
    *,
    environ: Optional[Mapping[str, str]],
    registry: Optional[Mapping[str, Any]],
) -> list[dict[str, str]]:
    active_env = dict(environ if environ is not None else os.environ)
    active_registry = registry if registry is not None else load_registry()
    candidates: list[dict[str, str]] = []
    if explicit_root is not None:
        candidates.append(
            {"source": "explicit_root", "path": str(Path(explicit_root).expanduser())}
        )
    env_value = active_env.get(ENV_ROOT)
    if env_value and env_value.strip():
        candidates.append(
            {"source": "environment", "path": str(Path(env_value).expanduser())}
        )
    entry = next(
        (item for item in active_registry.get("datasets", []) if item.get("id") == DATASET_ID),
        {},
    )
    for path in entry.get("local_availability", {}).get("paths", []) or []:
        candidates.append({"source": "registry", "path": str(Path(path).expanduser())})
    return candidates


def _split_dirs(root: Path) -> list[Path]:
    found: list[Path] = []
    for child in sorted(root.iterdir()):
        if child.is_dir() and child.name.lower() in {
            alias for aliases in SPLIT_DIRECTORY_ALIASES.values() for alias in aliases
        }:
            found.append(child)
    return found


def _list_files(root: Path, split_dirs: list[Path]) -> list[Path]:
    found: list[Path] = []
    for directory in [root, *split_dirs]:
        for child in sorted(directory.iterdir()):
            if (
                child.is_file()
                and child.suffix.lower() in LIST_SUFFIXES
                and "list" in child.name.lower()
            ):
                found.append(child)
    return found


def _layout_errors(root: Path) -> tuple[list[str], dict[str, Any]]:
    errors: list[str] = []
    splits = _split_dirs(root)
    if not splits:
        errors.append(
            "expected official split directories among "
            + ", ".join(
                sorted(alias for aliases in SPLIT_DIRECTORY_ALIASES.values() for alias in aliases)
            )
        )
    media: list[str] = []
    for split in splits:
        for name in MEDIA_DIRECTORIES:
            candidate = split / name
            if candidate.is_dir():
                media.append(f"{split.name}/{name}")
    if not media:
        errors.append("expected an images/ or videos/ directory inside a split directory")
    lists = _list_files(root, splits)
    if not lists:
        errors.append(
            "expected at least one official *list* annotation file at the root or in a "
            "split directory"
        )
    return errors, {
        "split_directories": [path.name for path in splits],
        "media_directories": media,
        "official_list_files": [path.name for path in lists],
    }


def _safe_relative(reference: Any, *, field: str) -> str:
    if not isinstance(reference, str) or not reference.strip():
        raise ValueError(f"{field} must be a non-empty relative path")
    clean = reference.replace("\\", "/")
    if clean.startswith("/") or Path(clean).is_absolute() or ".." in Path(clean).parts:
        raise ValueError(f"{field} must be a safe relative path")
    while clean.startswith("./"):
        clean = clean[2:]
    if not clean or ".." in Path(clean).parts:
        raise ValueError(f"{field} must be a safe relative path")
    return clean


def _verify_integrity(root: Path, integrity_path: Optional[Path]) -> dict[str, Any]:
    if integrity_path is None:
        return {
            "status": "UNVERIFIED",
            "checked_files": 0,
            "errors": [
                "no caller-supplied integrity manifest; file hashes cannot be compared "
                "with authoritative checksum evidence"
            ],
        }
    path = Path(integrity_path).expanduser()
    if not path.is_file():
        return {
            "status": "INVALID",
            "checked_files": 0,
            "errors": [f"integrity manifest not found: {path}"],
        }
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        return {
            "status": "INVALID",
            "checked_files": 0,
            "errors": [f"{path}: invalid or unreadable JSON: {exc}"],
        }
    if not isinstance(payload, Mapping):
        return {
            "status": "INVALID",
            "checked_files": 0,
            "errors": [f"{path}: expected a JSON object"],
        }
    algorithm = str(payload.get("algorithm", "")).lower()
    files = payload.get("files")
    if algorithm not in {"sha256", "md5"}:
        return {
            "status": "INVALID",
            "checked_files": 0,
            "errors": [f"{path}: algorithm must be 'sha256' or 'md5'"],
        }
    if not isinstance(files, Mapping) or not files:
        return {
            "status": "INVALID",
            "checked_files": 0,
            "errors": [f"{path}: files must be a non-empty object"],
        }

    errors: list[str] = []
    checked = 0
    mismatches: list[str] = []
    root_resolved = root.resolve()
    for reference, expected in sorted(files.items()):
        try:
            relative = _safe_relative(reference, field="integrity file path")
        except ValueError as exc:
            errors.append(str(exc))
            continue
        target = (root / relative).resolve()
        if target != root_resolved and root_resolved not in target.parents:
            errors.append(f"{relative}: resolves outside the explicit root")
            continue
        if not target.is_file():
            errors.append(f"{relative}: file missing")
            continue
        if not isinstance(expected, str) or not expected.strip():
            errors.append(f"{relative}: expected checksum must be a non-empty string")
            continue
        digest = hashlib.md5() if algorithm == "md5" else hashlib.sha256()
        try:
            with target.open("rb") as handle:
                for chunk in iter(lambda: handle.read(1024 * 1024), b""):
                    digest.update(chunk)
        except OSError as exc:
            errors.append(f"{relative}: could not read file: {exc}")
            continue
        checked += 1
        if digest.hexdigest().lower() != expected.strip().lower():
            mismatches.append(relative)

    if mismatches:
        errors.append(f"checksum mismatches: {mismatches}")
    status = "VERIFIED" if checked and not errors else "MISMATCH" if mismatches else "INVALID"
    return {
        "status": status,
        "algorithm": algorithm,
        "manifest_path": str(path.resolve()),
        "checked_files": checked,
        "mismatched_files": mismatches,
        "errors": errors,
    }


def _load_access_evidence(path: Optional[Path]) -> dict[str, Any]:
    if path is None:
        return {
            "status": "NOT_RECORDED",
            "note": (
                "No access/authorization evidence was supplied. This module never "
                "requests access or accepts terms."
            ),
        }
    evidence_file = Path(path).expanduser()
    if not evidence_file.is_file():
        raise ValueError(f"access evidence file not found: {evidence_file}")
    try:
        payload = json.loads(evidence_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        raise ValueError(f"access evidence is not valid JSON: {exc}") from exc
    if not isinstance(payload, Mapping):
        raise ValueError("access evidence must be a JSON object")
    unsupported = sorted(set(payload) - _ACCESS_FIELDS)
    if unsupported:
        raise ValueError(f"access evidence has unsupported fields: {unsupported}")
    status = str(payload.get("status", "")).upper()
    if status not in _ACCESS_STATUSES:
        raise ValueError(f"access evidence status must be one of {sorted(_ACCESS_STATUSES)}")
    source_url = payload.get("source_url")
    if source_url not in _OFFICIAL_URLS:
        raise ValueError(
            "access evidence source_url must be one of the four documented official URLs"
        )
    for field in ("evidence_id", "recorded_by"):
        value = payload.get(field)
        if not opaque_id(value):
            raise ValueError(f"access evidence {field} must be an opaque identifier")
    summary = {
        name: payload.get(name)
        for name in _ACCESS_FIELDS
        if name in payload
    }
    summary["status"] = status
    summary["note"] = (
        "Caller-supplied access evidence only. It is not verified against the dataset "
        "owner and does not create a TrainingAuthorization."
    )
    return summary


def load_authorization_evidence(path: Optional[Path]) -> dict[str, Any]:
    """Load caller-supplied authorization evidence without accepting anything."""

    if path is None:
        return {
            "status": "NOT_SUPPLIED",
            "note": (
                "No owner-supplied authorization evidence; registry and training gates "
                "remain BLOCKED."
            ),
        }
    evidence_file = Path(path).expanduser()
    if not evidence_file.is_file():
        return {"status": "INVALID", "errors": [f"file not found: {evidence_file}"]}
    try:
        payload = json.loads(evidence_file.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        return {"status": "INVALID", "errors": [f"invalid JSON: {exc}"]}
    if not isinstance(payload, dict):
        return {"status": "INVALID", "errors": ["authorization evidence must be a JSON object"]}
    summary = {
        name: value
        for name, value in payload.items()
        if name in _ALLOWED_AUTHORIZATION_FIELDS
    }
    unsupported = sorted(set(payload) - _ALLOWED_AUTHORIZATION_FIELDS)
    required = ("evidence_id", "source_url", "accepted_by", "permitted_use")
    missing = [
        name
        for name in required
        if name not in summary
        or summary.get(name) is None
        or is_sentinel(summary.get(name))
        or (isinstance(summary.get(name), str) and not summary[name].strip())
    ]
    if summary.get("source_url") not in _OFFICIAL_URLS:
        unsupported.append("source_url must be a documented official ForgeryNet URL")
    if unsupported:
        status = "INVALID"
    elif summary.get("software_test_only") is True:
        status = "SOFTWARE_TEST_ONLY"
    elif missing:
        status = "INCOMPLETE"
    else:
        status = "SUPPLIED_NOT_ACCEPTED_BY_AGENT"
    summary.update(
        {
            "status": status,
            "missing_fields": missing,
            "unsupported_fields": unsupported,
            "note": (
                "Owner-supplied evidence only. This workflow does not accept terms, "
                "verify ownership or grant research permission."
            ),
        }
    )
    return summary


def _governance_state(entry: Mapping[str, Any]) -> dict[str, Any]:
    blockers: list[str] = []
    if entry.get("status") == "BLOCKED":
        blockers.append(str(entry.get("blocking_reason") or "registry status is BLOCKED"))
    if entry.get("local_availability", {}).get("status") != "PRESENT":
        blockers.append("no verified local copy is registered")
    if str(entry.get("licence", {}).get("status", "")) in {"UNVERIFIED", ""}:
        blockers.append("licence/terms are UNVERIFIED")
    if entry.get("licence", {}).get("accepted") is not True:
        blockers.append("dataset terms have not been recorded by the data owner")
    if entry.get("research_use", {}).get("allowed") is not True:
        blockers.append(
            str(entry.get("research_use", {}).get("reason") or "research use is not allowed")
        )
    access_status = str(entry.get("access", {}).get("status", ""))
    if access_status in {"DENIED", "BLOCKED"}:
        blockers.append(f"registry access status is {access_status}")
    return {"blockers": blockers, "ready": not blockers}


def discover_forgerynet_root(
    explicit_root: Optional[Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    registry: Optional[Mapping[str, Any]] = None,
    integrity_path: Optional[Path] = None,
    access_evidence_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Report one of the Phase 3G.4 ForgeryNet readiness states.

    Discovery is limited to an explicit argument, ``INDICDEEPGUARD_FORGERYNET_ROOT``
    and registry paths. It never searches the filesystem broadly. A local copy is
    ``PRESENT_RESEARCH_ELIGIBLE`` only when its layout and caller-supplied checksum
    manifest verify and the registry does not block research use. That state is an
    integration-readiness state, not a licence acceptance or training approval.
    """

    active_registry = registry if registry is not None else load_registry()
    try:
        entry = get_entry(active_registry, DATASET_ID)
    except KeyError:
        entry = {}
    governance = _governance_state(entry)
    access = _load_access_evidence(access_evidence_path)
    candidates = _candidate_roots(
        explicit_root, environ=environ, registry=active_registry
    )
    if access["status"] in {"DENIED", "PENDING"}:
        local_present = any(
            Path(candidate["path"]).expanduser().exists() for candidate in candidates
        )
        access_report: dict[str, Any] = {
            "status": (
                STATE_ACCESS_DENIED
                if access["status"] == "DENIED"
                else STATE_ACCESS_PENDING
            ),
            "root": None,
            "configured": bool(candidates),
            "access_evidence": access,
            "search_scope": "explicit argument, environment variable and registry paths only",
        }
        if not local_present:
            access_report["finding"] = DATASET_NOT_PRESENT_FINDING
        return access_report

    if not candidates:
        return {
            "status": STATE_NOT_CONFIGURED,
            "root": None,
            "configured": False,
            "access_evidence": access,
            "finding": DATASET_NOT_PRESENT_FINDING,
            "governance_blockers": list(governance["blockers"]),
            "errors": [
                f"No ForgeryNet root is configured. Supply --root or set {ENV_ROOT}; "
                "registry paths are empty."
            ],
            "search_scope": "explicit argument, environment variable and registry paths only",
        }

    examined: list[dict[str, Any]] = []
    integrity_blocked: list[dict[str, Any]] = []
    governance_blocked: list[dict[str, Any]] = []
    eligible: list[dict[str, Any]] = []

    for candidate in candidates:
        path = Path(candidate["path"]).expanduser()
        if not path.exists():
            examined.append({**candidate, "result": STATE_NOT_PRESENT})
            continue
        if not path.is_dir():
            integrity_blocked.append(
                {
                    **candidate,
                    "result": STATE_INTEGRITY_BLOCKED,
                    "errors": ["configured path is not a directory"],
                }
            )
            continue
        layout_errors, layout = _layout_errors(path)
        if layout_errors:
            integrity_blocked.append(
                {
                    **candidate,
                    "result": STATE_INTEGRITY_BLOCKED,
                    "layout": layout,
                    "errors": layout_errors,
                }
            )
            continue
        integrity = _verify_integrity(path, integrity_path)
        if integrity["status"] != "VERIFIED":
            integrity_blocked.append(
                {
                    **candidate,
                    "result": STATE_INTEGRITY_BLOCKED,
                    "root": str(path.resolve()),
                    "layout": layout,
                    "integrity": integrity,
                    "errors": integrity["errors"],
                }
            )
            continue
        record = {
            **candidate,
            "root": str(path.resolve()),
            "layout": layout,
            "integrity": integrity,
            "access_evidence": access,
        }
        if governance["ready"]:
            eligible.append({**record, "result": STATE_RESEARCH_ELIGIBLE})
        else:
            governance_blocked.append(
                {
                    **record,
                    "result": STATE_GOVERNANCE_BLOCKED,
                    "governance_blockers": list(governance["blockers"]),
                    "errors": list(governance["blockers"]),
                }
            )

    base = {
        "configured": True,
        "examined": examined + integrity_blocked + governance_blocked + eligible,
        "governance_blockers": list(governance["blockers"]),
        "access_evidence": access,
        "search_scope": "explicit argument, environment variable and registry paths only",
    }
    for status, bucket in (
        (STATE_RESEARCH_ELIGIBLE, eligible),
        (STATE_GOVERNANCE_BLOCKED, governance_blocked),
        (STATE_INTEGRITY_BLOCKED, integrity_blocked),
    ):
        if bucket:
            selected = bucket[0]
            return {
                **base,
                **selected,
                "status": status,
                "root": selected.get("root"),
                "errors": selected.get("errors", []),
            }
    return {
        **base,
        "status": STATE_NOT_PRESENT,
        "root": None,
        "finding": DATASET_NOT_PRESENT_FINDING,
        "errors": [
            f"Configured paths do not exist. Supply --root or set {ENV_ROOT}."
        ],
    }


def _normalize_label(value: Any) -> tuple[Optional[str], Any]:
    if not isinstance(value, str):
        return None, value
    normalized = value.strip().lower()
    return (normalized if normalized in {"real", "fake"} else None), value


def _label_from_binary(value: Any) -> Optional[str]:
    if not isinstance(value, str):
        return None
    normalized = value.strip().upper()
    if normalized in {"0", "REAL", "REAL_0"}:
        return "real"
    if normalized in {"1", "FAKE", "FAKE_1"}:
        return "fake"
    return None


def _pick_path(item: Mapping[str, Any]) -> Optional[str]:
    if isinstance(item.get("file_path"), str):
        return item["file_path"]
    if isinstance(item.get("relative_path"), str):
        return item["relative_path"]
    return None


def _load_annotations(path: Optional[Path]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    if path is None:
        return {}, ["annotation file is required; no labels, groups or consent were inferred"]
    annotation_file = Path(path).expanduser()
    if not annotation_file.is_file():
        return {}, [f"annotation file not found: {annotation_file}"]
    raw_items: list[Mapping[str, Any]] = []
    path_conflicts: list[str] = []
    try:
        if annotation_file.suffix.lower() == ".jsonl":
            for line_number, line in enumerate(
                annotation_file.read_text(encoding="utf-8").splitlines(), start=1
            ):
                if not line.strip():
                    continue
                parsed = json.loads(line)
                if not isinstance(parsed, dict):
                    raise ManifestValidationError(
                        f"{annotation_file}:{line_number}: expected a JSON object"
                    )
                raw_items.append(parsed)
        else:
            parsed_file = json.loads(annotation_file.read_text(encoding="utf-8"))
            if isinstance(parsed_file, dict):
                for key, value in parsed_file.items():
                    if not isinstance(value, dict):
                        continue
                    for field in ("file_path", "relative_path"):
                        if field in value and value[field] != key:
                            path_conflicts.append(
                                f"annotation key {key!r} disagrees with {field}"
                            )
                    raw_items.append({**value, "file_path": key})
            elif isinstance(parsed_file, list):
                raw_items = [item for item in parsed_file if isinstance(item, dict)]
            else:
                raise ManifestValidationError(
                    f"{annotation_file}: expected a JSON object, JSONL or list of objects"
                )
    except json.JSONDecodeError as exc:
        return {}, [f"{annotation_file}: invalid JSON: {exc.msg}"]
    except ManifestValidationError as exc:
        return {}, [str(exc)]

    by_path: dict[str, dict[str, Any]] = {}
    errors: list[str] = list(path_conflicts)
    for index, item in enumerate(raw_items, start=1):
        raw_path = _pick_path(item)
        if not isinstance(raw_path, str) or not raw_path.strip():
            errors.append(f"annotation {index} needs a file_path/relative_path")
            continue
        if "file_path" in item and "relative_path" in item:
            try:
                if _safe_relative(item["file_path"], field="file_path") != _safe_relative(
                    item["relative_path"], field="relative_path"
                ):
                    errors.append(f"annotation {index}: file_path and relative_path disagree")
                    continue
            except ValueError as exc:
                errors.append(f"annotation {index}: {exc}")
                continue
        try:
            key = _safe_relative(raw_path, field="file_path")
        except ValueError as exc:
            errors.append(f"annotation {index}: {exc}")
            continue
        if key in by_path:
            errors.append(f"duplicate annotation for {key}")
            continue
        unsupported = sorted(set(item) - _ALLOWED_ANNOTATION_FIELDS)
        if unsupported:
            errors.append(f"annotation {index}: unsupported fields {unsupported}; rejected")
            continue
        by_path[key] = {
            name: value for name, value in item.items() if name in _ALLOWED_ANNOTATION_FIELDS
        }
    return by_path, errors


def _annotation_missing(field: str, value: Any) -> bool:
    if value is None:
        return True
    if field in {"consent_status", "manipulation_type"} and value == NOT_APPLICABLE:
        return False
    return is_sentinel(value)


def _check_official_line(
    root: Path,
    relative: str,
    annotation: Mapping[str, Any],
    *,
    modality: str,
) -> Optional[str]:
    try:
        annotation_file = _safe_relative(
            annotation.get("official_annotation_file"),
            field="official_annotation_file",
        )
    except ValueError as exc:
        return str(exc)
    if "list" not in Path(annotation_file).name.lower():
        return "official_annotation_file must be a documented *list* file"
    path = (root / annotation_file).resolve()
    root_resolved = root.resolve()
    if path != root_resolved and root_resolved not in path.parents:
        return "official_annotation_file resolves outside the explicit root"
    if not path.is_file():
        return f"official annotation file is missing: {annotation_file}"
    line_number = annotation.get("official_annotation_line")
    if not isinstance(line_number, int) or isinstance(line_number, bool) or line_number < 1:
        return "official_annotation_line must be a positive integer"
    try:
        lines = path.read_text(encoding="utf-8", errors="strict").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        return f"could not read official annotation file: {exc}"
    if line_number > len(lines):
        return (
            f"official_annotation_line {line_number} exceeds {len(lines)} lines in "
            f"{annotation_file}"
        )
    tokens = lines[line_number - 1].split()
    if len(tokens) < 4:
        return "official annotation line does not contain a filename and three labels"
    name_token = tokens[0] if modality == "image" else tokens[1] if len(tokens) >= 5 else ""
    expected_name = Path(relative).name
    if Path(name_token.replace("\\", "/")).name != expected_name:
        return (
            f"official annotation line names {name_token!r}, not the annotated file "
            f"{expected_name!r}"
        )
    observed = tokens[-3:]
    declared = [
        str(annotation.get("official_binary_label")),
        str(annotation.get("official_triple_label")),
        str(annotation.get("official_16cls_label")),
    ]
    if observed != declared:
        return (
            f"official annotation labels {observed} do not match the declared labels "
            f"{declared}"
        )
    return None


class ForgeryNetAdapter(StubDatasetAdapter):
    """Map an explicitly annotated, integrity-verified local ForgeryNet copy."""

    availability = "BLOCKED_NOT_AVAILABLE"

    def __init__(self, spec: AdapterSpec = FORGERYNET_SPEC) -> None:
        super().__init__(spec)
        self.modalities = ("image", "video")

    def detect(self, root: Optional[Path]) -> bool:
        if root is None:
            return False
        path = Path(root).expanduser()
        if not path.is_dir():
            return False
        errors, _ = _layout_errors(path)
        return not errors

    def discover(
        self,
        root: Optional[Path],
        *,
        base_dir: Optional[Path] = None,
        annotation_path: Optional[Path] = None,
        **options: Any,
    ) -> AdapterResult:
        active_environ = (
            {ENV_ROOT: str(options["environment_root"])}
            if options.get("environment_root")
            else None
        )
        registry = load_registry()
        discovery = discover_forgerynet_root(
            root,
            environ=active_environ,
            registry=registry,
            integrity_path=(
                Path(options["integrity_path"]) if options.get("integrity_path") else None
            ),
            access_evidence_path=(
                Path(options["access_evidence_path"])
                if options.get("access_evidence_path")
                else None
            ),
        )
        result = AdapterResult(dataset=self.name, status="BLOCKED")
        result.details["discovery"] = discovery
        if discovery["status"] in {
            STATE_NOT_CONFIGURED,
            STATE_NOT_PRESENT,
            STATE_ACCESS_PENDING,
            STATE_ACCESS_DENIED,
            STATE_INTEGRITY_BLOCKED,
        }:
            result.errors.extend(discovery.get("errors", []))
            return result

        active_root = Path(discovery["root"])
        if discovery["status"] == STATE_GOVERNANCE_BLOCKED:
            result.warnings.extend(discovery.get("governance_blockers", []))

        dataset_source = str(options.get("dataset_source", DATASET_SOURCE))
        if is_sentinel(dataset_source) or find_entry_for_source(registry, dataset_source) is None:
            result.errors.append(
                f"dataset_source {dataset_source!r} does not match a registry entry; "
                "no invented dataset identity is allowed"
            )
            return result

        authorization = load_authorization_evidence(
            Path(options["authorization_path"]) if options.get("authorization_path") else None
        )
        result.details["authorization_evidence"] = authorization
        if authorization.get("status") == "SOFTWARE_TEST_ONLY":
            result.warnings.append(
                "Authorization evidence is marked SOFTWARE_TEST_ONLY; it can never support research use."
            )

        annotations, annotation_errors = _load_annotations(annotation_path)
        result.errors.extend(annotation_errors)
        if annotation_errors:
            return result

        declared_version = options.get("dataset_version")
        if declared_version is not None and (
            not isinstance(declared_version, str) or not opaque_id(declared_version)
        ):
            result.errors.append("dataset_version must be an opaque identifier token")
            return result

        records: list[dict[str, Any]] = []
        used_annotations: set[str] = set()
        versions: set[str] = set()
        modalities: dict[str, int] = {}
        labels: dict[str, int] = {}
        methods: dict[str, int] = {}
        groups: set[str] = set()

        for relative in sorted(annotations):
            annotation = annotations[relative]
            used_annotations.add(relative)
            missing = [
                name
                for name in _REQUIRED_ANNOTATION_FIELDS
                if _annotation_missing(name, annotation.get(name))
            ]
            if missing:
                result.errors.append(
                    f"{relative}: missing annotation fields {missing}; sample skipped"
                )
                continue

            modality = str(annotation["modality"]).strip().lower()
            if modality not in {"image", "video"}:
                result.errors.append(
                    f"{relative}: modality must be image or video; sample skipped"
                )
                continue
            if modality == "video" and _annotation_missing(
                "source_video_id", annotation.get("source_video_id")
            ):
                result.errors.append(
                    f"{relative}: video samples require an explicit source_video_id; skipped"
                )
                continue

            label, raw_label = _normalize_label(annotation["label"])
            binary_label = _label_from_binary(annotation.get("official_binary_label"))
            if label is None or binary_label is None:
                result.errors.append(
                    f"{relative}: label and official_binary_label must resolve to REAL or FAKE; "
                    "sample skipped"
                )
                continue
            if label != binary_label:
                result.errors.append(
                    f"{relative}: label {annotation['label']!r} conflicts with official "
                    f"binary label {annotation['official_binary_label']!r}; sample skipped"
                )
                continue

            method = str(annotation["manipulation_type"])
            if label == "real" and method != NOT_APPLICABLE:
                result.errors.append(
                    f"{relative}: real samples require manipulation_type=NOT_APPLICABLE; skipped"
                )
                continue
            if label == "fake" and (is_sentinel(method) or not opaque_id(method)):
                result.errors.append(
                    f"{relative}: fake samples require an explicit opaque manipulation_type; "
                    "sample skipped"
                )
                continue

            line_error = _check_official_line(
                active_root, relative, annotation, modality=modality
            )
            if line_error is not None:
                result.errors.append(f"{relative}: {line_error}; sample skipped")
                continue

            version = str(annotation["dataset_version"])
            if declared_version is not None and version != declared_version:
                result.errors.append(
                    f"{relative}: dataset_version {version!r} conflicts with declared "
                    f"{declared_version!r}; sample skipped"
                )
                continue
            if not opaque_id(version):
                result.errors.append(
                    f"{relative}: dataset_version must be an opaque identifier token; skipped"
                )
                continue

            source_path = active_root / relative
            if not source_path.is_file():
                result.errors.append(f"{relative}: referenced media file is missing; skipped")
                continue
            try:
                file_hash = compute_file_hash(source_path)
            except OSError as exc:
                result.errors.append(f"{relative}: could not hash file: {exc}")
                continue

            extra_metadata = annotation.get("metadata", {})
            if not isinstance(extra_metadata, dict):
                result.errors.append(f"{relative}: annotation metadata must be an object")
                continue
            controlled_keys = frozenset(
                {
                    "adapter",
                    "label_source",
                    "relative_path",
                    "official_annotation_file",
                    "official_annotation_line",
                    "official_filename",
                    "official_binary_label",
                    "official_triple_label",
                    "official_16cls_label",
                    "split_assignment",
                    "source_video_id",
                    "annotation_provenance",
                    "dataset_version",
                    "base_dir",
                }
            )
            conflicting = sorted(controlled_keys.intersection(extra_metadata))
            if conflicting:
                result.errors.append(
                    f"{relative}: annotation metadata cannot override controlled fields "
                    f"{conflicting}; sample skipped"
                )
                continue

            metadata: dict[str, Any] = {
                **extra_metadata,
                "adapter": self.name,
                "label_source": _LABEL_SOURCE,
                "relative_path": relative,
                "official_annotation_file": str(annotation["official_annotation_file"]),
                "official_annotation_line": int(annotation["official_annotation_line"]),
                "official_filename": Path(relative).name,
                "official_binary_label": str(annotation["official_binary_label"]),
                "official_triple_label": str(annotation["official_triple_label"]),
                "official_16cls_label": str(annotation["official_16cls_label"]),
                "split_assignment": str(annotation["split_assignment"]),
                "source_video_id": str(annotation.get("source_video_id", NOT_APPLICABLE)),
                "annotation_provenance": str(annotation["annotation_provenance"]),
                "dataset_version": version,
            }
            if options.get("base_dir", base_dir) is not None:
                metadata["base_dir"] = str(
                    Path(options.get("base_dir", base_dir)).expanduser().resolve()
                )

            sample_token = hashlib.sha256(
                f"{relative}:{file_hash}".encode("utf-8")
            ).hexdigest()[:20]
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "sample_id": f"FORGERYNET_{sample_token}_{label[:1].upper()}",
                "file_path": relative,
                "modality": modality,
                "label": label,
                "manipulation_type": method,
                "dataset_source": dataset_source,
                "original_source_id": str(annotation["original_source_id"]),
                "identity_id": str(annotation["identity_id"]),
                "speaker_id": NOT_APPLICABLE,
                "language": UNKNOWN,
                "dialect": UNKNOWN,
                "license": str(annotation["license"]),
                "consent_status": str(annotation["consent_status"]),
                "collection_source": str(annotation["collection_source"]),
                "split_group": str(annotation["split_group"]),
                "file_hash": file_hash,
                "metadata": metadata,
            }
            try:
                records.append(validate_record(record))
            except ManifestValidationError as exc:
                result.errors.append(f"{relative}: {exc}")
                continue

            versions.add(version)
            modalities[modality] = modalities.get(modality, 0) + 1
            labels[label] = labels.get(label, 0) + 1
            methods[method] = methods.get(method, 0) + 1
            groups.add(str(annotation["split_group"]))

        for unused in sorted(set(annotations) - used_annotations):
            result.warnings.append(f"Annotation references an unmatched file: {unused}")

        result.records = records
        result.missing_metadata = sorted(
            {
                f"{record['sample_id']}:{field}"
                for record in records
                for field in ("identity_id", "original_source_id", "license", "consent_status")
                if is_sentinel(record.get(field))
                and not (field == "consent_status" and record.get(field) == NOT_APPLICABLE)
            }
        )
        result.details.update(
            {
                "dataset_source": dataset_source,
                "dataset_versions": sorted(versions),
                "modality_counts": dict(sorted(modalities.items())),
                "label_counts": dict(sorted(labels.items())),
                "manipulation_counts": dict(sorted(methods.items())),
                "split_group_count": len(groups),
                "registered_entry_status": "BLOCKED",
            }
        )
        result.warnings.extend(
            [
                "Labels and official list references come only from explicit owner "
                "annotations cross-checked against the named official list line.",
                "The registry remains BLOCKED until an authorized local copy, accepted "
                "terms, provenance/consent evidence and scoped approval are recorded.",
                "No original file was modified and no dataset was downloaded.",
            ]
        )
        if not records:
            result.errors.append("No annotated files produced valid manifest records")
            result.status = "BLOCKED"
        else:
            result.status = "COMPLETED"
        return result


__all__ = [
    "DATASET_ID",
    "DATASET_NOT_PRESENT_FINDING",
    "DATASET_SOURCE",
    "DISCOVERY_STATES",
    "ENV_ROOT",
    "FORGERYNET_SPEC",
    "ForgeryNetAdapter",
    "STATE_ACCESS_DENIED",
    "STATE_ACCESS_PENDING",
    "STATE_GOVERNANCE_BLOCKED",
    "STATE_INTEGRITY_BLOCKED",
    "STATE_NOT_CONFIGURED",
    "STATE_NOT_PRESENT",
    "STATE_RESEARCH_ELIGIBLE",
    "discover_forgerynet_root",
    "load_authorization_evidence",
]
