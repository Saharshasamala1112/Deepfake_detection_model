"""Read-only DFDC Preview adapter for authorized local copies.

The DFDC Preview dataset is a distinct 5K-video preview release described by
Meta's DFDC page and arXiv:1910.08854. It is not the 124K-video full competition
dataset. The only officially documented root metadata file is ``dataset.json``;
its train/test assignments and identity/swap information are read here, never
inferred from folder names or video content.

This adapter never downloads data, accepts terms, creates accounts, contacts
owners, infers consent, or creates a training authorization. Labels, method
names, opaque identities, filenames and source relationships must be explicitly
present in ``dataset.json`` and in a caller-supplied annotation file; conflicts
are rejected.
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
from . import (
    SUPPORTED_MEDIA_EXTENSIONS,
    AdapterResult,
    AdapterSpec,
    DatasetAdapter,
    StubDatasetAdapter,
)

ENV_ROOT = "INDICDEEPGUARD_DFDC_PREVIEW_ROOT"
DATASET_SOURCE = "dfdc_preview"
DATASET_ID = "dfdc-preview"
SCHEMA_VERSION = "1.0"
OFFICIAL_METADATA_FILENAME = "dataset.json"

SPLIT_KEYS = ("train", "test")
METHOD_A = "METHOD_A"
METHOD_B = "METHOD_B"
SUPPORTED_METHODS = (METHOD_A, METHOD_B, NOT_APPLICABLE)
SUPPORTED_AUGMENTATIONS = (
    NOT_APPLICABLE,
    "NONE",
    "FPS_15",
    "RESOLUTION_QUARTER",
    "ENCODING_QUALITY",
)

_OFFICIAL_FIELDS = frozenset(
    {
        "label",
        "manipulation_type",
        "method",
        "algorithm",
        "identity_id",
        "target_identity_id",
        "target_identity",
        "target",
        "swapped_identity_id",
        "swapped_identity",
        "swapped",
        "actors",
        "source_video_id",
        "target_video_id",
        "target_video",
        "original_video_id",
        "original_video",
        "clip_id",
        "clip",
        "augmentation",
        "augmentation_type",
        "file_path",
        "relative_path",
        "filename",
        "source_reference",
    }
)
_ALLOWED_ANNOTATION_FIELDS = frozenset(
    {
        "file_path",
        "relative_path",
        "label",
        "manipulation_type",
        "identity_id",
        "swapped_identity_id",
        "original_source_id",
        "source_video_id",
        "target_video_id",
        "clip_id",
        "split_assignment",
        "split_group",
        "license",
        "consent_status",
        "collection_source",
        "dataset_version",
        "annotation_provenance",
        "target_sequence_id",
        "source_reference",
        "official_filename",
        "augmentation",
        "authorization_id",
        "metadata",
    }
)
_REQUIRED_ANNOTATION_FIELDS = (
    "label",
    "manipulation_type",
    "identity_id",
    "swapped_identity_id",
    "original_source_id",
    "source_video_id",
    "target_video_id",
    "clip_id",
    "split_assignment",
    "split_group",
    "license",
    "consent_status",
    "collection_source",
    "dataset_version",
    "annotation_provenance",
    "target_sequence_id",
)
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

DFDC_PREVIEW_SPEC = AdapterSpec(
    name=DATASET_ID,
    modality="video",
    expected_layout=(
        "<root>/dataset.json with train/test video references; "
        "referenced .mp4 files must exist under the same explicit root"
    ),
    access_notes=(
        "Meta's DFDC page documents an AWS account/IAM prerequisite for dataset "
        "access. This adapter performs no download, account creation, terms "
        "acceptance or owner contact."
    ),
    required_metadata=_REQUIRED_ANNOTATION_FIELDS,
)


def _candidate_roots(
    explicit_root: Optional[Path],
    *,
    environ: Optional[Mapping[str, str]],
    registry: Optional[Mapping[str, Any]],
) -> list[dict[str, str]]:
    active_env = dict(os.environ if environ is None else environ)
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


def _has_official_skeleton(path: Path) -> bool:
    metadata_path = path / OFFICIAL_METADATA_FILENAME
    if not metadata_path.is_file():
        return False
    try:
        payload = json.loads(metadata_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return False
    if not isinstance(payload, dict):
        return False
    return set(payload) == set(SPLIT_KEYS) and all(
        isinstance(payload[name], dict) for name in SPLIT_KEYS
    )


def _governance_state(entry: Mapping[str, Any]) -> dict[str, Any]:
    blockers: list[str] = []
    if entry.get("status") == "BLOCKED":
        blockers.append(str(entry.get("blocking_reason") or "registry status is BLOCKED"))
    if entry.get("local_availability", {}).get("status") != "PRESENT":
        blockers.append("no verified local copy is registered")
    if entry.get("licence", {}).get("status") in {"UNVERIFIED", ""}:
        blockers.append("licence/terms are UNVERIFIED")
    if entry.get("licence", {}).get("accepted") is not True:
        blockers.append("dataset terms have not been recorded by the data owner")
    if entry.get("research_use", {}).get("allowed") is not True:
        blockers.append(
            str(entry.get("research_use", {}).get("reason") or "research use is not allowed")
        )
    return {"blockers": blockers, "ready": not blockers}


def discover_dfdc_preview_root(
    explicit_root: Optional[Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Check only explicitly configured roots; no filesystem-wide search.

    Statuses are ``NOT_PRESENT``, ``PRESENT_BUT_INVALID``,
    ``PRESENT_GOVERNANCE_BLOCKED`` and ``PRESENT``.
    """

    active_registry = registry if registry is not None else load_registry()
    examined: list[dict[str, str]] = []
    invalid: list[dict[str, str]] = []
    governance_blocked: list[dict[str, str]] = []
    try:
        entry = get_entry(active_registry, DATASET_ID)
        governance = _governance_state(entry)
    except KeyError:
        entry = {}
        governance = {
            "ready": False,
            "blockers": [f"registry entry {DATASET_ID!r} is missing"],
        }

    for candidate in _candidate_roots(
        explicit_root, environ=environ, registry=active_registry
    ):
        path = Path(candidate["path"]).expanduser()
        if not path.exists():
            examined.append({**candidate, "result": "NOT_PRESENT"})
            continue
        if not path.is_dir() or not _has_official_skeleton(path):
            invalid.append({**candidate, "result": "PRESENT_BUT_INVALID"})
            continue
        resolved = str(path.resolve())
        if governance["ready"]:
            return {
                "status": "PRESENT",
                "root": resolved,
                "requested_path": candidate["path"],
                "source": candidate["source"],
                "examined": examined + invalid + governance_blocked,
                "search_scope": "explicit argument, environment variable and registry paths only",
            }
        governance_blocked.append(
            {**candidate, "result": "PRESENT_GOVERNANCE_BLOCKED", "root": resolved}
        )

    if governance_blocked:
        selected = governance_blocked[0]
        return {
            "status": "PRESENT_GOVERNANCE_BLOCKED",
            "root": selected["root"],
            "requested_path": selected["path"],
            "source": selected["source"],
            "examined": examined + invalid + governance_blocked,
            "governance_blockers": list(governance["blockers"]),
            "errors": list(governance["blockers"]),
            "search_scope": "explicit argument, environment variable and registry paths only",
        }
    if invalid:
        return {
            "status": "PRESENT_BUT_INVALID",
            "root": None,
            "examined": examined + invalid,
            "errors": [
                "Configured path exists but is not a recognized DFDC Preview root; "
                "expected dataset.json with train and test objects at the root: "
                + ", ".join(item["path"] for item in invalid)
            ],
            "search_scope": "explicit argument, environment variable and registry paths only",
        }
    return {
        "status": "NOT_PRESENT",
        "root": None,
        "examined": examined,
        "errors": [
            f"No local copy found. Supply --root or set {ENV_ROOT}; "
            "registry paths are empty."
        ],
        "search_scope": "explicit argument, environment variable and registry paths only",
    }


def _normalize_label(value: Any) -> tuple[Optional[str], Any]:
    if not isinstance(value, str):
        return None, value
    normalized = value.strip().lower()
    return (normalized if normalized in {"real", "fake"} else None), value


def _normalize_method(value: Any) -> tuple[Optional[str], Any]:
    if not isinstance(value, str):
        return None, value
    normalized = value.strip().upper()
    if normalized == "A":
        normalized = METHOD_A
    elif normalized == "B":
        normalized = METHOD_B
    elif normalized == "NONE":
        normalized = NOT_APPLICABLE
    return (normalized if normalized in SUPPORTED_METHODS else None), value


def _normalize_augmentation(value: Any) -> tuple[Optional[str], Any]:
    if not isinstance(value, str):
        return None, value
    normalized = value.strip().upper()
    if normalized in SUPPORTED_AUGMENTATIONS:
        return normalized, value
    return None, value


def _pick_alias(item: Mapping[str, Any], aliases: tuple[str, ...]) -> Any:
    found = [(name, item[name]) for name in aliases if name in item and item[name] is not None]
    if not found:
        return None
    distinct = {json.dumps(value, sort_keys=True, default=str) for _, value in found}
    if len(distinct) > 1:
        raise ValueError(
            "ambiguous official metadata aliases that disagree: "
            + ", ".join(sorted(name for name, _ in found))
        )
    return found[0][1]


def _require_opaque(value: Any, field: str, *, allow_sentinel: bool = True) -> str:
    if allow_sentinel and is_sentinel(value):
        return str(value)
    if not opaque_id(value):
        raise ValueError(
            f"{field} must be an opaque identifier token"
            + (" or an explicit sentinel" if allow_sentinel else "")
        )
    return str(value)


def _normalize_relative(reference: str) -> str:
    """Normalize a path reference without silently stripping traversal tokens."""

    clean = reference.replace("\\", "/")
    if (
        not clean
        or clean.startswith("/")
        or Path(clean).is_absolute()
        or ".." in Path(clean).parts
    ):
        raise ValueError(f"path reference {reference!r} must be a safe relative path")
    while clean.startswith("./"):
        clean = clean[2:]
    if not clean or clean.startswith("/") or ".." in Path(clean).parts:
        raise ValueError(f"path reference {reference!r} must be a safe relative path")
    return clean


def _resolve_official_file(root: Path, reference: str) -> Path:
    clean = _normalize_relative(reference)
    direct = root / clean
    if direct.is_file():
        resolved = direct.resolve()
    elif "/" not in clean:
        matches = sorted(path.resolve() for path in root.rglob(Path(clean).name) if path.is_file())
        if len(matches) > 1:
            raise ValueError(
                f"official filename {clean!r} is ambiguous under {root}; "
                "supply a unique relative path"
            )
        if not matches:
            raise ValueError(f"official video reference {clean!r} was not found under {root}")
        resolved = matches[0]
    else:
        raise ValueError(f"official video reference {clean!r} was not found under {root}")
    root_resolved = root.resolve()
    if resolved != root_resolved and root_resolved not in resolved.parents:
        raise ValueError(f"official video reference {reference!r} resolves outside the root")
    return resolved


def _parse_official_item(
    root: Path,
    split_name: str,
    reference: str,
    item: Any,
) -> dict[str, Any]:
    if not isinstance(item, Mapping):
        raise ValueError("each official video entry must be a JSON object")
    unsupported = sorted(set(item) - _OFFICIAL_FIELDS)
    if unsupported:
        raise ValueError(f"unsupported official metadata fields {unsupported}; rejected")

    declared_path = _pick_alias(item, ("file_path", "relative_path", "filename"))
    if declared_path is not None and str(declared_path).replace("\\", "/") not in {
        str(reference).replace("\\", "/"),
        Path(str(reference)).name,
    }:
        raise ValueError(
            f"official file_path {declared_path!r} conflicts with entry key {reference!r}"
        )

    resolved = _resolve_official_file(root, str(reference))
    relative = resolved.relative_to(root.resolve()).as_posix()
    label, raw_label = _normalize_label(item.get("label"))
    if label is None:
        raise ValueError("official label must be an explicit REAL or FAKE value")
    method, raw_method = _normalize_method(
        _pick_alias(item, ("manipulation_type", "method", "algorithm"))
    )
    if method is None:
        raise ValueError("official method must be METHOD_A, METHOD_B or NOT_APPLICABLE")
    if label == "real" and method != NOT_APPLICABLE:
        raise ValueError("official REAL entries require manipulation_type=NOT_APPLICABLE")
    if label == "fake" and method == NOT_APPLICABLE:
        raise ValueError("official FAKE entries require METHOD_A or METHOD_B")

    target_identity = _pick_alias(
        item, ("target_identity_id", "target_identity", "target", "identity_id")
    )
    swapped_identity = _pick_alias(item, ("swapped_identity_id", "swapped_identity", "swapped"))
    actors = item.get("actors")
    if actors is not None:
        if not isinstance(actors, list) or len(actors) != 2:
            raise ValueError("official actors must list exactly [swapped_id, target_id]")
        alias_swapped, alias_target = actors[0], actors[1]
        if swapped_identity is not None and str(swapped_identity) != str(alias_swapped):
            raise ValueError("official actors conflict with explicit swapped identity")
        if target_identity is not None and str(target_identity) != str(alias_target):
            raise ValueError("official actors conflict with explicit target identity")
        swapped_identity, target_identity = alias_swapped, alias_target
    if target_identity is None or swapped_identity is None:
        raise ValueError(
            "official metadata must explicitly supply target and swapped identity IDs "
            "(use NOT_APPLICABLE for a real entry's swapped identity)"
        )
    target_identity = _require_opaque(target_identity, "target_identity_id", allow_sentinel=False)
    swapped_identity = _require_opaque(swapped_identity, "swapped_identity_id")
    if label == "fake" and is_sentinel(swapped_identity):
        raise ValueError("official FAKE entries require an explicit swapped identity ID")
    if label == "real" and swapped_identity != NOT_APPLICABLE:
        raise ValueError("official REAL entries require swapped_identity_id=NOT_APPLICABLE")

    target_video = _pick_alias(
        item,
        ("target_video_id", "target_video", "original_video_id", "original_video"),
    )
    source_video = _pick_alias(item, ("source_video_id",))
    clip_id = _pick_alias(item, ("clip_id", "clip"))
    if target_video is None or clip_id is None:
        raise ValueError(
            "official metadata must explicitly supply target_video_id and clip_id"
        )
    target_video = _require_opaque(target_video, "target_video_id", allow_sentinel=False)
    clip_id = _require_opaque(clip_id, "clip_id", allow_sentinel=False)
    if source_video is None:
        source_video = target_video
    source_video = _require_opaque(source_video, "source_video_id", allow_sentinel=False)
    if source_video != target_video:
        raise ValueError(
            "official source_video_id conflicts with the explicit target_video_id; "
            "ambiguous source relationships are rejected"
        )

    augmentation_raw = _pick_alias(item, ("augmentation", "augmentation_type"))
    if augmentation_raw is None:
        augmentation_raw = NOT_APPLICABLE
    augmentation, raw_augmentation = _normalize_augmentation(augmentation_raw)
    if augmentation is None:
        raise ValueError(
            f"unsupported official augmentation {augmentation_raw!r}; "
            f"expected one of {SUPPORTED_AUGMENTATIONS}"
        )
    source_reference = item.get("source_reference")
    if source_reference is not None and not isinstance(source_reference, str):
        raise ValueError("official source_reference must be a string when supplied")

    return {
        "relative_path": relative,
        "official_reference": str(reference),
        "official_filename": resolved.name,
        "official_label": raw_label,
        "label": label,
        "official_method": raw_method,
        "manipulation_type": method,
        "target_identity_id": target_identity,
        "swapped_identity_id": swapped_identity,
        "target_video_id": target_video,
        "source_video_id": source_video,
        "clip_id": clip_id,
        "augmentation": augmentation,
        "raw_augmentation": raw_augmentation,
        "split_assignment": split_name,
        "source_reference": source_reference if source_reference is not None else NOT_APPLICABLE,
    }


def _load_official_metadata(
    root: Path,
) -> tuple[list[dict[str, Any]], list[str], dict[str, Any]]:
    path = root / OFFICIAL_METADATA_FILENAME
    errors: list[str] = []
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError) as exc:
        return [], [f"{path}: invalid or unreadable JSON: {exc}"], {}
    if not isinstance(payload, dict):
        return [], [f"{path}: expected a JSON object"], {}
    unknown = sorted(set(payload) - set(SPLIT_KEYS))
    if unknown:
        errors.append(f"{path}: unsupported top-level keys {unknown}; rejected")
    missing = [name for name in SPLIT_KEYS if name not in payload]
    if missing:
        errors.append(f"{path}: missing official split keys {missing}")

    entries: list[dict[str, Any]] = []
    seen_paths: dict[str, str] = {}
    split_counts: dict[str, int] = {}
    for split_name in SPLIT_KEYS:
        bucket = payload.get(split_name)
        if not isinstance(bucket, dict):
            continue
        for reference, item in bucket.items():
            if not isinstance(reference, str) or not reference.strip():
                errors.append(f"{split_name}: video reference must be a non-empty string")
                continue
            try:
                parsed = _parse_official_item(root, split_name, reference, item)
            except ValueError as exc:
                errors.append(f"{split_name}/{reference}: {exc}")
                continue
            previous = seen_paths.get(parsed["relative_path"])
            if previous is not None:
                errors.append(
                    f"{parsed['relative_path']}: referenced in both {previous} and {split_name}; "
                    "ambiguous split assignment"
                )
                continue
            seen_paths[parsed["relative_path"]] = split_name
            entries.append(parsed)
            split_counts[split_name] = split_counts.get(split_name, 0) + 1
    return entries, errors, {
        "path": str(path.resolve()),
        "split_counts": dict(sorted(split_counts.items())),
        "reference_count": len(entries),
    }


def _load_annotations(path: Optional[Path]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    if path is None:
        return {}, ["annotation file is required; no labels, groups or consent were inferred"]
    annotation_file = Path(path).expanduser()
    if not annotation_file.is_file():
        return {}, [f"annotation file not found: {annotation_file}"]
    raw_items: list[Mapping[str, Any]] = []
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
                raw_items = [
                    {"file_path": key, **value}
                    for key, value in parsed_file.items()
                    if isinstance(value, dict)
                ]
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
    errors: list[str] = []
    for index, item in enumerate(raw_items, start=1):
        file_path = item.get("file_path") or item.get("relative_path")
        if not isinstance(file_path, str) or not file_path.strip():
            errors.append(f"annotation {index} needs a file_path/relative_path")
            continue
        if "file_path" in item and "relative_path" in item:
            try:
                if _normalize_relative(str(item["file_path"])) != _normalize_relative(
                    str(item["relative_path"])
                ):
                    errors.append(f"annotation {index}: file_path and relative_path disagree")
                    continue
            except ValueError as exc:
                errors.append(f"annotation {index}: {exc}")
                continue
        try:
            key = _normalize_relative(file_path)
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
            name: value
            for name, value in item.items()
            if name in _ALLOWED_ANNOTATION_FIELDS
        }
    return by_path, errors


def _annotation_missing(field: str, value: Any) -> bool:
    if value is None:
        return True
    # Real DFDC Preview entries legitimately carry NOT_APPLICABLE for method
    # and swapped identity. Fake entries still have to match explicit official
    # METHOD_A/METHOD_B and a swapped identity during the later cross-checks.
    if field in {"consent_status", "manipulation_type", "swapped_identity_id"} and (
        value == NOT_APPLICABLE
    ):
        return False
    return is_sentinel(value)


def _load_authorization(path: Optional[Path]) -> dict[str, Any]:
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
    missing = [name for name in required if is_sentinel(summary.get(name))]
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


def _check_official_filename(relative: str, official: Mapping[str, Any]) -> Optional[str]:
    if official["label"] != "fake":
        return None
    tokens = Path(relative).stem.split("_")
    if len(tokens) < 4:
        return (
            "swapped video filename does not contain the documented swapped/target/"
            "target-video/clip identifiers"
        )
    expected = [
        official["swapped_identity_id"],
        official["target_identity_id"],
        official["target_video_id"],
        official["clip_id"],
    ]
    positions: list[int] = []
    for identifier in expected:
        if identifier not in tokens:
            return (
                f"swapped video filename omits official identifier {identifier!r}; "
                f"expected ordered identifiers {expected}"
            )
        positions.append(tokens.index(identifier))
    if positions != sorted(positions):
        return (
            f"filename identifiers {[tokens[index] for index in positions]} are not in "
            f"documented order {expected}"
        )
    return None


class DfdcPreviewAdapter(StubDatasetAdapter):
    """Map an explicitly annotated local DFDC Preview copy to schema 1.0."""

    availability = "BLOCKED_NOT_AVAILABLE"

    def __init__(self, spec: AdapterSpec = DFDC_PREVIEW_SPEC) -> None:
        super().__init__(spec)
        self.modalities = ("video",)

    def detect(self, root: Optional[Path]) -> bool:
        if root is None:
            return False
        return _has_official_skeleton(Path(root).expanduser())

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
        root_report = discover_dfdc_preview_root(
            root, environ=active_environ, registry=load_registry()
        )
        result = AdapterResult(dataset=self.name, status="BLOCKED")
        result.details["discovery"] = root_report
        if root_report["status"] in {"NOT_PRESENT", "PRESENT_BUT_INVALID"}:
            result.errors.extend(root_report.get("errors", []))
            return result
        if root_report["status"] == "PRESENT_GOVERNANCE_BLOCKED":
            result.warnings.extend(root_report.get("governance_blockers", []))
        active_root = Path(root_report["root"])
        dataset_source = str(options.get("dataset_source", DATASET_SOURCE))
        registry = load_registry()
        if is_sentinel(dataset_source) or find_entry_for_source(registry, dataset_source) is None:
            result.errors.append(
                f"dataset_source {dataset_source!r} does not match a registry entry; "
                "no invented dataset identity is allowed"
            )
            return result

        official_entries, official_errors, official_summary = _load_official_metadata(active_root)
        result.errors.extend(official_errors)
        result.details["official_metadata"] = official_summary
        if official_errors:
            result.errors.append("official metadata was rejected instead of being repaired")
            return result

        annotations, annotation_errors = _load_annotations(annotation_path)
        result.errors.extend(annotation_errors)
        authorization = _load_authorization(
            Path(options["authorization_path"]) if options.get("authorization_path") else None
        )
        result.details["authorization_evidence"] = authorization
        if authorization.get("status") == "SOFTWARE_TEST_ONLY":
            result.warnings.append(
                "Authorization evidence is marked SOFTWARE_TEST_ONLY; it can never support research use."
            )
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
        methods: dict[str, int] = {}
        augmentations: dict[str, int] = {}
        target_identities: set[str] = set()
        swapped_identities: set[str] = set()
        source_videos: set[str] = set()

        for official in official_entries:
            relative = official["relative_path"]
            annotation = annotations.get(relative)
            if annotation is None:
                result.errors.append(f"{relative}: no explicit annotation; sample skipped")
                continue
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

            label, _ = _normalize_label(annotation["label"])
            method, _ = _normalize_method(annotation["manipulation_type"])
            if label != official["label"]:
                result.errors.append(
                    f"{relative}: annotation label {annotation['label']!r} conflicts with "
                    f"official label {official['official_label']!r}; sample skipped"
                )
                continue
            if method != official["manipulation_type"]:
                result.errors.append(
                    f"{relative}: annotation method {annotation['manipulation_type']!r} "
                    f"conflicts with official method {official['official_method']!r}; skipped"
                )
                continue

            cross_checks = (
                ("identity_id", "target_identity_id"),
                ("swapped_identity_id", "swapped_identity_id"),
                ("original_source_id", "target_video_id"),
                ("source_video_id", "source_video_id"),
                ("target_video_id", "target_video_id"),
                ("clip_id", "clip_id"),
                ("split_assignment", "split_assignment"),
                ("target_sequence_id", "target_identity_id"),
            )
            conflict = next(
                (
                    f"{annotation_name} {annotation[annotation_name]!r} conflicts with official "
                    f"{official_name} {official[official_name]!r}"
                    for annotation_name, official_name in cross_checks
                    if str(annotation[annotation_name]) != str(official[official_name])
                ),
                None,
            )
            if conflict is not None:
                result.errors.append(f"{relative}: {conflict}; sample skipped")
                continue
            official_filename = str(annotation.get("official_filename", official["official_filename"]))
            if official_filename != official["official_filename"]:
                result.errors.append(
                    f"{relative}: official_filename {official_filename!r} conflicts with "
                    f"dataset.json filename {official['official_filename']!r}; skipped"
                )
                continue
            annotation_augmentation = annotation.get("augmentation")
            if annotation_augmentation is not None:
                normalized_augmentation, _ = _normalize_augmentation(annotation_augmentation)
                if normalized_augmentation != official["augmentation"]:
                    result.errors.append(
                        f"{relative}: augmentation {annotation_augmentation!r} conflicts with "
                        f"official augmentation {official['raw_augmentation']!r}; skipped"
                    )
                    continue

            filename_error = _check_official_filename(relative, official)
            if filename_error is not None:
                result.errors.append(f"{relative}: {filename_error}; sample skipped")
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
                result.errors.append(f"{relative}: referenced video is missing; sample skipped")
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
                    "official_reference",
                    "official_filename",
                    "official_label",
                    "official_method",
                    "augmentation",
                    "raw_augmentation",
                    "split_assignment",
                    "target_identity_id",
                    "swapped_identity_id",
                    "target_video_id",
                    "clip_id",
                    "source_video_id",
                    "source_reference",
                    "annotation_provenance",
                    "dataset_version",
                    "authorization_id",
                    "base_dir",
                }
            )
            conflicting_keys = sorted(controlled_keys.intersection(extra_metadata))
            if conflicting_keys:
                result.errors.append(
                    f"{relative}: annotation metadata cannot override controlled fields "
                    f"{conflicting_keys}; sample skipped"
                )
                continue
            metadata: dict[str, Any] = {
                **extra_metadata,
                "adapter": self.name,
                "label_source": "owner_annotation_cross_checked_with_official_metadata",
                "relative_path": relative,
                "official_reference": official["official_reference"],
                "official_filename": official["official_filename"],
                "official_label": official["official_label"],
                "official_method": official["official_method"],
                "augmentation": official["augmentation"],
                "raw_augmentation": official["raw_augmentation"],
                "split_assignment": official["split_assignment"],
                "target_identity_id": official["target_identity_id"],
                "swapped_identity_id": official["swapped_identity_id"],
                "target_video_id": official["target_video_id"],
                "clip_id": official["clip_id"],
                "source_video_id": official["source_video_id"],
                "source_reference": official["source_reference"],
                "annotation_provenance": annotation["annotation_provenance"],
                "dataset_version": version,
            }
            if annotation.get("authorization_id") is not None:
                metadata["authorization_id"] = str(annotation["authorization_id"])
            if options.get("base_dir", base_dir) is not None:
                metadata["base_dir"] = str(
                    Path(options.get("base_dir", base_dir)).expanduser().resolve()
                )

            sample_token = hashlib.sha256(
                f"{relative}:{file_hash}".encode("utf-8")
            ).hexdigest()[:20]
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "sample_id": f"DFDC_{sample_token}_{label[:1].upper()}",
                "file_path": relative,
                "modality": "video",
                "label": label,
                "manipulation_type": official["manipulation_type"],
                "dataset_source": dataset_source,
                "original_source_id": official["target_video_id"],
                "identity_id": official["target_identity_id"],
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
            methods[official["manipulation_type"]] = (
                methods.get(official["manipulation_type"], 0) + 1
            )
            augmentations[official["augmentation"]] = (
                augmentations.get(official["augmentation"], 0) + 1
            )
            target_identities.add(official["target_identity_id"])
            if not is_sentinel(official["swapped_identity_id"]):
                swapped_identities.add(str(official["swapped_identity_id"]))
            source_videos.add(official["source_video_id"])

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
                "official_manipulation_counts": dict(sorted(methods.items())),
                "official_augmentation_counts": dict(sorted(augmentations.items())),
                "official_target_identity_count": len(target_identities),
                "official_swapped_identity_count": len(swapped_identities),
                "official_source_video_count": len(source_videos),
                "registered_entry_status": "BLOCKED",
            }
        )
        result.warnings.extend(
            [
                "Labels, methods, identities, filenames and relationships come only from "
                "explicit dataset.json metadata cross-checked with owner annotations.",
                "DFDC Preview is distinct from the full DFDC competition dataset; "
                "no full-DFDC access or metadata is assumed.",
                "Registry status remains BLOCKED until the data owner records accepted "
                "terms and a verified local copy.",
                "No original file was modified and no dataset was downloaded.",
            ]
        )
        if not records:
            result.errors.append("No annotated files produced valid manifest records")
            result.status = "BLOCKED"
        else:
            result.status = "COMPLETED"
        return result


load_authorization_evidence = _load_authorization

__all__ = [
    "DATASET_ID",
    "DATASET_SOURCE",
    "DFDC_PREVIEW_SPEC",
    "ENV_ROOT",
    "OFFICIAL_METADATA_FILENAME",
    "DfdcPreviewAdapter",
    "discover_dfdc_preview_root",
    "load_authorization_evidence",
]
