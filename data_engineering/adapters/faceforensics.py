"""Read-only FaceForensics++ adapter for authorized local copies.

The official layout and access process are documented in
``docs/PHASE_3G_1_FACEFORENSICS_SPECIFICATION.md``. This adapter never downloads
data, accepts terms, registers an account or contacts the dataset owners. It
only maps an explicitly annotated local copy into manifest schema 1.0.

Labels, manipulation categories, identity and provenance come from an explicit
owner-supplied annotation file. Folder roles and method names are used only to
cross-check those annotations; they are never the sole source of a label.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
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
from ..registry import find_entry_for_source, load_registry
from . import (
    SUPPORTED_MEDIA_EXTENSIONS,
    AdapterResult,
    AdapterSpec,
    DatasetAdapter,
    StubDatasetAdapter,
)

ENV_ROOT = "INDICDEEPGUARD_FACEFORENSICS_ROOT"
DATASET_SOURCE = "FACEFORENSICS++"
SCHEMA_VERSION = "1.0"

# Recognized tokens are taken from the official dataset README (see the Phase
# 3G.1 specification document). Unknown values are rejected, never guessed.
COMPRESSION_LEVELS = ("raw", "c0", "c23", "c40")
ORIGINAL_SEQUENCES = ("youtube", "actors")
MANIPULATION_METHODS = {
    "deepfakes": "DEEPFAKES",
    "face2face": "FACE2FACE",
    "faceswap": "FACESWAP",
    "neuraltextures": "NEURALTEXTURES",
    "faceshifter": "FACESHIFTER",
    "deepfakedetection": "DEEPFAKE_DETECTION",
}
MEDIA_SUBDIRS = ("videos", "images")

_SEQUENCE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")
_FF_SEQUENCE_PAIR_RE = re.compile(
    r"^(?P<target>[A-Za-z0-9][A-Za-z0-9_-]*)_"
    r"(?P<source>[A-Za-z0-9][A-Za-z0-9_-]*)$"
)
_ACTOR_SEQUENCE_RE = re.compile(
    r"^(?P<target_actor>[A-Za-z0-9][A-Za-z0-9_-]*)_"
    r"(?P<source_actor>[A-Za-z0-9][A-Za-z0-9_-]*)__"
    r"(?P<sequence>[A-Za-z0-9][A-Za-z0-9_-]*)__"
    r"(?P<experiment>[A-Za-z0-9]{8})$"
)
_ALLOWED_ANNOTATION_FIELDS = frozenset(
    {
        "label",
        "manipulation_type",
        "identity_id",
        "speaker_id",
        "language",
        "dialect",
        "license",
        "consent_status",
        "collection_source",
        "original_source_id",
        "source_video_id",
        "split_group",
        "dataset_version",
        "annotation_provenance",
        "target_sequence_id",
        "source_sequence_id",
        "authorization_id",
        "metadata",
    }
)
_REQUIRED_ANNOTATION_FIELDS = (
    "label",
    "manipulation_type",
    "identity_id",
    "original_source_id",
    "source_video_id",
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


FACEFORENSICS_SPEC = AdapterSpec(
    name="faceforensics++",
    modality="image/video",
    expected_layout=(
        "<root>/original_sequences/<youtube|actors>/<raw|c0|c23|c40>/<videos|images>/; "
        "<root>/manipulated_sequences/<Deepfakes|Face2Face|FaceSwap|NeuralTextures|"
        "FaceShifter|DeepFakeDetection>/<raw|c0|c23|c40>/<videos|images>/"
    ),
    access_notes=(
        "Official access requires a user-submitted form and locally downloaded data. "
        "This adapter performs no download, no registration, no licence acceptance "
        "and no owner contact."
    ),
    required_metadata=_REQUIRED_ANNOTATION_FIELDS,
)


def _canonical_layout(root: Optional[Path]) -> Optional[Path]:
    """Return the directory that holds the two official top-level folders."""

    if root is None:
        return None
    candidate = Path(root).expanduser()
    for base in (candidate, candidate / "FaceForensics++"):
        if (base / "original_sequences").is_dir() and (
            base / "manipulated_sequences"
        ).is_dir():
            return base.resolve()
    return None


def discover_faceforensics_root(
    explicit_root: Optional[Path] = None,
    *,
    environ: Optional[Mapping[str, str]] = None,
    registry: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Check only explicitly configured roots; no filesystem-wide search.

    Resolution order: explicit argument, ``INDICDEEPGUARD_FACEFORENSICS_ROOT``,
    then paths already recorded in the registry's ``local_availability.paths``.
    """

    active_env = dict(os.environ if environ is None else environ)
    active_registry = registry if registry is not None else load_registry()
    entry = next(
        (item for item in active_registry.get("datasets", []) if item.get("id") == "faceforensics++"),
        {},
    )
    candidates: list[dict[str, str]] = []
    if explicit_root is not None:
        candidates.append({"source": "explicit_root", "path": str(Path(explicit_root).expanduser())})
    env_value = active_env.get(ENV_ROOT)
    if env_value and env_value.strip():
        candidates.append({"source": "environment", "path": str(Path(env_value).expanduser())})
    for path in entry.get("local_availability", {}).get("paths", []) or []:
        candidates.append({"source": "registry", "path": str(Path(path).expanduser())})

    examined: list[dict[str, str]] = []
    unrecognized: list[dict[str, str]] = []
    for candidate in candidates:
        path = Path(candidate["path"])
        if not path.exists():
            examined.append({**candidate, "result": "NOT_PRESENT"})
            continue
        layout = _canonical_layout(path)
        if layout is None:
            unrecognized.append({**candidate, "result": "LAYOUT_UNRECOGNIZED"})
            continue
        return {
            "status": "PRESENT",
            "root": str(layout),
            "requested_path": candidate["path"],
            "source": candidate["source"],
            "examined": examined + unrecognized,
            "search_scope": "explicit argument, environment variable and registry paths only",
        }

    if unrecognized:
        return {
            "status": "LAYOUT_UNRECOGNIZED",
            "root": None,
            "examined": examined + unrecognized,
            "errors": [
                "Configured path exists but is not a recognized FaceForensics++ layout: "
                + ", ".join(item["path"] for item in unrecognized)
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


def _load_annotations(path: Optional[Path]) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Load explicit per-file annotations; never derive values from a path."""

    if path is None:
        return {}, ["annotation file is required; no labels or groups were inferred"]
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
        key = file_path.replace("\\", "/").lstrip("./")
        if key in by_path:
            errors.append(f"duplicate annotation for {key}")
            continue
        payload = {
            name: value
            for name, value in item.items()
            if name in _ALLOWED_ANNOTATION_FIELDS
        }
        by_path[key] = payload
    return by_path, errors


def _annotation_value_missing(name: str, value: Any) -> bool:
    """Treat explicit not-applicable values as present where the schema allows."""

    if not is_sentinel(value):
        return False
    if name in {"manipulation_type", "consent_status"} and value == NOT_APPLICABLE:
        return False
    return True


def _load_authorization(path: Optional[Path]) -> dict[str, Any]:
    """Summarize owner-supplied evidence. Acceptance is never performed here."""

    if path is None:
        return {
            "status": "NOT_SUPPLIED",
            "note": "No authorization evidence supplied; registry and training gates remain BLOCKED.",
        }
    evidence_file = Path(path).expanduser()
    if not evidence_file.is_file():
        return {"status": "INVALID", "errors": [f"file not found: {evidence_file}"]}
    try:
        payload = json.loads(evidence_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        return {"status": "INVALID", "errors": [f"invalid JSON: {exc.msg}"]}
    if not isinstance(payload, dict):
        return {"status": "INVALID", "errors": ["authorization evidence must be a JSON object"]}
    summary = {
        name: value
        for name, value in payload.items()
        if name in _ALLOWED_AUTHORIZATION_FIELDS
    }
    required = ("evidence_id", "source_url", "accepted_by", "permitted_use")
    missing = [name for name in required if is_sentinel(summary.get(name))]
    if summary.get("software_test_only") is True:
        status = "SOFTWARE_TEST_ONLY"
    elif missing:
        status = "INCOMPLETE"
    else:
        status = "SUPPLIED_NOT_ACCEPTED_BY_AGENT"
    summary["status"] = status
    summary["missing_fields"] = missing
    summary["note"] = (
        "Owner-supplied evidence only. This workflow does not accept terms, "
        "verify ownership or grant research permission."
    )
    return summary


def _parse_sequence_identity(
    relative_path: str, *, label: str, method_token: str, method_key: str
) -> tuple[dict[str, str], list[str]]:
    """Parse documented naming only for original/manipulated pairing metadata."""

    stem = Path(relative_path).stem
    metadata: dict[str, str] = {}
    errors: list[str] = []
    if label == "real":
        if not _SEQUENCE_RE.fullmatch(stem):
            errors.append(f"{relative_path}: original sequence name is not a recognized opaque token")
        else:
            metadata["target_sequence_id"] = stem
        return metadata, errors

    if method_key == "deepfakedetection":
        match = _ACTOR_SEQUENCE_RE.fullmatch(stem)
        if match is None:
            errors.append(
                f"{relative_path}: DeepFakeDetection names must be "
                "<target_actor>_<source_actor>__<sequence>__<8-char-experiment-id>"
            )
            return metadata, errors
        metadata.update(
            {
                "target_sequence_id": match.group("target_actor"),
                "source_sequence_id": match.group("source_actor"),
                "sequence_name": match.group("sequence"),
                "experiment_id": match.group("experiment"),
            }
        )
        return metadata, errors

    match = _FF_SEQUENCE_PAIR_RE.fullmatch(stem)
    if match is None:
        errors.append(
            f"{relative_path}: manipulated names must be <target_sequence>_<source_sequence>"
        )
        return metadata, errors
    metadata.update(
        {
            "target_sequence_id": match.group("target"),
            "source_sequence_id": match.group("source"),
            "manipulation_type": method_token,
        }
    )
    return metadata, errors


def _iter_media_files(folder: Path, extensions: set[str]) -> list[Path]:
    if not folder.is_dir():
        return []
    return sorted(path for path in folder.iterdir() if path.is_file() and path.suffix.lower() in extensions)


class FaceForensicsAdapter(StubDatasetAdapter):
    """Map an explicitly annotated local FaceForensics++ copy to schema 1.0."""

    availability = "BLOCKED_NOT_AVAILABLE"

    def __init__(self, spec: AdapterSpec = FACEFORENSICS_SPEC) -> None:
        super().__init__(spec)
        self.modalities = ("image", "video")

    def detect(self, root: Optional[Path]) -> bool:
        return _canonical_layout(root) is not None

    def discover(
        self,
        root: Optional[Path],
        *,
        base_dir: Optional[Path] = None,
        annotation_path: Optional[Path] = None,
        **options: Any,
    ) -> AdapterResult:
        root_report = discover_faceforensics_root(
            root,
            environ={ENV_ROOT: str(options["environment_root"])} if options.get("environment_root") else None,
        )
        result = AdapterResult(dataset=self.name, status="BLOCKED")
        result.details["discovery"] = root_report
        if root_report["status"] != "PRESENT":
            result.errors.extend(root_report.get("errors", []))
            return result
        active_root = Path(root_report["root"])

        dataset_source = str(options.get("dataset_source", DATASET_SOURCE))
        if is_sentinel(dataset_source) or find_entry_for_source(load_registry(), dataset_source) is None:
            result.errors.append(
                f"dataset_source {dataset_source!r} does not match a registry entry; "
                "no invented dataset identity is allowed"
            )
            return result

        media_subdir = str(options.get("media_subdir", "videos"))
        if media_subdir not in MEDIA_SUBDIRS:
            result.errors.append(
                f"Unknown media_subdir {media_subdir!r}; expected one of {MEDIA_SUBDIRS}"
            )
            return result
        modality = str(options.get("modality", "video" if media_subdir == "videos" else "image"))
        if modality not in {"video", "image"} or modality != (
            "video" if media_subdir == "videos" else "image"
        ):
            result.errors.append(
                f"modality {modality!r} conflicts with media_subdir {media_subdir!r}"
            )
            return result
        extensions = SUPPORTED_MEDIA_EXTENSIONS[modality]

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

        candidates: list[tuple[Path, str, str, str]] = []
        layout_errors: list[str] = []
        original_root = active_root / "original_sequences"
        manipulated_root = active_root / "manipulated_sequences"

        for source_dir in sorted(original_root.iterdir()):
            if not source_dir.is_dir():
                continue
            if source_dir.name not in ORIGINAL_SEQUENCES:
                layout_errors.append(
                    f"{source_dir.relative_to(active_root).as_posix()}: unknown original source "
                    f"directory; recognized: {ORIGINAL_SEQUENCES}"
                )
                continue
            for compression_dir in sorted(source_dir.iterdir()):
                if not compression_dir.is_dir():
                    continue
                if compression_dir.name not in COMPRESSION_LEVELS:
                    layout_errors.append(
                        f"{compression_dir.relative_to(active_root).as_posix()}: unknown compression "
                        f"level; recognized: {COMPRESSION_LEVELS}"
                    )
                    continue
                for media_path in _iter_media_files(compression_dir / media_subdir, extensions):
                    candidates.append(
                        (
                            media_path,
                            "real",
                            NOT_APPLICABLE,
                            compression_dir.name,
                        )
                    )

        for method_dir in sorted(manipulated_root.iterdir()):
            if not method_dir.is_dir():
                continue
            method_key = method_dir.name.lower()
            if method_key not in MANIPULATION_METHODS:
                layout_errors.append(
                    f"{method_dir.relative_to(active_root).as_posix()}: unknown manipulation method; "
                    f"recognized: {sorted(MANIPULATION_METHODS)}"
                )
                continue
            method_token = MANIPULATION_METHODS[method_key]
            for compression_dir in sorted(method_dir.iterdir()):
                if not compression_dir.is_dir():
                    continue
                if compression_dir.name not in COMPRESSION_LEVELS:
                    layout_errors.append(
                        f"{compression_dir.relative_to(active_root).as_posix()}: unknown compression "
                        f"level; recognized: {COMPRESSION_LEVELS}"
                    )
                    continue
                for media_path in _iter_media_files(compression_dir / media_subdir, extensions):
                    candidates.append(
                        (media_path, "fake", method_token, compression_dir.name)
                    )

        if layout_errors:
            result.errors.extend(layout_errors)
            result.errors.append("Unknown layout elements were rejected instead of guessed")
            return result

        declared_version = options.get("dataset_version")
        if declared_version is not None and (
            not isinstance(declared_version, str) or not opaque_id(declared_version)
        ):
            result.errors.append("dataset_version must be an opaque identifier token")
            return result

        used_annotation_keys: set[str] = set()
        records: list[dict[str, Any]] = []
        versions: set[str] = set()
        compressions: set[str] = set()
        method_counts: dict[str, int] = {}
        original_sources: set[str] = set()

        for media_path, role_label, method_token, compression in candidates:
            relative = media_path.relative_to(active_root).as_posix()
            annotation = annotations.get(relative)
            if annotation is None:
                result.errors.append(f"{relative}: no explicit annotation; sample skipped")
                continue
            used_annotation_keys.add(relative)

            missing_fields = [
                name
                for name in _REQUIRED_ANNOTATION_FIELDS
                if _annotation_value_missing(name, annotation.get(name))
            ]
            if missing_fields:
                result.errors.append(
                    f"{relative}: missing annotation fields {missing_fields}; sample skipped"
                )
                continue

            annotation_label = str(annotation["label"])
            if annotation_label != role_label:
                result.errors.append(
                    f"{relative}: annotation label {annotation_label!r} conflicts with "
                    f"official layout role {role_label!r}; sample skipped"
                )
                continue

            annotated_method = str(annotation["manipulation_type"])
            method_key = next(
                (
                    key
                    for key, token in MANIPULATION_METHODS.items()
                    if token == annotated_method.upper()
                ),
                None,
            )
            if role_label == "real":
                if annotated_method != NOT_APPLICABLE:
                    result.errors.append(
                        f"{relative}: real samples require manipulation_type=NOT_APPLICABLE"
                    )
                    continue
            elif method_key is None or method_token != annotated_method.upper():
                result.errors.append(
                    f"{relative}: annotation manipulation_type {annotated_method!r} conflicts "
                    f"with official method directory {method_token!r}; sample skipped"
                )
                continue

            version = str(annotation["dataset_version"])
            if declared_version is not None and version != declared_version:
                result.errors.append(
                    f"{relative}: annotation dataset_version {version!r} conflicts with "
                    f"declared {declared_version!r}; sample skipped"
                )
                continue
            if not opaque_id(version):
                result.errors.append(
                    f"{relative}: dataset_version must be an opaque identifier token; sample skipped"
                )
                continue

            parsed, parse_errors = _parse_sequence_identity(
                relative,
                label=role_label,
                method_token=method_token,
                method_key=method_key or "",
            )
            if parse_errors:
                result.errors.extend(f"{relative}: {item}" for item in parse_errors)
                continue
            if parsed["target_sequence_id"] != str(annotation["target_sequence_id"]):
                result.errors.append(
                    f"{relative}: annotation target_sequence_id "
                    f"{annotation['target_sequence_id']!r} conflicts with parsed "
                    f"{parsed['target_sequence_id']!r}; sample skipped"
                )
                continue

            try:
                file_hash = compute_file_hash(media_path)
            except OSError as exc:
                result.errors.append(f"{relative}: could not hash file: {exc}")
                continue

            sample_token = hashlib.sha256(
                f"{relative}:{file_hash}".encode("utf-8")
            ).hexdigest()[:20]
            label_code = "R" if role_label == "real" else "F"
            extra_metadata = dict(annotation.get("metadata", {}))
            if not isinstance(extra_metadata, dict):
                result.errors.append(f"{relative}: annotation metadata must be an object")
                continue

            metadata: dict[str, Any] = {
                "adapter": self.name,
                "label_source": "owner_annotation_cross_checked_with_official_layout",
                "relative_path": relative,
                "dataset_version": version,
                "compression": compression,
                "sequence_role": "original" if role_label == "real" else "manipulated",
                "manipulation_method": method_token,
                "source_video_id": annotation["source_video_id"],
                "annotation_provenance": annotation["annotation_provenance"],
                **parsed,
                **extra_metadata,
            }
            record: dict[str, Any] = {
                "schema_version": SCHEMA_VERSION,
                "sample_id": f"FF_{sample_token}_{label_code}",
                "file_path": relative,
                "modality": modality,
                "label": role_label,
                "manipulation_type": annotated_method,
                "dataset_source": dataset_source,
                "original_source_id": str(annotation["original_source_id"]),
                "identity_id": str(annotation["identity_id"]),
                "speaker_id": str(annotation.get("speaker_id", NOT_APPLICABLE)),
                "language": str(annotation.get("language", UNKNOWN)),
                "dialect": str(annotation.get("dialect", UNKNOWN)),
                "license": str(annotation["license"]),
                "consent_status": str(annotation["consent_status"]),
                "collection_source": str(annotation["collection_source"]),
                "split_group": str(annotation["split_group"]),
                "file_hash": file_hash,
                "metadata": metadata,
            }
            if annotation.get("authorization_id") is not None:
                metadata["authorization_id"] = str(annotation["authorization_id"])
            if options.get("base_dir", base_dir) is not None:
                metadata["base_dir"] = str(
                    Path(options.get("base_dir", base_dir)).expanduser().resolve()
                )
            try:
                records.append(validate_record(record))
            except ManifestValidationError as exc:
                result.errors.append(f"{relative}: {exc}")
                continue

            versions.add(version)
            compressions.add(compression)
            method_counts[str(annotation["manipulation_type"])] = (
                method_counts.get(str(annotation["manipulation_type"]), 0) + 1
            )
            if relative.startswith("original_sequences/"):
                original_sources.add(relative.split("/")[1])

        for unused in sorted(set(annotations) - used_annotation_keys):
            result.warnings.append(f"Annotation references an unmatched file: {unused}")

        result.records = records
        result.missing_metadata = sorted(
            {
                f"{record['sample_id']}:{field}"
                for record in records
                for field in ("identity_id", "original_source_id", "license", "consent_status")
                if is_sentinel(record.get(field))
            }
        )
        result.details.update(
            {
                "dataset_source": dataset_source,
                "dataset_versions": sorted(versions),
                "compression_levels": sorted(compressions),
                "media_subdir": media_subdir,
                "modality": modality,
                "original_sources": sorted(original_sources),
                "manipulation_counts": dict(sorted(method_counts.items())),
                "candidate_count": len(candidates),
                "registered_entry_status": "BLOCKED",
            }
        )
        result.warnings.extend(
            [
                "Labels and manipulation categories come only from explicit annotations; "
                "folder roles were cross-checked, never used alone.",
                "Registry status remains BLOCKED until the data owner records accepted "
                "terms and a verified local copy.",
                "No original file was modified and no video was downloaded.",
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
    "DATASET_SOURCE",
    "ENV_ROOT",
    "FACEFORENSICS_SPEC",
    "FaceForensicsAdapter",
    "discover_faceforensics_root",
    "load_authorization_evidence",
]
