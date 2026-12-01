"""Dataset adapters and extension interfaces.

Only adapters for data actually present locally produce records. Most named
external datasets are registered as blocked extension interfaces with their
expected layout and access notes; FaceForensics++, DFDC Preview and ForgeryNet
have real, read-only adapters in :mod:`data_engineering.adapters.faceforensics`,
:mod:`data_engineering.adapters.dfdc_preview` and
:mod:`data_engineering.adapters.forgerynet`. No adapter downloads data or
invents labels, identities, speakers, languages, consent or licences.
"""

from __future__ import annotations

import hashlib
import json
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from ..manifest import (
    NOT_APPLICABLE,
    UNKNOWN,
    ManifestValidationError,
    compute_file_hash,
    validate_record,
)

SUPPORTED_MEDIA_EXTENSIONS = {
    "image": {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"},
    "video": {".mp4", ".avi", ".mov", ".mkv", ".webm"},
    "audio": {".wav", ".mp3", ".flac", ".aac", ".ogg", ".m4a"},
    "document": {".txt", ".pdf", ".doc", ".docx"},
}


@dataclass
class AdapterResult:
    """Outcome of one adapter discovery pass."""

    dataset: str
    status: str
    records: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    unsupported_formats: list[str] = field(default_factory=list)
    missing_metadata: list[str] = field(default_factory=list)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "status": self.status,
            "sample_count": len(self.records),
            "warnings": self.warnings,
            "errors": self.errors,
            "unsupported_formats": self.unsupported_formats,
            "missing_metadata": sorted(set(self.missing_metadata)),
            "details": dict(self.details),
        }


class DatasetAdapter(ABC):
    """Interface every dataset adapter must implement."""

    name: str = "base"
    modalities: tuple[str, ...] = ()
    availability: str = "UNKNOWN"

    @abstractmethod
    def detect(self, root: Optional[Path]) -> bool:
        """Return whether a usable local dataset exists at ``root``."""

    @abstractmethod
    def discover(
        self,
        root: Optional[Path],
        *,
        base_dir: Optional[Path] = None,
        annotation_path: Optional[Path] = None,
        **options: Any,
    ) -> AdapterResult:
        """Read local structure and emit normalized manifest records."""


def _load_annotations(path: Optional[Path]) -> dict[str, dict[str, Any]]:
    """Load explicit per-file metadata from JSON/JSONL; never infer values."""

    if path is None:
        return {}
    annotation_file = Path(path).expanduser()
    if not annotation_file.is_file():
        raise FileNotFoundError(f"Annotation file not found: {annotation_file}")

    allowed_fields = {
        "label",
        "manipulation_type",
        "identity_id",
        "speaker_id",
        "language",
        "dialect",
        "license",
        "consent_status",
        "original_source_id",
        "collection_source",
        "split_group",
        "metadata",
    }
    annotations: dict[str, dict[str, Any]] = {}
    raw_items: list[Mapping[str, Any]]
    if annotation_file.suffix.lower() == ".jsonl":
        raw_items = []
        for line_number, line in enumerate(
            annotation_file.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if line.strip():
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ManifestValidationError(
                        f"{annotation_file}:{line_number}: invalid JSON: {exc.msg}"
                    ) from exc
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

    for index, item in enumerate(raw_items, start=1):
        file_path = item.get("file_path") or item.get("relative_path")
        if not isinstance(file_path, str) or not file_path.strip():
            raise ManifestValidationError(
                f"{annotation_file}: annotation {index} needs file_path/relative_path"
            )
        key = file_path.replace("\\", "/").lstrip("./")
        annotations[key] = {
            field_name: value
            for field_name, value in item.items()
            if field_name in allowed_fields and field_name != "file_path"
        }
    return annotations


class GenericFolderAdapter(DatasetAdapter):
    """Adapter for the Phase 0 ``real/`` and ``fake/`` folder convention.

    Folder names are treated as existing labels; they are not content-based
    label inference. All other metadata defaults to explicit sentinels unless
    supplied through an annotation file.
    """

    name = "generic_local_folder"
    modalities = ("image", "video", "audio", "document")
    availability = "AVAILABLE"

    def __init__(
        self,
        modality: str = "image",
        dataset_source: str = "LOCAL_UNSPECIFIED",
        consent_status: str = UNKNOWN,
    ) -> None:
        if modality not in SUPPORTED_MEDIA_EXTENSIONS:
            raise ValueError(f"Unsupported modality: {modality}")
        self.modality = modality
        self.dataset_source = dataset_source
        self.consent_status = consent_status

    def detect(self, root: Optional[Path]) -> bool:
        if root is None:
            return False
        folder = Path(root).expanduser()
        return (folder / "real").is_dir() and (folder / "fake").is_dir()

    def discover(
        self,
        root: Optional[Path],
        *,
        base_dir: Optional[Path] = None,
        annotation_path: Optional[Path] = None,
        **options: Any,
    ) -> AdapterResult:
        result = AdapterResult(dataset=self.name, status="BLOCKED")
        if not self.detect(root):
            result.errors.append(
                f"Expected real/ and fake/ folders under {root}; no records produced"
            )
            return result

        folder = Path(root).expanduser()
        extensions = SUPPORTED_MEDIA_EXTENSIONS[self.modality]
        annotations = _load_annotations(annotation_path)
        used_annotation_keys: set[str] = set()
        missing_metadata: set[str] = set()
        records: list[dict[str, Any]] = []

        for folder_label, label in (("real", "real"), ("fake", "fake")):
            for path in sorted((folder / folder_label).iterdir()):
                if not path.is_file():
                    continue
                suffix = path.suffix.lower()
                if suffix not in extensions:
                    result.unsupported_formats.append(str(path.relative_to(folder)))
                    continue

                relative = path.relative_to(folder).as_posix()
                annotation = annotations.get(relative, {})
                if relative in annotations:
                    used_annotation_keys.add(relative)
                declared_label = annotation.get("label", label)
                if declared_label != label:
                    result.errors.append(
                        f"{relative}: folder label {label!r} conflicts with annotation "
                        f"label {declared_label!r}; skipped"
                    )
                    continue

                manipulation_type = annotation.get(
                    "manipulation_type", NOT_APPLICABLE if label == "real" else UNKNOWN
                )
                identity_id = annotation.get("identity_id", UNKNOWN)
                speaker_id = annotation.get("speaker_id", UNKNOWN)
                language = annotation.get("language", UNKNOWN)
                dialect = annotation.get("dialect", UNKNOWN)
                license_value = annotation.get("license", UNKNOWN)
                consent_status = annotation.get("consent_status", self.consent_status)
                original_source_id = annotation.get("original_source_id", UNKNOWN)
                collection_source = annotation.get("collection_source", str(folder.resolve()))
                split_group = annotation.get("split_group", UNKNOWN)
                extra_metadata = dict(annotation.get("metadata", {}))

                for field_name, value in (
                    ("identity_id", identity_id),
                    ("speaker_id", speaker_id),
                    ("language", language),
                    ("license", license_value),
                    ("consent_status", consent_status),
                    ("manipulation_type", manipulation_type),
                    ("split_group", split_group),
                ):
                    if value == UNKNOWN:
                        missing_metadata.add(f"{relative}:{field_name}")

                try:
                    file_hash = compute_file_hash(path)
                except OSError as exc:
                    result.errors.append(f"{relative}: could not hash file: {exc}")
                    continue

                identity_token = hashlib.sha256(
                    f"{relative}:{file_hash}".encode("utf-8")
                ).hexdigest()[:20]
                record: dict[str, Any] = {
                    "schema_version": "1.0",
                    "sample_id": f"LOCAL_{identity_token}_{label[:1].upper()}",
                    "file_path": relative,
                    "modality": self.modality,
                    "label": label,
                    "manipulation_type": manipulation_type,
                    "dataset_source": self.dataset_source,
                    "original_source_id": original_source_id,
                    "identity_id": identity_id,
                    "speaker_id": speaker_id,
                    "language": language,
                    "dialect": dialect,
                    "license": license_value,
                    "consent_status": consent_status,
                    "collection_source": collection_source,
                    "split_group": split_group,
                    "file_hash": file_hash,
                    "metadata": {
                        "adapter": self.name,
                        "label_source": "explicit_folder_name",
                        "relative_path": relative,
                        **extra_metadata,
                    },
                }
                if options.get("base_dir", base_dir) is not None:
                    record["metadata"]["base_dir"] = str(
                        Path(options.get("base_dir", base_dir)).expanduser().resolve()
                    )
                try:
                    records.append(validate_record(record))
                except ManifestValidationError as exc:
                    result.errors.append(f"{relative}: {exc}")
                    continue

        for unused in sorted(set(annotations) - used_annotation_keys):
            result.warnings.append(f"Annotation references an unmatched file: {unused}")

        if not records:
            result.errors.append("No supported files produced manifest records")
            result.status = "BLOCKED"
        else:
            result.status = "COMPLETED"

        result.records = records
        result.missing_metadata = sorted(missing_metadata)
        result.warnings.extend(
            [
                "Folder labels are explicit annotations, not content-based labels.",
                "Unspecified provenance, consent, identity and language stay UNKNOWN.",
            ]
        )
        return result


@dataclass(frozen=True)
class AdapterSpec:
    """Documentation and extension contract for a known dataset."""

    name: str
    modality: str
    expected_layout: str
    access_notes: str
    required_metadata: tuple[str, ...]


_STUB_SPECS = (
    AdapterSpec(
        "celeb-df",
        "video/image",
        "Celeb-DF-v2/<Celeb-real|Celeb-synthesis|YouTube-real>/*",
        "Requires approved access; frame extraction must retain source video ID.",
        ("identity_id", "manipulation_type", "source_video_id"),
    ),
    AdapterSpec(
        "dfdc",
        "video",
        "dfdc_train_part_*/<video>.mp4 with metadata.json / train.csv",
        "Requires competition acceptance and local data; use provided label metadata only.",
        ("original_source_id", "manipulation_type", "split_group"),
    ),
    AdapterSpec(
        "deeperforensics",
        "video/image",
        "DeeperForensics-1.0/<real|fake>/* with identity/source annotations",
        "Requires approved access and local data.",
        ("identity_id", "manipulation_type", "source_video_id"),
    ),
    AdapterSpec(
        "wilddeepfake",
        "image/video",
        "WildDeepfake/<real|fake>/*",
        "Requires local data; do not infer manipulation type from filenames.",
        ("dataset_source", "manipulation_type"),
    ),
    AdapterSpec(
        "forgerynet",
        "image/video",
        "ForgeryNet/<split>/<label>/* with official annotations",
        "Requires local data and official annotation files.",
        ("manipulation_type", "original_source_id", "split_group"),
    ),
    AdapterSpec(
        "asvspoof",
        "audio",
        "ASVspoof/<year>/<track>/<protocol>/<LA|PA>/* with trial metadata",
        "Requires local data; use protocol files for labels and speaker IDs.",
        ("speaker_id", "manipulation_type", "original_source_id"),
    ),
    AdapterSpec(
        "wavefake",
        "audio",
        "WaveFake/<vocoder>/<utterance>.wav with source metadata",
        "Requires local data; manipulation type comes from vocoder metadata, not audio content.",
        ("speaker_id", "manipulation_type", "license"),
    ),
    AdapterSpec(
        "fakeavceleb",
        "multimodal",
        "FakeAVCeleb/<split>/<real-video|fake-video>/*",
        "Requires local data; preserve video and audio provenance separately.",
        ("identity_id", "speaker_id", "source_video_id", "manipulation_type"),
    ),
    AdapterSpec(
        "lav-df",
        "multimodal",
        "LAV-DF/<split>/<label>/* with local annotation JSON",
        "Requires local data and annotation files; no audio/video label inference.",
        ("identity_id", "speaker_id", "source_video_id", "manipulation_type"),
    ),
    AdapterSpec(
        "swecha",
        "audio/video",
        "Local Swecha contribution folders plus an explicit consent/label manifest",
        "Access, licence, consent and language metadata must be supplied separately. "
        "Authentic contributions are real only; no synthetic identity/voice generation.",
        ("consent_status", "license", "language", "dialect", "split_group"),
    ),
)


class StubDatasetAdapter(DatasetAdapter):
    """Documented extension interface for locally unavailable datasets."""

    availability = "BLOCKED_NOT_AVAILABLE"

    def __init__(self, spec: AdapterSpec) -> None:
        self.spec = spec
        self.name = spec.name
        self.modalities = tuple(spec.modality.split("/"))

    def detect(self, root: Optional[Path]) -> bool:
        return False

    def discover(
        self,
        root: Optional[Path],
        *,
        base_dir: Optional[Path] = None,
        annotation_path: Optional[Path] = None,
        **options: Any,
    ) -> AdapterResult:
        return AdapterResult(
            dataset=self.name,
            status="BLOCKED",
            errors=[
                f"{self.name} is not available in this checkout and must not be synthesized.",
                self.spec.access_notes,
            ],
            warnings=[
                f"Expected layout: {self.spec.expected_layout}",
                "Required metadata before integration: "
                + ", ".join(self.spec.required_metadata),
            ],
        )


_GENERIC = GenericFolderAdapter()
ADAPTER_REGISTRY: dict[str, DatasetAdapter] = {
    "generic_local_folder": _GENERIC,
    **{spec.name: StubDatasetAdapter(spec) for spec in _STUB_SPECS},
}

# The real adapters are imported after the base classes and registry are defined
# so they can subclass the shared interfaces without a circular dependency. They
# remain read-only adapters: no download, no licence acceptance.
from .faceforensics import (  # noqa: E402
    FACEFORENSICS_SPEC,
    FaceForensicsAdapter,
    discover_faceforensics_root,
)
from .dfdc_preview import (  # noqa: E402
    DFDC_PREVIEW_SPEC,
    DfdcPreviewAdapter,
    discover_dfdc_preview_root,
)
from .forgerynet import (  # noqa: E402
    FORGERYNET_SPEC,
    ForgeryNetAdapter,
    discover_forgerynet_root,
)

ADAPTER_REGISTRY[FACEFORENSICS_SPEC.name] = FaceForensicsAdapter(FACEFORENSICS_SPEC)
ADAPTER_REGISTRY[DFDC_PREVIEW_SPEC.name] = DfdcPreviewAdapter(DFDC_PREVIEW_SPEC)
ADAPTER_REGISTRY[FORGERYNET_SPEC.name] = ForgeryNetAdapter(FORGERYNET_SPEC)


def get_adapter(name: str) -> DatasetAdapter:
    key = name.strip().lower()
    if key not in ADAPTER_REGISTRY:
        raise KeyError(f"Unknown dataset adapter: {name}. Known: {sorted(ADAPTER_REGISTRY)}")
    return ADAPTER_REGISTRY[key]


def list_adapters() -> list[dict[str, Any]]:
    return [
        {
            "name": name,
            "modalities": list(adapter.modalities),
            "availability": adapter.availability,
        }
        for name, adapter in sorted(ADAPTER_REGISTRY.items())
    ]


__all__ = [
    "ADAPTER_REGISTRY",
    "AdapterResult",
    "AdapterSpec",
    "DFDC_PREVIEW_SPEC",
    "DatasetAdapter",
    "DfdcPreviewAdapter",
    "FACEFORENSICS_SPEC",
    "FORGERYNET_SPEC",
    "FaceForensicsAdapter",
    "ForgeryNetAdapter",
    "GenericFolderAdapter",
    "StubDatasetAdapter",
    "discover_dfdc_preview_root",
    "discover_faceforensics_root",
    "discover_forgerynet_root",
    "get_adapter",
    "list_adapters",
]
