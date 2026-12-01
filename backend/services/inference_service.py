"""Image analysis service used by the API route.

HTTP concerns stay in the route; this module validates uploads, creates safe
temporary files and invokes the existing model-based image pipeline off the
event loop. Phase 3F adds optional forensic evidence through the shared
orchestrator without changing the legacy success fields.
"""

from __future__ import annotations

import asyncio
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from fastapi import UploadFile

from core.config import Settings, get_settings
from core.forensics.orchestrator import (
    ForensicAnalysisError,
    ForensicAnalysisOptions,
    build_transform_spec,
    run_visual_forensics,
)
from pipelines.model_cache import get_device

# Declared on AnalyzeResponse so every legacy key remains present even when
# forensic evidence is disabled. These are additive only.
FORENSIC_RESPONSE_KEYS = (
    "forensics",
    "components",
    "processing",
    "limitations",
    "provenance",
    "robustness_preview",
)

_MIME_BY_SUFFIX = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".bmp": "image/bmp",
    ".tif": "image/tiff",
    ".tiff": "image/tiff",
}

_SIGNATURES = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".bmp": (b"BM",),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
}


class AnalysisOptionError(ValueError):
    """A client-supplied forensic option is invalid."""

    error_type = "invalid_options"


async def _read_limited(upload: UploadFile, max_bytes: int) -> bytes:
    chunks: list[bytes] = []
    read_total = 0
    while True:
        chunk = await upload.read(1024 * 1024)
        if not chunk:
            break
        read_total += len(chunk)
        if read_total > max_bytes:
            raise ValueError(f"Uploaded file exceeds the {max_bytes} byte limit")
        chunks.append(chunk)
    if read_total == 0:
        raise ValueError("Uploaded file is empty")
    return b"".join(chunks)


def validate_upload(upload: UploadFile, settings: Settings) -> str:
    filename = upload.filename or "upload"
    suffix = Path(filename).suffix.lower()
    if suffix not in settings.allowed_image_extensions:
        raise ValueError(
            "Unsupported file extension. Allowed: "
            + ", ".join(settings.allowed_image_extensions)
        )
    mime_type = (upload.content_type or "").split(";", 1)[0].strip().lower()
    if mime_type not in settings.allowed_image_mime_types:
        raise ValueError(
            "Unsupported MIME type. Allowed: "
            + ", ".join(settings.allowed_image_mime_types)
        )
    if _MIME_BY_SUFFIX.get(suffix) != mime_type:
        raise ValueError("File extension and MIME type do not match")
    if upload.size is not None and upload.size > settings.max_upload_bytes:
        raise ValueError(f"Uploaded file exceeds the {settings.max_upload_bytes} byte limit")
    return suffix


def validate_image_signature(content: bytes, suffix: str) -> None:
    """Reject files whose leading bytes do not match the declared image type."""

    signatures = _SIGNATURES.get(suffix)
    if not signatures:
        raise AnalysisOptionError("Unsupported image signature")
    if not any(content.startswith(marker) for marker in signatures):
        raise ValueError("Uploaded file does not match its declared image format")


def build_analysis_options(
    *,
    generate_gradcam: bool,
    threshold: Optional[float],
    forensics: bool,
    include_regions: bool,
    include_descriptors: bool,
    include_uncertainty: bool,
    include_localization: bool,
    include_robustness: bool,
    robustness_transform: Optional[str],
    robustness_value: Optional[float],
    robustness_seed: int,
    compare_transformed_prediction: bool,
) -> ForensicAnalysisOptions:
    """Translate validated query options into the core orchestration config."""

    transform = None
    if robustness_transform:
        try:
            transform = build_transform_spec(
                robustness_transform, value=robustness_value, seed=robustness_seed
            )
        except (TypeError, ValueError) as exc:
            raise AnalysisOptionError(str(exc)) from exc
    active_robustness = bool(forensics and (include_robustness or transform is not None))
    try:
        return ForensicAnalysisOptions(
            include_suspicious_regions=bool(forensics and include_regions),
            include_descriptors=bool(forensics and include_descriptors),
            include_gradcam=bool(generate_gradcam),
            include_uncertainty=bool(forensics and include_uncertainty),
            include_localization=bool(forensics and include_localization),
            include_robustness=active_robustness,
            compare_transformed_prediction=bool(
                forensics and compare_transformed_prediction
            ),
            robustness_specs=(transform,) if transform is not None else (),
            threshold=threshold,
            artifact_url_prefix="/artifacts",
        )
    except (TypeError, ValueError) as exc:
        raise AnalysisOptionError(str(exc)) from exc


def _strip_additive_fields(result: Dict[str, Any]) -> Dict[str, Any]:
    """Return the exact legacy response shape when forensics are disabled."""

    return {
        key: value
        for key, value in result.items()
        if key not in FORENSIC_RESPONSE_KEYS
    }


async def analyze_upload(
    upload: UploadFile,
    *,
    generate_gradcam: bool = True,
    threshold: Optional[float] = None,
    settings: Optional[Settings] = None,
    forensics: bool = True,
    include_regions: bool = True,
    include_descriptors: bool = True,
    include_uncertainty: bool = True,
    include_localization: bool = False,
    include_robustness: bool = False,
    robustness_transform: Optional[str] = None,
    robustness_value: Optional[float] = None,
    robustness_seed: int = 0,
    compare_transformed_prediction: bool = False,
) -> Dict[str, Any]:
    active_settings = settings or get_settings()
    suffix = validate_upload(upload, active_settings)
    filename = Path(upload.filename or "upload").name
    content = await _read_limited(upload, active_settings.max_upload_bytes)
    validate_image_signature(content, suffix)
    options = build_analysis_options(
        generate_gradcam=generate_gradcam,
        threshold=threshold,
        forensics=forensics,
        include_regions=include_regions,
        include_descriptors=include_descriptors,
        include_uncertainty=include_uncertainty,
        include_localization=include_localization,
        include_robustness=include_robustness,
        robustness_transform=robustness_transform,
        robustness_value=robustness_value,
        robustness_seed=robustness_seed,
        compare_transformed_prediction=compare_transformed_prediction,
    )

    temp_path: Optional[Path] = None
    try:
        with tempfile.NamedTemporaryFile(
            suffix=suffix, prefix="indicdeepguard_upload_", delete=False
        ) as handle:
            handle.write(content)
            temp_path = Path(handle.name)

        active_settings.output_dir.mkdir(parents=True, exist_ok=True)
        analysis = await asyncio.to_thread(
            run_visual_forensics,
            temp_path,
            options=options,
            settings=active_settings,
        )
        result: Dict[str, Any] = analysis.to_dict()
        if not forensics:
            result = _strip_additive_fields(result)
        if result.get("status") == "success":
            result["filename"] = filename
        return result
    finally:
        if temp_path is not None:
            try:
                os.unlink(temp_path)
            except FileNotFoundError:
                pass


def health_payload(settings: Optional[Settings] = None) -> Dict[str, Any]:
    active_settings = settings or get_settings()
    return {
        "status": "ok",
        "project": "IndicDeepGuard Phase 0",
        "version": "0.1.0",
        "supported_capability": "image_deepfake_detection_baseline",
        "checkpoint": str(active_settings.checkpoint_path),
        "checkpoint_exists": active_settings.checkpoint_path.is_file(),
        "device": str(get_device()),
    }


__all__ = [
    "FORENSIC_RESPONSE_KEYS",
    "AnalysisOptionError",
    "analyze_upload",
    "build_analysis_options",
    "health_payload",
    "validate_image_signature",
    "validate_upload",
]
