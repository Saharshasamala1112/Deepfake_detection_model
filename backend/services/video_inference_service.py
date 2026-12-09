"""Phase 3H.5 video forensic API service.

HTTP concerns stay in the route; this module validates uploads, streams them to
a bounded temporary file, invokes the existing Phase 3H.4 pipeline and builds an
explicit experimental response with model-readiness metadata.

No untrained output is ever presented as a FAKE/REAL verdict.
"""

from __future__ import annotations

import hmac
import os
import tempfile
import uuid
from pathlib import Path
from typing import Any, Mapping, Optional

from fastapi import UploadFile
from torch import nn

from core.config import Settings, get_settings
from core.temporal import FrameSamplingConfig, SegmentDecoderConfig
from core.video import VideoLimits
from pipelines.video_forensic_pipeline import (
    VideoForensicAnalysisResult,
    analyze_video,
)

VIDEO_API_ANALYSIS_MODE = "experimental_video_forensics"
VIDEO_API_TEMPORAL_DETAIL_SCHEMA = "indicdeepguard_video_temporal_detail_v1"

VIDEO_API_CLAIM_BOUNDARY = (
    "Experimental software integration output from models that are untrained or "
    "only locally initialized. Scores are uncalibrated and are not probabilities "
    "or confidence values. No FAKE/REAL verdict is produced. A run with no "
    "suspicious segments does not establish that a video is authentic."
)

NO_VERDICT_REASON = (
    "No verdict is available: the temporal and localization models are not "
    "trained and independently validated in this checkout. The response reports "
    "experimental software output only."
)

_UPLOAD_CHUNK_BYTES = 1024 * 1024

_VIDEO_MIME_BY_SUFFIX = {
    ".mp4": "video/mp4",
    ".avi": "video/x-msvideo",
    ".mov": "video/quicktime",
    ".mkv": "video/x-matroska",
    ".webm": "video/webm",
}

_GENERIC_MIME_TYPES = frozenset({"", "application/octet-stream"})

_INPUT_FAILURE_TYPES = {
    "MISSING": "invalid_upload",
    "EMPTY": "empty_upload",
    "UNSUPPORTED_FORMAT": "unsupported_format",
    "UNSUPPORTED_CODEC": "unsupported_format",
    "CORRUPTED": "corrupted_video",
    "DECODE_FAILED": "corrupted_video",
    "LIMITS_EXCEEDED": "resource_limit",
    "INVALID": "invalid_upload",
}


class VideoApiError(ValueError):
    """A client-visible video API failure with an explicit error type."""

    def __init__(self, message: str, *, error_type: str) -> None:
        super().__init__(message)
        self.error_type = error_type


def require_video_api_access(
    authorization: Optional[str], settings: Settings
) -> str:
    """Fail-closed bearer-token gate for the experimental video endpoint.

    There is no authentication system in this checkout, so the endpoint is
    disabled unless an operator explicitly configures both the enable flag and
    a token. This is a stopgap, not a complete authorization model.
    """

    if not settings.video_api_enabled:
        raise VideoApiError(
            "The experimental video analysis API is disabled.",
            error_type="video_api_disabled",
        )
    token = settings.video_api_token
    if not token:
        raise VideoApiError(
            "No video API access token is configured.",
            error_type="video_api_token_not_configured",
        )
    if not authorization or not authorization.strip():
        raise VideoApiError(
            "A bearer token is required.", error_type="unauthorized"
        )
    scheme, _, credentials = authorization.partition(" ")
    provided = credentials.strip()
    if scheme.strip().lower() != "bearer" or not provided:
        raise VideoApiError(
            "A bearer token is required.", error_type="unauthorized"
        )
    if not hmac.compare_digest(
        provided.encode("utf-8"), token.encode("utf-8")
    ):
        raise VideoApiError(
            "The bearer token is invalid.", error_type="unauthorized"
        )
    return "bearer"


def validate_video_upload(upload: UploadFile, settings: Settings) -> str:
    """Validate extension, declared MIME type and declared size.

    The actual container/codec is validated later by the Phase 3H.1 ingestion
    stage; neither the filename nor the MIME type is trusted as content proof.
    """

    filename = upload.filename or "upload"
    suffix = Path(filename).suffix.lower()
    if suffix not in settings.allowed_video_extensions:
        raise VideoApiError(
            "Unsupported video extension. Allowed: "
            + ", ".join(settings.allowed_video_extensions),
            error_type="unsupported_format",
        )
    mime_type = (
        (upload.content_type or "").split(";", 1)[0].strip().lower()
    )
    if mime_type not in _GENERIC_MIME_TYPES:
        expected = _VIDEO_MIME_BY_SUFFIX.get(suffix)
        if expected is None or mime_type != expected:
            raise VideoApiError(
                "File extension and MIME type do not match.",
                error_type="invalid_upload",
            )
    max_bytes = min(
        settings.video_api_max_upload_bytes, settings.max_video_bytes
    )
    if upload.size is not None and upload.size > max_bytes:
        raise VideoApiError(
            f"Uploaded video exceeds the {max_bytes} byte limit.",
            error_type="upload_too_large",
        )
    return suffix


def persist_upload_bounded(
    upload: UploadFile, *, suffix: str, max_bytes: int
) -> Path:
    """Stream an upload into a unique temporary file with a hard byte limit.

    The upload is never fully buffered in memory. On any failure the temporary
    file is removed before the error propagates.
    """

    stream = upload.file
    try:
        stream.seek(0)
    except (AttributeError, OSError):
        pass
    handle = tempfile.NamedTemporaryFile(
        prefix="indicdeepguard_video_", suffix=suffix, delete=False
    )
    destination = Path(handle.name)
    total = 0
    try:
        while True:
            chunk = stream.read(_UPLOAD_CHUNK_BYTES)
            if not chunk:
                break
            total += len(chunk)
            if total > max_bytes:
                raise VideoApiError(
                    f"Uploaded video exceeds the {max_bytes} byte limit.",
                    error_type="upload_too_large",
                )
            handle.write(chunk)
        handle.flush()
    except BaseException:
        handle.close()
        destination.unlink(missing_ok=True)
        raise
    handle.close()
    if total == 0:
        destination.unlink(missing_ok=True)
        raise VideoApiError(
            "Uploaded video is empty.", error_type="empty_upload"
        )
    return destination


def _public_video_metadata(metadata: Any) -> Optional[dict[str, Any]]:
    if metadata is None:
        return None
    payload = metadata.to_dict()
    payload.pop("path", None)
    return payload


def _display_filename(filename: Optional[str]) -> str:
    """Return a basename only, neutralizing both POSIX and Windows separators."""

    value = (filename or "upload").replace("\\", "/")
    return value.rsplit("/", 1)[-1] or "upload"


def _public_error(entry: Mapping[str, Any], temp_path: Path) -> dict[str, Any]:
    message = str(entry.get("error", ""))
    for token, replacement in (
        (str(temp_path), "<upload>"),
        (str(temp_path.parent), "<upload-directory>"),
    ):
        message = message.replace(token, replacement)
    return {
        "stage": entry.get("stage"),
        "error_type": entry.get("error_type"),
        "error": message,
        "clip_id": entry.get("clip_id"),
    }


def _capability_status(result: VideoForensicAnalysisResult) -> str:
    if not result.models:
        return "UNAVAILABLE"
    if any(
        record.readiness == "EXPERIMENTAL_UNTRAINED"
        for record in result.models
    ):
        return "EXPERIMENTAL_UNTRAINED"
    return "EXPERIMENTAL_LOCAL_CHECKPOINT_UNVALIDATED"


def build_video_response(
    result: VideoForensicAnalysisResult,
    *,
    filename: str,
    request_id: str,
    temp_path: Path,
) -> dict[str, Any]:
    """Build the explicit experimental API payload from a pipeline result."""

    status = {
        "SUCCESS": "experimental",
        "PARTIAL": "partial",
        "BLOCKED": "blocked",
    }[result.status]
    clip_classification = [
        {
            "clip_id": record.clip.clip_id,
            "clip_logit": record.localization.clip_logit,
            "uncalibrated_score": record.localization.clip_fake_probability,
            "status": "experimental_uncalibrated",
        }
        for record in result.clips
    ]
    return {
        "status": status,
        "request_id": request_id,
        "type": "video",
        "filename": filename,
        "analysis_mode": VIDEO_API_ANALYSIS_MODE,
        "capability_status": _capability_status(result),
        "verdict_available": False,
        "verdict_unavailable_reason": NO_VERDICT_REASON,
        "video": _public_video_metadata(result.metadata),
        "processing": {
            "validation_status": result.validation.status,
            "sampling": dict(result.sampling),
            "clip_count": len(result.clips),
            "sampled_frame_count": len(
                result.sampling.get("sampled_frame_indices", [])
            ),
            "decoder_config": dict(result.decoder_config),
            "warnings": list(result.warnings),
        },
        "model_readiness": [record.to_dict() for record in result.models],
        "clip_classification": clip_classification,
        "temporal_detail": {
            "schema": VIDEO_API_TEMPORAL_DETAIL_SCHEMA,
            "clips": [record.to_dict() for record in result.clips],
        },
        "evidence": [item.to_dict() for item in result.evidence],
        "errors": [_public_error(entry, temp_path) for entry in result.errors],
        "warnings": list(result.warnings),
        "claim_boundary": VIDEO_API_CLAIM_BOUNDARY,
    }


def _raise_for_input_failure(result: VideoForensicAnalysisResult) -> None:
    if result.status != "BLOCKED" or result.validation.status == "VALID":
        return
    error_type = _INPUT_FAILURE_TYPES.get(
        result.validation.status, "invalid_upload"
    )
    raise VideoApiError(
        f"The uploaded video could not be validated: {result.validation.status}",
        error_type=error_type,
    )


def _raise_for_model_failure(result: VideoForensicAnalysisResult) -> None:
    if result.status != "BLOCKED":
        return
    if any(entry.get("stage") == "model_initialization" for entry in result.errors):
        raise VideoApiError(
            "The video analysis models could not be initialized. No fallback "
            "weights are used.",
            error_type="model_unavailable",
        )


def analyze_video_upload(
    upload: UploadFile,
    *,
    settings: Optional[Settings] = None,
    request_id: Optional[str] = None,
    sampling: FrameSamplingConfig = FrameSamplingConfig(),
    clip_length: int = 8,
    stride: int = 8,
    decoder_config: Optional[SegmentDecoderConfig] = None,
    spatial_backbone: Optional[nn.Module] = None,
    localization_model: Optional[nn.Module] = None,
    checkpoints: Optional[Mapping[str, str | Path]] = None,
) -> dict[str, Any]:
    """Validate, persist, analyze and serialize one uploaded video.

    The temporary file is removed on success and on every failure path.
    """

    active_settings = settings or get_settings()
    suffix = validate_video_upload(upload, active_settings)
    max_bytes = min(
        active_settings.video_api_max_upload_bytes,
        active_settings.max_video_bytes,
    )
    temp_path = persist_upload_bounded(upload, suffix=suffix, max_bytes=max_bytes)
    try:
        result = analyze_video(
            temp_path,
            sampling=sampling,
            clip_length=clip_length,
            stride=stride,
            decoder_config=decoder_config,
            limits=VideoLimits.from_settings(active_settings),
            spatial_backbone=spatial_backbone,
            localization_model=localization_model,
            checkpoints=checkpoints,
        )
        _raise_for_input_failure(result)
        _raise_for_model_failure(result)
        return build_video_response(
            result,
            filename=_display_filename(upload.filename),
            request_id=request_id or uuid.uuid4().hex,
            temp_path=temp_path,
        )
    finally:
        try:
            os.unlink(temp_path)
        except FileNotFoundError:
            pass


__all__ = [
    "NO_VERDICT_REASON",
    "VIDEO_API_ANALYSIS_MODE",
    "VIDEO_API_CLAIM_BOUNDARY",
    "VIDEO_API_TEMPORAL_DETAIL_SCHEMA",
    "VideoApiError",
    "analyze_video_upload",
    "build_video_response",
    "persist_upload_bounded",
    "require_video_api_access",
    "validate_video_upload",
]
