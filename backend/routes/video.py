"""Experimental video forensic analysis endpoint (Phase 3H.5).

The endpoint is disabled by default and requires an operator-configured bearer
token. It never returns a FAKE/REAL verdict for untrained or unvalidated
models, and HTTP concerns stay separate from the pipeline in
``backend.services.video_inference_service``.
"""

from __future__ import annotations

import logging
import threading
from typing import Optional

from fastapi import (
    APIRouter,
    File,
    Header,
    HTTPException,
    Query,
    UploadFile,
    status,
)

from backend.schemas.video import VideoAnalyzeResponse
from backend.services.video_inference_service import (
    VideoApiError,
    analyze_video_upload,
    require_video_api_access,
)
from core.config import get_settings
from core.temporal import FrameSamplingConfig

LOG = logging.getLogger(__name__)

router = APIRouter(tags=["video"])

# One video analysis at a time: prevents unbounded concurrent video processing
# in the shared threadpool. Extra requests receive an explicit 429.
_VIDEO_SLOT = threading.Lock()

_ERROR_STATUS = {
    "invalid_upload": status.HTTP_400_BAD_REQUEST,
    "empty_upload": status.HTTP_400_BAD_REQUEST,
    "invalid_options": status.HTTP_400_BAD_REQUEST,
    "unsupported_format": status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
    "corrupted_video": status.HTTP_422_UNPROCESSABLE_ENTITY,
    "resource_limit": status.HTTP_422_UNPROCESSABLE_ENTITY,
    "upload_too_large": status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
    "unauthorized": status.HTTP_401_UNAUTHORIZED,
    "video_api_disabled": status.HTTP_503_SERVICE_UNAVAILABLE,
    "video_api_token_not_configured": status.HTTP_503_SERVICE_UNAVAILABLE,
    "model_unavailable": status.HTTP_503_SERVICE_UNAVAILABLE,
}


def _http_error(error_type: str, message: str) -> HTTPException:
    return HTTPException(
        status_code=_ERROR_STATUS.get(error_type, status.HTTP_400_BAD_REQUEST),
        detail={"error_type": error_type, "error": message},
    )


def build_sampling_config(
    *,
    max_frames: Optional[int],
    strategy: str,
    step: int,
    start_frame: int,
    settings,
) -> FrameSamplingConfig:
    """Build a sampling plan bounded by the existing server-side limits."""

    cap = int(settings.max_frames_per_pass)
    active_max = max_frames if max_frames is not None else min(32, cap)
    if active_max > cap:
        raise VideoApiError(
            f"max_frames must be <= {cap} (configured server limit).",
            error_type="invalid_options",
        )
    try:
        return FrameSamplingConfig(
            strategy=strategy,
            max_frames=active_max,
            step=step,
            start_frame=start_frame,
        )
    except ValueError as exc:
        raise VideoApiError(str(exc), error_type="invalid_options") from exc


@router.post("/analyze/video", response_model=VideoAnalyzeResponse)
def analyze_video_endpoint(
    file: UploadFile = File(...),
    max_frames: Optional[int] = Query(
        None, ge=1, description="Sampled frames per pass; capped by server settings"
    ),
    sampling_strategy: str = Query(
        "uniform", description="uniform or every_n_frames"
    ),
    sampling_step: int = Query(1, ge=1, description="Step for every_n_frames"),
    start_frame: int = Query(0, ge=0, description="First frame to consider"),
    clip_length: int = Query(8, ge=1, description="Frames per temporal clip"),
    stride: int = Query(8, ge=1, description="Frame offset between clips"),
    authorization: Optional[str] = Header(default=None),
) -> VideoAnalyzeResponse:
    settings = get_settings()
    try:
        require_video_api_access(authorization, settings)
        if (
            clip_length > settings.max_frames_per_pass
            or stride > settings.max_frames_per_pass
        ):
            raise VideoApiError(
                "clip_length and stride must be <= "
                f"{settings.max_frames_per_pass} (configured server limit).",
                error_type="invalid_options",
            )
        sampling = build_sampling_config(
            max_frames=max_frames,
            strategy=sampling_strategy,
            step=sampling_step,
            start_frame=start_frame,
            settings=settings,
        )
    except VideoApiError as exc:
        raise _http_error(exc.error_type, str(exc)) from exc

    if not _VIDEO_SLOT.acquire(blocking=False):
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error_type": "busy",
                "error": "Another video analysis is already running.",
            },
        )
    try:
        payload = analyze_video_upload(
            file,
            settings=settings,
            sampling=sampling,
            clip_length=clip_length,
            stride=stride,
        )
        # Auxiliary history only; persistence failures never affect this response.
        from backend.persistence import record_analysis

        record_analysis(
            kind="video",
            result=payload,
            filename=getattr(file, "filename", None),
        )
        return VideoAnalyzeResponse(**payload)
    except VideoApiError as exc:
        raise _http_error(exc.error_type, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001 - mapped to a generic 500 envelope
        LOG.exception("Experimental video analysis failed")
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail={
                "error_type": "processing_error",
                "error": "Video analysis failed.",
            },
        ) from exc
    finally:
        _VIDEO_SLOT.release()


__all__ = ["router"]
