"""CLI inference dispatcher.

Pipelines are imported lazily so an optional/unsupported modality cannot break
image inference. This module measures elapsed time; it does not pretend to
enforce a hard timeout.
"""

from __future__ import annotations

import logging
import time
from typing import Any

import torch

from pipelines.model_cache import get_device

LOG = logging.getLogger(__name__)


def _base_result(type_: str) -> dict[str, Any]:
    return {"status": "error", "type": type_, "error_type": "unsupported"}


def run_inference(path: str, type_: str, generate_gradcam: bool = True) -> dict[str, Any]:
    """Dispatch one input to the appropriate pipeline."""

    start_time = time.perf_counter()
    LOG.info("Starting %s inference for %s", type_, path)

    try:
        if type_ == "image":
            from pipelines.image_pipeline import process_image

            result = process_image(path, generate_gradcam=generate_gradcam)
        elif type_ == "video":
            from pipelines.video_pipeline import process_video

            result = process_video(path)
        elif type_ == "audio":
            from pipelines.audio_pipeline import process_audio

            result = process_audio(path)
        elif type_ == "document":
            from pipelines.document_pipeline import process_document

            result = process_document(path)
        elif type_ == "webcam":
            from pipelines.webcam_pipeline import process_webcam

            result = process_webcam()
        else:
            result = _base_result(type_ or "unknown")
            result["error"] = (
                f"Unsupported input type: {type_}. Supported: image, video, "
                "audio (not supported), document (not supported), webcam (not supported)."
            )
    except ModuleNotFoundError as exc:
        LOG.exception("Optional dependency missing for %s", type_)
        result = _base_result(type_)
        result["error_type"] = "missing_dependency"
        result["error"] = f"Required module is unavailable: {exc.name}"
    except Exception as exc:
        LOG.exception("Unexpected error during %s inference", type_)
        result = _base_result(type_)
        result["error_type"] = "internal_error"
        result["error"] = f"{type(exc).__name__} during {type_} inference"

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    result.setdefault("dispatch_time_ms", round(elapsed_ms, 3))
    result.setdefault("device", str(get_device()))
    return result


__all__ = ["run_inference"]
