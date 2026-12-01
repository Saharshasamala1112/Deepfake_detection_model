"""Experimental frame-based video scoring.

Phase 0 explicitly does not implement temporal deepfake analysis. This module
applies the verified image classifier to sampled frames and labels the output
as experimental frame-based scoring.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import torch

from core.config import get_settings
from core.model import ARCHITECTURE_NAME
from core.preprocessing import bgr_to_rgb, build_eval_transform, image_to_batch
from pipelines.model_cache import get_device, load_model

LOG = logging.getLogger(__name__)


def _error(message: str, error_type: str = "invalid_video") -> Dict[str, Any]:
    return {
        "status": "error",
        "type": "video",
        "error_type": error_type,
        "error": message,
    }


def process_video(
    path: Union[str, Path],
    model: Optional[torch.nn.Module] = None,
    model_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    frame_sample_rate: int = 30,
    max_frames: int = 30,
    threshold: Optional[float] = None,
) -> Dict[str, Any]:
    start_time = time.perf_counter()
    video_path = Path(path).expanduser()

    if not video_path.is_file():
        return _error(f"Video not found: {video_path}", "not_found")
    if frame_sample_rate < 1 or max_frames < 1:
        return _error("frame_sample_rate and max_frames must be positive", "invalid_configuration")

    active_device = (
        torch.device(device)
        if isinstance(device, str)
        else (device or (next(model.parameters()).device if model is not None else get_device()))
    )
    settings = get_settings()
    active_threshold = settings.threshold if threshold is None else float(threshold)

    try:
        selected_model = model or load_model(model_path=model_path, device=active_device)
        selected_model.to(active_device)
        selected_model.eval()

        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            return _error("Video file could not be opened by OpenCV", "invalid_video")

        fps = float(capture.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        transform = build_eval_transform()
        frame_scores: list[float] = []
        suspicious_frames: list[dict[str, Any]] = []
        frame_index = 0
        processed = 0

        while processed < max_frames:
            ok, frame_bgr = capture.read()
            if not ok:
                break
            if frame_index % frame_sample_rate != 0:
                frame_index += 1
                continue

            rgb = bgr_to_rgb(frame_bgr)
            batch = image_to_batch(rgb, transform=transform).to(active_device)
            with torch.inference_mode():
                logits = selected_model(batch)
            fake_probability = float(torch.sigmoid(logits[0, 0]).item())
            frame_scores.append(fake_probability)
            if fake_probability >= active_threshold:
                suspicious_frames.append(
                    {
                        "frame_index": frame_index,
                        "timestamp_seconds": round(frame_index / fps, 3) if fps > 0 else None,
                        "fake_probability": round(fake_probability, 6),
                    }
                )
            frame_index += 1
            processed += 1
        capture.release()
    except Exception as exc:
        LOG.exception("Experimental video scoring failed for %s", video_path)
        return _error(
            f"Video processing failed: {type(exc).__name__}: {exc}",
            "processing_error",
        )

    if not frame_scores:
        return _error("No frames could be processed", "no_frames")

    mean_score = sum(frame_scores) / len(frame_scores)
    prediction = "FAKE" if mean_score >= active_threshold else "REAL"
    return {
        "status": "success",
        "type": "video",
        "filename": video_path.name,
        "prediction": prediction,
        "fake_probability": round(mean_score, 6),
        "real_probability": round(1.0 - mean_score, 6),
        "confidence": round(max(mean_score, 1.0 - mean_score), 6),
        "threshold": float(active_threshold),
        "model": ARCHITECTURE_NAME,
        "analysis_mode": "experimental_frame_based_scoring",
        "temporal_analysis": False,
        "audio_analysis": False,
        "frames_processed": len(frame_scores),
        "total_frames": total_frames,
        "fps": fps,
        "suspicious_frames": suspicious_frames,
        "explanation": (
            "Mean sigmoid score of sampled frames from the image classifier. "
            "This is experimental frame-based scoring, not temporal deepfake analysis."
        ),
        "device": str(active_device),
        "total_time_ms": round((time.perf_counter() - start_time) * 1000.0, 3),
    }


__all__ = ["process_video"]
