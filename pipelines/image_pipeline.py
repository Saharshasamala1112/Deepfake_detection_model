"""Model-based image inference for the Phase 0 baseline."""

from __future__ import annotations

import logging
import re
import time
from pathlib import Path
from typing import Any, Dict, Optional, Union

import cv2
import torch

from core.config import get_settings
from core.gradcam import generate_gradcam as _generate_gradcam
from core.model import ARCHITECTURE_NAME
from core.preprocessing import IMAGE_SIZE, bgr_to_rgb, build_eval_transform, image_to_batch
from pipelines.model_cache import get_model_info, load_model

LOG = logging.getLogger(__name__)
_SAFE_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


def _safe_stem(filename: str) -> str:
    return _SAFE_NAME.sub("_", Path(filename).stem) or "image"


def _error(message: str, *, filename: str | None = None, error_type: str = "inference_error") -> Dict[str, Any]:
    response: Dict[str, Any] = {
        "status": "error",
        "type": "image",
        "error_type": error_type,
        "error": message,
    }
    if filename is not None:
        response["filename"] = filename
    return response


def process_image(
    image_path: Union[str, Path],
    model: Optional[torch.nn.Module] = None,
    model_path: Optional[Union[str, Path]] = None,
    device: Optional[Union[str, torch.device]] = None,
    output_dir: Optional[Union[str, Path]] = None,
    artifact_url_prefix: Optional[str] = None,
    generate_gradcam: bool = True,
    threshold: Optional[float] = None,
    ae_model=None,
    ae_model_path=None,
) -> Dict[str, Any]:
    """Run the verified visual model on one image.

    Returns a structured result. Errors are explicit; the function never
    returns REAL/FAKE as a fallback.
    """

    if ae_model is not None or ae_model_path is not None:
        return _error(
            "Autoencoder reconstruction scoring is not implemented in Phase 0.",
            error_type="not_supported",
        )

    start_time = time.perf_counter()
    settings = get_settings()
    path = Path(image_path).expanduser()
    filename = path.name

    if not path.is_file():
        return _error(f"Image not found: {path}", filename=filename, error_type="not_found")
    if path.suffix.lower() not in settings.allowed_image_extensions:
        return _error(
            f"Unsupported image extension: {path.suffix or '(none)'}",
            filename=filename,
            error_type="unsupported_format",
        )
    if path.stat().st_size == 0:
        return _error("Image file is empty", filename=filename, error_type="invalid_image")

    image_bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image_bgr is None:
        return _error(
            "Image could not be decoded by OpenCV",
            filename=filename,
            error_type="invalid_image",
        )

    try:
        image_rgb = bgr_to_rgb(image_bgr)
        transform = build_eval_transform()
        batch = image_to_batch(image_rgb, transform=transform)
        if device is not None or model is None:
            from pipelines.model_cache import get_device

            active_device = torch.device(device) if isinstance(device, str) else device
            if active_device is None:
                active_device = get_device()
        else:
            active_device = next(model.parameters()).device
    except Exception as exc:
        return _error(
            f"Image preprocessing failed: {type(exc).__name__}: {exc}",
            filename=filename,
            error_type="preprocessing_error",
        )

    try:
        if model is None:
            model = load_model(model_path=model_path, device=active_device)
        model.to(active_device)
        model.eval()
        batch = batch.to(active_device)
    except Exception as exc:
        return _error(
            f"Model initialization failed: {type(exc).__name__}: {exc}",
            filename=filename,
            error_type="model_unavailable",
        )

    active_threshold = settings.threshold if threshold is None else float(threshold)
    inference_start = time.perf_counter()
    try:
        with torch.inference_mode():
            logits = model(batch)
        if logits.ndim != 2 or logits.shape[0] != 1 or logits.shape[1] != 1:
            raise RuntimeError(f"Unexpected model output shape: {tuple(logits.shape)}")
        fake_probability = float(torch.sigmoid(logits[0, 0]).item())
        if not 0.0 <= fake_probability <= 1.0:
            raise RuntimeError("Model produced a non-probabilistic score")
    except Exception as exc:
        return _error(
            f"Model inference failed: {type(exc).__name__}: {exc}",
            filename=filename,
            error_type="inference_error",
        )
    inference_ms = (time.perf_counter() - inference_start) * 1000.0

    real_probability = 1.0 - fake_probability
    prediction = "FAKE" if fake_probability >= active_threshold else "REAL"
    selected_confidence = (
        fake_probability if prediction == "FAKE" else real_probability
    )

    artifacts: Dict[str, Any] = {"gradcam": None}
    explanation_status = "not_requested"
    if generate_gradcam:
        artifact_dir = (
            Path(output_dir).expanduser() if output_dir is not None else settings.output_dir
        )
        artifact_dir.mkdir(parents=True, exist_ok=True)
        cam_path = artifact_dir / f"{_safe_stem(filename)}_gradcam.jpg"
        try:
            _generate_gradcam(
                model=model,
                input_batch=batch,
                original_bgr=image_bgr,
                output_path=cam_path,
            )
            url = None
            if artifact_url_prefix:
                url = f"{artifact_url_prefix.rstrip('/')}/{cam_path.name}"
            artifacts["gradcam"] = {
                "path": str(cam_path.resolve()),
                "url": url,
            }
            explanation_status = "generated"
        except Exception as exc:
            explanation_status = "unavailable"
            artifacts["gradcam_error"] = f"{type(exc).__name__}: {exc}"
            LOG.warning("Grad-CAM unavailable for %s: %s", path, exc)

    checkpoint_path = None
    selection_reason = None
    if model_path is None:
        info = get_model_info(model_path=model_path, device=active_device)
        if info is not None:
            checkpoint_path = str(info.checkpoint_path)
            selection_reason = info.selection_reason

    result: Dict[str, Any] = {
        "status": "success",
        "type": "image",
        "filename": filename,
        "prediction": prediction,
        "fake_probability": round(fake_probability, 6),
        "real_probability": round(real_probability, 6),
        "confidence": round(selected_confidence, 6),
        "threshold": float(active_threshold),
        "model": ARCHITECTURE_NAME,
        "checkpoint": checkpoint_path or (str(model_path) if model_path else None),
        "checkpoint_selection_reason": selection_reason,
        "input_size": list(IMAGE_SIZE),
        "device": str(active_device),
        "inference_time_ms": round(inference_ms, 3),
        "total_time_ms": round((time.perf_counter() - start_time) * 1000.0, 3),
        "explanation": (
            "Model-based EfficientNet-B0 classification of a single image. "
            "The probability is sigmoid(logit); no reconstruction or heuristic score is used."
        ),
        "explanation_status": explanation_status,
        "artifacts": artifacts,
        "gradcam": artifacts["gradcam"]["url"] if artifacts["gradcam"] else None,
        "gradcam_path": (
            artifacts["gradcam"]["path"] if artifacts["gradcam"] else None
        ),
    }
    LOG.info(
        "Image inference complete: %s fake_probability=%.4f prediction=%s",
        filename,
        fake_probability,
        prediction,
    )
    return result


__all__ = ["process_image"]
