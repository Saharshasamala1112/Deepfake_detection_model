"""Image adapter over the verified EfficientNet-B0 baseline.

The adapter reuses the canonical preprocessing and one-logit model. It does
not create a new model, download weights, or infer localization evidence.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torch import nn

from core.interfaces.contracts import EvidenceItem, ModalityResult
from core.model import ARCHITECTURE_NAME, logits_to_fake_probability
from core.preprocessing import bgr_to_rgb, build_eval_transform, image_to_batch


def load_rgb_image(path: str | Path) -> np.ndarray:
    """Load an image file through OpenCV and convert it to RGB uint8."""

    image_path = Path(path).expanduser()
    if not image_path.is_file():
        raise FileNotFoundError(f"Image not found: {image_path}")
    decoded = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if decoded is None:
        raise ValueError(f"Image could not be decoded: {image_path}")
    return bgr_to_rgb(decoded)


def image_result_from_model(
    model: nn.Module,
    image: np.ndarray,
    *,
    threshold: float = 0.5,
    device: torch.device | str | None = None,
    sample_id: str | None = None,
) -> ModalityResult:
    """Run one verified image model on one RGB image and wrap the output."""

    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if not isinstance(image, np.ndarray):
        raise TypeError("image must be an RGB NumPy array")

    active_device = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )
    was_training = model.training
    model.eval()
    try:
        batch = image_to_batch(image, transform=build_eval_transform()).to(active_device)
        with torch.inference_mode():
            logits = model(batch)
        probability = float(logits_to_fake_probability(logits)[0].item())
    finally:
        model.train(was_training)

    prediction = "FAKE" if probability >= threshold else "REAL"
    prefix = f" for {sample_id}" if sample_id else ""
    evidence = (
        EvidenceItem(
            kind="prediction",
            modality="image",
            description=f"One-logit EfficientNet-B0 classification{prefix}",
            score=round(probability, 6),
            provenance=f"{ARCHITECTURE_NAME}_logit_sigmoid",
        ),
    )
    return ModalityResult(
        modality="image",
        status="SUCCESS",
        prediction=prediction,
        fake_probability=round(probability, 6),
        confidence=round(max(probability, 1.0 - probability), 6),
        reliability=None,
        model_name=ARCHITECTURE_NAME,
        evidence=evidence,
        reasons=(),
        limitations=(
            "Single-image result from an existing image classifier.",
            "No spatial localization, temporal analysis, audio analysis or "
            "Indic-language performance claim is produced.",
        ),
    )


def image_result_dict(result: ModalityResult) -> dict[str, Any]:
    """Return the contract serialization used by downstream evidence reports."""

    return result.to_dict()


__all__ = [
    "image_result_dict",
    "image_result_from_model",
    "load_rgb_image",
]
