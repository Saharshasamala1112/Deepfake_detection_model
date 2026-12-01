"""Pure-PyTorch Grad-CAM for the EfficientNet-B0 visual model.

No external Grad-CAM package or runtime installation is required.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from torch import Tensor, nn


class _ActivationCapture:
    def __init__(self) -> None:
        self.activation: Optional[Tensor] = None
        self.gradient: Optional[Tensor] = None

    def forward_hook(self, _module: nn.Module, _inputs: tuple, output: Tensor) -> None:
        self.activation = output
        output.register_hook(self.backward_hook)

    def backward_hook(self, gradient: Tensor) -> None:
        self.gradient = gradient


def generate_gradcam(
    model: nn.Module,
    input_batch: Tensor,
    original_bgr: np.ndarray,
    output_path: Union[str, Path],
) -> Tuple[np.ndarray, np.ndarray]:
    """Generate and save a real Grad-CAM overlay.

    Args:
        model: A ``DeepfakeModel`` instance.
        input_batch: Normalized batch shaped ``(1, 3, H, W)``.
        original_bgr: Original OpenCV BGR image used for the overlay.
        output_path: Controlled destination for the overlay image.

    Returns:
        ``(overlay_bgr, heatmap_uint8)``.

    Raises:
        ValueError: For invalid input shapes/images.
        RuntimeError: If gradients or activations are unavailable.
    """

    if input_batch.ndim != 4 or input_batch.shape[0] != 1:
        raise ValueError(
            f"Grad-CAM expects a single-image batch, got {tuple(input_batch.shape)}"
        )
    if not isinstance(original_bgr, np.ndarray) or original_bgr.ndim != 3:
        raise ValueError("original_bgr must be a 3-dimensional NumPy array")
    if original_bgr.shape[0] <= 0 or original_bgr.shape[1] <= 0:
        raise ValueError("original_bgr is empty")

    target_getter = getattr(model, "gradcam_target_layer", None)
    target_layer = target_getter() if callable(target_getter) else None
    if target_layer is None:
        raise RuntimeError("Model does not expose a Grad-CAM target layer")

    capture = _ActivationCapture()
    handle = target_layer.register_forward_hook(capture.forward_hook)
    model.eval()
    try:
        model.zero_grad(set_to_none=True)
        logits = model(input_batch)
        if logits.ndim != 2 or logits.shape[1] != 1:
            raise RuntimeError(
                f"Expected one logit per image, got {tuple(logits.shape)}"
            )
        score = logits[:, 0]
        score.backward()

        if capture.activation is None or capture.gradient is None:
            raise RuntimeError("Grad-CAM hooks did not capture activations/gradients")

        activations = capture.activation.detach()
        gradients = capture.gradient.detach()
        if not torch.isfinite(activations).all() or not torch.isfinite(gradients).all():
            raise RuntimeError("Non-finite values in Grad-CAM activations/gradients")

        weights = gradients.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * activations).sum(dim=1, keepdim=True))
        cam = F.interpolate(
            cam,
            size=(original_bgr.shape[0], original_bgr.shape[1]),
            mode="bilinear",
            align_corners=False,
        )
        heatmap_float = cam[0, 0].cpu().numpy()
        heatmap_min = float(heatmap_float.min())
        heatmap_max = float(heatmap_float.max())
        if not np.isfinite(heatmap_float).all() or heatmap_max - heatmap_min <= 1e-12:
            raise RuntimeError("Degenerate Grad-CAM heatmap")

        normalized = (heatmap_float - heatmap_min) / (heatmap_max - heatmap_min)
        heatmap = (np.clip(normalized, 0.0, 1.0) * 255.0).astype(np.uint8)
        color_map = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
        overlay = cv2.addWeighted(original_bgr, 0.5, color_map, 0.5, 0)

        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(destination), overlay):
            raise RuntimeError(f"Failed to write Grad-CAM artifact: {destination}")
        return overlay, heatmap
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


__all__ = ["generate_gradcam"]
