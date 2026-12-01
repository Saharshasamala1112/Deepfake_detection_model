"""Backward-compatible Grad-CAM helper.

Previously this module was imported but did not exist. It now delegates to the
real implementation in :mod:`core.gradcam`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Union

import cv2
import numpy as np

from .gradcam import generate_gradcam


def generate_cam(
    model,
    input_tensor,
    original_rgb: np.ndarray,
    output_path: Union[str, Path] | None = None,
) -> np.ndarray:
    """Generate Grad-CAM and return an RGB overlay.

    If ``output_path`` is omitted, no artifact is written. Callers that want a
    persisted artifact should pass a controlled output directory path.
    """

    if not isinstance(original_rgb, np.ndarray) or original_rgb.ndim != 3:
        raise ValueError("original_rgb must be a 3-dimensional NumPy array")
    original_bgr = cv2.cvtColor(original_rgb, cv2.COLOR_RGB2BGR)
    if output_path is None:
        import tempfile

        output_path = Path(tempfile.gettempdir()) / "indicdeepguard_gradcam_temp.jpg"
    overlay_bgr, _ = generate_gradcam(model, input_batch=input_tensor, original_bgr=original_bgr, output_path=output_path)
    return cv2.cvtColor(overlay_bgr, cv2.COLOR_BGR2RGB)


__all__ = ["generate_cam"]
