"""Grad-CAM support check.

Phase 0 implements Grad-CAM in core/gradcam.py using only PyTorch/OpenCV.
This script intentionally does not install packages at runtime.
"""

from __future__ import annotations

import torch
import cv2

from core.gradcam import generate_gradcam


def main() -> int:
    print(f"PyTorch {torch.__version__}, OpenCV {cv2.__version__}")
    print("Grad-CAM support: implemented in core/gradcam.py (no runtime install required)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
