"""Phase 3H.1 frame preprocessing for temporal clip construction.

Frame preprocessing reuses the centralized visual preprocessing contract
(``core.preprocessing``) so that sampled frames feed the established
EfficientNet-B0 / Xception input tensors without introducing a second,
incompatible pipeline. The final tensor contract stays ``(3, H, W)`` with
ImageNet normalization.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Sequence, Tuple

import cv2
import numpy as np
import torch
from torch import Tensor

from core.preprocessing import (
    bgr_to_rgb,
    build_eval_transform,
    validate_rgb_image,
)


@dataclass(frozen=True)
class FramePreprocessingConfig:
    """Explicit, hashable configuration for frame preprocessing."""

    image_size: Tuple[int, int] = (128, 128)
    preserve_aspect_ratio: bool = True
    interpolation: str = "linear"

    def __post_init__(self) -> None:
        size = self.image_size
        if (
            not isinstance(size, tuple)
            or len(size) != 2
            or isinstance(size[0], bool)
            or isinstance(size[1], bool)
            or not isinstance(size[0], int)
            or not isinstance(size[1], int)
            or size[0] <= 0
            or size[1] <= 0
        ):
            raise ValueError(f"image_size must be a positive (height, width) tuple, got {size!r}")
        if not isinstance(self.preserve_aspect_ratio, bool):
            raise ValueError("preserve_aspect_ratio must be a boolean")
        if self.interpolation not in {"nearest", "linear", "area", "cubic"}:
            raise ValueError(
                f"interpolation must be one of nearest, linear, area, cubic; got {self.interpolation!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "image_size": [int(self.image_size[0]), int(self.image_size[1])],
            "preserve_aspect_ratio": bool(self.preserve_aspect_ratio),
            "interpolation": str(self.interpolation),
        }

    @property
    def config_hash(self) -> str:
        payload = f"frame_preprocessing:{self.to_dict()}"
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:20]


def _interpolation_value(name: str) -> int:
    return {
        "nearest": cv2.INTER_NEAREST,
        "linear": cv2.INTER_LINEAR,
        "area": cv2.INTER_AREA,
        "cubic": cv2.INTER_CUBIC,
    }[name]


def resize_frame(
    image: np.ndarray,
    *,
    config: FramePreprocessingConfig,
) -> np.ndarray:
    """Resize one frame per the explicit preprocessing config.

    With ``preserve_aspect_ratio`` the frame is scaled to fit inside
    ``image_size`` and centered on a canvas of exactly ``image_size``. Without it,
    the frame is resized directly (aspect ratio not preserved).
    """

    rgb = validate_rgb_image(image)
    height, width = int(rgb.shape[0]), int(rgb.shape[1])
    target_height, target_width = int(config.image_size[0]), int(config.image_size[1])
    interpolation = _interpolation_value(config.interpolation)
    if config.preserve_aspect_ratio:
        scale = min(target_height / height, target_width / width)
        new_height = max(1, int(round(height * scale)))
        new_width = max(1, int(round(width * scale)))
        resized = cv2.resize(rgb, (new_width, new_height), interpolation=interpolation)
        canvas = np.zeros((target_height, target_width, 3), dtype=np.uint8)
        top = (target_height - new_height) // 2
        left = (target_width - new_width) // 2
        canvas[top : top + new_height, left : left + new_width] = resized
        return canvas
    return cv2.resize(rgb, (target_width, target_height), interpolation=interpolation)


def preprocess_frame(
    image_bgr: np.ndarray,
    *,
    config: FramePreprocessingConfig,
) -> Tensor:
    """Convert one BGR frame into a normalized ``(1, 3, H, W)`` model batch."""

    rgb = bgr_to_rgb(image_bgr)
    rgb = resize_frame(rgb, config=config)
    transform = build_eval_transform(image_size=tuple(config.image_size))
    tensor = transform(rgb)
    if not isinstance(tensor, Tensor):
        raise TypeError("Visual transform did not produce a torch.Tensor")
    target_shape = (3, int(config.image_size[0]), int(config.image_size[1]))
    if tuple(tensor.shape) != target_shape:
        raise ValueError(
            f"Expected a {target_shape} tensor, got {tuple(tensor.shape)}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError("Preprocessing produced non-finite tensor values")
    return tensor.unsqueeze(0)


def preprocess_frames(
    images: Sequence[np.ndarray],
    *,
    config: FramePreprocessingConfig,
) -> list[Tensor]:
    """Preprocess an ordered sequence of BGR frames into normalized batches."""

    return [preprocess_frame(image, config=config) for image in images]


def frame_preprocessing_config_hash(config: FramePreprocessingConfig) -> str:
    return config.config_hash


__all__ = [
    "FramePreprocessingConfig",
    "frame_preprocessing_config_hash",
    "preprocess_frame",
    "preprocess_frames",
    "resize_frame",
]
