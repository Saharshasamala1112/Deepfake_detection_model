"""Single source of truth for visual preprocessing.

The same RGB conversion, resize, tensor conversion and ImageNet normalization
are used by training, evaluation, CLI inference and the FastAPI backend.
"""

from __future__ import annotations

from typing import Tuple, Union

import cv2
import numpy as np
import torch
from torch import Tensor
from torchvision import transforms

IMAGE_SIZE: Tuple[int, int] = (128, 128)
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

ArrayLike = Union[np.ndarray, "torch.Tensor"]


def validate_rgb_image(image: np.ndarray) -> np.ndarray:
    """Validate an RGB uint8/HWC image and return it unchanged."""

    if not isinstance(image, np.ndarray):
        raise TypeError(f"Expected a NumPy RGB image, got {type(image).__name__}")
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(
            f"Expected an RGB image with shape (H, W, 3), got {image.shape}"
        )
    if image.shape[0] <= 0 or image.shape[1] <= 0:
        raise ValueError(f"Empty image is not allowed: {image.shape}")
    if image.dtype != np.uint8:
        raise TypeError(f"Expected uint8 image pixels, got dtype {image.dtype}")
    return image


def bgr_to_rgb(image_bgr: np.ndarray) -> np.ndarray:
    """Convert a non-empty 3-channel BGR image (OpenCV) to RGB."""

    if not isinstance(image_bgr, np.ndarray):
        raise TypeError(f"Expected a NumPy BGR image, got {type(image_bgr).__name__}")
    if image_bgr.ndim != 3 or image_bgr.shape[2] != 3:
        raise ValueError(
            f"Expected a BGR image with shape (H, W, 3), got {image_bgr.shape}"
        )
    if image_bgr.shape[0] <= 0 or image_bgr.shape[1] <= 0:
        raise ValueError(f"Empty image is not allowed: {image_bgr.shape}")
    return cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)


def build_transform(
    *, train: bool = False, image_size: Tuple[int, int] = IMAGE_SIZE
) -> transforms.Compose:
    """Build the canonical visual transform.

    Args:
        train: If True, apply the Phase 0 augmentations.
        image_size: Target ``(height, width)``.

    Returns:
        A torchvision transform producing a normalized ``(3, H, W)`` tensor.
    """

    if len(image_size) != 2 or image_size[0] <= 0 or image_size[1] <= 0:
        raise ValueError(f"Invalid image size: {image_size}")

    steps = [transforms.ToPILImage(), transforms.Resize(image_size)]
    if train:
        steps.extend(
            [
                transforms.RandomHorizontalFlip(p=0.5),
                transforms.RandomRotation(10),
            ]
        )
    steps.extend(
        [
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
        ]
    )
    return transforms.Compose(steps)


def build_train_transform(
    image_size: Tuple[int, int] = IMAGE_SIZE
) -> transforms.Compose:
    return build_transform(train=True, image_size=image_size)


def build_eval_transform(
    image_size: Tuple[int, int] = IMAGE_SIZE
) -> transforms.Compose:
    return build_transform(train=False, image_size=image_size)


def image_to_batch(
    rgb_image: np.ndarray,
    *,
    transform: transforms.Compose | None = None,
    device: Union[str, torch.device, None] = None,
) -> Tensor:
    """Convert one validated RGB image to a normalized ``(1, 3, H, W)`` batch."""

    validate_rgb_image(rgb_image)
    active_transform = transform or build_eval_transform()
    tensor = active_transform(rgb_image)
    if not isinstance(tensor, Tensor):
        raise TypeError("Visual transform did not produce a torch.Tensor")
    if tensor.ndim != 3 or tuple(tensor.shape) != (3, *IMAGE_SIZE):
        raise ValueError(
            f"Expected a (3, {IMAGE_SIZE[0]}, {IMAGE_SIZE[1]}) tensor, got {tuple(tensor.shape)}"
        )
    if not torch.isfinite(tensor).all():
        raise ValueError("Preprocessing produced non-finite tensor values")

    batch = tensor.unsqueeze(0)
    if device is not None:
        batch = batch.to(torch.device(device))
    return batch


__all__ = [
    "IMAGE_SIZE",
    "IMAGENET_MEAN",
    "IMAGENET_STD",
    "bgr_to_rgb",
    "build_eval_transform",
    "build_train_transform",
    "build_transform",
    "image_to_batch",
    "validate_rgb_image",
]
