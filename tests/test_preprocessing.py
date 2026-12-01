import numpy as np
import pytest
import torch

from core.preprocessing import bgr_to_rgb, build_eval_transform, build_train_transform, image_to_batch


def test_bgr_to_rgb_swaps_channels():
    image = np.zeros((2, 2, 3), dtype=np.uint8)
    image[:, :, 0] = 10
    image[:, :, 2] = 30
    rgb = bgr_to_rgb(image)
    assert rgb[0, 0].tolist() == [30, 0, 10]


def test_transforms_share_shape_and_normalization():
    image = np.full((64, 64, 3), 128, dtype=np.uint8)
    train_tensor = build_train_transform()(image)
    eval_tensor = build_eval_transform()(image)
    assert tuple(train_tensor.shape) == tuple(eval_tensor.shape) == (3, 128, 128)
    assert torch.isfinite(train_tensor).all() and torch.isfinite(eval_tensor).all()


def test_image_to_batch_has_batch_dimension_and_rejects_bad_input():
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    batch = image_to_batch(image)
    assert tuple(batch.shape) == (1, 3, 128, 128)

    with pytest.raises(ValueError):
        image_to_batch(np.zeros((32, 32), dtype=np.uint8))

    with pytest.raises(ValueError):
        image_to_batch(np.zeros((0, 32, 3), dtype=np.uint8))
