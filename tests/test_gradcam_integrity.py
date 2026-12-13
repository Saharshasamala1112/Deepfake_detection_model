"""Grad-CAM integrity: target-layer contract and unsupported architectures."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from torch import nn

from core.gradcam import generate_gradcam
from core.model import DeepfakeModel


def test_efficientnet_target_layer_is_last_feature_block():
    model = DeepfakeModel()
    assert model.gradcam_target_layer() is model.model.features[-1]


def test_unsupported_architecture_without_target_layer_fails_explicitly():
    class NoTargetModel(nn.Module):
        def forward(self, x):
            return x.mean(dim=(1, 2, 3), keepdim=True)

    with pytest.raises(RuntimeError, match="target layer"):
        generate_gradcam(
            NoTargetModel(),
            torch.zeros(1, 3, 8, 8),
            np.zeros((8, 8, 3), dtype=np.uint8),
            "unused.jpg",
        )


def test_gradcam_rejects_invalid_batch_shape():
    model = DeepfakeModel()
    with pytest.raises(ValueError, match="single-image batch"):
        generate_gradcam(
            model,
            torch.zeros(2, 3, 8, 8),
            np.zeros((8, 8, 3), dtype=np.uint8),
            "unused.jpg",
        )
