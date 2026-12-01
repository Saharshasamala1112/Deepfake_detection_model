"""EfficientNet-B0 binary classifier.

The checkpoint shipped with this repository contains the complete wrapper
state dict, so ``pretrained=False`` is the safe default and avoids any network
access during import or unit tests.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn
from torchvision import models

from .preprocessing import IMAGE_SIZE

ARCHITECTURE_NAME = "EfficientNet-B0"


class DeepfakeModel(nn.Module):
    """Single-logit EfficientNet-B0 classifier; higher logit means FAKE."""

    architecture = ARCHITECTURE_NAME
    input_size = IMAGE_SIZE
    num_classes = 1

    def __init__(self, pretrained: bool = False) -> None:
        super().__init__()
        weights = "IMAGENET1K_V1" if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)
        in_features = backbone.classifier[1].in_features
        backbone.classifier[1] = nn.Linear(in_features, 1)
        self.model = backbone

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                f"Expected input batch shaped (B, 3, H, W), got {tuple(x.shape)}"
            )
        return self.model(x)

    def gradcam_target_layer(self) -> nn.Module:
        """Return the last EfficientNet feature block for Grad-CAM."""

        return self.model.features[-1]


def logits_to_fake_probability(logits: Tensor) -> Tensor:
    """Convert a one-logit output tensor to FAKE probability."""

    if logits.ndim != 2 or logits.shape[1] != 1:
        raise ValueError(
            f"Expected logits shaped (B, 1), got {tuple(logits.shape)}"
        )
    return torch.sigmoid(logits[:, 0])


__all__ = [
    "ARCHITECTURE_NAME",
    "DeepfakeModel",
    "logits_to_fake_probability",
]
