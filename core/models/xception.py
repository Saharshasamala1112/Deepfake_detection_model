"""Modular Xception-style visual detector.

The architecture uses reusable depthwise-separable convolutions and preserves
the repository's one-logit FAKE convention. It is trainable software only: no
pretrained weights are bundled and no download is attempted.
"""

from __future__ import annotations

from typing import cast

from torch import Tensor, nn

from .configs import XceptionConfig


class DepthwiseSeparableConv(nn.Module):
    """Depthwise convolution followed by a pointwise convolution.

    This block is intentionally independent of any dataset or weight source.
    It may be reused in future forensic branches without changing this model.
    """

    def __init__(self, in_channels: int, out_channels: int, stride: int = 1) -> None:
        super().__init__()
        if in_channels <= 0 or out_channels <= 0:
            raise ValueError("convolution channels must be positive")
        if stride not in (1, 2):
            raise ValueError("stride must be 1 or 2")

        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=3,
            stride=stride,
            padding=1,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(
            in_channels, out_channels, kernel_size=1, bias=False
        )
        self.depthwise_norm = nn.BatchNorm2d(in_channels)
        self.pointwise_norm = nn.BatchNorm2d(out_channels)
        self.activation = nn.ReLU(inplace=True)
        self.use_residual = stride == 1 and in_channels == out_channels

    def forward(self, x: Tensor) -> Tensor:
        residual = x if self.use_residual else None
        x = self.activation(self.depthwise_norm(self.depthwise(x)))
        x = self.pointwise_norm(self.pointwise(x))
        if residual is not None:
            x = x + residual
        return self.activation(x)


class XceptionStyleDetector(nn.Module):
    """Configurable Xception-style binary visual classifier.

    Output: one logit per image; higher logit means FAKE, matching Phase 0.
    """

    architecture = "Xception-style-v1"
    num_classes = 1

    def __init__(self, config: XceptionConfig | None = None) -> None:
        super().__init__()
        active = config or XceptionConfig()
        if not isinstance(active, XceptionConfig):
            raise ValueError("config must be an XceptionConfig or None")
        self.config = active
        self.input_size = active.input_size

        def width(base: int) -> int:
            return max(8, int(round(base * active.width_multiplier)))

        c32, c64, c128, c256, c512 = (
            width(32),
            width(64),
            width(128),
            width(256),
            width(512),
        )

        features: list[nn.Module] = [
            nn.Conv2d(3, c32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(c32),
            nn.ReLU(inplace=True),
            nn.Conv2d(c32, c64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c64),
            nn.ReLU(inplace=True),
            DepthwiseSeparableConv(c64, c128, stride=2),
            DepthwiseSeparableConv(c128, c128),
            DepthwiseSeparableConv(c128, c256, stride=2),
            DepthwiseSeparableConv(c256, c256),
            DepthwiseSeparableConv(c256, c256),
            DepthwiseSeparableConv(c256, c512, stride=2),
            DepthwiseSeparableConv(c512, c512),
            DepthwiseSeparableConv(c512, c512),
            DepthwiseSeparableConv(c512, c512),
            nn.AdaptiveAvgPool2d((1, 1)),
        ]
        self.features = nn.Sequential(*features)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(active.dropout),
            nn.Linear(c512, active.classifier_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(active.dropout),
            nn.Linear(active.classifier_hidden, 1),
        )
        self.output_channels = c512

    def forward(self, x: Tensor) -> Tensor:
        if x.ndim != 4 or x.shape[1] != 3:
            raise ValueError(
                f"Expected input batch shaped (B, 3, H, W), got {tuple(x.shape)}"
            )
        if x.shape[2] < 32 or x.shape[3] < 32:
            raise ValueError(
                f"Xception-style input must be at least 32x32, got {tuple(x.shape)}"
            )
        return cast(Tensor, self.classifier(self.features(x)))

    def gradcam_target_layer(self) -> nn.Module:
        """Return the final feature block for Grad-CAM-style inspection."""

        return cast(nn.Module, self.features[-2])


def build_xception_model(config: XceptionConfig | None = None) -> XceptionStyleDetector:
    """Build a from-scratch Xception-style detector from validated config."""

    return XceptionStyleDetector(config)


__all__ = [
    "DepthwiseSeparableConv",
    "XceptionStyleDetector",
    "build_xception_model",
]
