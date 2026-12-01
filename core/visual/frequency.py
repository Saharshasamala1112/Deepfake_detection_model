"""Deterministic frequency-domain feature extraction.

These descriptors are deliberately separate from learned predictions. FFT/DCT
and high-frequency summaries may inform a future trained ablation branch, but
they are never converted into a REAL/FAKE decision here.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable

import torch
from torch import Tensor


FEATURE_METHODS = ("fft_magnitude", "dct", "high_frequency_artifact")
NORMALIZATION_MODES = ("none", "log1p", "minmax", "zscore")


@dataclass(frozen=True)
class FrequencyFeatureConfig:
    methods: tuple[str, ...] = FEATURE_METHODS
    normalization: str = "log1p"
    high_frequency_cutoff_ratio: float = 0.25
    epsilon: float = 1e-6

    def __post_init__(self) -> None:
        if isinstance(self.methods, str):
            raise ValueError("methods must be a sequence of method names")
        methods = tuple(self.methods)
        if not methods:
            raise ValueError("at least one frequency method is required")
        unknown = [name for name in methods if name not in FEATURE_METHODS]
        if unknown:
            raise ValueError(
                "unknown frequency method(s): " + ", ".join(sorted(set(unknown)))
            )
        if len(set(methods)) != len(methods):
            raise ValueError("frequency methods must be unique")
        object.__setattr__(self, "methods", methods)
        if self.normalization not in NORMALIZATION_MODES:
            raise ValueError(
                "normalization must be one of " + ", ".join(NORMALIZATION_MODES)
            )
        if (
            isinstance(self.high_frequency_cutoff_ratio, bool)
            or not isinstance(self.high_frequency_cutoff_ratio, (int, float))
            or not 0.0 < float(self.high_frequency_cutoff_ratio) < 1.0
        ):
            raise ValueError("high_frequency_cutoff_ratio must be between 0 and 1")
        object.__setattr__(
            self,
            "high_frequency_cutoff_ratio",
            float(self.high_frequency_cutoff_ratio),
        )
        if (
            isinstance(self.epsilon, bool)
            or not isinstance(self.epsilon, (int, float))
            or not 0.0 < float(self.epsilon) < 1.0
        ):
            raise ValueError("epsilon must be between 0 and 1")
        object.__setattr__(self, "epsilon", float(self.epsilon))

    def to_dict(self) -> dict[str, Any]:
        return {
            "methods": list(self.methods),
            "normalization": self.normalization,
            "high_frequency_cutoff_ratio": self.high_frequency_cutoff_ratio,
            "epsilon": self.epsilon,
        }


@dataclass(frozen=True)
class FrequencyFeatures:
    feature_vector: Tensor
    summary: dict[str, Any]
    fft_magnitude: Tensor | None = None
    dct_magnitude: Tensor | None = None
    high_frequency_map: Tensor | None = None
    high_frequency_energy: Tensor | None = None

    def to_dict(self, *, include_maps: bool = False) -> dict[str, Any]:
        payload = dict(self.summary)
        payload["feature_vector_shape"] = list(self.feature_vector.shape)
        if include_maps:
            for name, tensor in (
                ("fft_magnitude", self.fft_magnitude),
                ("dct_magnitude", self.dct_magnitude),
                ("high_frequency_map", self.high_frequency_map),
                ("high_frequency_energy", self.high_frequency_energy),
            ):
                if tensor is not None:
                    payload[name] = tensor.detach().cpu().tolist()
        return payload


def _validate_images(images: Tensor) -> Tensor:
    if not isinstance(images, Tensor):
        raise TypeError("images must be a torch.Tensor")
    if images.ndim != 4 or images.shape[1] != 3:
        raise ValueError(
            f"Expected images shaped (B, 3, H, W), got {tuple(images.shape)}"
        )
    height, width = images.shape[2], images.shape[3]
    if height < 16 or width < 16:
        raise ValueError("Frequency features require H,W >= 16")
    if not torch.isfinite(images).all():
        raise ValueError("images must contain only finite values")
    return images.float()


def _grayscale(images: Tensor) -> Tensor:
    weights = images.new_tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)
    return (images * weights).sum(dim=1)


def _normalize_map(values: Tensor, mode: str, epsilon: float) -> Tensor:
    if mode == "none":
        return values
    if mode == "log1p":
        values = torch.log1p(values.clamp_min(0.0))
        maximum = values.amax(dim=(-2, -1), keepdim=True)
        return values / maximum.clamp_min(epsilon)
    if mode == "minmax":
        minimum = values.amin(dim=(-2, -1), keepdim=True)
        maximum = values.amax(dim=(-2, -1), keepdim=True)
        return (values - minimum) / (maximum - minimum).clamp_min(epsilon)
    mean = values.mean(dim=(-2, -1), keepdim=True)
    std = values.std(dim=(-2, -1), unbiased=False, keepdim=True)
    return (values - mean) / std.clamp_min(epsilon)


def _dct_matrix(length: int, device: Any, dtype: Any) -> Tensor:
    indices = torch.arange(length, device=device, dtype=dtype)
    basis = torch.cos(
        math.pi
        * indices[:, None]
        * (indices[None, :] + 0.5)
        / float(length)
    )
    basis[0] = basis[0] / math.sqrt(2.0)
    return basis


def _summary_for_map(name: str, values: Tensor) -> dict[str, Any]:
    return {
        "shape": list(values.shape),
        "mean": [round(float(value), 8) for value in values.mean(dim=(-2, -1))],
        "std": [
            round(float(value), 8)
            for value in values.std(dim=(-2, -1), unbiased=False)
        ],
        "max": [round(float(value), 8) for value in values.amax(dim=(-2, -1))],
        "name": name,
    }


def extract_frequency_features(
    images: Tensor,
    *,
    config: FrequencyFeatureConfig | None = None,
) -> FrequencyFeatures:
    """Extract normalized frequency descriptors from a float image batch."""

    active = config or FrequencyFeatureConfig()
    if not isinstance(active, FrequencyFeatureConfig):
        raise ValueError("config must be a FrequencyFeatureConfig or None")
    batch = _validate_images(images)
    gray = _grayscale(batch)
    height, width = gray.shape[-2], gray.shape[-1]

    fft_map: Tensor | None = None
    dct_map: Tensor | None = None
    high_freq_map: Tensor | None = None
    high_freq_energy: Tensor | None = None

    if "fft_magnitude" in active.methods or "high_frequency_artifact" in active.methods:
        spectrum = torch.fft.fftshift(
            torch.fft.fft2(gray, norm="ortho"), dim=(-2, -1)
        )
        magnitude = spectrum.abs()
        if "fft_magnitude" in active.methods:
            fft_map = _normalize_map(magnitude, active.normalization, active.epsilon)
        if "high_frequency_artifact" in active.methods:
            rows = torch.arange(height, device=gray.device, dtype=gray.dtype) - height // 2
            cols = torch.arange(width, device=gray.device, dtype=gray.dtype) - width // 2
            radius = torch.sqrt(rows[:, None] ** 2 + cols[None, :] ** 2)
            cutoff = active.high_frequency_cutoff_ratio * float(max(height, width))
            mask = radius > cutoff
            selected = magnitude[..., mask]
            baseline = magnitude.mean(dim=(-2, -1), keepdim=True)
            high_freq_energy = selected.mean(dim=-1) / baseline.reshape(
                selected.shape[0]
            ).clamp_min(active.epsilon)
            artifact_map = magnitude * mask
            high_freq_map = _normalize_map(
                artifact_map, active.normalization, active.epsilon
            )

    if "dct" in active.methods:
        dct_rows = _dct_matrix(height, gray.device, gray.dtype)
        dct_cols = _dct_matrix(width, gray.device, gray.dtype)
        dct_values = (dct_rows @ gray @ dct_cols.T).abs()
        dct_map = _normalize_map(dct_values, active.normalization, active.epsilon)

    columns: list[Tensor] = []
    method_summaries: dict[str, Any] = {}
    if fft_map is not None:
        columns.extend([fft_map.mean(dim=(-2, -1)), fft_map.std(dim=(-2, -1))])
        method_summaries["fft_magnitude"] = _summary_for_map("fft_magnitude", fft_map)
    if dct_map is not None:
        columns.extend([dct_map.mean(dim=(-2, -1)), dct_map.std(dim=(-2, -1))])
        method_summaries["dct"] = _summary_for_map("dct", dct_map)
    if high_freq_map is not None and high_freq_energy is not None:
        columns.extend(
            [
                high_freq_map.mean(dim=(-2, -1)),
                high_freq_map.amax(dim=(-2, -1)),
                high_freq_energy,
            ]
        )
        method_summaries["high_frequency_artifact"] = _summary_for_map(
            "high_frequency_artifact", high_freq_map
        )
        method_summaries["high_frequency_energy"] = [
            round(float(value), 8) for value in high_freq_energy
        ]

    feature_vector = torch.stack(columns, dim=1)
    summary = {
        "status": "COMPLETED",
        "config": active.to_dict(),
        "methods": list(active.methods),
        "maps": method_summaries,
        "claim_boundary": (
            "Frequency descriptors are not predictions, proof of manipulation "
            "or validated localization."
        ),
    }
    return FrequencyFeatures(
        feature_vector=feature_vector,
        summary=summary,
        fft_magnitude=fft_map,
        dct_magnitude=dct_map,
        high_frequency_map=high_freq_map,
        high_frequency_energy=high_freq_energy,
    )


def frequency_feature_names(config: FrequencyFeatureConfig | None = None) -> tuple[str, ...]:
    """Return deterministic column names for ``feature_vector``."""

    active = config or FrequencyFeatureConfig()
    names: list[str] = []
    if "fft_magnitude" in active.methods:
        names.extend(["fft_mean", "fft_std"])
    if "dct" in active.methods:
        names.extend(["dct_mean", "dct_std"])
    if "high_frequency_artifact" in active.methods:
        names.extend(["high_freq_map_mean", "high_freq_map_max", "high_freq_energy"])
    return tuple(names)


__all__ = [
    "FEATURE_METHODS",
    "NORMALIZATION_MODES",
    "FrequencyFeatureConfig",
    "FrequencyFeatures",
    "extract_frequency_features",
    "frequency_feature_names",
]
