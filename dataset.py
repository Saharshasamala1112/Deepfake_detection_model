"""Backward-compatible root import for the canonical dataset implementations."""

from core.dataset import DeepfakeDataset, ManifestImageDataset

__all__ = ["DeepfakeDataset", "ManifestImageDataset"]
