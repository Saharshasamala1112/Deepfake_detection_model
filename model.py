"""Backward-compatible root import for the canonical model implementation."""

from core.model import ARCHITECTURE_NAME, DeepfakeModel, logits_to_fake_probability

__all__ = ["ARCHITECTURE_NAME", "DeepfakeModel", "logits_to_fake_probability"]
