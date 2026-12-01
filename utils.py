"""Backward-compatible metric helpers backed by core.metrics."""

from core.metrics import binary_metrics, roc_auc_score

__all__ = ["binary_metrics", "roc_auc_score"]
