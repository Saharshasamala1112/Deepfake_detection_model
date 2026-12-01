"""Phase 3B evaluation framework for supplied labels and scores."""

from __future__ import annotations

from .metrics import (
    EvaluationSample,
    build_evaluation_report,
    calibration_analysis,
    collect_dataset_scores,
    compute_visual_metrics,
    error_analysis,
    pr_auc_score,
    threshold_analysis,
    write_evaluation_report,
)

__all__ = [
    "EvaluationSample",
    "build_evaluation_report",
    "calibration_analysis",
    "collect_dataset_scores",
    "compute_visual_metrics",
    "error_analysis",
    "pr_auc_score",
    "threshold_analysis",
    "write_evaluation_report",
]
