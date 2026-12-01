"""Gated, reproducible Phase 3B training infrastructure."""

from __future__ import annotations

from .checkpointing import (
    PROTECTED_CHECKPOINTS,
    assert_writable_checkpoint_path,
    load_visual_checkpoint,
    save_experiment_checkpoint,
    write_json_report,
)
from .config import TrainingConfig
from .gate import (
    REQUIRED_DATASET_GATE_FIELDS,
    TrainingAuthorization,
    authorization_from_mapping,
    check_dataset_gate,
)
from .trainer import (
    TrainingBlockedError,
    TrainingOutcome,
    VisualTrainer,
    make_generator,
    select_device,
    set_seed,
)

__all__ = [
    "PROTECTED_CHECKPOINTS",
    "REQUIRED_DATASET_GATE_FIELDS",
    "TrainingAuthorization",
    "TrainingBlockedError",
    "TrainingConfig",
    "TrainingOutcome",
    "VisualTrainer",
    "assert_writable_checkpoint_path",
    "authorization_from_mapping",
    "check_dataset_gate",
    "load_visual_checkpoint",
    "make_generator",
    "save_experiment_checkpoint",
    "select_device",
    "set_seed",
    "write_json_report",
]
