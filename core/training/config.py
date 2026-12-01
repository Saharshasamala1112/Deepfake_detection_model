"""Reproducible experiment configuration for Phase 3B visual training."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

OPTIMIZERS = ("adam", "adamw", "sgd")
SCHEDULERS = ("none", "reduce_lr_on_plateau", "cosine", "step")
METRIC_MODES = ("min", "max")
VALIDATION_METRICS = (
    "val_loss",
    "val_accuracy",
    "val_f1_score",
    "val_roc_auc",
)
CLASS_IMBALANCE_POLICIES = ("none", "balanced")


@dataclass(frozen=True)
class TrainingConfig:
    """Frozen config describing one visual training experiment.

    ``explicit_training_approval`` defaults to False. A separate signed
    authorization object is also required before any optimizer loop runs.
    """

    experiment_id: str
    model_id: str = "xception_v1"
    model_version: str = "1.0.0"
    seed: int = 42
    epochs: int = 1
    batch_size: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 1e-4
    optimizer: str = "adam"
    scheduler: str = "reduce_lr_on_plateau"
    scheduler_factor: float = 0.5
    scheduler_patience: int = 2
    step_size: int = 5
    validation_metric: str = "val_loss"
    validation_metric_mode: str = "min"
    patience: int = 3
    class_imbalance: str = "none"
    threshold: float = 0.5
    checkpoint_path: str = "checkpoints/phase3b_best.pth"
    history_path: str = "checkpoints/phase3b_history.jsonl"
    summary_path: str = "checkpoints/phase3b_summary.json"
    device: str = "auto"
    amp: bool = False
    num_workers: int = 0
    explicit_training_approval: bool = False
    approval_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.experiment_id, str) or not self.experiment_id.strip():
            raise ValueError("experiment_id must be a non-empty string")
        if not isinstance(self.model_id, str) or not self.model_id.strip():
            raise ValueError("model_id must be a non-empty string")
        if not isinstance(self.model_version, str) or not self.model_version.strip():
            raise ValueError("model_version must be a non-empty string")
        for name in ("seed", "epochs", "batch_size", "step_size", "num_workers"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be at least 1")
        if self.num_workers < 0:
            raise ValueError("num_workers must be non-negative")
        for name in (
            "learning_rate",
            "weight_decay",
            "scheduler_factor",
            "threshold",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{name} must be a number")
            if not 0.0 <= float(value) <= 1.0:
                raise ValueError(f"{name} must be between 0 and 1")
        if self.learning_rate <= 0.0:
            raise ValueError("learning_rate must be positive")
        if not 0.0 < self.scheduler_factor < 1.0:
            raise ValueError("scheduler_factor must be between 0 and 1")
        if self.optimizer not in OPTIMIZERS:
            raise ValueError("optimizer must be one of " + ", ".join(OPTIMIZERS))
        if self.scheduler not in SCHEDULERS:
            raise ValueError("scheduler must be one of " + ", ".join(SCHEDULERS))
        if self.validation_metric not in VALIDATION_METRICS:
            raise ValueError(
                "validation_metric must be one of " + ", ".join(VALIDATION_METRICS)
            )
        if self.validation_metric_mode not in METRIC_MODES:
            raise ValueError(
                "validation_metric_mode must be one of " + ", ".join(METRIC_MODES)
            )
        if self.patience < 1:
            raise ValueError("patience must be at least 1")
        if self.class_imbalance not in CLASS_IMBALANCE_POLICIES:
            raise ValueError(
                "class_imbalance must be one of " + ", ".join(CLASS_IMBALANCE_POLICIES)
            )
        if self.device not in {"auto", "cpu", "cuda"}:
            raise ValueError("device must be auto, cpu or cuda")
        if not isinstance(self.amp, bool):
            raise ValueError("amp must be a boolean")
        if not isinstance(self.explicit_training_approval, bool):
            raise ValueError("explicit_training_approval must be a boolean")
        if self.explicit_training_approval and (
            not isinstance(self.approval_id, str) or not self.approval_id.strip()
        ):
            raise ValueError("approval_id is required when training is approved")
        for name in ("checkpoint_path", "history_path", "summary_path"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"{name} must be a non-empty path string")
            object.__setattr__(self, name, str(Path(value).expanduser()))

    def to_dict(self) -> dict[str, Any]:
        return {
            "experiment_id": self.experiment_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "seed": self.seed,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "optimizer": self.optimizer,
            "scheduler": self.scheduler,
            "scheduler_factor": self.scheduler_factor,
            "scheduler_patience": self.scheduler_patience,
            "step_size": self.step_size,
            "validation_metric": self.validation_metric,
            "validation_metric_mode": self.validation_metric_mode,
            "patience": self.patience,
            "class_imbalance": self.class_imbalance,
            "threshold": self.threshold,
            "checkpoint_path": self.checkpoint_path,
            "history_path": self.history_path,
            "summary_path": self.summary_path,
            "device": self.device,
            "amp": self.amp,
            "num_workers": self.num_workers,
            "explicit_training_approval": self.explicit_training_approval,
            "approval_id": self.approval_id,
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "TrainingConfig":
        """Build a config from JSON/CLI values and reject unknown keys."""

        if not isinstance(values, Mapping):
            raise ValueError("TrainingConfig.from_mapping expects a mapping")
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError("unknown training config keys: " + ", ".join(unknown))
        return cls(**dict(values))


__all__ = [
    "CLASS_IMBALANCE_POLICIES",
    "METRIC_MODES",
    "OPTIMIZERS",
    "SCHEDULERS",
    "VALIDATION_METRICS",
    "TrainingConfig",
]
