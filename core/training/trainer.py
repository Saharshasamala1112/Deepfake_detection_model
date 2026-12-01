"""Training loop with dataset/approval gates and reproducible artifacts.

No optimizer step runs unless both the dataset gate and a scoped human
authorization are present. This module is software infrastructure, not a
research result.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

from core.metrics import binary_metrics

from .checkpointing import (
    assert_writable_checkpoint_path,
    save_experiment_checkpoint,
    write_json_report,
)
from .config import TrainingConfig
from .gate import (
    DatasetGateReport,
    TrainingAuthorization,
    check_dataset_gate,
)


class TrainingBlockedError(RuntimeError):
    """Raised for unsafe or incomplete training setup."""


@dataclass(frozen=True)
class TrainingOutcome:
    status: str
    experiment_id: str
    reasons: tuple[str, ...]
    history: tuple[dict[str, Any], ...]
    summary: dict[str, Any]
    best_epoch: int | None = None
    best_score: float | None = None
    checkpoint_path: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "experiment_id": self.experiment_id,
            "reasons": list(self.reasons),
            "history": [dict(record) for record in self.history],
            "summary": dict(self.summary),
            "best_epoch": self.best_epoch,
            "best_score": self.best_score,
            "checkpoint_path": self.checkpoint_path,
            "claim_boundary": (
                "A completed run describes only the supplied experiment. No "
                "generalization, Indic-language or production claim is made."
            ),
        }


def set_seed(seed: int) -> None:
    """Seed Python, NumPy and PyTorch RNGs deterministically."""

    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ValueError("seed must be a non-negative integer")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    if hasattr(torch.backends, "cudnn"):
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def select_device(preference: str) -> torch.device:
    if preference == "cpu":
        return torch.device("cpu")
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise TrainingBlockedError("CUDA was requested but is unavailable")
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def make_generator(seed: int) -> torch.Generator:
    generator = torch.Generator()
    generator.manual_seed(seed)
    return generator


def _build_optimizer(model: nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    parameters = model.parameters()
    if config.optimizer == "adam":
        return torch.optim.Adam(
            parameters, lr=config.learning_rate, weight_decay=config.weight_decay
        )
    if config.optimizer == "adamw":
        return torch.optim.AdamW(
            parameters, lr=config.learning_rate, weight_decay=config.weight_decay
        )
    return torch.optim.SGD(
        parameters, lr=config.learning_rate, weight_decay=config.weight_decay
    )


def _build_scheduler(
    optimizer: torch.optim.Optimizer, config: TrainingConfig
) -> Any | None:
    if config.scheduler == "reduce_lr_on_plateau":
        return torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode=config.validation_metric_mode,
            factor=config.scheduler_factor,
            patience=config.scheduler_patience,
        )
    if config.scheduler == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, config.epochs)
        )
    if config.scheduler == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=config.step_size, gamma=config.scheduler_factor
        )
    return None


def _step_scheduler(scheduler: Any | None, config: TrainingConfig, score: float | None) -> None:
    if scheduler is None:
        return
    if config.scheduler == "reduce_lr_on_plateau":
        if score is not None:
            scheduler.step(score)
    else:
        scheduler.step()


def _class_counts(train_dataset: Any) -> dict[str, int] | None:
    if train_dataset is None or not hasattr(train_dataset, "class_counts"):
        return None
    counts = train_dataset.class_counts()
    if not isinstance(counts, Mapping):
        return None
    real = counts.get("real")
    fake = counts.get("fake")
    if isinstance(real, int) and isinstance(fake, int):
        return {"real": real, "fake": fake}
    return None


def _pos_weight(counts: dict[str, int] | None, config: TrainingConfig) -> Tensor | None:
    if config.class_imbalance != "balanced" or counts is None:
        return None
    if counts["fake"] <= 0 or counts["real"] <= 0:
        raise TrainingBlockedError(
            "Balanced loss requires both classes in the training split"
        )
    return torch.tensor([counts["real"] / counts["fake"]], dtype=torch.float32)


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    config: TrainingConfig,
    optimizer: torch.optim.Optimizer | None,
    scaler: torch.amp.GradScaler | None,
    use_amp: bool,
) -> tuple[float, list[float], list[int]]:
    training = optimizer is not None
    model.train(training)
    total_loss = 0.0
    probabilities: list[float] = []
    labels: list[int] = []

    context = torch.enable_grad() if training else torch.inference_mode()
    with context:
        for images, batch_labels in loader:
            images = images.to(device, non_blocking=device.type == "cuda")
            targets = batch_labels.float().to(device).view(-1, 1)
            with torch.amp.autocast("cuda", enabled=use_amp and device.type == "cuda"):
                logits = model(images)
                loss = criterion(logits, targets)

            if training:
                assert optimizer is not None and scaler is not None
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += float(loss.detach().item()) * int(targets.shape[0])
            probabilities.extend(torch.sigmoid(logits.detach().view(-1)).cpu().tolist())
            labels.extend(batch_labels.view(-1).tolist())

    average = total_loss / max(len(loader.dataset), 1)
    return average, probabilities, labels


def _metric_score(record: Mapping[str, Any], metric: str) -> float | None:
    value = record.get(metric)
    if value is None:
        return None
    return float(value)


def _is_better(score: float | None, best: float | None, config: TrainingConfig) -> bool:
    if score is None:
        return False
    if best is None:
        return True
    if config.validation_metric_mode == "min":
        return score < best
    return score > best


class VisualTrainer:
    """Train or validate one declared visual experiment."""

    def __init__(
        self,
        model: nn.Module,
        train_loader: DataLoader,
        val_loader: DataLoader,
        config: TrainingConfig,
        *,
        train_dataset: Any = None,
        authorization: TrainingAuthorization | None = None,
        dataset_gate: Mapping[str, Any] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader
        self.config = config
        self.train_dataset = train_dataset
        self.authorization = authorization
        self.dataset_gate = dataset_gate
        self.device = device

    def _blockers(self) -> tuple[list[str], DatasetGateReport | None, dict[str, int] | None]:
        blockers: list[str] = []
        gate: DatasetGateReport | None = None
        counts = _class_counts(self.train_dataset)

        if not self.config.explicit_training_approval:
            blockers.append("explicit_training_approval is False")
        if self.authorization is None:
            blockers.append("no scoped TrainingAuthorization was supplied")
        else:
            blockers.extend(self.authorization.blockers_for(self.config))

        if self.dataset_gate is None:
            blockers.append("no dataset gate evidence was supplied")
        else:
            gate = check_dataset_gate(self.dataset_gate)
            blockers.extend(gate.blockers)

        if counts is None:
            blockers.append("training dataset does not expose class_counts()")
        elif counts["real"] < 1 or counts["fake"] < 1:
            blockers.append("training split must contain both real and fake samples")

        try:
            checkpoint_destination = assert_writable_checkpoint_path(
                self.config.checkpoint_path
            )
        except PermissionError as exc:
            blockers.append(str(exc))
            checkpoint_destination = None
        if checkpoint_destination is not None and checkpoint_destination.exists():
            blockers.append(
                f"checkpoint destination already exists: {checkpoint_destination}"
            )
        if Path(self.config.summary_path).exists():
            blockers.append(f"summary report already exists: {self.config.summary_path}")
        return blockers, gate, counts

    def fit(self) -> TrainingOutcome:
        blockers, gate, counts = self._blockers()
        if blockers:
            summary = {
                "training_run": "BLOCKED",
                "experiment_id": self.config.experiment_id,
                "reason": "training gates were not satisfied",
                "config": self.config.to_dict(),
                "dataset_gate": gate.to_dict() if gate is not None else None,
            }
            return TrainingOutcome(
                status="BLOCKED",
                experiment_id=self.config.experiment_id,
                reasons=tuple(sorted(set(blockers))),
                history=(),
                summary=summary,
            )

        assert gate is not None and counts is not None
        device = self.device or select_device(self.config.device)
        set_seed(self.config.seed)
        self.model.to(device)

        pos_weight = _pos_weight(counts, self.config)
        criterion = nn.BCEWithLogitsLoss(
            pos_weight=pos_weight.to(device) if pos_weight is not None else None
        )
        optimizer = _build_optimizer(self.model, self.config)
        scheduler = _build_scheduler(optimizer, self.config)
        use_amp = bool(self.config.amp and device.type == "cuda")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        history: list[dict[str, Any]] = []
        best_epoch: int | None = None
        best_score: float | None = None
        checkpoint_path: str | None = None
        stale_epochs = 0
        history_file = Path(self.config.history_path)
        history_file.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, self.config.epochs + 1):
            train_loss, train_probs, train_labels = _run_epoch(
                self.model, self.train_loader, criterion, device, self.config,
                optimizer, scaler, use_amp,
            )
            val_loss, val_probs, val_labels = _run_epoch(
                self.model, self.val_loader, criterion, device, self.config,
                None, scaler, use_amp,
            )
            train_metrics = binary_metrics(train_labels, train_probs, self.config.threshold)
            val_metrics = binary_metrics(val_labels, val_probs, self.config.threshold)
            learning_rate = float(optimizer.param_groups[0]["lr"])

            record: dict[str, Any] = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "epoch": epoch,
                "train_loss": round(train_loss, 8),
                "val_loss": round(val_loss, 8),
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_score": val_metrics["f1_score"],
                "val_roc_auc": val_metrics["roc_auc"],
                "learning_rate": learning_rate,
            }
            history.append(record)
            with history_file.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

            score = _metric_score(record, self.config.validation_metric)
            _step_scheduler(scheduler, self.config, score)

            if _is_better(score, best_score, self.config):
                best_score = score
                best_epoch = epoch
                stale_epochs = 0
                metadata = {
                    "architecture": getattr(
                        self.model, "architecture", type(self.model).__name__
                    ),
                    "model_id": self.config.model_id,
                    "model_version": self.config.model_version,
                    "experiment_id": self.config.experiment_id,
                    "epoch": epoch,
                    "validation_metric": self.config.validation_metric,
                    "validation_score": best_score,
                    "validation_metrics": val_metrics,
                    "train_class_counts": counts,
                    "seed": self.config.seed,
                    "config": self.config.to_dict(),
                    "authorization": (
                        self.authorization.to_dict() if self.authorization else None
                    ),
                    "claim_boundary": (
                        "Synthetic software run only when synthetic tensors are used. "
                        "No accuracy or generalization claim is implied."
                    ),
                }
                saved, _ = save_experiment_checkpoint(
                    self.config.checkpoint_path,
                    self.model,
                    metadata,
                    overwrite=checkpoint_path is not None,
                )
                checkpoint_path = str(saved)
            else:
                stale_epochs += 1
                if stale_epochs >= self.config.patience:
                    break

        summary = {
            "training_run": "COMPLETED",
            "experiment_id": self.config.experiment_id,
            "config": self.config.to_dict(),
            "model_architecture": getattr(
                self.model, "architecture", type(self.model).__name__
            ),
            "class_counts": counts,
            "dataset_gate": gate.to_dict(),
            "authorization": (
                self.authorization.to_dict() if self.authorization else None
            ),
            "best_epoch": best_epoch,
            "best_validation_metric": self.config.validation_metric,
            "best_validation_score": best_score,
            "checkpoint_path": checkpoint_path,
            "epochs_completed": len(history),
            "history_path": self.config.history_path,
            "claim_boundary": (
                "This summary describes the supplied run only. Research claims "
                "require authorized held-out evaluation and independent review."
            ),
        }
        write_json_report(summary, self.config.summary_path)
        return TrainingOutcome(
            status="COMPLETED",
            experiment_id=self.config.experiment_id,
            reasons=(),
            history=tuple(history),
            summary=summary,
            best_epoch=best_epoch,
            best_score=best_score,
            checkpoint_path=checkpoint_path,
        )


__all__ = [
    "TrainingBlockedError",
    "TrainingOutcome",
    "VisualTrainer",
    "make_generator",
    "select_device",
    "set_seed",
]
