"""Reproducible Phase 0 image-classifier training.

Dataset convention (preserved from the original project):

    data/train/real, data/train/fake
    data/val/real,   data/val/fake

No synthetic data is created and existing checkpoints are never overwritten
without an explicit flag.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from core.checkpoint import CheckpointError, load_model_checkpoint, save_checkpoint
from core.config import get_settings
from core.dataset import DeepfakeDataset, ManifestImageDataset
from data_engineering.manifest import read_manifest, validate_records
from core.metrics import binary_metrics
from core.model import ARCHITECTURE_NAME, DeepfakeModel
from core.preprocessing import IMAGENET_MEAN, IMAGENET_STD, build_eval_transform, build_train_transform


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the Phase 0 EfficientNet-B0 baseline.")
    parser.add_argument("--train-dir", default="data/train")
    parser.add_argument("--val-dir", default="data/val")
    parser.add_argument(
        "--train-manifest", default=None, help="Validated Phase 1 JSONL manifest for training"
    )
    parser.add_argument(
        "--val-manifest", default=None, help="Validated Phase 1 JSONL manifest for validation"
    )
    parser.add_argument(
        "--manifest-base-dir",
        default=None,
        help="Directory that manifest file_path values resolve against",
    )
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument(
        "--checkpoint",
        default="checkpoints/efficientnet_b0_best.pth",
        help="Destination for the best validation checkpoint.",
    )
    parser.add_argument(
        "--allow-checkpoint-overwrite",
        action="store_true",
        help="Explicit approval to replace an existing checkpoint (a backup is created).",
    )
    parser.add_argument(
        "--init-from",
        default=None,
        help="Optional compatible checkpoint to fine-tune from. Originals are not modified.",
    )
    parser.add_argument(
        "--history-file",
        default="checkpoints/training_history.jsonl",
        help="Append-only JSONL training log.",
    )
    parser.add_argument("--amp", action="store_true", help="Use CUDA automatic mixed precision when available.")
    parser.add_argument("--patience", type=int, default=5, help="Early-stopping patience on validation loss.")
    return parser.parse_args(argv)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def select_device(preference: str) -> torch.device:
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested but is not available")
        return torch.device("cuda")
    if preference == "cpu":
        return torch.device("cpu")
    settings = get_settings()
    if settings.force_cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_epoch(
    model: DeepfakeModel,
    loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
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
                optimizer.zero_grad(set_to_none=True)
                assert scaler is not None
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

            total_loss += float(loss.detach().item()) * targets.shape[0]
            probabilities.extend(torch.sigmoid(logits.detach().view(-1)).cpu().tolist())
            labels.extend(batch_labels.view(-1).tolist())

    avg_loss = total_loss / max(len(loader.dataset), 1)
    return avg_loss, probabilities, labels


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        if args.epochs < 1 or args.batch_size < 1:
            raise ValueError("--epochs and --batch-size must be positive")
        destination = Path(args.checkpoint).expanduser()
        if destination.exists() and not args.allow_checkpoint_overwrite:
            print(
                f"BLOCKED: checkpoint already exists: {destination}. "
                "Use --allow-checkpoint-overwrite only after reviewing the backup that will be created.",
                file=sys.stderr,
            )
            return 2

        set_seed(args.seed)
        device = select_device(args.device)
        train_transform = build_train_transform()
        val_transform = build_eval_transform()

        if bool(args.train_manifest) != bool(args.val_manifest):
            raise ValueError("--train-manifest and --val-manifest must be supplied together")
        if args.train_manifest:
            base_dir = (
                Path(args.manifest_base_dir).expanduser()
                if args.manifest_base_dir
                else None
            )
            train_dataset = ManifestImageDataset(
                validate_records(read_manifest(Path(args.train_manifest).expanduser())),
                base_dir=base_dir,
                transform=train_transform,
                verify_hash=True,
            )
            val_dataset = ManifestImageDataset(
                validate_records(read_manifest(Path(args.val_manifest).expanduser())),
                base_dir=base_dir,
                transform=val_transform,
                verify_hash=True,
            )
        else:
            train_dataset = DeepfakeDataset(args.train_dir, transform=train_transform)
            val_dataset = DeepfakeDataset(args.val_dir, transform=val_transform)
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.batch_size,
            shuffle=True,
            num_workers=0,
            generator=generator,
            pin_memory=device.type == "cuda",
        )
        val_loader = DataLoader(
            val_dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            pin_memory=device.type == "cuda",
        )

        model = DeepfakeModel(pretrained=False)
        if args.init_from:
            try:
                loaded = load_model_checkpoint(
                    model, path=args.init_from, device=torch.device("cpu")
                )
                print(f"Initialized from compatible checkpoint: {loaded.checkpoint_path}")
            except CheckpointError as exc:
                print(f"BLOCKED: incompatible init checkpoint: {exc}", file=sys.stderr)
                return 2

        model = model.to(device)
        criterion = nn.BCEWithLogitsLoss()
        optimizer = torch.optim.Adam(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, mode="min", factor=0.5, patience=2
        )
        use_amp = bool(args.amp and device.type == "cuda")
        if args.amp and not use_amp:
            print("AMP requested but unavailable on this device; continuing without AMP.")
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

        print(
            f"Device={device} seed={args.seed} epochs={args.epochs} batch_size={args.batch_size} "
            f"train={len(train_dataset)} val={len(val_dataset)} "
            f"train_classes={train_dataset.class_counts()} val_classes={val_dataset.class_counts()}"
        )

        best_val_loss = float("inf")
        patience_counter = 0
        history_path = Path(args.history_file).expanduser()
        history_path.parent.mkdir(parents=True, exist_ok=True)

        for epoch in range(1, args.epochs + 1):
            train_loss, train_probs, train_labels = run_epoch(
                model, train_loader, criterion, optimizer, device, scaler, use_amp
            )
            val_loss, val_probs, val_labels = run_epoch(
                model, val_loader, criterion, None, device, scaler, use_amp
            )
            train_metrics = binary_metrics(train_labels, train_probs)
            val_metrics = binary_metrics(val_labels, val_probs)
            scheduler.step(val_loss)

            record = {
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "epoch": epoch,
                "train_loss": round(train_loss, 6),
                "val_loss": round(val_loss, 6),
                "train_accuracy": train_metrics["accuracy"],
                "val_accuracy": val_metrics["accuracy"],
                "val_f1_score": val_metrics["f1_score"],
                "val_roc_auc": val_metrics["roc_auc"],
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
            with history_path.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")

            print(
                f"Epoch {epoch:03d}/{args.epochs} | "
                f"train_loss={train_loss:.4f} train_acc={train_metrics['accuracy']:.4f} | "
                f"val_loss={val_loss:.4f} val_acc={val_metrics['accuracy']:.4f} "
                f"val_f1={val_metrics['f1_score']:.4f}"
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                metadata = {
                    "architecture": ARCHITECTURE_NAME,
                    "num_classes": 1,
                    "input_size": list(DeepfakeModel.input_size),
                    "normalization": {
                        "mean": list(IMAGENET_MEAN),
                        "std": list(IMAGENET_STD),
                    },
                    "epoch": epoch,
                    "validation_loss": round(val_loss, 6),
                    "validation_metrics": val_metrics,
                    "seed": args.seed,
                    "config": {
                        key: str(value) if isinstance(value, Path) else value
                        for key, value in vars(args).items()
                    },
                }
                saved, backup = save_checkpoint(
                    destination,
                    model,
                    metadata,
                    overwrite=args.allow_checkpoint_overwrite,
                )
                print(f"Saved best checkpoint: {saved}")
                if backup is not None:
                    print(f"Previous checkpoint backed up to: {backup}")
            else:
                patience_counter += 1
                if patience_counter >= args.patience:
                    print(f"Early stopping at epoch {epoch}")
                    break

        print(f"Training complete. Best validation loss: {best_val_loss:.6f}")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"TRAINING BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
