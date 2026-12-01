"""Honest evaluation of the Phase 0 image classifier.

If a real test dataset is unavailable, the script reports BLOCKED and writes
no performance numbers.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from core.checkpoint import CheckpointError, load_model_checkpoint
from core.config import get_settings
from core.dataset import DeepfakeDataset, ManifestImageDataset
from data_engineering.manifest import read_manifest, validate_records
from core.metrics import binary_metrics
from core.model import ARCHITECTURE_NAME, DeepfakeModel
from core.preprocessing import build_eval_transform


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the Phase 0 image classifier.")
    parser.add_argument("--data-dir", default="data/test")
    parser.add_argument("--test-manifest", default=None, help="Validated Phase 1 JSONL manifest")
    parser.add_argument(
        "--manifest-base-dir",
        default=None,
        help="Directory that manifest file_path values resolve against",
    )
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--threshold", type=float, default=None)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--report", default=None, help="Optional exact JSON report path.")
    return parser.parse_args(argv)


def select_device(preference: str) -> torch.device:
    if preference == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        return torch.device("cuda")
    if preference == "cpu" or get_settings().force_cpu:
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main(argv=None) -> int:
    args = parse_args(argv)
    try:
        test_root = Path(args.data_dir).expanduser()
        if args.test_manifest:
            manifest_path = Path(args.test_manifest).expanduser()
            base_dir = (
                Path(args.manifest_base_dir).expanduser()
                if args.manifest_base_dir
                else manifest_path.parent
            )
            dataset = ManifestImageDataset(
                validate_records(read_manifest(manifest_path)),
                base_dir=base_dir,
                transform=build_eval_transform(),
                verify_hash=True,
            )
            dataset_label = str(manifest_path.resolve())
        else:
            if not (test_root / "real").is_dir() or not (test_root / "fake").is_dir():
                print(
                    "EVALUATION BLOCKED: expected real/ and fake/ folders under "
                    f"{test_root}. No metrics were produced.",
                    file=sys.stderr,
                )
                return 2
            dataset = DeepfakeDataset(test_root, transform=build_eval_transform())
            dataset_label = str(test_root.resolve())
        loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0)
        device = select_device(args.device)
        threshold = get_settings().threshold if args.threshold is None else float(args.threshold)

        model = DeepfakeModel(pretrained=False)
        try:
            loaded = load_model_checkpoint(model, path=args.checkpoint, device=device)
        except CheckpointError as exc:
            print(f"EVALUATION BLOCKED: {exc}", file=sys.stderr)
            return 2

        probabilities: list[float] = []
        labels: list[int] = []
        model.eval()
        with torch.inference_mode():
            for images, batch_labels in loader:
                images = images.to(device)
                logits = model(images)
                probabilities.extend(torch.sigmoid(logits.view(-1)).cpu().tolist())
                labels.extend(batch_labels.view(-1).tolist())

        metrics = binary_metrics(labels, probabilities, threshold=threshold)
        report = {
            "status": "completed",
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "dataset": dataset_label,
            "architecture": ARCHITECTURE_NAME,
            "checkpoint": str(loaded.checkpoint_path),
            "checkpoint_selection_reason": loaded.selection_reason,
            "device": str(device),
            "metrics": metrics,
            "caveat": (
                "These numbers describe only the supplied dataset. Cross-dataset "
                "generalization is not established in Phase 0."
            ),
        }

        if args.report:
            report_path = Path(args.report).expanduser()
        else:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            report_path = get_settings().report_dir / f"evaluation_{stamp}.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        if report_path.exists():
            print(
                f"EVALUATION BLOCKED: report already exists: {report_path}. "
                "Choose a new --report path.",
                file=sys.stderr,
            )
            return 2
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")

        print(f"Evaluated {metrics['sample_count']} images from {dataset_label}")
        print(f"Class distribution: {metrics['class_distribution']}")
        print(
            "accuracy={accuracy:.4f} precision={precision:.4f} recall={recall:.4f} "
            "f1={f1_score:.4f} specificity={specificity:.4f}".format(**metrics)
        )
        auc = metrics["roc_auc"]
        print(f"roc_auc={'unavailable (single class)' if auc is None else f'{auc:.4f}'}")
        print(f"Confusion matrix: {metrics['confusion_matrix']}")
        print(f"JSON report: {report_path}")
        return 0
    except (FileNotFoundError, ValueError, RuntimeError) as exc:
        print(f"EVALUATION BLOCKED: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
