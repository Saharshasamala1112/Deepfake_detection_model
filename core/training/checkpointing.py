"""Phase 3B checkpoint writing and safe loading.

Protected Phase 0 artifacts are never valid destinations for new experiments.
"""

from __future__ import annotations

import json
import os
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

import torch
from torch import nn

from core.checkpoint import CheckpointError, inspect_checkpoint


REPO_ROOT = Path(__file__).resolve().parents[2]
PROTECTED_CHECKPOINTS = (
    (REPO_ROOT / "best_model.pth").resolve(),
    (REPO_ROOT / "training" / "model.pth").resolve(),
)


def _json_safe(value: Any) -> bool:
    if isinstance(value, (str, int, float, bool, type(None))):
        return True
    if isinstance(value, (list, tuple)):
        return all(_json_safe(item) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(key, str) and _json_safe(item) for key, item in value.items())
    return False


def assert_writable_checkpoint_path(path: str | Path) -> Path:
    """Return a resolved new checkpoint path or refuse a protected artifact."""

    destination = Path(path).expanduser().resolve()
    if destination in PROTECTED_CHECKPOINTS:
        raise PermissionError(
            f"Refusing to write a protected Phase 0 checkpoint: {destination}"
        )
    return destination


def save_experiment_checkpoint(
    path: str | Path,
    model: nn.Module,
    metadata: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> tuple[Path, Path | None]:
    """Atomically save an experiment checkpoint with JSON-safe metadata."""

    if not _json_safe(metadata):
        raise ValueError("checkpoint metadata must be JSON-safe")
    destination = assert_writable_checkpoint_path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    backup: Path | None = None
    if destination.exists():
        if not overwrite:
            raise FileExistsError(f"Experiment checkpoint already exists: {destination}")
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup = destination.with_name(f"{destination.name}.backup-{stamp}")
        shutil.copy2(destination, backup)

    payload = {
        "format_version": 2,
        "architecture": metadata.get("architecture"),
        "model_id": metadata.get("model_id"),
        "model_version": metadata.get("model_version"),
        "model_state_dict": model.state_dict(),
        "metadata": dict(metadata),
    }
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return destination, backup


def load_visual_checkpoint(
    model: nn.Module,
    path: str | Path,
    *,
    expected_architecture: str | None = None,
) -> dict[str, Any]:
    """Strictly load a Phase 3B checkpoint using safe deserialization."""

    destination = Path(path).expanduser()
    inspection = inspect_checkpoint(destination, model=model)
    if not inspection.compatible or inspection.state_dict is None:
        raise CheckpointError(
            "Incompatible checkpoint was not loaded: "
            + "; ".join(inspection.diagnostics)
        )
    metadata = dict(inspection.metadata)
    nested = metadata.get("metadata")
    if isinstance(nested, Mapping):
        for key, value in nested.items():
            if isinstance(key, str):
                metadata.setdefault(key, value)
    if expected_architecture and metadata.get("architecture") not in {
        None,
        expected_architecture,
    }:
        raise CheckpointError(
            "Checkpoint architecture "
            f"{metadata.get('architecture')!r} does not match {expected_architecture!r}"
        )
    model.load_state_dict(inspection.state_dict, strict=True)
    return metadata


def write_json_report(payload: Mapping[str, Any], path: str | Path) -> Path:
    """Write deterministic JSON without overwriting an existing report."""

    if not _json_safe(payload):
        raise ValueError("report payload must be JSON-safe")
    destination = Path(path).expanduser()
    if destination.exists():
        raise FileExistsError(f"Report already exists: {destination}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return destination


__all__ = [
    "PROTECTED_CHECKPOINTS",
    "assert_writable_checkpoint_path",
    "load_visual_checkpoint",
    "save_experiment_checkpoint",
    "write_json_report",
]
