"""Safe checkpoint inspection, loading and saving.

Serialization policy:
    * load with ``weights_only=True`` whenever PyTorch supports it;
    * never fall back to unrestricted pickle deserialization;
    * require strict state-dict compatibility with the current architecture.
"""

from __future__ import annotations

import inspect
import os
import shutil
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Union

import torch
from torch import nn

from .config import resolve_against_root
from .model import ARCHITECTURE_NAME

STATE_DICT_KEYS = ("model_state_dict", "state_dict")
DEFAULT_CHECKPOINT_CANDIDATES = (
    "best_model.pth",
    "checkpoints/efficientnet_b0_best.pth",
)


class CheckpointError(RuntimeError):
    """Raised for unsafe, incompatible or missing checkpoints."""


@dataclass
class CheckpointInspection:
    path: Path
    payload_type: str
    state_dict: Optional[Dict[str, torch.Tensor]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    diagnostics: List[str] = field(default_factory=list)
    compatible: bool = False

    @property
    def summary(self) -> str:
        status = "compatible" if self.compatible else "incompatible"
        return f"{self.path}: {self.payload_type} ({status})"


@dataclass
class LoadedCheckpoint:
    model: nn.Module
    checkpoint_path: Path
    selection_reason: str
    inspection: CheckpointInspection
    device: torch.device


def _supports_weights_only() -> bool:
    return "weights_only" in inspect.signature(torch.load).parameters


def load_safely(
    path: Union[str, Path], map_location: Union[str, torch.device] = "cpu"
) -> Any:
    """Load a checkpoint without unrestricted pickle deserialization."""

    checkpoint_path = Path(path).expanduser()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

    if not _supports_weights_only():
        raise CheckpointError(
            "This PyTorch version cannot enforce weights_only=True. "
            "Upgrade PyTorch to a version that supports safe state-dict loading."
        )

    try:
        return torch.load(
            checkpoint_path, map_location=map_location, weights_only=True
        )
    except Exception as exc:
        raise CheckpointError(
            f"Unsafe or unsupported checkpoint payload in {checkpoint_path}: "
            f"{type(exc).__name__}: {exc}"
        ) from exc


def _is_state_dict(payload: Any) -> bool:
    return (
        isinstance(payload, Mapping)
        and len(payload) > 0
        and all(isinstance(value, torch.Tensor) for value in payload.values())
    )


def _json_safe(value: Any) -> bool:
    if isinstance(value, (str, int, float, bool, type(None))):
        return True
    if isinstance(value, (list, tuple)):
        return all(_json_safe(item) for item in value)
    if isinstance(value, Mapping):
        return all(isinstance(k, str) and _json_safe(v) for k, v in value.items())
    return False


def _extract_state_dict(payload: Any) -> tuple[Dict[str, torch.Tensor], Dict[str, Any]]:
    if _is_state_dict(payload):
        return dict(payload), {"format": "raw_state_dict"}

    if isinstance(payload, Mapping):
        for wrapper_key in STATE_DICT_KEYS:
            candidate = payload.get(wrapper_key)
            if _is_state_dict(candidate):
                metadata = {
                    str(key): value
                    for key, value in payload.items()
                    if key != wrapper_key and _json_safe(value)
                }
                metadata["format"] = wrapper_key
                return dict(candidate), metadata

        top_level = ", ".join(str(key) for key in list(payload.keys())[:12])
        raise CheckpointError(
            "No recognized state dict found. Expected a raw tensor mapping or "
            f"a wrapper containing {STATE_DICT_KEYS}. Top-level keys: {top_level}"
        )

    raise CheckpointError(
        f"Unsupported checkpoint payload type: {type(payload).__name__}"
    )


def validate_state_dict(
    model: nn.Module, state_dict: Mapping[str, torch.Tensor]
) -> List[str]:
    """Return strict-loading diagnostics; an empty list means compatible."""

    model_state = model.state_dict()
    provided_keys = set(state_dict.keys())
    expected_keys = set(model_state.keys())

    diagnostics: List[str] = []
    missing = sorted(expected_keys - provided_keys)
    unexpected = sorted(provided_keys - expected_keys)
    if missing:
        diagnostics.append(f"missing keys ({len(missing)}): {missing[:8]}")
    if unexpected:
        diagnostics.append(f"unexpected keys ({len(unexpected)}): {unexpected[:8]}")

    shape_errors = []
    for key in sorted(provided_keys & expected_keys):
        provided_shape = tuple(state_dict[key].shape)
        expected_shape = tuple(model_state[key].shape)
        if provided_shape != expected_shape:
            shape_errors.append(
                f"{key}: checkpoint {provided_shape} vs model {expected_shape}"
            )
    if shape_errors:
        diagnostics.append(
            f"shape mismatches ({len(shape_errors)}): {shape_errors[:8]}"
        )
    return diagnostics


def inspect_checkpoint(
    path: Union[str, Path],
    model: Optional[nn.Module] = None,
    map_location: Union[str, torch.device] = "cpu",
) -> CheckpointInspection:
    """Inspect a checkpoint safely and optionally validate it against ``model``."""

    checkpoint_path = Path(path).expanduser()
    inspection = CheckpointInspection(
        path=checkpoint_path, payload_type=type(None).__name__
    )
    try:
        payload = load_safely(checkpoint_path, map_location=map_location)
        inspection.payload_type = type(payload).__name__
        state_dict, metadata = _extract_state_dict(payload)
        inspection.state_dict = state_dict
        inspection.metadata = metadata

        tensor_count = len(state_dict)
        if tensor_count == 0:
            raise CheckpointError("State dict is empty")
        inspection.diagnostics.append(f"state dict contains {tensor_count} tensors")

        classifier_key = "model.classifier.1.weight"
        if classifier_key in state_dict:
            inspection.diagnostics.append(
                "classifier shape: "
                + str(tuple(state_dict[classifier_key].shape))
            )

        if model is not None:
            errors = validate_state_dict(model, state_dict)
            inspection.diagnostics.extend(errors)
            inspection.compatible = not errors
        else:
            inspection.diagnostics.append(
                "architecture compatibility NOT VERIFIED (no model supplied)"
            )
    except Exception as exc:
        inspection.diagnostics.append(f"{type(exc).__name__}: {exc}")
    return inspection


def _candidate_paths(path: Optional[Union[str, Path]]) -> list[Path]:
    root = Path(__file__).resolve().parents[1]
    if path is not None:
        return [resolve_against_root(path)]
    configured = os.environ.get("INDICDEEPGUARD_CHECKPOINT")
    if configured:
        return [resolve_against_root(configured)]
    return [root / candidate for candidate in DEFAULT_CHECKPOINT_CANDIDATES]


def load_model_checkpoint(
    model: nn.Module,
    *,
    path: Optional[Union[str, Path]] = None,
    device: Optional[torch.device] = None,
) -> LoadedCheckpoint:
    """Select, validate and strictly load the first compatible checkpoint.

    Explicit paths are never silently skipped: their diagnostic is returned in
    the raised ``CheckpointError`` when incompatible.
    """

    active_device = device or torch.device(
        "cpu" if not torch.cuda.is_available() else "cuda"
    )
    candidates = _candidate_paths(path)
    attempted: List[CheckpointInspection] = []

    for candidate in candidates:
        if not candidate.exists():
            attempted.append(
                CheckpointInspection(
                    path=candidate,
                    payload_type="missing",
                    diagnostics=["file does not exist"],
                )
            )
            continue
        inspection = inspect_checkpoint(
            candidate, model=model, map_location=active_device
        )
        attempted.append(inspection)
        if inspection.compatible and inspection.state_dict is not None:
            model.load_state_dict(inspection.state_dict, strict=True)
            model.to(active_device)
            model.eval()
            reason = (
                "strictly compatible with "
                f"{ARCHITECTURE_NAME}; selected from known checkpoint candidates"
            )
            if path is not None or os.environ.get("INDICDEEPGUARD_CHECKPOINT"):
                reason = "strictly compatible with the explicitly configured checkpoint"
            return LoadedCheckpoint(
                model=model,
                checkpoint_path=candidate,
                selection_reason=reason,
                inspection=inspection,
                device=active_device,
            )

    details = "\n".join(
        f"  - {item.summary}: {'; '.join(item.diagnostics)}" for item in attempted
    )
    raise CheckpointError(
        "No compatible checkpoint could be loaded. Tried:\n" + details
    )


def save_checkpoint(
    path: Union[str, Path],
    model: nn.Module,
    metadata: Mapping[str, Any],
    *,
    overwrite: bool = False,
) -> tuple[Path, Optional[Path]]:
    """Save a checkpoint atomically, preserving the previous file as a backup.

    Args:
        path: Destination checkpoint path.
        model: Model whose state dict will be stored under ``model_state_dict``.
        metadata: JSON-safe training metadata.
        overwrite: Must be True to replace an existing file.

    Returns:
        ``(saved_path, backup_path)``.
    """

    destination = Path(path).expanduser()
    destination.parent.mkdir(parents=True, exist_ok=True)

    backup_path: Optional[Path] = None
    if destination.exists():
        if not overwrite:
            raise FileExistsError(
                f"Refusing to overwrite existing checkpoint: {destination}. "
                "Pass --allow-checkpoint-overwrite only after reviewing this decision."
            )
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        backup_path = destination.with_name(
            f"{destination.name}.backup-{stamp}"
        )
        shutil.copy2(destination, backup_path)

    payload = {
        "format_version": 1,
        "architecture": ARCHITECTURE_NAME,
        "model_state_dict": model.state_dict(),
        "metadata": dict(metadata),
    }
    temporary = destination.with_name(destination.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, destination)
    return destination, backup_path


__all__ = [
    "CheckpointError",
    "CheckpointInspection",
    "DEFAULT_CHECKPOINT_CANDIDATES",
    "LoadedCheckpoint",
    "inspect_checkpoint",
    "load_model_checkpoint",
    "load_safely",
    "save_checkpoint",
    "validate_state_dict",
]
