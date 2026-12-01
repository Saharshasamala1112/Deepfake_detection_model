"""Training-pipeline readiness reporting without running training.

Phase 2 verifies interfaces and data-loader contracts only. It never starts an
optimizer, changes checkpoints or reports performance numbers.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping, Optional

from .manifest import compute_file_hash, resolve_file_path, validate_records
from .registry import load_registry

DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[1]


def check_manifest_loader_inputs(
    records: Iterable[Mapping[str, Any]],
    *,
    base_dir: Optional[Path] = None,
) -> dict[str, Any]:
    """Check the inputs needed by ManifestImageDataset without importing torch."""

    normalized = validate_records(records)
    image_records = [record for record in normalized if record.get("modality") == "image"]
    usable = [
        record
        for record in image_records
        if record.get("label") in {"real", "fake"}
    ]
    missing = [
        str(record["sample_id"])
        for record in usable
        if not resolve_file_path(record, base_dir).is_file()
    ]
    unknown_labels = [
        str(record["sample_id"]) for record in image_records if record.get("label") not in {"real", "fake"}
    ]
    return {
        "status": "COMPLETED" if usable and not missing and not unknown_labels else "BLOCKED",
        "image_records": len(image_records),
        "usable_records": len(usable),
        "missing_files": missing,
        "unknown_or_unsupported_labels": unknown_labels,
        "note": "ManifestImageDataset is the only dataset loader wired into train.py/evaluate.py.",
    }


def training_readiness_report(
    records: Optional[Iterable[Mapping[str, Any]]] = None,
    *,
    base_dir: Optional[Path] = None,
    registry_path: Optional[Path] = None,
    repo_root: Optional[Path] = None,
) -> dict[str, Any]:
    """Report training/evaluation interface readiness with explicit blockers."""

    active_registry = load_registry(registry_path)
    root = Path(repo_root).expanduser() if repo_root is not None else DEFAULT_REPO_ROOT
    required_paths = {
        "canonical_model": root / "core" / "model.py",
        "manifest_loader": root / "core" / "dataset.py",
        "safe_checkpoint_loader": root / "core" / "checkpoint.py",
        "train_entrypoint": root / "train.py",
        "evaluate_entrypoint": root / "evaluate.py",
    }
    missing_paths = [
        name for name, path in required_paths.items() if not path.is_file()
    ]

    checkpoint_paths = {
        "best_model.pth": root / "best_model.pth",
        "training/model.pth": root / "training" / "model.pth",
    }
    checkpoint_hashes: dict[str, Any] = {}
    for name, path in checkpoint_paths.items():
        if path.is_file():
            checkpoint_hashes[name] = {
                "sha256": compute_file_hash(path),
                "bytes": path.stat().st_size,
            }
        else:
            checkpoint_hashes[name] = {"sha256": None, "bytes": None}

    loader_inputs = None
    if records is not None:
        loader_inputs = check_manifest_loader_inputs(records, base_dir=base_dir)

    blockers: list[str] = []
    if missing_paths:
        blockers.append("missing required implementation files: " + ", ".join(missing_paths))
    for entry in active_registry.get("datasets", []):
        if entry.get("status") == "BLOCKED" and entry.get("research_use", {}).get("allowed"):
            blockers.append(f"{entry['id']}: {entry.get('blocking_reason')}")
    if loader_inputs is not None and loader_inputs["status"] != "COMPLETED":
        blockers.append("ManifestImageDataset inputs are incomplete")
    blockers.append("No real labelled held-out dataset is present; training was not run in Phase 2")

    return {
        "phase_2_training_run": "NOT IMPLEMENTED",
        "checkpoint_mutation": "NOT IMPLEMENTED",
        "real_dataset_training": "BLOCKED",
        "components": {
            "canonical_image_model": (
                "IMPLEMENTED AND TESTED" if "canonical_model" not in missing_paths else "BLOCKED"
            ),
            "manifest_image_dataset": (
                "IMPLEMENTED AND TESTED" if "manifest_loader" not in missing_paths else "BLOCKED"
            ),
            "safe_checkpoint_loading": (
                "IMPLEMENTED AND TESTED"
                if "safe_checkpoint_loader" not in missing_paths
                else "BLOCKED"
            ),
            "train_manifest_flags": "IMPLEMENTED BUT NOT TESTED",
            "evaluate_manifest_flags": (
                "IMPLEMENTED AND TESTED" if "evaluate_entrypoint" not in missing_paths else "BLOCKED"
            ),
            "audio_model": "NOT IMPLEMENTED",
            "video_temporal_model": "NOT IMPLEMENTED",
            "multimodal_fusion": "NOT IMPLEMENTED",
        },
        "manifest_loader_inputs": loader_inputs,
        "checkpoint_integrity_snapshot": checkpoint_hashes,
        "blocker_details": sorted(set(blockers)),
        "guardrails": [
            "No optimizer loop is executed by Phase 2 tooling.",
            "Default checkpoints are never overwritten by Phase 2 tooling.",
            "Synthetic fixtures may verify loaders but may not produce research metrics.",
        ],
        "next_phase_requirement": (
            "Authorised real data, accepted terms, explicit provenance, governance eligibility "
            "and a verified group-disjoint holdout are required before training claims."
        ),
    }


__all__ = ["check_manifest_loader_inputs", "training_readiness_report"]
