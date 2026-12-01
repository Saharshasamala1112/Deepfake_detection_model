"""Gated, reproducible visual experiment runner.

The runner trains using train/validation data only, selects the checkpoint on
validation metrics, and touches the held-out test split exactly once afterwards.
Every artifact is written to a new versioned experiment directory.
"""

from __future__ import annotations

import copy
import hashlib
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import nn

from core.evaluation import (
    build_evaluation_report,
    collect_dataset_scores,
    write_evaluation_report,
)
from core.models import build_visual_model
from core.training import (
    TrainingAuthorization,
    TrainingConfig,
    VisualTrainer,
    load_visual_checkpoint,
    select_device,
    set_seed,
)

from .config import EXPERIMENT_SCHEMA_VERSION, VisualExperimentConfig
from .gate import ExperimentGateReport
from .splits import ExperimentSplitSet

RESULT_SCHEMA_VERSION = "1.0"
_READY_STATUSES = {"READY", "READY_SOFTWARE_TEST"}


def _json_safe(value: Any) -> bool:
    try:
        json.dumps(value, allow_nan=False)
    except (TypeError, ValueError):
        return False
    return True


def _sha256(path: str | Path) -> str:
    return hashlib.sha256(Path(path).expanduser().read_bytes()).hexdigest()


@dataclass(frozen=True)
class ExperimentResult:
    status: str
    experiment_id: str
    run_dir: str | None = None
    reasons: tuple[str, ...] = ()
    artifacts: dict[str, str] | None = None
    checkpoint_sha256: str | None = None
    test_access_count: int = 0
    duration_seconds: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": RESULT_SCHEMA_VERSION,
            "status": self.status,
            "experiment_id": self.experiment_id,
            "run_dir": self.run_dir,
            "reasons": list(self.reasons),
            "artifacts": dict(self.artifacts or {}),
            "checkpoint_sha256": self.checkpoint_sha256,
            "test_access_count": self.test_access_count,
            "duration_seconds": self.duration_seconds,
            "claim_boundary": (
                "A completed software test is not research evidence. Real-data "
                "results require an eligible dataset, scoped approval and "
                "independent held-out review. No comparison claim is made here."
            ),
        }


class VisualExperimentRunner:
    """Run one gated EfficientNet/Xception visual experiment."""

    def __init__(
        self,
        config: VisualExperimentConfig,
        *,
        gate_report: ExperimentGateReport,
        split_set: ExperimentSplitSet,
        authorization: TrainingAuthorization | None,
        dataset_gate_evidence: Mapping[str, Any] | None,
        model: nn.Module,
        train_dataset: Any,
        val_dataset: Any,
        test_dataset: Any,
        manifest_records: Sequence[Mapping[str, Any]] | None = None,
        device: torch.device | None = None,
    ) -> None:
        self.config = config
        self.gate_report = gate_report
        self.split_set = split_set
        self.authorization = authorization
        self.dataset_gate_evidence = dataset_gate_evidence
        self.model = model
        self.train_dataset = train_dataset
        self.val_dataset = val_dataset
        self.test_dataset = test_dataset
        self.manifest_records = manifest_records
        self.device = device
        self._test_access_count = 0

    def _blocked(self, reasons: Sequence[str]) -> ExperimentResult:
        return ExperimentResult(
            status="BLOCKED",
            experiment_id=self.config.experiment_id,
            reasons=tuple(sorted(set(reasons))),
        )

    def run(self) -> ExperimentResult:
        """Execute the experiment or stop before writing any artifact."""

        preflight: list[str] = []
        if self.gate_report.status not in _READY_STATUSES or self.gate_report.blockers:
            preflight.append("experiment gate is not ready")
            preflight.extend(self.gate_report.blockers)
        if self.gate_report.status == "READY_SOFTWARE_TEST" and not self.config.software_test:
            preflight.append("software-test gate cannot authorize a real-data experiment")
        if self.gate_report.status == "READY" and self.config.software_test:
            preflight.append("real-data gate does not match software_test config")
        if self.config.run_dir.exists():
            preflight.append(f"experiment directory already exists: {self.config.run_dir}")
        if preflight:
            return self._blocked(preflight)

        started = time.monotonic()
        run_dir = self.config.run_dir
        run_dir.mkdir(parents=True, exist_ok=False)
        artifacts: dict[str, str] = {}

        def write(name: str, payload: Mapping[str, Any]) -> Path:
            if not _json_safe(payload):
                raise ValueError(f"artifact {name} is not JSON-safe")
            destination = run_dir / name
            if destination.exists():
                raise FileExistsError(f"Refusing to overwrite artifact: {destination}")
            destination.write_text(
                json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8"
            )
            artifacts[name] = str(destination)
            return destination

        write("config.json", self.config.to_dict())
        write("gate_report.json", self.gate_report.to_dict())
        write("split_reference.json", self.split_set.to_dict())

        manifest_path = Path(self.config.manifest_path).expanduser()
        dataset_reference = {
            "dataset_id": self.config.dataset_id,
            "dataset_version": self.config.dataset_version,
            "manifest_path": self.config.manifest_path,
            "manifest_sha256": _sha256(manifest_path) if manifest_path.is_file() else None,
            "split_manifest_path": self.config.split_manifest_path,
            "in_memory_software_records": (
                len(self.manifest_records) if self.manifest_records is not None else 0
            ),
            "software_test": self.config.software_test,
        }
        write("dataset_reference.json", dataset_reference)

        training_config = self.config.training_config(run_dir)
        write("training_config.json", training_config.to_dict())

        batch_size = training_config.batch_size
        device = self.device or select_device(training_config.device)
        loaders = {
            "train": _loader(self.train_dataset, batch_size, shuffle=True, seed=self.config.seed),
            "val": _loader(self.val_dataset, batch_size, shuffle=False),
        }
        trainer = VisualTrainer(
            self.model,
            loaders["train"],
            loaders["val"],
            training_config,
            train_dataset=self.train_dataset,
            authorization=self.authorization,
            dataset_gate=self.dataset_gate_evidence,
            device=device,
        )
        outcome = trainer.fit()
        write("training_outcome.json", outcome.to_dict())
        if outcome.status != "COMPLETED" or not outcome.checkpoint_path:
            result = self._blocked(outcome.reasons or ("training did not complete",))
            return ExperimentResult(
                status=result.status,
                experiment_id=self.config.experiment_id,
                run_dir=str(run_dir),
                reasons=result.reasons,
                artifacts=artifacts,
                test_access_count=0,
                duration_seconds=round(time.monotonic() - started, 6),
            )

        artifacts["training_history.jsonl"] = training_config.history_path
        artifacts["training_summary.json"] = training_config.summary_path
        artifacts["checkpoint_best.pth"] = outcome.checkpoint_path
        checkpoint_sha256 = _sha256(outcome.checkpoint_path)

        eval_model = copy.deepcopy(self.model)
        checkpoint_metadata = load_visual_checkpoint(
            eval_model,
            outcome.checkpoint_path,
            expected_architecture=getattr(self.model, "architecture", None),
        )
        write(
            "checkpoint_metadata.json",
            {
                "schema_version": RESULT_SCHEMA_VERSION,
                "experiment_id": self.config.experiment_id,
                "model_id": self.config.model_id,
                "model_version": self.config.model_version,
                "architecture": getattr(self.model, "architecture", type(self.model).__name__),
                "checkpoint_path": outcome.checkpoint_path,
                "checkpoint_sha256": checkpoint_sha256,
                "selected_epoch": outcome.best_epoch,
                "selection_metric": training_config.validation_metric,
                "selection_score": outcome.best_score,
                "seed": self.config.seed,
                "split_id": self.split_set.split_id,
                "software_test": self.config.software_test,
                "claim_boundary": (
                    "Integrity metadata only. Selection used validation data; "
                    "the held-out test set was not used for checkpoint selection."
                ),
            },
        )
        del checkpoint_metadata

        val_report = self._evaluate(eval_model, self.val_dataset, "val", device, batch_size)
        write("evaluation_val.json", val_report)
        test_report = self._evaluate(
            eval_model, self.test_dataset, "test", device, batch_size
        )
        write("evaluation_test.json", test_report)
        write(
            "error_analysis.json",
            {
                "schema_version": RESULT_SCHEMA_VERSION,
                "experiment_id": self.config.experiment_id,
                "split_name": "test",
                "error_analysis": test_report.get("error_analysis", {}),
                "threshold_source": "frozen_validation_config",
                "test_access_count": self._test_access_count,
                "claim_boundary": (
                    "Opaque sample ids only. Error counts describe this run and "
                    "are not a research or generalization result."
                ),
            },
        )

        result_payload = {
            "schema_version": RESULT_SCHEMA_VERSION,
            "experiment_schema_version": EXPERIMENT_SCHEMA_VERSION,
            "status": "COMPLETED_SOFTWARE_TEST" if self.config.software_test else "COMPLETED",
            "experiment_id": self.config.experiment_id,
            "model_id": self.config.model_id,
            "model_version": self.config.model_version,
            "dataset_id": self.config.dataset_id,
            "split_id": self.split_set.split_id,
            "seed": self.config.seed,
            "checkpoint_sha256": checkpoint_sha256,
            "test_access_count": self._test_access_count,
            "duration_seconds": round(time.monotonic() - started, 6),
            "artifacts": artifacts,
            "claim_boundary": (
                "This result reports only the supplied experiment. A software "
                "test is never research evidence; no comparative superiority, "
                "accuracy or generalization claim is made."
            ),
        }
        result_path = write("result.json", result_payload)
        artifacts["result.json"] = str(result_path)

        return ExperimentResult(
            status=str(result_payload["status"]),
            experiment_id=self.config.experiment_id,
            run_dir=str(run_dir),
            artifacts=artifacts,
            checkpoint_sha256=checkpoint_sha256,
            test_access_count=self._test_access_count,
            duration_seconds=round(time.monotonic() - started, 6),
        )

    def _evaluate(
        self,
        model: nn.Module,
        dataset: Any,
        split_name: str,
        device: torch.device,
        batch_size: int,
    ) -> dict[str, Any]:
        if split_name == "test":
            if self._test_access_count != 0:
                raise RuntimeError("held-out test set may be evaluated only once")
            self._test_access_count += 1
        samples = collect_dataset_scores(
            model,
            dataset,
            batch_size=batch_size,
            device=device,
            threshold=self.config.evaluation_threshold,
        )
        return build_evaluation_report(
            samples,
            experiment_id=self.config.experiment_id,
            model_id=self.config.model_id,
            checkpoint_path=str(self.config.run_dir / "checkpoint_best.pth"),
            split_name=split_name,
            threshold=self.config.evaluation_threshold,
            software_test=self.config.software_test,
        )


def build_experiment_model(
    config: VisualExperimentConfig, *, model_config: Any | None = None
) -> nn.Module:
    """Build the experiment model strictly through the Phase 3B catalog."""

    set_seed(config.seed)
    return build_visual_model(config.model_id, config=model_config)


def _loader(
    dataset: Any, batch_size: int, *, shuffle: bool = False, seed: int = 0
) -> torch.utils.data.DataLoader:
    from core.training import make_generator

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=make_generator(seed) if shuffle else None,
        num_workers=0,
    )


__all__ = ["ExperimentResult", "VisualExperimentRunner", "build_experiment_model"]
