"""Versioned configuration for Phase 3C visual benchmarking experiments.

A configuration declares explicit dataset, split, model and training choices.
It never downloads data or weights, never infers labels, and defaults to an
unapproved training run.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from core.models import VISUAL_MODEL_SPECS, UnsupportedArchitectureError
from core.training import TrainingConfig

EXPERIMENT_SCHEMA_VERSION = "1.0"
PREPROCESSING_PROFILE = (
    "core.preprocessing:RGB conversion, 128x128 resize, ImageNet mean/std, "
    "float tensor (B, 3, 128, 128)"
)
GROUP_POLICIES = ("identity", "speaker", "source_video", "split_group")
TEST_ACCESS_POLICY = "frozen_after_validation_checkpoint_selection"
_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.:-]{0,127}$")


def _require_id(value: Any, name: str) -> str:
    if not isinstance(value, str) or not _ID_RE.fullmatch(value):
        raise ValueError(f"{name} must be an opaque identifier token")
    return value


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class VisualExperimentConfig:
    """One versioned, reproducible visual experiment declaration."""

    experiment_id: str
    model_id: str
    model_version: str
    dataset_id: str
    dataset_version: str
    manifest_path: str
    split_manifest_path: str
    split_id: str
    group_policy: str
    schema_version: str = EXPERIMENT_SCHEMA_VERSION
    seed: int = 42
    output_dir: str = "experiments/visual"
    preprocessing_profile: str = PREPROCESSING_PROFILE
    evaluation_threshold: float = 0.5
    test_access_policy: str = TEST_ACCESS_POLICY
    software_test: bool = False
    training: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.schema_version != EXPERIMENT_SCHEMA_VERSION:
            raise ValueError(
                f"unsupported experiment schema_version {self.schema_version!r}; "
                f"expected {EXPERIMENT_SCHEMA_VERSION!r}"
            )
        for name in (
            "experiment_id",
            "model_id",
            "model_version",
            "dataset_id",
            "dataset_version",
            "split_id",
        ):
            _require_id(getattr(self, name), name)
        for name in ("manifest_path", "split_manifest_path", "output_dir"):
            _require_text(getattr(self, name), name)
        if self.group_policy not in GROUP_POLICIES:
            raise ValueError("group_policy must be one of " + ", ".join(GROUP_POLICIES))
        if self.preprocessing_profile != PREPROCESSING_PROFILE:
            raise ValueError(
                "preprocessing_profile must be the declared single source of truth"
            )
        if self.test_access_policy != TEST_ACCESS_POLICY:
            raise ValueError("unsupported test_access_policy")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int) or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if isinstance(self.evaluation_threshold, bool) or not isinstance(
            self.evaluation_threshold, (int, float)
        ):
            raise ValueError("evaluation_threshold must be a number")
        if not 0.0 <= float(self.evaluation_threshold) <= 1.0:
            raise ValueError("evaluation_threshold must be between 0 and 1")
        if not isinstance(self.software_test, bool):
            raise ValueError("software_test must be a boolean")
        if not isinstance(self.training, Mapping):
            raise ValueError("training must be a mapping")

        spec = VISUAL_MODEL_SPECS.get(self.model_id)
        if spec is None:
            raise UnsupportedArchitectureError(f"Unknown model id {self.model_id!r}")
        if spec.kind != "classifier":
            raise UnsupportedArchitectureError(
                f"{self.model_id} is a {spec.kind}, not a classifier"
            )
        if spec.version != self.model_version:
            raise ValueError(
                f"model_version {self.model_version!r} does not match catalog "
                f"version {spec.version!r} for {self.model_id}"
            )

        object.__setattr__(self, "training", dict(self.training))
        object.__setattr__(self, "evaluation_threshold", float(self.evaluation_threshold))
        # Validate the training override mapping without writing anything.
        self.training_config(self.run_dir)

    @property
    def run_dir(self) -> Path:
        """Resolved experiment directory; creation is handled by the runner."""

        return (Path(self.output_dir).expanduser() / self.experiment_id).resolve()

    def training_config(self, run_dir: str | Path | None = None) -> TrainingConfig:
        """Resolve training overrides into a fully validated TrainingConfig."""

        destination = Path(run_dir).expanduser() if run_dir is not None else self.run_dir
        values = dict(self.training)
        values.update(
            {
                "experiment_id": self.experiment_id,
                "model_id": self.model_id,
                "model_version": self.model_version,
                "seed": self.seed,
                "checkpoint_path": str(destination / "checkpoint_best.pth"),
                "history_path": str(destination / "training_history.jsonl"),
                "summary_path": str(destination / "training_summary.json"),
                "threshold": self.evaluation_threshold,
            }
        )
        return TrainingConfig.from_mapping(values)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "dataset_id": self.dataset_id,
            "dataset_version": self.dataset_version,
            "manifest_path": self.manifest_path,
            "split_manifest_path": self.split_manifest_path,
            "split_id": self.split_id,
            "group_policy": self.group_policy,
            "seed": self.seed,
            "output_dir": self.output_dir,
            "preprocessing_profile": self.preprocessing_profile,
            "evaluation_threshold": self.evaluation_threshold,
            "test_access_policy": self.test_access_policy,
            "software_test": self.software_test,
            "training": dict(self.training),
        }

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "VisualExperimentConfig":
        if not isinstance(values, Mapping):
            raise ValueError("VisualExperimentConfig.from_mapping expects a mapping")
        known = set(cls.__dataclass_fields__)
        unknown = sorted(set(values) - known)
        if unknown:
            raise ValueError("unknown experiment config keys: " + ", ".join(unknown))
        return cls(**dict(values))


__all__ = [
    "EXPERIMENT_SCHEMA_VERSION",
    "GROUP_POLICIES",
    "PREPROCESSING_PROFILE",
    "TEST_ACCESS_POLICY",
    "VisualExperimentConfig",
]
