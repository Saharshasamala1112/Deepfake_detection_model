"""Phase 3K evaluation protocol, leakage prevention, robustness and statistics.

The protocol records every input needed to reproduce an evaluation. It refuses
to treat training/validation data as held-out test data, and it enforces
identity/source/hash grouping when checking split isolation.

Robustness transforms are deterministic software transformations; they establish
software behavior only, never real-world robustness.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

import cv2
import numpy as np

from core.metrics import roc_auc_score
from data_engineering.splitting import detect_split_overlaps

PROTOCOL_SCHEMA = "indicdeepguard_evaluation_protocol_v1"
PROTOCOL_VERSION = "1.0"

EVALUATION_SPLITS = ("train", "val", "calibration", "test")
FINAL_EVALUATION_SPLIT = "test"

THRESHOLD_POLICIES = ("fixed_0.5", "validation_optimized", "predeclared")
CALIBRATION_METHODS = ("none", "temperature_scaling")
UNCERTAINTY_METHODS = ("none", "selective_prediction", "group_bootstrap")

PROTOCOL_CLAIM_BOUNDARY = (
    "A recorded protocol makes an evaluation reproducible; it does not make the "
    "model trained, validated or accurate."
)

BOOTSTRAP_CLAIM_BOUNDARY = (
    "Confidence intervals describe resampling variability of the supplied "
    "predictions. They do not establish statistical significance, generalization "
    "or causal claims, and they are not model-performance results on their own."
)


class ProtocolError(ValueError):
    """Raised for invalid evaluation protocol, split or generalization inputs."""


def _is_sha256(value: Any) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(character in "0123456789abcdef" for character in value)
    )


def _require_text(value: Any, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProtocolError(f"{name} must be a non-empty string")
    return value


@dataclass(frozen=True)
class EvaluationProtocol:
    """Complete, reproducible evaluation configuration and provenance."""

    experiment_id: str
    dataset_id: str
    dataset_variant: str
    dataset_version: str
    integrity_manifest_sha256: str
    model_id: str
    model_version: str
    checkpoint_sha256: str
    preprocessing_config_hash: str
    evaluation_split: str
    label_mapping: Mapping[str, int]
    random_seeds: tuple[int, ...]
    evaluation_timestamp: str
    metric_definitions_version: str
    threshold_policy: str
    calibration_method: str
    uncertainty_method: str
    threshold_selection_split: str = "none"
    calibration_fit_split: str = "none"
    exclusions: tuple[str, ...] = ()
    schema: str = PROTOCOL_SCHEMA
    schema_version: str = PROTOCOL_VERSION

    def __post_init__(self) -> None:
        for name in (
            "experiment_id",
            "dataset_id",
            "dataset_variant",
            "dataset_version",
            "model_id",
            "model_version",
            "evaluation_timestamp",
            "metric_definitions_version",
        ):
            _require_text(getattr(self, name), name)
        for name in (
            "integrity_manifest_sha256",
            "checkpoint_sha256",
            "preprocessing_config_hash",
        ):
            if not _is_sha256(getattr(self, name)):
                raise ProtocolError(
                    f"{name} must be 64 lowercase hexadecimal characters"
                )
        if self.evaluation_split not in EVALUATION_SPLITS:
            raise ProtocolError(
                f"evaluation_split must be one of {EVALUATION_SPLITS}"
            )
        mapping = dict(self.label_mapping)
        if mapping != {"real": 0, "fake": 1}:
            raise ProtocolError(
                "label_mapping must be exactly {'real': 0, 'fake': 1} to prevent "
                "silent class flipping"
            )
        object.__setattr__(self, "label_mapping", mapping)
        seeds = tuple(self.random_seeds)
        if not seeds:
            raise ProtocolError("random_seeds must not be empty")
        for seed in seeds:
            if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
                raise ProtocolError("random_seeds must contain non-negative integers")
        object.__setattr__(self, "random_seeds", seeds)
        if self.threshold_policy not in THRESHOLD_POLICIES:
            raise ProtocolError(
                f"threshold_policy must be one of {THRESHOLD_POLICIES}"
            )
        if self.calibration_method not in CALIBRATION_METHODS:
            raise ProtocolError(
                f"calibration_method must be one of {CALIBRATION_METHODS}"
            )
        if self.uncertainty_method not in UNCERTAINTY_METHODS:
            raise ProtocolError(
                f"uncertainty_method must be one of {UNCERTAINTY_METHODS}"
            )
        exclusions = tuple(self.exclusions)
        for value in exclusions:
            if not isinstance(value, str) or not value.strip():
                raise ProtocolError("exclusions must be non-empty strings")
        object.__setattr__(self, "exclusions", exclusions)
        approved_selection_splits = ("none", "validation", "calibration")
        if self.threshold_selection_split not in approved_selection_splits:
            raise ProtocolError(
                "threshold selection must happen on validation/calibration data "
                "or not at all; the held-out test split is forbidden"
            )
        if self.calibration_fit_split not in approved_selection_splits:
            raise ProtocolError(
                "calibration must be fitted on validation/calibration data or not "
                "at all; the held-out test split is forbidden"
            )
        if self.threshold_policy == "validation_optimized" and (
            self.threshold_selection_split not in {"validation", "calibration"}
        ):
            raise ProtocolError(
                "validation_optimized requires threshold_selection_split "
                "validation or calibration"
            )
        if self.calibration_method == "temperature_scaling" and (
            self.calibration_fit_split not in {"validation", "calibration"}
        ):
            raise ProtocolError(
                "temperature_scaling requires calibration_fit_split "
                "validation or calibration"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "schema_version": self.schema_version,
            "experiment_id": self.experiment_id,
            "dataset_id": self.dataset_id,
            "dataset_variant": self.dataset_variant,
            "dataset_version": self.dataset_version,
            "integrity_manifest_sha256": self.integrity_manifest_sha256,
            "model_id": self.model_id,
            "model_version": self.model_version,
            "checkpoint_sha256": self.checkpoint_sha256,
            "preprocessing_config_hash": self.preprocessing_config_hash,
            "evaluation_split": self.evaluation_split,
            "label_mapping": dict(self.label_mapping),
            "random_seeds": list(self.random_seeds),
            "evaluation_timestamp": self.evaluation_timestamp,
            "metric_definitions_version": self.metric_definitions_version,
            "threshold_policy": self.threshold_policy,
            "calibration_method": self.calibration_method,
            "uncertainty_method": self.uncertainty_method,
            "threshold_selection_split": self.threshold_selection_split,
            "calibration_fit_split": self.calibration_fit_split,
            "exclusions": list(self.exclusions),
            "claim_boundary": PROTOCOL_CLAIM_BOUNDARY,
        }

    @property
    def fingerprint(self) -> str:
        payload = json.dumps(
            self.to_dict(), sort_keys=True, separators=(",", ":")
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "EvaluationProtocol":
        if not isinstance(values, Mapping):
            raise ProtocolError("protocol mapping is required")
        payload = dict(values)
        payload.pop("schema", None)
        payload.pop("schema_version", None)
        payload.pop("claim_boundary", None)
        if "random_seeds" in payload:
            payload["random_seeds"] = tuple(payload["random_seeds"])
        if "exclusions" in payload:
            payload["exclusions"] = tuple(payload["exclusions"])
        return cls(**payload)


def assert_held_out_evaluation(protocol: EvaluationProtocol) -> None:
    """Reject final evaluation on anything but the held-out test split."""

    if not isinstance(protocol, EvaluationProtocol):
        raise ProtocolError("protocol must be an EvaluationProtocol")
    if protocol.evaluation_split != FINAL_EVALUATION_SPLIT:
        raise ProtocolError(
            "final evaluation must use the held-out test split, got "
            f"{protocol.evaluation_split!r}"
        )


SPLIT_ISOLATION_CLAIM_BOUNDARY = (
    "Split isolation is checked over declared opaque identifiers and groups. "
    "It does not prove the underlying dataset is authorized or correctly labelled."
)


def check_split_isolation(
    splits: Mapping[str, Sequence[str]],
    *,
    groups: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Check that the held-out test split shares no sample or group with others.

    Reuses the established group-aware overlap detector. Without group
    metadata the check is BLOCKED, because identity leakage cannot be excluded.
    """

    if not isinstance(splits, Mapping) or not splits:
        raise ProtocolError("splits must be a non-empty mapping")
    normalized: dict[str, list[str]] = {}
    seen: dict[str, str] = {}
    findings: list[dict[str, Any]] = []
    for name, identifiers in splits.items():
        _require_text(name, "split name")
        if isinstance(identifiers, str) or not isinstance(identifiers, Sequence):
            raise ProtocolError(f"split {name} must be a sequence of sample ids")
        values = list(identifiers)
        normalized[name] = []
        for value in values:
            if not isinstance(value, str) or not value.strip():
                raise ProtocolError("sample ids must be non-empty strings")
            if value in seen:
                findings.append(
                    {
                        "severity": "error",
                        "code": "duplicate_assignment",
                        "value": value,
                        "splits": sorted({seen[value], name}),
                    }
                )
                # Keep the duplicated assignment visible so overlap checks also fire.
                normalized[name].append(value)
                continue
            seen[value] = name
            normalized[name].append(value)

    test_ids = set(normalized.get("test", []))
    for other in ("train", "val", "calibration"):
        overlap = sorted(test_ids & set(normalized.get(other, [])))
        if overlap:
            findings.append(
                {
                    "severity": "error",
                    "code": "test_overlap",
                    "split": other,
                    "count": len(overlap),
                    "ids": overlap[:20],
                }
            )
    group_status = "CHECKED"
    if groups is None:
        group_status = "UNAVAILABLE"
        findings.append(
            {
                "severity": "error",
                "code": "group_metadata_absent",
                "message": (
                    "No identity/source group metadata was supplied, so group "
                    "leakage cannot be excluded."
                ),
            }
        )
    else:
        unknown = sorted(
            sample_id
            for sample_id in seen
            if sample_id not in groups
            or not isinstance(groups[sample_id], str)
            or not groups[sample_id].strip()
            or groups[sample_id] in {"UNKNOWN", "UNAVAILABLE", "NOT_APPLICABLE"}
        )
        if unknown:
            findings.append(
                {
                    "severity": "error",
                    "code": "unknown_group_mapping",
                    "count": len(unknown),
                    "ids": unknown[:20],
                    "message": "Unknown groups are not distinct identities.",
                }
            )
        pseudo = {
            name: [
                {
                    "sample_id": sample_id,
                    "file_hash": "UNKNOWN",
                    "identity_id": groups.get(sample_id, "UNKNOWN"),
                    "metadata": {},
                }
                for sample_id in identifiers
            ]
            for name, identifiers in normalized.items()
        }
        for warning in detect_split_overlaps(pseudo):
            findings.append(
                {
                    "severity": "error",
                    "code": "group_overlap",
                    "field": warning["field"],
                    "value": warning["value"],
                    "splits": warning["splits"],
                }
            )
    return {
        "schema": "indicdeepguard_split_isolation_v1",
        "status": "PASS" if not findings else "BLOCKED",
        "group_policy": "identity",
        "group_check_status": group_status,
        "split_sizes": {name: len(ids) for name, ids in normalized.items()},
        "findings": findings,
        "claim_boundary": SPLIT_ISOLATION_CLAIM_BOUNDARY,
    }


@dataclass(frozen=True)
class CrossDatasetPlan:
    """Source-to-target generalization protocol identity and constraints."""

    experiment_id: str
    source_dataset_ids: tuple[str, ...]
    target_dataset_id: str
    source_checkpoint_sha256: str
    approved_dataset_ids: tuple[str, ...] = ()
    checkpoint_selection_data: str = "source_only"
    test_time_adaptation: bool = False
    adaptation_protocol_document: Optional[str] = None
    random_seed: int = 42

    def __post_init__(self) -> None:
        _require_text(self.experiment_id, "experiment_id")
        sources = tuple(self.source_dataset_ids)
        if not sources:
            raise ProtocolError("source_dataset_ids must not be empty")
        for value in sources:
            _require_text(value, "source dataset id")
        _require_text(self.target_dataset_id, "target_dataset_id")
        if self.target_dataset_id in sources:
            raise ProtocolError("the target dataset cannot also be a source")
        if len(set(sources)) != len(sources):
            raise ProtocolError("source_dataset_ids must be unique")
        if not _is_sha256(self.source_checkpoint_sha256):
            raise ProtocolError("source_checkpoint_sha256 must be a SHA-256 hex digest")
        if (
            isinstance(self.random_seed, bool)
            or not isinstance(self.random_seed, int)
            or self.random_seed < 0
        ):
            raise ProtocolError("random_seed must be a non-negative integer")
        object.__setattr__(self, "source_dataset_ids", sources)
        object.__setattr__(
            self, "approved_dataset_ids", tuple(self.approved_dataset_ids)
        )


CROSS_DATASET_REQUIRED_LEAKAGE_KINDS = ("identity", "source_video", "file_sha256")


def validate_cross_dataset_plan(
    plan: CrossDatasetPlan,
    *,
    dataset_readiness: Mapping[str, str],
    leakage_tokens: Optional[
        Mapping[str, Mapping[str, Sequence[str]]]
    ] = None,
) -> dict[str, Any]:
    """Fail closed unless approvals, readiness and leakage evidence are complete."""

    if not isinstance(plan, CrossDatasetPlan):
        raise ProtocolError("plan must be a CrossDatasetPlan")
    if not isinstance(dataset_readiness, Mapping):
        raise ProtocolError("dataset_readiness must be a mapping")
    blockers: list[str] = []
    datasets = tuple(plan.source_dataset_ids) + (plan.target_dataset_id,)
    for dataset in datasets:
        if dataset not in plan.approved_dataset_ids:
            blockers.append(f"dataset {dataset} is not in approved_dataset_ids")
        state = dataset_readiness.get(dataset)
        if state != "READY":
            blockers.append(f"dataset {dataset} readiness is {state!r}, not READY")
    if plan.checkpoint_selection_data != "source_only":
        blockers.append(
            "checkpoint selection must use source data only ('source_only')"
        )
    if plan.test_time_adaptation and not (
        isinstance(plan.adaptation_protocol_document, str)
        and plan.adaptation_protocol_document.strip()
    ):
        blockers.append(
            "test-time adaptation requires an explicit separate protocol document"
        )

    leakage_findings: list[dict[str, Any]] = []
    if leakage_tokens is None:
        blockers.append(
            "no identity/source-video/file-hash tokens were supplied for leakage "
            "verification"
        )
    else:
        for kind in CROSS_DATASET_REQUIRED_LEAKAGE_KINDS:
            entry = leakage_tokens.get(kind)
            if not isinstance(entry, Mapping):
                blockers.append(f"leakage check missing for {kind}")
                continue
            source = {str(value) for value in entry.get("source", [])}
            target = {str(value) for value in entry.get("target", [])}
            overlap = sorted(source & target)
            if overlap:
                blockers.append(
                    f"{kind} overlaps between source and target: {overlap[:10]}"
                )
                leakage_findings.append(
                    {"kind": kind, "count": len(overlap), "values": overlap[:20]}
                )
    return {
        "schema": "indicdeepguard_cross_dataset_plan_report_v1",
        "experiment_id": plan.experiment_id,
        "source_dataset_ids": list(plan.source_dataset_ids),
        "target_dataset_id": plan.target_dataset_id,
        "status": "READY_FOR_PROTOCOL" if not blockers else "BLOCKED",
        "blockers": blockers,
        "leakage_findings": leakage_findings,
        "checkpoint_selection_data": plan.checkpoint_selection_data,
        "test_time_adaptation": plan.test_time_adaptation,
        "claim_boundary": (
            "Source-to-target protocol validation only. No cross-dataset result "
            "exists without authorized data, splits and a trained model."
        ),
    }


@dataclass(frozen=True)
class RobustnessTransformSpec:
    """One documented, deterministic distribution-shift transformation."""

    name: str
    kind: str
    parameters: Mapping[str, Any]
    parameter_range: Mapping[str, tuple[float, float]]
    preserves_semantic_label: bool
    description: str
    limitation: str

    def __post_init__(self) -> None:
        _require_text(self.name, "name")
        if self.kind not in {"pixel", "temporal", "multimodal"}:
            raise ProtocolError("kind must be pixel, temporal or multimodal")
        if not isinstance(self.preserves_semantic_label, bool):
            raise ProtocolError("preserves_semantic_label must be boolean")
        _require_text(self.description, "description")
        _require_text(self.limitation, "limitation")

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "parameters": dict(self.parameters),
            "parameter_range": {
                key: list(value) for key, value in self.parameter_range.items()
            },
            "preserves_semantic_label": self.preserves_semantic_label,
            "description": self.description,
            "limitation": self.limitation,
        }


ROBUSTNESS_TRANSFORMS: Mapping[str, RobustnessTransformSpec] = {
    spec.name: spec
    for spec in (
        RobustnessTransformSpec(
            "jpeg_compression",
            "pixel",
            {"quality": 30},
            {"quality": (10.0, 95.0)},
            True,
            "Re-encodes a frame as low-quality JPEG to simulate video compression.",
            "Quality is fixed and does not model a real codec chain.",
        ),
        RobustnessTransformSpec(
            "resolution_scale",
            "pixel",
            {"scale": 0.5},
            {"scale": (0.25, 0.9)},
            True,
            "Downscales then restores the original resolution.",
            "Resampling is a proxy for capture/transcode resolution loss.",
        ),
        RobustnessTransformSpec(
            "brightness_shift",
            "pixel",
            {"delta": 20},
            {"delta": (-60.0, 60.0)},
            True,
            "Adds a constant brightness offset.",
            "Does not model sensor-specific exposure behavior.",
        ),
        RobustnessTransformSpec(
            "contrast_scale",
            "pixel",
            {"factor": 0.8},
            {"factor": (0.4, 1.6)},
            True,
            "Scales contrast around the frame mean.",
            "A global affine change only.",
        ),
        RobustnessTransformSpec(
            "gaussian_blur",
            "pixel",
            {"kernel_size": 5},
            {"kernel_size": (3.0, 15.0)},
            True,
            "Applies a Gaussian blur.",
            "Blur radius is not tied to a specific camera or platform.",
        ),
        RobustnessTransformSpec(
            "gaussian_noise",
            "pixel",
            {"sigma": 8.0},
            {"sigma": (1.0, 30.0)},
            True,
            "Adds seeded Gaussian noise.",
            "Noise is synthetic and does not model compression artifacts.",
        ),
        RobustnessTransformSpec(
            "center_crop",
            "pixel",
            {"fraction": 0.8},
            {"fraction": (0.5, 0.95)},
            True,
            "Crops centrally and restores the original size.",
            "Assumes the relevant content survives a central crop.",
        ),
        RobustnessTransformSpec(
            "frame_rate_resample",
            "temporal",
            {"target_fps": 10.0},
            {"target_fps": (1.0, 60.0)},
            True,
            "Temporal frame-rate reduction.",
            "Requires the full video pipeline; not applied at frame level.",
        ),
        RobustnessTransformSpec(
            "av_desynchronization",
            "multimodal",
            {"offset_seconds": 0.2},
            {"offset_seconds": (-1.0, 1.0)},
            True,
            "Audio-video temporal offset.",
            "Requires supported audio and multimodal inference; not available.",
        ),
    )
}


class RobustnessError(ValueError):
    """Raised for invalid robustness inputs."""


def get_robustness_transform(name: str) -> RobustnessTransformSpec:
    try:
        return ROBUSTNESS_TRANSFORMS[name]
    except KeyError as exc:
        raise RobustnessError(f"unknown robustness transform: {name}") from exc


def apply_robustness_transform(
    frame: np.ndarray,
    transform: str | RobustnessTransformSpec,
    *,
    seed: int = 0,
) -> np.ndarray:
    """Apply one deterministic pixel transform to a uint8 HxWx3 frame."""

    spec = (
        transform
        if isinstance(transform, RobustnessTransformSpec)
        else get_robustness_transform(transform)
    )
    if not isinstance(frame, np.ndarray) or frame.dtype != np.uint8:
        raise RobustnessError("frame must be a uint8 NumPy array")
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.size == 0:
        raise RobustnessError("frame must be a non-empty HxWx3 array")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise RobustnessError("seed must be a non-negative integer")
    if spec.kind != "pixel":
        raise RobustnessError(
            f"{spec.name} is a {spec.kind} transform requiring the full pipeline; "
            "it is documented but not applied at frame level"
        )
    parameters = dict(spec.parameters)
    if spec.name == "jpeg_compression":
        quality = int(parameters["quality"])
        ok, encoded = cv2.imencode(
            ".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), quality]
        )
        if not ok:
            raise RobustnessError("JPEG encoding failed")
        return cv2.imdecode(encoded, cv2.IMREAD_COLOR)
    if spec.name == "resolution_scale":
        scale = float(parameters["scale"])
        height, width = frame.shape[:2]
        small = cv2.resize(
            frame,
            (max(1, int(width * scale)), max(1, int(height * scale))),
            interpolation=cv2.INTER_AREA,
        )
        return cv2.resize(small, (width, height), interpolation=cv2.INTER_LINEAR)
    if spec.name == "brightness_shift":
        delta = float(parameters["delta"])
        return np.clip(frame.astype(np.float64) + delta, 0, 255).astype(np.uint8)
    if spec.name == "contrast_scale":
        factor = float(parameters["factor"])
        mean = float(frame.mean())
        return np.clip(
            (frame.astype(np.float64) - mean) * factor + mean, 0, 255
        ).astype(np.uint8)
    if spec.name == "gaussian_blur":
        kernel = int(parameters["kernel_size"])
        kernel = kernel if kernel % 2 == 1 else kernel + 1
        return cv2.GaussianBlur(frame, (kernel, kernel), 0)
    if spec.name == "gaussian_noise":
        sigma = float(parameters["sigma"])
        rng = np.random.default_rng(seed)
        noise = rng.normal(0.0, sigma, size=frame.shape)
        return np.clip(frame.astype(np.float64) + noise, 0, 255).astype(np.uint8)
    if spec.name == "center_crop":
        fraction = float(parameters["fraction"])
        height, width = frame.shape[:2]
        crop_h = max(1, int(height * fraction))
        crop_w = max(1, int(width * fraction))
        top = (height - crop_h) // 2
        left = (width - crop_w) // 2
        cropped = frame[top : top + crop_h, left : left + crop_w]
        return cv2.resize(cropped, (width, height), interpolation=cv2.INTER_LINEAR)
    raise RobustnessError(f"no pixel implementation for {spec.name}")


def robustness_matrix() -> list[dict[str, Any]]:
    """Document every registered transformation and its semantics."""

    return [spec.to_dict() for spec in ROBUSTNESS_TRANSFORMS.values()]


MetricFunction = Callable[[Sequence[int], Sequence[float]], Optional[float]]


def _validate_bootstrap_inputs(
    labels: Sequence[int],
    scores: Sequence[float],
    groups: Sequence[str],
    *,
    n_resamples: int,
    confidence: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = np.asarray(list(labels), dtype=np.int64).reshape(-1)
    s = np.asarray(list(scores), dtype=np.float64).reshape(-1)
    g = np.asarray(list(groups), dtype=object).reshape(-1)
    if y.size == 0:
        raise ProtocolError("labels is empty")
    if not (y.shape == s.shape == g.shape):
        raise ProtocolError("labels, scores and groups must have equal length")
    if not np.isin(y, (0, 1)).all():
        raise ProtocolError("labels must be binary 0/1")
    if not np.isfinite(s).all():
        raise ProtocolError("scores must be finite")
    unique = sorted({str(value) for value in g})
    if len(unique) < 2:
        raise ProtocolError("at least two independent groups are required")
    if any(not str(value).strip() for value in g):
        raise ProtocolError("groups must be non-empty strings")
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int) or n_resamples < 10:
        raise ProtocolError("n_resamples must be an integer >= 10")
    if not 0.0 < float(confidence) < 1.0:
        raise ProtocolError("confidence must be in (0, 1)")
    if isinstance(seed, bool) or not isinstance(seed, int) or seed < 0:
        raise ProtocolError("seed must be a non-negative integer")
    return y, s, g


def _evaluate_metric(
    metric: MetricFunction, y: np.ndarray, s: np.ndarray
) -> Optional[float]:
    try:
        value = metric(list(y), list(s))
    except ValueError:
        return None
    if value is None:
        return None
    number = float(value)
    return number if math.isfinite(number) else None


def group_bootstrap_ci(
    labels: Sequence[int],
    scores: Sequence[float],
    groups: Sequence[str],
    *,
    metric: MetricFunction = roc_auc_score,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Percentile bootstrap that resamples independent groups, not frames."""

    y, s, g = _validate_bootstrap_inputs(
        labels, scores, groups, n_resamples=n_resamples, confidence=confidence, seed=seed
    )
    point = _evaluate_metric(metric, y, s)
    unique_groups = sorted({str(value) for value in g})
    members = {
        group: np.flatnonzero(
            np.asarray([str(value) == group for value in g], dtype=bool)
        )
        for group in unique_groups
    }
    rng = np.random.default_rng(seed)
    values: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.choice(len(unique_groups), size=len(unique_groups), replace=True)
        indices = np.concatenate([members[unique_groups[index]] for index in drawn])
        value = _evaluate_metric(metric, y[indices], s[indices])
        if value is not None:
            values.append(value)
    lower = upper = None
    if len(values) >= 2:
        alpha = (1.0 - confidence) / 2.0
        lower, upper = (
            round(float(value), 8)
            for value in np.percentile(np.asarray(values), [alpha * 100, (1 - alpha) * 100])
        )
    return {
        "schema": "indicdeepguard_group_bootstrap_v1",
        "point_estimate": None if point is None else round(point, 8),
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence": float(confidence),
        "n_resamples": n_resamples,
        "defined_resamples": len(values),
        "undefined_resamples": n_resamples - len(values),
        "group_count": len(unique_groups),
        "sample_count": int(y.size),
        "resampling_unit": "group",
        "seed": seed,
        "assumptions": [
            "Groups are the independent unit; frames inside one group are dependent.",
            "Groups are exchangeable for the bootstrap approximation.",
            "The metric is defined on most resamples (missing classes are skipped, not zeroed).",
        ],
        "claim_boundary": BOOTSTRAP_CLAIM_BOUNDARY,
    }


def paired_group_bootstrap_difference(
    labels: Sequence[int],
    scores_a: Sequence[float],
    scores_b: Sequence[float],
    groups: Sequence[str],
    *,
    metric: MetricFunction = roc_auc_score,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired group bootstrap of ``metric(A) - metric(B)`` on identical groups."""

    values_a = list(scores_a)
    values_b = list(scores_b)
    if len(values_a) != len(labels) or len(values_b) != len(labels):
        raise ProtocolError("scores_a, scores_b, labels and groups must align")
    y, s_a, g = _validate_bootstrap_inputs(
        labels,
        values_a,
        groups,
        n_resamples=n_resamples,
        confidence=confidence,
        seed=seed,
    )
    s_b = np.asarray(values_b, dtype=np.float64)
    if not np.isfinite(s_b).all():
        raise ProtocolError("scores_b must be finite")
    point_a = _evaluate_metric(metric, y, s_a)
    point_b = _evaluate_metric(metric, y, s_b)
    point = (
        point_a - point_b
        if point_a is not None and point_b is not None
        else None
    )
    unique_groups = sorted({str(value) for value in g})
    members = {
        group: np.flatnonzero(
            np.asarray([str(value) == group for value in g], dtype=bool)
        )
        for group in unique_groups
    }
    rng = np.random.default_rng(seed)
    differences: list[float] = []
    for _ in range(n_resamples):
        drawn = rng.choice(len(unique_groups), size=len(unique_groups), replace=True)
        indices = np.concatenate([members[unique_groups[index]] for index in drawn])
        value_a = _evaluate_metric(metric, y[indices], s_a[indices])
        value_b = _evaluate_metric(metric, y[indices], s_b[indices])
        if value_a is not None and value_b is not None:
            differences.append(value_a - value_b)
    lower = upper = None
    if len(differences) >= 2:
        alpha = (1.0 - confidence) / 2.0
        lower, upper = (
            round(float(value), 8)
            for value in np.percentile(
                np.asarray(differences), [alpha * 100, (1 - alpha) * 100]
            )
        )
    return {
        "schema": "indicdeepguard_paired_group_bootstrap_v1",
        "point_difference": None if point is None else round(point, 8),
        "ci_lower": lower,
        "ci_upper": upper,
        "confidence": float(confidence),
        "n_resamples": n_resamples,
        "defined_resamples": len(differences),
        "undefined_resamples": n_resamples - len(differences),
        "group_count": len(unique_groups),
        "sample_count": int(y.size),
        "resampling_unit": "group",
        "seed": seed,
        "significance_claim": False,
        "assumptions": [
            "Paired predictions exist for the same samples.",
            "Groups are the independent unit.",
            "A percentile interval is not a significance test.",
        ],
        "claim_boundary": BOOTSTRAP_CLAIM_BOUNDARY,
    }


__all__ = [
    "BOOTSTRAP_CLAIM_BOUNDARY",
    "CALIBRATION_METHODS",
    "CROSS_DATASET_REQUIRED_LEAKAGE_KINDS",
    "EVALUATION_SPLITS",
    "FINAL_EVALUATION_SPLIT",
    "PROTOCOL_CLAIM_BOUNDARY",
    "PROTOCOL_SCHEMA",
    "PROTOCOL_VERSION",
    "ROBUSTNESS_TRANSFORMS",
    "SPLIT_ISOLATION_CLAIM_BOUNDARY",
    "THRESHOLD_POLICIES",
    "UNCERTAINTY_METHODS",
    "CrossDatasetPlan",
    "EvaluationProtocol",
    "ProtocolError",
    "RobustnessError",
    "RobustnessTransformSpec",
    "apply_robustness_transform",
    "assert_held_out_evaluation",
    "check_split_isolation",
    "get_robustness_transform",
    "group_bootstrap_ci",
    "paired_group_bootstrap_difference",
    "robustness_matrix",
    "validate_cross_dataset_plan",
]
