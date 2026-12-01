"""Phase 3C software checks.

All tensors, manifests, governance summaries and registry entries created here
are in-memory or in pytest temporary directories and are explicitly marked as
software tests. No real dataset, licence acceptance, pretrained weight or
protected checkpoint is used. No research result is claimed.
"""

from __future__ import annotations

import hashlib
import importlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from core.checkpoint import load_safely
from core.evaluation import EvaluationSample, build_evaluation_report
from core.experiments import (
    EXPERIMENT_SCHEMA_VERSION,
    REQUIRED_INFORMATION,
    ExperimentDataError,
    ExperimentSplitSet,
    VisualExperimentConfig,
    VisualExperimentRunner,
    analyze_descriptor_features,
    build_experiment_model,
    check_experiment_gate,
    check_governance_eligibility,
    check_manifest_supports_splits,
    frequency_descriptor_report,
    load_manifest_records,
    load_split_set,
    score_delta_report,
    spatial_descriptor_report,
)
from core.interfaces import CAPABILITIES, capability_report
from core.models import (
    XceptionConfig,
    XceptionStyleDetector,
    build_image_model,
    build_visual_model,
)
from core.training import (
    PROTECTED_CHECKPOINTS,
    REQUIRED_DATASET_GATE_FIELDS,
    TrainingAuthorization,
    assert_writable_checkpoint_path,
)
from data_engineering.registry import load_registry


PHASE3C_MODULES = (
    "core.experiments.config",
    "core.experiments.splits",
    "core.experiments.data",
    "core.experiments.gate",
    "core.experiments.runner",
    "core.experiments.descriptors",
)

SAMPLE_IDS = (f"S{index:03d}" for index in range(1, 7))
ALL_IDS = tuple(SAMPLE_IDS)
TRAIN_IDS = ALL_IDS[:2]
VAL_IDS = ALL_IDS[2:4]
TEST_IDS = ALL_IDS[4:6]
GROUPS = {sample_id: f"G{index:03d}" for index, sample_id in enumerate(ALL_IDS, start=1)}


class TensorDatasetWithMeta(Dataset):
    """Deterministic in-memory tensor dataset; software tests only."""

    def __init__(self, images: torch.Tensor, labels: list[int], ids: list[str]) -> None:
        self.images = images
        self.labels = labels
        self.metadata = [
            {
                "sample_id": sample_id,
                "manipulation_type": "UNKNOWN" if label else "NOT_APPLICABLE",
                "dataset_source": "controlled_lab_fixture",
            }
            for sample_id, label in zip(ids, labels)
        ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index]

    def class_counts(self) -> dict[str, int]:
        return {
            "real": sum(label == 0 for label in self.labels),
            "fake": sum(label == 1 for label in self.labels),
        }


class CountingDataset:
    """Wraps a dataset to verify held-out access without changing behavior."""

    def __init__(self, dataset: Dataset) -> None:
        self.dataset = dataset
        self.access_count = 0
        self.metadata = getattr(dataset, "metadata", None)
        self.samples = getattr(dataset, "samples", None)

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int):
        self.access_count += 1
        return self.dataset[index]

    def class_counts(self) -> dict[str, int]:
        return self.dataset.class_counts()


def software_images(indices: tuple[str, ...], size: int = 32) -> torch.Tensor:
    torch.manual_seed(0)
    return torch.randn(len(indices), 3, size, size)


def experiment_config(tmp_path: Path, name: str = "exp_sw", **overrides) -> VisualExperimentConfig:
    values = {
        "experiment_id": name,
        "model_id": "xception_v1",
        "model_version": "1.0.0",
        "dataset_id": "controlled_lab_fixture",
        "dataset_version": "1.0",
        "manifest_path": str(tmp_path / "manifest.jsonl"),
        "split_manifest_path": str(tmp_path / "split.json"),
        "split_id": "split_001",
        "group_policy": "identity",
        "seed": 42,
        "output_dir": str(tmp_path / "experiments"),
        "software_test": True,
        "training": {
            "explicit_training_approval": True,
            "approval_id": "APR-001",
            "epochs": 1,
            "batch_size": 2,
            "learning_rate": 1e-4,
            "device": "cpu",
        },
    }
    values.update(overrides)
    return VisualExperimentConfig.from_mapping(values)


def software_records() -> list[dict]:
    labels = [0 if index % 2 == 0 else 1 for index in range(len(ALL_IDS))]
    records: list[dict] = []
    for index, (sample_id, label) in enumerate(zip(ALL_IDS, labels)):
        group = GROUPS[sample_id]
        records.append(
            {
                "schema_version": "1.0",
                "sample_id": sample_id,
                "file_path": f"images/{sample_id}.png",
                "modality": "image",
                "label": "real" if label == 0 else "fake",
                "manipulation_type": "NOT_APPLICABLE" if label == 0 else "UNKNOWN",
                "dataset_source": "controlled_lab_fixture",
                "original_source_id": f"SRC{index:03d}",
                "identity_id": group,
                "speaker_id": "NOT_APPLICABLE",
                "language": "UNKNOWN",
                "dialect": "UNKNOWN",
                "license": "SOFTWARE_TEST_LAB",
                "consent_status": "NOT_APPLICABLE",
                "collection_source": "software_test",
                "split_group": group,
                "file_hash": hashlib.sha256(sample_id.encode("utf-8")).hexdigest(),
                "metadata": {},
            }
        )
    return records


def software_split() -> ExperimentSplitSet:
    return ExperimentSplitSet(
        split_id="split_001",
        seed=42,
        group_policy="identity",
        train_ids=TRAIN_IDS,
        val_ids=VAL_IDS,
        test_ids=TEST_IDS,
        sample_groups=GROUPS,
    )


def software_registry() -> dict:
    return {
        "registry_version": "SOFTWARE_TEST",
        "datasets": [
            {
                "id": "controlled_lab_fixture",
                "status": "IMPLEMENTED AND TESTED",
                "research_use": {"allowed": True},
                "local_availability": {"status": "PRESENT"},
                "licence": {"status": "VERIFIED_SOURCE_LINK", "accepted": True},
            }
        ],
    }


def software_governance() -> dict:
    return {
        "research_readiness_status": "PENDING_HOLDOUT",
        "research_eligible_ids": list(ALL_IDS),
        "counts": {"research_eligible": len(ALL_IDS)},
    }


def software_gate_evidence() -> dict:
    values = {name: True for name in REQUIRED_DATASET_GATE_FIELDS}
    values["dataset_identity"] = "controlled_lab_fixture"
    values["dataset_version"] = "1.0"
    values["research_eligible_samples"] = len(ALL_IDS)
    return values


def software_authorization(config: VisualExperimentConfig) -> TrainingAuthorization:
    return TrainingAuthorization(
        approved=True,
        approval_id=config.training["approval_id"],
        approved_by="software_test",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope=config.experiment_id,
    )


def ready_gate(config: VisualExperimentConfig) -> tuple:
    report = check_experiment_gate(
        config,
        split_set=software_split(),
        governance_report=software_governance(),
        dataset_gate_evidence=software_gate_evidence(),
        authorization=software_authorization(config),
        registry=software_registry(),
        manifest_records=software_records(),
    )
    assert report.status == "READY_SOFTWARE_TEST"
    assert report.blockers == ()
    return report, software_split(), software_authorization(config)


# ---------------------------------------------------------------------------
# Module availability and capability boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_name", PHASE3C_MODULES)
def test_phase3c_modules_import(module_name):
    assert importlib.import_module(module_name) is not None


def test_phase3c_capabilities_do_not_claim_a_benchmark():
    assert CAPABILITIES["visual_experiment_runner"].implementation_status == (
        "IMPLEMENTED AND TESTED"
    )
    assert CAPABILITIES["visual_experiment_runner"].runtime_status == "BLOCKED"
    assert CAPABILITIES["descriptor_distribution_analysis"].runtime_status == "SUCCESS"
    assert CAPABILITIES["validated_visual_benchmark"].implementation_status == (
        "NOT IMPLEMENTED"
    )
    assert CAPABILITIES["descriptor_based_classifier"].implementation_status == (
        "NOT IMPLEMENTED"
    )
    assert "No detection accuracy" in capability_report()["claim_boundary"]


# ---------------------------------------------------------------------------
# Versioned experiment configuration
# ---------------------------------------------------------------------------


def test_experiment_config_is_versioned_and_serializable(tmp_path):
    config = experiment_config(tmp_path)
    payload = config.to_dict()
    assert payload["schema_version"] == EXPERIMENT_SCHEMA_VERSION
    assert payload["software_test"] is True
    assert payload["model_id"] == "xception_v1"
    assert json.loads(json.dumps(payload))["seed"] == 42
    assert VisualExperimentConfig.from_mapping(payload).to_dict() == payload


@pytest.mark.parametrize(
    "overrides, message",
    [
        ({"schema_version": "9.9"}, "schema_version"),
        ({"seed": -1}, "seed"),
        ({"group_policy": "none"}, "group_policy"),
        ({"model_id": "efficientnet_b0_v2", "model_version": "1.0.0"}, "Unknown model id"),
        ({"model_id": "frequency_features_v1"}, "not a classifier"),
        ({"evaluation_threshold": 1.2}, "evaluation_threshold"),
        ({"experiment_id": "../escape"}, "opaque identifier"),
        ({"preprocessing_profile": "other"}, "preprocessing_profile"),
    ],
)
def test_experiment_config_rejects_invalid_values(tmp_path, overrides, message):
    with pytest.raises(ValueError, match=message):
        experiment_config(tmp_path, **overrides)


def test_experiment_config_rejects_unknown_keys(tmp_path):
    with pytest.raises(ValueError, match="unknown experiment config keys"):
        VisualExperimentConfig.from_mapping(
            {**experiment_config(tmp_path).to_dict(), "surprise": 1}
        )


def test_training_config_is_resolved_into_experiment_directory(tmp_path):
    config = experiment_config(tmp_path)
    resolved = config.training_config()
    assert Path(resolved.checkpoint_path).parent == config.run_dir
    assert Path(resolved.history_path).parent == config.run_dir
    assert Path(resolved.summary_path).parent == config.run_dir
    assert resolved.explicit_training_approval is True
    assert resolved.approval_id == "APR-001"
    assert resolved.seed == config.seed


def test_model_selection_uses_existing_catalog_for_both_classifiers(tmp_path):
    efficientnet = experiment_config(
        tmp_path,
        name="exp_eff",
        model_id="efficientnet_b0_v1",
        model_version="1.0.0",
    )
    xception = experiment_config(tmp_path)
    assert build_experiment_model(efficientnet).architecture == "EfficientNet-B0"
    assert isinstance(build_experiment_model(xception), XceptionStyleDetector)
    assert build_experiment_model(
        xception, model_config=XceptionConfig(width_multiplier=0.25)
    )(torch.randn(2, 3, 32, 32)).shape == (2, 1)


def test_legacy_catalog_contract_is_still_enforced():
    with pytest.raises(ValueError, match="NOT IMPLEMENTED"):
        build_image_model("xception_style")
    with pytest.raises(ValueError, match="forbidden"):
        build_image_model("efficientnet_b0", pretrained=True)
    with pytest.raises(ValueError, match="Unknown model id"):
        build_visual_model("xception_style")


# ---------------------------------------------------------------------------
# Split references, manifest and governance validation
# ---------------------------------------------------------------------------


def test_split_reference_is_group_disjoint_and_serializable():
    split = software_split()
    payload = split.to_dict()
    assert set(split.all_ids) == set(ALL_IDS)
    assert not set(split.train_ids) & set(split.test_ids)
    assert json.loads(json.dumps(payload))["split_id"] == "split_001"
    assert ExperimentSplitSet.from_mapping(payload).to_dict() == payload


def test_split_reference_rejects_id_overlap_and_group_leakage():
    base = software_split().to_dict()
    overlapping = dict(base, test_ids=[base["train_ids"][0], base["test_ids"][1]])
    with pytest.raises(ValueError, match="overlap"):
        ExperimentSplitSet.from_mapping(overlapping)

    leaked_groups = dict(base, sample_groups=dict(base["sample_groups"], S001="G003"))
    with pytest.raises(ValueError, match="group leakage"):
        ExperimentSplitSet.from_mapping(leaked_groups)

    with pytest.raises(ValueError, match="sentinel"):
        ExperimentSplitSet.from_mapping(
            dict(base, sample_groups=dict(base["sample_groups"], S001="UNKNOWN"))
        )


def test_split_reference_rejects_none_policy_and_missing_groups():
    base = software_split().to_dict()
    with pytest.raises(ValueError, match="non-none"):
        ExperimentSplitSet.from_mapping(dict(base, group_policy="none"))
    incomplete = dict(base, sample_groups={key: value for key, value in base["sample_groups"].items() if key != "S006"})
    with pytest.raises(ValueError, match="missing"):
        ExperimentSplitSet.from_mapping(incomplete)


def test_split_reference_json_loader_validates_external_file(tmp_path):
    path = tmp_path / "split.json"
    path.write_text(json.dumps(software_split().to_dict()), encoding="utf-8")
    assert load_split_set(path).split_id == "split_001"

    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValueError, match="Invalid split reference JSON"):
        load_split_set(path)

    with pytest.raises(FileNotFoundError):
        load_split_set(tmp_path / "missing.json")


def test_manifest_loader_accepts_valid_records_and_rejects_invalid_jsonl(tmp_path):
    path = tmp_path / "manifest.jsonl"
    path.write_text(
        "\n".join(json.dumps(record) for record in software_records()), encoding="utf-8"
    )
    assert len(load_manifest_records(path)) == len(ALL_IDS)

    path.write_text("{bad json}\n", encoding="utf-8")
    with pytest.raises(ExperimentDataError, match="validation failed"):
        load_manifest_records(path)

    path.write_text(
        json.dumps(dict(software_records()[0], label="maybe")) + "\n", encoding="utf-8"
    )
    with pytest.raises(ExperimentDataError, match="validation failed"):
        load_manifest_records(path)


def test_manifest_split_checks_labels_hashes_and_duplicate_leakage():
    split = software_split()
    records = software_records()
    summary = check_manifest_supports_splits(records, split)
    assert summary["split_sample_count"] == len(ALL_IDS)
    assert summary["hash_cross_split_leakage"] == 0

    bad_labels = [dict(record) for record in records]
    bad_labels[0]["label"] = "UNKNOWN"
    with pytest.raises(ExperimentDataError, match="real/fake labels"):
        check_manifest_supports_splits(bad_labels, split)

    bad_hashes = [dict(record) for record in records]
    bad_hashes[0]["file_hash"] = "UNKNOWN"
    with pytest.raises(ExperimentDataError, match="SHA-256"):
        check_manifest_supports_splits(bad_hashes, split)

    duplicated = [dict(record) for record in records]
    duplicated[4]["file_hash"] = duplicated[0]["file_hash"]
    with pytest.raises(ExperimentDataError, match="cross split"):
        check_manifest_supports_splits(duplicated, split)


def test_governance_eligibility_requires_every_split_sample():
    partial = dict(software_governance(), research_eligible_ids=list(ALL_IDS[:-1]))
    with pytest.raises(ExperimentDataError, match="not research-eligible"):
        check_governance_eligibility(partial, software_split())
    with pytest.raises(ExperimentDataError, match="no governance report"):
        check_governance_eligibility(None, software_split())


# ---------------------------------------------------------------------------
# Gate behavior and blocker reporting
# ---------------------------------------------------------------------------


def test_real_dataset_gate_is_blocked_in_this_checkout(tmp_path):
    config = experiment_config(
        tmp_path,
        name="exp_real",
        dataset_id="faceforensics-pp",
        software_test=False,
    )
    report = check_experiment_gate(
        config,
        split_set=None,
        governance_report=None,
        dataset_gate_evidence=None,
        authorization=None,
    )
    assert report.status == "BLOCKED"
    joined = " ".join(report.blockers)
    assert "manifest file not found" in joined
    assert "registry status is BLOCKED" in joined
    assert "no signed" not in joined
    assert all(item in report.required_information for item in REQUIRED_INFORMATION)


def test_synthetic_fixture_cannot_satisfy_gate(tmp_path):
    config = experiment_config(
        tmp_path,
        name="exp_synthetic",
        dataset_id="synthetic_test_fixture",
        software_test=False,
    )
    records = [dict(record, dataset_source="synthetic_test_fixture") for record in software_records()]
    report = check_experiment_gate(
        config,
        split_set=software_split(),
        governance_report=software_governance(),
        dataset_gate_evidence=software_gate_evidence(),
        authorization=software_authorization(config),
        manifest_records=records,
    )
    assert report.status == "BLOCKED"
    assert any("synthetic fixtures" in blocker for blocker in report.blockers)


def test_gate_blocks_missing_approval_and_missing_governance(tmp_path):
    config = experiment_config(tmp_path)
    report = check_experiment_gate(
        config,
        split_set=software_split(),
        governance_report=None,
        dataset_gate_evidence=software_gate_evidence(),
        authorization=None,
        registry=software_registry(),
        manifest_records=software_records(),
    )
    assert report.status == "BLOCKED"
    joined = " ".join(report.blockers)
    assert "governance" in joined
    assert "Authorization" in joined


def test_gate_blocks_mismatched_authorization_scope(tmp_path):
    config = experiment_config(tmp_path)
    wrong = TrainingAuthorization(
        approved=True,
        approval_id="APR-001",
        approved_by="software_test",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope="different_experiment",
    )
    report = check_experiment_gate(
        config,
        split_set=software_split(),
        governance_report=software_governance(),
        dataset_gate_evidence=software_gate_evidence(),
        authorization=wrong,
        registry=software_registry(),
        manifest_records=software_records(),
    )
    assert report.status == "BLOCKED"
    assert any("scope" in blocker for blocker in report.blockers)


def test_software_gate_report_is_serializable_and_explicit(tmp_path):
    report, _, _ = ready_gate(experiment_config(tmp_path))
    payload = json.loads(json.dumps(report.to_dict()))
    assert payload["status"] == "READY_SOFTWARE_TEST"
    assert payload["blockers"] == []
    assert "documentation checks only" in payload["claim_boundary"]


# ---------------------------------------------------------------------------
# Runner, checkpoint isolation and held-out test discipline
# ---------------------------------------------------------------------------


def make_datasets(indices: tuple[str, ...], labels: list[int]) -> TensorDatasetWithMeta:
    return TensorDatasetWithMeta(software_images(indices), labels, list(indices))


def test_blocked_runner_writes_no_artifacts_and_never_touches_test(tmp_path):
    config = experiment_config(tmp_path)
    blocked = check_experiment_gate(
        config,
        split_set=software_split(),
        governance_report=software_governance(),
        dataset_gate_evidence=software_gate_evidence(),
        authorization=software_authorization(config),
        registry=software_registry(),
        manifest_records=software_records(),
    )
    # Deliberately use a gate with one blocker while keeping authorization present.
    blocked_report = type(blocked)(
        "BLOCKED", ("governance evidence incomplete",), dict(blocked.checks)
    )
    test_dataset = CountingDataset(make_datasets(TEST_IDS, [0, 1]))
    model = build_experiment_model(
        config, model_config=XceptionConfig(width_multiplier=0.25)
    )
    runner = VisualExperimentRunner(
        config,
        gate_report=blocked_report,
        split_set=software_split(),
        authorization=software_authorization(config),
        dataset_gate_evidence=software_gate_evidence(),
        model=model,
        train_dataset=make_datasets(TRAIN_IDS, [0, 1]),
        val_dataset=make_datasets(VAL_IDS, [0, 1]),
        test_dataset=test_dataset,
        manifest_records=software_records(),
    )
    result = runner.run()
    assert result.status == "BLOCKED"
    assert result.run_dir is None
    assert not config.run_dir.exists()
    assert test_dataset.access_count == 0


def test_completed_software_experiment_produces_isolated_metadata(tmp_path):
    config = experiment_config(tmp_path)
    gate_report, split_set, authorization = ready_gate(config)
    test_dataset = CountingDataset(make_datasets(TEST_IDS, [0, 1]))
    model = build_experiment_model(
        config, model_config=XceptionConfig(width_multiplier=0.25)
    )
    runner = VisualExperimentRunner(
        config,
        gate_report=gate_report,
        split_set=split_set,
        authorization=authorization,
        dataset_gate_evidence=software_gate_evidence(),
        model=model,
        train_dataset=make_datasets(TRAIN_IDS, [0, 1]),
        val_dataset=make_datasets(VAL_IDS, [0, 1]),
        test_dataset=test_dataset,
        manifest_records=software_records(),
    )
    result = runner.run()
    assert result.status == "COMPLETED_SOFTWARE_TEST"
    assert Path(result.run_dir).is_dir()
    assert result.test_access_count == 1
    assert test_dataset.access_count == len(TEST_IDS)

    artifact_names = set(result.artifacts)
    assert {
        "config.json",
        "gate_report.json",
        "split_reference.json",
        "dataset_reference.json",
        "training_config.json",
        "training_outcome.json",
        "checkpoint_metadata.json",
        "evaluation_val.json",
        "evaluation_test.json",
        "error_analysis.json",
        "result.json",
    }.issubset(artifact_names)

    result_payload = json.loads((Path(result.run_dir) / "result.json").read_text())
    assert result_payload["status"] == "COMPLETED_SOFTWARE_TEST"
    assert result_payload["test_access_count"] == 1
    val_report = json.loads((Path(result.run_dir) / "evaluation_val.json").read_text())
    test_report = json.loads((Path(result.run_dir) / "evaluation_test.json").read_text())
    assert val_report["split_name"] == "val"
    assert test_report["split_name"] == "test"
    assert test_report["software_test"] is True
    assert "accuracy" in test_report["claim_boundary"]

    metadata = json.loads(
        (Path(result.run_dir) / "checkpoint_metadata.json").read_text()
    )
    assert metadata["checkpoint_sha256"] == result.checkpoint_sha256
    assert metadata["split_id"] == config.split_id

    checkpoint = Path(str(result.artifacts["checkpoint_best.pth"]))
    assert checkpoint.resolve() not in PROTECTED_CHECKPOINTS
    assert load_safely(checkpoint)["model_state_dict"]


def test_existing_experiment_directory_is_not_overwritten(tmp_path):
    config = experiment_config(tmp_path)
    config.run_dir.mkdir(parents=True)
    sentinel = config.run_dir / "keep.txt"
    sentinel.write_text("preserved", encoding="utf-8")
    gate_report, split_set, authorization = ready_gate(config)
    runner = VisualExperimentRunner(
        config,
        gate_report=gate_report,
        split_set=split_set,
        authorization=authorization,
        dataset_gate_evidence=software_gate_evidence(),
        model=build_experiment_model(
            config, model_config=XceptionConfig(width_multiplier=0.25)
        ),
        train_dataset=make_datasets(TRAIN_IDS, [0, 1]),
        val_dataset=make_datasets(VAL_IDS, [0, 1]),
        test_dataset=make_datasets(TEST_IDS, [0, 1]),
        manifest_records=software_records(),
    )
    result = runner.run()
    assert result.status == "BLOCKED"
    assert any("already exists" in reason for reason in result.reasons)
    assert sentinel.read_text() == "preserved"


def test_protected_checkpoints_are_refused_as_destinations():
    for path in PROTECTED_CHECKPOINTS:
        with pytest.raises(PermissionError, match="protected"):
            assert_writable_checkpoint_path(path)


def test_repeated_software_runs_are_weight_reproducible(tmp_path):
    hashes = []
    state_dicts = []
    for name in ("exp_run_1", "exp_run_2"):
        config = experiment_config(tmp_path, name=name)
        gate_report, split_set, authorization = ready_gate(config)
        runner = VisualExperimentRunner(
            config,
            gate_report=gate_report,
            split_set=split_set,
            authorization=authorization,
            dataset_gate_evidence=software_gate_evidence(),
            model=build_experiment_model(
                config, model_config=XceptionConfig(width_multiplier=0.25)
            ),
            train_dataset=make_datasets(TRAIN_IDS, [0, 1]),
            val_dataset=make_datasets(VAL_IDS, [0, 1]),
            test_dataset=make_datasets(TEST_IDS, [0, 1]),
            manifest_records=software_records(),
        )
        result = runner.run()
        assert result.status == "COMPLETED_SOFTWARE_TEST"
        payload = load_safely(result.artifacts["checkpoint_best.pth"])
        state_dicts.append(
            {key: value.clone() for key, value in payload["model_state_dict"].items()}
        )
        hashes.append(result.checkpoint_sha256)
    assert state_dicts[0].keys() == state_dicts[1].keys()
    for key in state_dicts[0]:
        assert torch.equal(state_dicts[0][key], state_dicts[1][key]), key
    # File hashes include different output paths in metadata; weights must match.
    assert isinstance(hashes[0], str) and isinstance(hashes[1], str)


# ---------------------------------------------------------------------------
# Evaluation generation and descriptor analysis
# ---------------------------------------------------------------------------


def test_experiment_evaluation_report_is_generated_from_supplied_scores():
    samples = [
        EvaluationSample(
            sample_id=sample_id,
            label=label,
            fake_probability=probability,
            manipulation_type="UNKNOWN" if label else "NOT_APPLICABLE",
            dataset_source="software_test",
        )
        for sample_id, label, probability in (
            ("S001", 0, 0.1),
            ("S002", 1, 0.9),
            ("S003", 0, 0.4),
            ("S004", 1, 0.6),
        )
    ]
    report = build_evaluation_report(
        samples,
        experiment_id="exp_eval",
        model_id="xception_v1",
        checkpoint_path=None,
        split_name="test",
        software_test=True,
    )
    assert report["status"] == "COMPLETED"
    assert report["software_test"] is True
    assert report["metrics"]["accuracy"] == 1.0
    assert report["metrics"]["roc_auc"] == 1.0
    assert report["per_manipulation"]
    assert report["error_analysis"]["false_positive_count"] == 0


def test_descriptor_reports_are_distributions_not_predictions():
    images = torch.randn(6, 3, 32, 32)
    labels = [0, 1, 0, 1, 0, 1]
    frequency = frequency_descriptor_report(images, labels)
    spatial = spatial_descriptor_report(images, labels)
    assert frequency["analysis_kind"] == "frequency_descriptor_distribution"
    assert spatial["analysis_kind"] == "spatial_descriptor_distribution"
    assert frequency["sample_count"] == 6
    assert spatial["feature_count"] == 8
    assert all("single_feature_roc_auc" in item for item in frequency["features"])
    assert "not trained classifiers" in frequency["claim_boundary"]


def test_descriptor_analysis_rejects_invalid_inputs():
    with pytest.raises(ValueError, match="shape"):
        analyze_descriptor_features(torch.randn(4), [0, 1])
    with pytest.raises(ValueError, match="binary"):
        analyze_descriptor_features(torch.randn(2, 3), [0, 2])
    with pytest.raises(ValueError, match="finite"):
        analyze_descriptor_features(torch.tensor([[float("nan")]]), [0])


def test_score_delta_report_is_descriptive_only():
    labels = [0, 1, 0, 1]
    reference = [0.1, 0.9, 0.2, 0.8]
    perturbed = [0.5, 0.9, 0.5, 0.8]
    report = score_delta_report(reference, perturbed, labels, perturbation="resize_64")
    assert report["perturbation"] == "resize_64"
    assert report["accuracy_delta"] == -0.5
    assert "Robustness" in report["claim_boundary"]
    with pytest.raises(ValueError, match="score counts"):
        score_delta_report(reference, perturbed[:3], labels, perturbation="bad")


def test_no_real_dataset_was_used_or_inferred():
    registry = load_registry()
    synthetic = [
        entry for entry in registry["datasets"] if entry["id"] == "synthetic_test_fixture"
    ]
    assert len(synthetic) == 1
    assert synthetic[0]["research_use"]["allowed"] is False
    assert all(entry["licence"]["accepted"] is False for entry in registry["datasets"])
