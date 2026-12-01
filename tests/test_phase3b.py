"""Phase 3B software checks.

All tensors are deterministic synthetic values created in memory. No dataset is
downloaded, no pretrained weights are fetched, and no accuracy or research
result is claimed. No protected Phase 0 checkpoint is written.
"""

from __future__ import annotations

import importlib
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import Dataset

from core.checkpoint import CheckpointError, load_safely
from core.interfaces import CAPABILITIES, capability_report
from core.model import DeepfakeModel
from core.models import (
    PRETRAINED_PATH_REQUIRED,
    VISUAL_MODEL_SPECS,
    DepthwiseSeparableConv,
    EfficientNetConfig,
    UnsupportedArchitectureError,
    XceptionConfig,
    XceptionStyleDetector,
    build_image_model,
    build_visual_model,
    load_pretrained_weights_safely,
    visual_architecture_report,
    visual_model_catalog_report,
)
from core.training import (
    PROTECTED_CHECKPOINTS,
    TrainingAuthorization,
    TrainingConfig,
    VisualTrainer,
    assert_writable_checkpoint_path,
    check_dataset_gate,
    load_visual_checkpoint,
    save_experiment_checkpoint,
    set_seed,
)
from core.evaluation import (
    EvaluationSample,
    build_evaluation_report,
    calibration_analysis,
    collect_dataset_scores,
    compute_visual_metrics,
    pr_auc_score,
    threshold_analysis,
    write_evaluation_report,
)
from core.visual import (
    FrequencyFeatureConfig,
    SpatialArtifactConfig,
    extract_frequency_features,
    extract_spatial_artifact_features,
    frequency_feature_names,
    spatial_feature_names,
)


PHASE3B_MODULES = (
    "core.models.configs",
    "core.models.xception",
    "core.models.catalog",
    "core.visual.frequency",
    "core.visual.spatial",
    "core.training.config",
    "core.training.gate",
    "core.training.checkpointing",
    "core.training.trainer",
    "core.evaluation.metrics",
)


def synthetic_images(batch: int = 2, height: int = 64, width: int = 64) -> torch.Tensor:
    """Deterministic synthetic float batch; never a dataset fixture."""

    torch.manual_seed(0)
    return torch.randn(batch, 3, height, width)


# ---------------------------------------------------------------------------
# Module availability and capability boundaries
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("module_name", PHASE3B_MODULES)
def test_phase3b_modules_import(module_name):
    assert importlib.import_module(module_name) is not None


def test_phase3b_capabilities_are_declared_without_overclaiming():
    report = capability_report()

    assert CAPABILITIES["visual_xception_forward"].implementation_status == (
        "IMPLEMENTED AND TESTED"
    )
    assert CAPABILITIES["visual_frequency_features"].runtime_status == "SUCCESS"
    assert CAPABILITIES["visual_spatial_artifact_features"].runtime_status == "SUCCESS"
    assert CAPABILITIES["visual_training_infrastructure"].runtime_status == "BLOCKED"
    assert CAPABILITIES["validated_visual_research_model"].runtime_status == (
        "NOT_SUPPORTED"
    )
    assert CAPABILITIES["validated_visual_research_model"].implementation_status == (
        "NOT IMPLEMENTED"
    )
    assert "No detection accuracy" in report["claim_boundary"]
    assert all(capability.claim_boundary for capability in CAPABILITIES.values())


# ---------------------------------------------------------------------------
# Visual model catalog, configs and factory
# ---------------------------------------------------------------------------


def test_visual_configs_validate_explicit_identity_and_no_download():
    config = XceptionConfig(width_multiplier=0.5, dropout=0.1)
    assert config.model_id == "xception_v1"
    assert config.version == "1.0.0"
    assert config.pretrained is False

    with pytest.raises(ValueError, match="one-logit"):
        XceptionConfig(num_classes=2)
    with pytest.raises(ValueError, match="width_multiplier"):
        XceptionConfig(width_multiplier=3.0)
    with pytest.raises(ValueError, match="dropout"):
        XceptionConfig(dropout=1.0)
    with pytest.raises(ValueError, match="pretrained_weights_path"):
        XceptionConfig(pretrained=True)
    with pytest.raises(ValueError, match="one-logit"):
        EfficientNetConfig(num_classes=2)
    with pytest.raises(ValueError, match="128x128"):
        EfficientNetConfig(input_size=(64, 64))
    with pytest.raises(ValueError, match=PRETRAINED_PATH_REQUIRED):
        EfficientNetConfig(pretrained=True)


def test_xception_forward_preserves_one_logit_fake_contract():
    model = build_visual_model("xception_v1")
    assert isinstance(model, XceptionStyleDetector)
    assert model.num_classes == 1

    output = model(synthetic_images())
    assert output.shape == (2, 1)
    assert torch.isfinite(output).all()
    assert model.gradcam_target_layer() is model.features[-2]

    with pytest.raises(ValueError, match=r"\(B, 3, H, W\)"):
        model(torch.randn(2, 1, 64, 64))
    with pytest.raises(ValueError, match="at least 32x32"):
        model(torch.randn(2, 3, 16, 16))


def test_depthwise_separable_block_is_reusable_and_validated():
    block = DepthwiseSeparableConv(8, 8, stride=1)
    output = block(torch.randn(2, 8, 16, 16))
    assert output.shape == (2, 8, 16, 16)
    assert block.use_residual is True

    downsample = DepthwiseSeparableConv(8, 16, stride=2)
    assert downsample.use_residual is False
    assert downsample(torch.randn(2, 8, 16, 16)).shape == (2, 16, 8, 8)
    with pytest.raises(ValueError, match="stride"):
        DepthwiseSeparableConv(8, 8, stride=3)
    with pytest.raises(ValueError, match="channels"):
        DepthwiseSeparableConv(0, 8)


def test_explicit_catalog_is_versioned_and_claim_free():
    report = visual_model_catalog_report()

    assert report["entries"]["xception_v1"]["version"] == "1.0.0"
    assert report["entries"]["xception_v1"]["implementation_status"] == (
        "IMPLEMENTED AND TESTED"
    )
    assert report["entries"]["vision_transformer_v1"]["implementation_status"] == (
        "NOT IMPLEMENTED"
    )
    assert "not a benchmark" in report["catalog_scope"]
    assert "No entry is research-validated" in report["claim_boundary"]
    assert VISUAL_MODEL_SPECS["frequency_features_v1"].kind == "feature_extractor"

    with pytest.raises(UnsupportedArchitectureError, match="Unknown model id"):
        build_visual_model("not_a_registered_model")
    with pytest.raises(UnsupportedArchitectureError, match="NOT IMPLEMENTED"):
        build_visual_model("vision_transformer_v1")
    with pytest.raises(UnsupportedArchitectureError, match="not a classifier"):
        build_visual_model("frequency_features_v1")
    with pytest.raises(UnsupportedArchitectureError, match="version"):
        build_visual_model("xception_v1", config=XceptionConfig(version="2.0.0"))


def test_legacy_phase3a_factory_contract_is_unchanged():
    model = build_image_model("efficientnet_b0")
    assert isinstance(model, DeepfakeModel)
    assert model.architecture == "EfficientNet-B0"
    assert "IMPLEMENTED AND TESTED" in str(
        visual_architecture_report()["entries"]["efficientnet_b0"]
    )
    with pytest.raises(UnsupportedArchitectureError, match="NOT IMPLEMENTED"):
        build_image_model("xception_style")
    with pytest.raises(UnsupportedArchitectureError, match="forbidden"):
        build_image_model("efficientnet_b0", pretrained=True)


def test_pretrained_weights_require_explicit_verified_local_path(tmp_path):
    with pytest.raises(ValueError, match=PRETRAINED_PATH_REQUIRED):
        build_visual_model("xception_v1", pretrained=True)

    missing = tmp_path / "missing.pth"
    with pytest.raises(FileNotFoundError):
        XceptionConfig(pretrained=True, pretrained_weights_path=str(missing))

    incompatible = tmp_path / "incompatible.pth"
    torch.save({"model_state_dict": {"unexpected": torch.ones(1)}}, incompatible)
    model = build_visual_model("xception_v1")
    with pytest.raises(CheckpointError, match="Incompatible pretrained weights"):
        load_pretrained_weights_safely(
            model, str(incompatible), expected_architecture="Xception-style-v1"
        )


def test_callers_supplied_local_weights_load_strictly(tmp_path):
    model = build_visual_model(
        "xception_v1", config=XceptionConfig(width_multiplier=0.25)
    )
    path = tmp_path / "local_weights.pth"
    torch.save({"model_state_dict": model.state_dict()}, path)

    reloaded = build_visual_model(
        "xception_v1",
        config=XceptionConfig(width_multiplier=0.25),
        pretrained=True,
        pretrained_weights_path=str(path),
    )
    assert isinstance(reloaded, XceptionStyleDetector)
    assert all(
        torch.equal(reloaded.state_dict()[key], value)
        for key, value in model.state_dict().items()
    )


# ---------------------------------------------------------------------------
# Frequency and spatial feature extractors
# ---------------------------------------------------------------------------


def test_frequency_features_are_deterministic_and_normalized():
    config = FrequencyFeatureConfig()
    images = synthetic_images()
    first = extract_frequency_features(images, config=config)
    second = extract_frequency_features(images, config=config)

    assert first.feature_vector.shape == (2, 7)
    assert frequency_feature_names(config) == (
        "fft_mean",
        "fft_std",
        "dct_mean",
        "dct_std",
        "high_freq_map_mean",
        "high_freq_map_max",
        "high_freq_energy",
    )
    assert torch.isfinite(first.feature_vector).all()
    assert torch.allclose(first.feature_vector, second.feature_vector)
    payload = first.to_dict()
    assert payload["status"] == "COMPLETED"
    assert "not predictions" in payload["claim_boundary"]

    subset = extract_frequency_features(
        images,
        config=FrequencyFeatureConfig(
            methods=("dct",), normalization="minmax"
        ),
    )
    assert subset.feature_vector.shape == (2, 2)
    assert subset.fft_magnitude is None
    assert subset.dct_magnitude is not None


def test_frequency_config_validation_is_explicit():
    with pytest.raises(ValueError, match="unknown frequency method"):
        FrequencyFeatureConfig(methods=("wavelet",))
    with pytest.raises(ValueError, match="unique"):
        FrequencyFeatureConfig(methods=("dct", "dct"))
    with pytest.raises(ValueError, match="normalization"):
        FrequencyFeatureConfig(normalization="invalid")
    with pytest.raises(ValueError, match="cutoff_ratio"):
        FrequencyFeatureConfig(high_frequency_cutoff_ratio=1.0)
    with pytest.raises(ValueError, match=r"H,W >= 16"):
        extract_frequency_features(torch.randn(2, 3, 8, 8))


def test_spatial_artifact_features_are_descriptors_not_detections():
    config = SpatialArtifactConfig()
    images = synthetic_images()
    first = extract_spatial_artifact_features(images, config=config)
    second = extract_spatial_artifact_features(images, config=config)

    assert first.feature_vector.shape == (2, 8)
    assert len(spatial_feature_names(config)) == 8
    assert torch.isfinite(first.feature_vector).all()
    assert torch.allclose(first.feature_vector, second.feature_vector)
    assert first.maps == {}
    payload = first.to_dict()
    assert set(payload["descriptors"]) == set(SPATIAL_FEATURES_EXPECTED)
    assert "not proof" in payload["claim_boundary"]


SPATIAL_FEATURES_EXPECTED = (
    "texture_inconsistency",
    "boundary_artifact",
    "resampling_pattern",
    "compression_artifact",
)


def test_spatial_config_validation_and_subsets():
    with pytest.raises(ValueError, match="unknown spatial feature"):
        SpatialArtifactConfig(features=("unsupported",))
    with pytest.raises(ValueError, match="unique"):
        SpatialArtifactConfig(features=("boundary_artifact", "boundary_artifact"))
    with pytest.raises(ValueError, match="patch_size"):
        SpatialArtifactConfig(patch_size=2)
    with pytest.raises(ValueError, match=r"H,W >= 16"):
        extract_spatial_artifact_features(torch.randn(2, 3, 8, 8))

    subset = extract_spatial_artifact_features(
        synthetic_images(),
        config=SpatialArtifactConfig(features=("boundary_artifact",)),
    )
    assert subset.feature_vector.shape == (2, 2)
    assert spatial_feature_names(
        SpatialArtifactConfig(features=("boundary_artifact",))
    ) == ("boundary_mean", "boundary_p95")


# ---------------------------------------------------------------------------
# Training infrastructure (gated; no real-data run)
# ---------------------------------------------------------------------------


def test_training_config_is_validated_and_frozen():
    config = TrainingConfig(experiment_id="software_config_test")
    payload = config.to_dict()
    assert payload["explicit_training_approval"] is False
    assert payload["validation_metric"] == "val_loss"
    assert TrainingConfig.from_mapping(payload) == config

    with pytest.raises(ValueError, match="experiment_id"):
        TrainingConfig(experiment_id="")
    with pytest.raises(ValueError, match="optimizer"):
        TrainingConfig(experiment_id="bad", optimizer="unknown")
    with pytest.raises(ValueError, match="approval_id"):
        TrainingConfig(experiment_id="bad", explicit_training_approval=True)
    with pytest.raises(ValueError, match="unknown training config keys"):
        TrainingConfig.from_mapping({"experiment_id": "ok", "bogus": 1})


def test_seed_control_is_reproducible():
    set_seed(7)
    first = torch.randn(4)
    set_seed(7)
    second = torch.randn(4)
    assert torch.allclose(first, second)
    with pytest.raises(ValueError, match="non-negative"):
        set_seed(-1)


def test_dataset_gate_blocks_incomplete_evidence():
    report = check_dataset_gate(None)
    assert report.status == "BLOCKED"
    assert len(report.blockers) >= 11

    fixture_only = check_dataset_gate({"synthetic_fixture_only": True})
    assert any("software tests only" in reason for reason in fixture_only.blockers)

    complete = {
        "authorized_local_dataset": True,
        "dataset_identity": "AUTHORIZED_TEST_DATASET",
        "dataset_version": "v1",
        "licence_verified": True,
        "permitted_use": True,
        "consent_documented": True,
        "provenance_documented": True,
        "explicit_labels": True,
        "manipulation_labels_traceable": True,
        "identity_source_disjoint_splits": True,
        "duplicate_leakage_checks_pass": True,
        "held_out_test_protected": True,
    }
    passed = check_dataset_gate(complete)
    assert passed.status == "COMPLETED"
    assert passed.blockers == ()


def test_training_authorization_must_be_scoped_and_matching():
    config = TrainingConfig(
        experiment_id="software_auth_test",
        explicit_training_approval=True,
        approval_id="APPROVAL-1",
    )
    authorization = TrainingAuthorization(
        approved=True,
        approval_id="APPROVAL-1",
        approved_by="software-test",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope="software_auth_test",
    )
    assert authorization.blockers_for(config) == ()

    mismatched = TrainingAuthorization(
        approved=True,
        approval_id="APPROVAL-2",
        approved_by="software-test",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope="software_auth_test",
    )
    assert any("approval_id" in reason for reason in mismatched.blockers_for(config))
    with pytest.raises(ValueError, match="ISO-8601"):
        TrainingAuthorization(
            approved=True,
            approval_id="APPROVAL-1",
            approved_by="software-test",
            timestamp_utc="not-a-date",
            scope="software_auth_test",
        )


def test_protected_phase0_checkpoints_cannot_be_destinations():
    for path in PROTECTED_CHECKPOINTS:
        with pytest.raises(PermissionError, match="protected Phase 0 checkpoint"):
            assert_writable_checkpoint_path(path)
    assert len(PROTECTED_CHECKPOINTS) == 2


class _SyntheticTensorDataset(Dataset):
    """In-memory deterministic tensors for software verification only."""

    def __init__(self, count: int = 8) -> None:
        torch.manual_seed(1)
        self.images = torch.randn(count, 3, 64, 64)
        self.labels = torch.tensor([0, 1] * (count // 2), dtype=torch.long)
        self.metadata = [
            {
                "sample_id": f"SYNTH_{index}",
                "manipulation_type": "SOFTWARE_TEST",
                "dataset_source": "IN_MEMORY_SYNTHETIC",
            }
            for index in range(count)
        ]

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return self.images[index], self.labels[index]

    def class_counts(self) -> dict[str, int]:
        return {"real": 4, "fake": 4}


def _complete_gate() -> dict[str, object]:
    return {
        "authorized_local_dataset": True,
        "dataset_identity": "IN_MEMORY_SYNTHETIC_TENSOR_TEST",
        "dataset_version": "v1",
        "licence_verified": True,
        "permitted_use": True,
        "consent_documented": True,
        "provenance_documented": True,
        "explicit_labels": True,
        "manipulation_labels_traceable": True,
        "identity_source_disjoint_splits": True,
        "duplicate_leakage_checks_pass": True,
        "held_out_test_protected": True,
    }


def test_trainer_blocks_without_approval_and_gate(tmp_path):
    config = TrainingConfig(
        experiment_id="software_blocked_run",
        checkpoint_path=str(tmp_path / "should_not_exist.pth"),
        history_path=str(tmp_path / "should_not_exist.jsonl"),
        summary_path=str(tmp_path / "should_not_exist.json"),
    )
    dataset = _SyntheticTensorDataset()
    loader = torch.utils.data.DataLoader(dataset, batch_size=4)
    trainer = VisualTrainer(
        build_visual_model("xception_v1", config=XceptionConfig(width_multiplier=0.25)),
        loader,
        loader,
        config,
        train_dataset=dataset,
    )
    outcome = trainer.fit()

    assert outcome.status == "BLOCKED"
    assert outcome.history == ()
    assert any("explicit_training_approval" in reason for reason in outcome.reasons)
    assert any("dataset gate" in reason for reason in outcome.reasons)
    assert not (tmp_path / "should_not_exist.pth").exists()
    assert not (tmp_path / "should_not_exist.jsonl").exists()


def test_trainer_records_reproducible_synthetic_software_run(tmp_path):
    config = TrainingConfig(
        experiment_id="software_trainer_run",
        model_id="xception_v1",
        epochs=2,
        batch_size=4,
        learning_rate=1e-3,
        optimizer="adam",
        scheduler="none",
        validation_metric="val_loss",
        checkpoint_path=str(tmp_path / "experiment_best.pth"),
        history_path=str(tmp_path / "experiment_history.jsonl"),
        summary_path=str(tmp_path / "experiment_summary.json"),
        explicit_training_approval=True,
        approval_id="APPROVAL-SOFTWARE",
    )
    authorization = TrainingAuthorization(
        approved=True,
        approval_id="APPROVAL-SOFTWARE",
        approved_by="software-test",
        timestamp_utc=datetime.now(timezone.utc).isoformat(),
        scope="software_trainer_run",
    )
    dataset = _SyntheticTensorDataset()
    loader = torch.utils.data.DataLoader(dataset, batch_size=4)
    model = build_visual_model(
        "xception_v1", config=XceptionConfig(width_multiplier=0.25)
    )
    trainer = VisualTrainer(
        model,
        loader,
        loader,
        config,
        train_dataset=dataset,
        authorization=authorization,
        dataset_gate=_complete_gate(),
    )
    outcome = trainer.fit()

    assert outcome.status == "COMPLETED"
    assert len(outcome.history) == 2
    assert outcome.best_epoch in (1, 2)
    assert outcome.checkpoint_path == str(tmp_path / "experiment_best.pth")
    assert (tmp_path / "experiment_summary.json").exists()

    records = [
        json.loads(line)
        for line in (tmp_path / "experiment_history.jsonl").read_text().splitlines()
    ]
    assert [record["epoch"] for record in records] == [1, 2]
    assert all("val_loss" in record for record in records)
    assert "software" in json.dumps(outcome.summary).lower()

    loaded = load_visual_checkpoint(
        build_visual_model(
            "xception_v1", config=XceptionConfig(width_multiplier=0.25)
        ),
        outcome.checkpoint_path,
        expected_architecture="Xception-style-v1",
    )
    assert loaded["experiment_id"] == "software_trainer_run"
    assert loaded["model_id"] == "xception_v1"


def test_experiment_checkpoint_roundtrip_and_no_overwrite(tmp_path):
    model = build_visual_model(
        "xception_v1", config=XceptionConfig(width_multiplier=0.25)
    )
    destination = tmp_path / "roundtrip.pth"
    metadata = {
        "architecture": "Xception-style-v1",
        "model_id": "xception_v1",
        "model_version": "1.0.0",
        "experiment_id": "roundtrip",
    }
    saved, backup = save_experiment_checkpoint(destination, model, metadata)
    assert saved == destination
    assert backup is None

    payload = load_safely(saved)
    assert payload["model_id"] == "xception_v1"
    with pytest.raises(FileExistsError):
        save_experiment_checkpoint(destination, model, metadata)
    with pytest.raises(ValueError, match="JSON-safe"):
        save_experiment_checkpoint(
            tmp_path / "invalid.pth", model, {"bad": object()}
        )


# ---------------------------------------------------------------------------
# Evaluation framework
# ---------------------------------------------------------------------------


def _evaluation_samples() -> list[EvaluationSample]:
    return [
        EvaluationSample("S1", 0, 0.05, "NONE", "DATASET_A"),
        EvaluationSample("S2", 0, 0.40, "NONE", "DATASET_A"),
        EvaluationSample("S3", 1, 0.60, "FACE_SWAP", "DATASET_A"),
        EvaluationSample("S4", 1, 0.95, "FACE_SWAP", "DATASET_B"),
        EvaluationSample("S5", 1, 0.80, "FACE_REENACTMENT", "DATASET_B"),
        EvaluationSample("S6", 0, 0.10, "NONE", "DATASET_B"),
    ]


def test_evaluation_metrics_are_mathematically_consistent():
    samples = _evaluation_samples()
    metrics = compute_visual_metrics(samples, threshold=0.5)

    assert metrics["sample_count"] == 6
    assert metrics["accuracy"] == 1.0
    assert metrics["precision"] == 1.0
    assert metrics["recall"] == 1.0
    assert metrics["f1_score"] == 1.0
    assert metrics["roc_auc"] == 1.0
    assert metrics["pr_auc"] == 1.0
    assert metrics["confusion_matrix"] == {
        "true_negative": 3,
        "false_positive": 0,
        "false_negative": 0,
        "true_positive": 3,
    }
    assert metrics["calibration"]["brier_score"] < 0.1
    with pytest.raises(ValueError, match="at least one sample"):
        compute_visual_metrics([])


def test_pr_auc_and_calibration_edge_cases():
    assert pr_auc_score([0, 0, 0], [0.1, 0.5, 0.9]) is None
    assert pr_auc_score([1, 1, 1], [0.1, 0.5, 0.9]) == pytest.approx(1.0)

    calibration = calibration_analysis([0, 1, 0, 1], [0.1, 0.9, 0.2, 0.8], bins=5)
    assert 0.0 <= calibration["expected_calibration_error"] <= 1.0
    assert 0.0 <= calibration["brier_score"] <= 1.0
    with pytest.raises(ValueError, match="bins"):
        calibration_analysis([0], [0.5], bins=1)
    with pytest.raises(ValueError, match="same length"):
        calibration_analysis([0, 1], [0.5])


def test_threshold_analysis_does_not_select_a_test_threshold():
    analysis = threshold_analysis(_evaluation_samples())
    assert len(analysis["observations"]) >= 7
    assert "leak test information" in analysis["claim_boundary"]
    assert all(0.0 <= item["accuracy"] <= 1.0 for item in analysis["observations"])


def test_evaluation_report_includes_breakdowns_and_claim_boundary():
    report = build_evaluation_report(
        _evaluation_samples(),
        experiment_id="software_eval",
        model_id="xception_v1",
        checkpoint_path=None,
        split_name="SOFTWARE_SYNTHETIC",
        software_test=True,
    )
    assert report["status"] == "COMPLETED"
    assert report["software_test"] is True
    assert "per_manipulation" in report and "per_dataset" in report
    assert "FACE_SWAP" in report["per_manipulation"]
    assert "DATASET_A" in report["per_dataset"]
    assert "error_analysis" in report
    assert "never constitute research evidence" in report["claim_boundary"]

    blocked = build_evaluation_report(
        [],
        experiment_id="software_eval",
        model_id="xception_v1",
        checkpoint_path=None,
        split_name="EMPTY",
    )
    assert blocked["status"] == "BLOCKED"
    assert "metrics" not in blocked


def test_collect_dataset_scores_wraps_declared_metadata_only():
    dataset = _SyntheticTensorDataset()
    model = build_visual_model(
        "xception_v1", config=XceptionConfig(width_multiplier=0.25)
    )
    samples = collect_dataset_scores(model, dataset, batch_size=4, device="cpu")
    assert len(samples) == len(dataset)
    assert all(sample.sample_id.startswith("SYNTH_") for sample in samples)
    assert all(sample.dataset_source == "IN_MEMORY_SYNTHETIC" for sample in samples)
    assert all(0.0 <= sample.fake_probability <= 1.0 for sample in samples)


def test_evaluation_report_writes_once(tmp_path):
    report = build_evaluation_report(
        _evaluation_samples(),
        experiment_id="software_eval",
        model_id="xception_v1",
        checkpoint_path=None,
        split_name="SOFTWARE_SYNTHETIC",
        software_test=True,
    )
    destination = tmp_path / "evaluation.json"
    assert write_evaluation_report(report, destination) == destination
    assert json.loads(destination.read_text())["status"] == "COMPLETED"
    with pytest.raises(FileExistsError):
        write_evaluation_report(report, destination)


def test_evaluation_sample_rejects_invalid_values():
    with pytest.raises(ValueError, match="label"):
        EvaluationSample("BAD", 2, 0.5)
    with pytest.raises(ValueError, match="fake_probability"):
        EvaluationSample("BAD", 0, 1.5)
    with pytest.raises(ValueError, match="manipulation_type"):
        EvaluationSample("BAD", 0, 0.5, "")


# ---------------------------------------------------------------------------
# Research claim boundary
# ---------------------------------------------------------------------------


def test_no_research_metrics_are_fabricated():
    catalog = visual_model_catalog_report()
    report = capability_report()
    serialized = json.dumps({"catalog": catalog, "capabilities": report})

    assert "No entry is research-validated" in serialized
    assert "No detection accuracy" in serialized
    assert "BLOCKED" in CAPABILITIES["visual_training_infrastructure"].runtime_status
    assert CAPABILITIES["validated_visual_research_model"].implementation_status == (
        "NOT IMPLEMENTED"
    )


def test_synthetic_phase1_fixtures_are_not_used_as_training_evidence():
    gate = check_dataset_gate(
        {
            "authorized_local_dataset": True,
            "dataset_identity": "examples/synthetic_files",
            "dataset_version": "v1",
            "licence_verified": True,
            "permitted_use": True,
            "consent_documented": True,
            "provenance_documented": True,
            "explicit_labels": True,
            "manipulation_labels_traceable": True,
            "identity_source_disjoint_splits": True,
            "duplicate_leakage_checks_pass": True,
            "held_out_test_protected": True,
            "synthetic_fixture_only": True,
        }
    )
    assert gate.status == "BLOCKED"
    assert any("software tests only" in reason for reason in gate.blockers)
