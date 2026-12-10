"""Phase 3K evaluation framework tests.

Hand-calculated metric examples and synthetic tensors only. No dataset is read,
no model is trained or evaluated on real data, and no research result is claimed.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import torch

from core.evaluation import (
    CalibrationArtifact,
    CalibrationError,
    CrossDatasetPlan,
    EvaluationProtocol,
    EvaluationReport,
    MetricError,
    ProtocolError,
    ReadinessError,
    ResearchClaimEvidence,
    RobustnessError,
    TemporalMetricError,
    apply_calibration,
    apply_robustness_transform,
    assess_research_claim,
    assert_held_out_evaluation,
    binary_classification_metrics,
    brier_score,
    build_research_evaluation_report,
    calibration_summary,
    check_split_isolation,
    cohens_kappa,
    coverage_risk_curve,
    current_research_status,
    expected_calibration_error,
    fit_temperature,
    frame_level_metrics,
    get_robustness_transform,
    group_bootstrap_ci,
    logits_to_probabilities,
    matthews_corrcoef,
    maximum_calibration_error,
    metric_definitions,
    negative_log_likelihood,
    paired_group_bootstrap_difference,
    reliability_bins,
    robustness_matrix,
    segment_level_metrics,
    segments_to_intervals,
    selective_prediction_summary,
    temperature_scale,
    validate_cross_dataset_plan,
)
from core.temporal import SegmentDecoderConfig, decode_suspicious_segments
from data_engineering.temporal_annotations import TemporalInterval

CHECKPOINT_SHA = "a" * 64


def _protocol(**overrides) -> EvaluationProtocol:
    values = dict(
        experiment_id="EXP_0001",
        dataset_id="DATASET_A",
        dataset_variant="preview",
        dataset_version="1.0",
        integrity_manifest_sha256="b" * 64,
        model_id="temporal_transformer_v1",
        model_version="1.0.0",
        checkpoint_sha256=CHECKPOINT_SHA,
        preprocessing_config_hash="c" * 64,
        evaluation_split="test",
        label_mapping={"real": 0, "fake": 1},
        random_seeds=(42,),
        evaluation_timestamp="2026-12-10T00:00:00Z",
        metric_definitions_version="indicdeepguard_metrics_v1",
        threshold_policy="fixed_0.5",
        calibration_method="none",
        uncertainty_method="none",
    )
    values.update(overrides)
    return EvaluationProtocol(**values)


def _plan(**overrides) -> CrossDatasetPlan:
    values = dict(
        experiment_id="CROSS_0001",
        source_dataset_ids=("DATASET_A",),
        target_dataset_id="DATASET_B",
        source_checkpoint_sha256="d" * 64,
        approved_dataset_ids=("DATASET_A", "DATASET_B"),
    )
    values.update(overrides)
    return CrossDatasetPlan(**values)


def _tokens(**overrides):
    values = {
        kind: {"source": ["source_token"], "target": ["target_token"]}
        for kind in ("identity", "source_video", "file_sha256")
    }
    values.update(overrides)
    return values


def _interval(identifier, start, end, label="fake", convention="inclusive"):
    return TemporalInterval(
        identifier, start, end, label, interval_convention=convention
    )


# ---------------------------------------------------------------------------
# Classification metrics
# ---------------------------------------------------------------------------


def test_binary_metrics_hand_calculated():
    report = binary_classification_metrics(
        [1, 1, 0, 0], [0.9, 0.4, 0.6, 0.2], threshold=0.5
    )
    assert report["confusion_matrix"] == {
        "true_positive": 1,
        "true_negative": 1,
        "false_positive": 1,
        "false_negative": 1,
    }
    metrics = report["metrics"]
    assert metrics["accuracy"] == 0.5
    assert metrics["balanced_accuracy"] == 0.5
    assert metrics["precision"] == 0.5
    assert metrics["recall"] == 0.5
    assert metrics["specificity"] == 0.5
    assert metrics["f1_score"] == 0.5
    assert metrics["false_positive_rate"] == 0.5
    assert metrics["false_negative_rate"] == 0.5
    assert metrics["matthews_corrcoef"] == 0.0
    assert metrics["cohens_kappa"] == 0.0
    assert metrics["roc_auc"] == 0.75


def test_binary_metrics_perfect_predictions():
    report = binary_classification_metrics([1, 1, 0, 0], [0.9, 0.8, 0.2, 0.1])
    for name in ("accuracy", "balanced_accuracy", "precision", "recall", "f1_score"):
        assert report["metrics"][name] == 1.0
    assert report["metrics"]["matthews_corrcoef"] == 1.0
    assert report["metrics"]["cohens_kappa"] == 1.0
    assert report["metrics"]["roc_auc"] == 1.0
    assert report["undefined_metrics"] == []


def test_binary_metrics_missing_class_is_undefined_not_zero():
    report = binary_classification_metrics([1, 1], [0.9, 0.8])
    metrics = report["metrics"]
    for name in (
        "specificity",
        "false_positive_rate",
        "balanced_accuracy",
        "roc_auc",
        "matthews_corrcoef",
    ):
        assert metrics[name] is None
        assert report["metric_status"][name] == "UNDEFINED"
    assert "roc_auc" in report["undefined_metrics"]
    assert metrics["recall"] == 1.0


def test_binary_metrics_precision_undefined_without_positive_predictions():
    report = binary_classification_metrics([1, 0], [0.1, 0.2])
    assert report["metrics"]["precision"] is None
    assert report["metrics"]["recall"] == 0.0
    assert report["metric_status"]["precision"] == "UNDEFINED"


def test_metric_helpers_hand_calculated():
    assert matthews_corrcoef([1, 1, 0, 0], [1, 0, 1, 0]) == 0.0
    assert cohens_kappa([1, 1, 0, 0], [1, 1, 0, 0]) == 1.0
    assert cohens_kappa([1, 1, 0, 0], [0, 0, 1, 1]) == -1.0


def test_logits_to_probabilities_matches_torch_and_is_stable():
    logits = [-1000.0, -2.0, 0.0, 2.0, 1000.0]
    converted = logits_to_probabilities(logits)
    expected = torch.sigmoid(torch.tensor(logits)).numpy()
    assert np.allclose(converted, expected, atol=1e-12)
    assert converted[0] == 0.0
    assert converted[-1] == 1.0


def test_binary_metrics_rejects_invalid_inputs():
    with pytest.raises(MetricError):
        binary_classification_metrics([1, 0], [2.0, 0.5])  # not a probability
    with pytest.raises(MetricError):
        binary_classification_metrics([2, 0], [0.5, 0.5])  # not binary labels
    with pytest.raises(MetricError):
        binary_classification_metrics([1], [0.5, 0.5])  # length mismatch
    with pytest.raises(MetricError):
        binary_classification_metrics([], [])
    with pytest.raises(MetricError):
        binary_classification_metrics([1, 0], [float("nan"), 0.5])


def test_metric_definitions_are_versioned_and_serializable():
    definitions = metric_definitions()
    assert definitions["version"] == "indicdeepguard_metrics_v1"
    assert "None" in definitions["undefined_policy"]
    json.dumps(definitions)
    report = binary_classification_metrics([1, 0], [0.9, 0.1])
    json.dumps(report)


# ---------------------------------------------------------------------------
# Calibration and uncertainty
# ---------------------------------------------------------------------------


def test_calibration_metrics_hand_calculated():
    probabilities = [0.1, 0.9]
    labels = [0, 1]
    assert brier_score(probabilities, labels) == 0.01
    assert expected_calibration_error(probabilities, labels) == pytest.approx(0.1)
    assert maximum_calibration_error(probabilities, labels) == pytest.approx(0.1)
    expected_nll = -math.log(0.9)
    assert negative_log_likelihood(probabilities, labels) == pytest.approx(
        expected_nll, abs=1e-8
    )


def test_reliability_bins_cover_every_sample():
    probabilities = [0.05, 0.15, 0.5, 0.85, 0.95]
    labels = [0, 0, 1, 1, 1]
    bins = reliability_bins(probabilities, labels, bins=10)
    assert len(bins) == 10
    assert sum(entry["count"] for entry in bins) == len(probabilities)


def test_calibration_summary_states_limitations():
    summary = calibration_summary([0.2, 0.8], [0, 1])
    assert summary["schema"] == "indicdeepguard_calibration_summary_v1"
    assert "binning-dependent" in summary["ece_limitation"]
    assert summary["score_semantics"].startswith("uncalibrated")


def test_temperature_scaling_preserves_ranking():
    logits = [-2.0, 0.0, 1.0, 3.0]
    scaled = temperature_scale(logits, 2.5)
    order = np.argsort(logits)
    assert np.array_equal(order, np.argsort(scaled))


def test_fit_temperature_requires_approved_split_and_checkpoint():
    with pytest.raises(CalibrationError):
        fit_temperature(
            [2.0, -2.0],
            [1, 0],
            split_role="test",
            checkpoint_sha256=CHECKPOINT_SHA,
            model_id="model",
        )
    with pytest.raises(CalibrationError):
        fit_temperature(
            [2.0, -2.0],
            [1, 0],
            split_role="validation",
            checkpoint_sha256="not-a-hash",
            model_id="model",
        )


def test_fit_temperature_produces_provenanced_artifact():
    torch.manual_seed(0)
    logits = [1.0, -0.5, 0.3, -1.2, 2.0, -2.2, 0.1, 0.8]
    labels = [1, 0, 1, 0, 1, 0, 0, 1]
    artifact = fit_temperature(
        logits,
        labels,
        split_role="validation",
        checkpoint_sha256=CHECKPOINT_SHA,
        model_id="temporal_transformer_v1",
    )
    assert artifact.fitted_on_split == "validation"
    assert artifact.checkpoint_sha256 == CHECKPOINT_SHA
    assert artifact.temperature > 0.0
    assert artifact.post_calibration["negative_log_likelihood"] <= (
        artifact.pre_calibration["negative_log_likelihood"] + 1e-9
    )
    assert artifact.to_dict()["schema"] == "indicdeepguard_calibration_artifact_v1"


def test_calibration_artifact_round_trip_and_rejection():
    artifact = fit_temperature(
        [1.0, -1.0, 0.5, -0.5],
        [1, 0, 1, 0],
        split_role="calibration",
        checkpoint_sha256=CHECKPOINT_SHA,
        model_id="model",
    )
    restored = CalibrationArtifact.from_dict(artifact.to_dict())
    assert restored.temperature == artifact.temperature
    assert restored.fitted_on_split == "calibration"
    with pytest.raises(CalibrationError):
        CalibrationArtifact.from_dict({**artifact.to_dict(), "schema": "wrong"})
    with pytest.raises(CalibrationError):
        CalibrationArtifact.from_dict({**artifact.to_dict(), "schema_version": "9.9"})
    with pytest.raises(CalibrationError):
        CalibrationArtifact.from_dict(
            {**artifact.to_dict(), "checkpoint_sha256": ""}
        )
    with pytest.raises(CalibrationError):
        CalibrationArtifact(
            temperature=1.0,
            fitted_on_split="test",
            sample_count=2,
            positive_count=1,
            model_id="model",
            checkpoint_sha256=CHECKPOINT_SHA,
            pre_calibration={},
            post_calibration={},
        )


def test_apply_calibration_rejects_non_artifact():
    with pytest.raises(CalibrationError):
        apply_calibration([1.0], {"temperature": 1.0})  # type: ignore[arg-type]


def test_coverage_risk_curve_and_selective_summary():
    probabilities = [0.95, 0.55, 0.52, 0.45]
    labels = [1, 0, 1, 0]
    curve = coverage_risk_curve(probabilities, labels)
    assert curve[0]["coverage"] == pytest.approx(0.25)
    assert curve[-1]["coverage"] == pytest.approx(1.0)
    assert all(
        curve[index]["coverage"] <= curve[index + 1]["coverage"]
        for index in range(len(curve) - 1)
    )
    summary = selective_prediction_summary(
        probabilities, labels, confidence_threshold=0.5
    )
    assert summary["accepted_count"] + summary["abstained_count"] == 4
    assert summary["coverage"] == 1.0


def test_calibration_rejects_invalid_inputs():
    with pytest.raises(CalibrationError):
        brier_score([1.5], [1])
    with pytest.raises(CalibrationError):
        brier_score([0.5], [2])
    with pytest.raises(CalibrationError):
        expected_calibration_error([], [])
    with pytest.raises(CalibrationError):
        temperature_scale([1.0], 0.0)


# ---------------------------------------------------------------------------
# Temporal localization metrics
# ---------------------------------------------------------------------------


def test_frame_level_metrics_perfect_match():
    report = frame_level_metrics(["fake", "real"], ["fake", "real"])
    assert report["precision"] == 1.0
    assert report["recall"] == 1.0
    assert report["f1_score"] == 1.0
    assert report["frame_iou"] == 1.0
    assert report["coverage"] == 1.0
    assert report["space"] == "sampled_frames"


def test_frame_level_metrics_exclude_unknown_and_unannotated():
    report = frame_level_metrics(
        ["fake", "unknown", "conflict", None, "real"],
        ["fake", "fake", "fake", "fake", "real"],
    )
    assert report["ignored_annotated_frame_count"] == 2
    assert report["unannotated_frame_count"] == 1
    assert report["included_frame_count"] == 2
    assert report["precision"] == 1.0
    assert report["recall"] == 1.0
    assert report["coverage"] == 0.4


def test_frame_level_metrics_abstention_is_a_miss_not_a_false_positive():
    report = frame_level_metrics(["fake"], [None])
    assert report["confusion"]["false_negative"] == 1
    assert report["confusion"]["false_positive"] == 0
    assert report["precision"] is None
    assert report["recall"] == 0.0


def test_frame_level_metrics_roc_auc_with_scores():
    report = frame_level_metrics(
        ["real", "fake", "real", "fake"],
        ["real", "fake", "fake", "fake"],
        scores=[0.1, 0.9, 0.2, 0.8],
    )
    assert report["roc_auc"] == 1.0
    not_scored = frame_level_metrics(["real", "fake"], ["real", "fake"])
    assert not_scored["roc_auc"] is None
    assert not_scored["metric_status"]["roc_auc"] == "NOT_COMPUTED"


def test_frame_level_metrics_reject_invalid_inputs():
    with pytest.raises(TemporalMetricError):
        frame_level_metrics(["maybe"], ["fake"])
    with pytest.raises(TemporalMetricError):
        frame_level_metrics(["fake"], ["maybe"])
    with pytest.raises(TemporalMetricError):
        frame_level_metrics(["fake"], [])
    with pytest.raises(TemporalMetricError):
        frame_level_metrics([], [])


def test_segment_level_metrics_perfect_match():
    ground_truth = [_interval("g1", 0.0, 2.0), _interval("g2", 4.0, 6.0)]
    predicted = [_interval("p1", 0.0, 2.0), _interval("p2", 4.0, 6.0)]
    report = segment_level_metrics(ground_truth, predicted)
    summary = report["summary"]
    assert summary["precision"] == 1.0
    assert summary["recall"] == 1.0
    assert summary["f1_score"] == 1.0
    assert summary["mean_matched_iou"] == 1.0
    assert summary["spurious_segment_count"] == 0
    assert summary["missed_segment_count"] == 0
    assert report["space"] == "original_video_timeline"


def test_segment_level_metrics_partial_match_and_boundaries():
    ground_truth = [_interval("g1", 0.0, 2.0), _interval("g2", 4.0, 6.0)]
    predicted = [_interval("p1", 0.5, 2.5), _interval("p2", 10.0, 11.0)]
    report = segment_level_metrics(ground_truth, predicted)
    summary = report["summary"]
    assert summary["matched_segment_count"] == 1
    assert summary["precision"] == 0.5
    assert summary["recall"] == 0.5
    assert summary["f1_score"] == 0.5
    assert summary["mean_matched_iou"] == pytest.approx(0.6)
    assert summary["mean_absolute_start_boundary_error_seconds"] == 0.5
    assert summary["mean_absolute_end_boundary_error_seconds"] == 0.5
    assert summary["mean_detection_delay_seconds"] == 0.5
    assert summary["missed_segment_count"] == 1
    assert summary["spurious_segment_count"] == 1


def test_segment_level_metrics_exclude_unknown_ground_truth():
    report = segment_level_metrics(
        [_interval("g1", 0.0, 2.0, label="unknown")],
        [_interval("p1", 0.0, 2.0)],
    )
    assert report["excluded_ground_truth_ids"] == ["g1"]
    assert report["included_ground_truth_count"] == 0
    assert report["summary"]["recall"] is None
    assert report["summary"]["precision"] == 0.0


def test_segment_level_metrics_reject_mixed_conventions():
    with pytest.raises(TemporalMetricError):
        segment_level_metrics(
            [_interval("g1", 0.0, 2.0, convention="half_open")],
            [_interval("p1", 0.0, 2.0, convention="inclusive")],
        )


def test_segments_to_intervals_preserves_and_excludes_explicitly():
    segments = decode_suspicious_segments(
        [5.0, -5.0, 5.0],
        frame_indices=[0, 4, 8],
        timestamps_seconds=[0.0, 0.4, 0.8],
    )
    intervals, excluded = segments_to_intervals(segments)
    assert excluded == ()
    assert [item.start_seconds for item in intervals] == [0.0, 0.8]
    assert all(item.interval_convention == "inclusive" for item in intervals)
    assert len({item.interval_id for item in intervals}) == 2
    partial = decode_suspicious_segments(
        [5.0],
        frame_indices=[0],
        timestamps_seconds=[None],
    )
    intervals, excluded = segments_to_intervals(partial)
    assert intervals == ()
    assert len(excluded) == 1


def test_frame_metrics_document_sparse_sampling():
    report = frame_level_metrics(["fake"], ["fake"])
    assert "sampled frames" in report["sampling_note"]
    assert "never treated as authentic" in report["sampling_note"]


# ---------------------------------------------------------------------------
# Evaluation protocol and split isolation
# ---------------------------------------------------------------------------


def test_protocol_requires_exact_label_mapping():
    with pytest.raises(ProtocolError):
        _protocol(label_mapping={"real": 1, "fake": 0})


def test_protocol_fingerprint_is_deterministic_and_sensitive():
    first = _protocol()
    second = _protocol()
    assert first.fingerprint == second.fingerprint
    changed = _protocol(random_seeds=(7,))
    assert changed.fingerprint != first.fingerprint
    assert EvaluationProtocol.from_mapping(first.to_dict()) == first


def test_protocol_forbids_test_split_for_selection():
    with pytest.raises(ProtocolError):
        _protocol(threshold_selection_split="test")
    with pytest.raises(ProtocolError):
        _protocol(calibration_fit_split="test")
    with pytest.raises(ProtocolError):
        _protocol(
            threshold_policy="validation_optimized",
            threshold_selection_split="none",
        )
    with pytest.raises(ProtocolError):
        _protocol(
            calibration_method="temperature_scaling",
            calibration_fit_split="none",
        )
    accepted = _protocol(
        threshold_policy="validation_optimized",
        threshold_selection_split="validation",
        calibration_method="temperature_scaling",
        calibration_fit_split="calibration",
    )
    assert accepted.evaluation_split == "test"


def test_assert_held_out_evaluation():
    assert_held_out_evaluation(_protocol())
    with pytest.raises(ProtocolError):
        assert_held_out_evaluation(_protocol(evaluation_split="val"))


def test_split_isolation_passes_with_disjoint_ids_and_groups():
    report = check_split_isolation(
        {"train": ["a"], "val": ["b"], "test": ["c"]},
        groups={"a": "g1", "b": "g2", "c": "g3"},
    )
    assert report["status"] == "PASS"
    assert report["group_check_status"] == "CHECKED"


def test_split_isolation_blocks_test_id_overlap():
    report = check_split_isolation(
        {"train": ["a", "x"], "test": ["x"]},
        groups={"a": "g1", "x": "g2"},
    )
    assert report["status"] == "BLOCKED"
    assert any(item["code"] == "test_overlap" for item in report["findings"])


def test_split_isolation_blocks_group_overlap():
    report = check_split_isolation(
        {"train": ["a"], "test": ["b"]},
        groups={"a": "shared", "b": "shared"},
    )
    assert report["status"] == "BLOCKED"
    assert any(item["code"] == "group_overlap" for item in report["findings"])


def test_split_isolation_blocks_unknown_groups():
    report = check_split_isolation(
        {"train": ["a"], "test": ["b"]}, groups={"a": "g1"}
    )
    assert report["status"] == "BLOCKED"
    assert any(
        item["code"] == "unknown_group_mapping" for item in report["findings"]
    )


def test_split_isolation_blocks_without_group_metadata():
    report = check_split_isolation({"train": ["a"], "test": ["b"]})
    assert report["status"] == "BLOCKED"
    assert report["group_check_status"] == "UNAVAILABLE"


def test_split_isolation_reports_duplicate_assignment():
    report = check_split_isolation(
        {"train": ["a"], "test": ["a"]}, groups={"a": "g1"}
    )
    assert report["status"] == "BLOCKED"
    codes = {finding["code"] for finding in report["findings"]}
    assert "duplicate_assignment" in codes
    assert "test_overlap" in codes


# ---------------------------------------------------------------------------
# Cross-dataset generalization
# ---------------------------------------------------------------------------


def test_cross_dataset_plan_ready_with_complete_evidence():
    report = validate_cross_dataset_plan(
        _plan(),
        dataset_readiness={"DATASET_A": "READY", "DATASET_B": "READY"},
        leakage_tokens=_tokens(),
    )
    assert report["status"] == "READY_FOR_PROTOCOL"
    assert report["blockers"] == []


def test_cross_dataset_plan_blocks_unapproved_or_unready_datasets():
    unapproved = validate_cross_dataset_plan(
        _plan(approved_dataset_ids=("DATASET_A",)),
        dataset_readiness={"DATASET_A": "READY", "DATASET_B": "READY"},
        leakage_tokens=_tokens(),
    )
    assert unapproved["status"] == "BLOCKED"
    assert any("DATASET_B" in blocker for blocker in unapproved["blockers"])
    unready = validate_cross_dataset_plan(
        _plan(),
        dataset_readiness={"DATASET_A": "READY", "DATASET_B": "BLOCKED"},
        leakage_tokens=_tokens(),
    )
    assert unready["status"] == "BLOCKED"
    assert any("BLOCKED" in blocker for blocker in unready["blockers"])


def test_cross_dataset_plan_blocks_target_label_selection():
    report = validate_cross_dataset_plan(
        _plan(checkpoint_selection_data="target_test"),
        dataset_readiness={"DATASET_A": "READY", "DATASET_B": "READY"},
        leakage_tokens=_tokens(),
    )
    assert report["status"] == "BLOCKED"
    assert any("source_only" in blocker for blocker in report["blockers"])


def test_cross_dataset_plan_blocks_undeclared_adaptation():
    report = validate_cross_dataset_plan(
        _plan(test_time_adaptation=True),
        dataset_readiness={"DATASET_A": "READY", "DATASET_B": "READY"},
        leakage_tokens=_tokens(),
    )
    assert report["status"] == "BLOCKED"
    documented = validate_cross_dataset_plan(
        _plan(
            test_time_adaptation=True,
            adaptation_protocol_document="docs/PROTOCOL.md",
        ),
        dataset_readiness={"DATASET_A": "READY", "DATASET_B": "READY"},
        leakage_tokens=_tokens(),
    )
    assert documented["status"] == "READY_FOR_PROTOCOL"


def test_cross_dataset_plan_blocks_leakage_and_missing_tokens():
    overlapping = validate_cross_dataset_plan(
        _plan(),
        dataset_readiness={"DATASET_A": "READY", "DATASET_B": "READY"},
        leakage_tokens=_tokens(
            identity={"source": ["person_1"], "target": ["person_1"]}
        ),
    )
    assert overlapping["status"] == "BLOCKED"
    assert overlapping["leakage_findings"][0]["kind"] == "identity"
    missing = validate_cross_dataset_plan(
        _plan(),
        dataset_readiness={"DATASET_A": "READY", "DATASET_B": "READY"},
    )
    assert missing["status"] == "BLOCKED"
    assert any("tokens" in blocker for blocker in missing["blockers"])


def test_cross_dataset_plan_rejects_target_as_source():
    with pytest.raises(ProtocolError):
        _plan(source_dataset_ids=("DATASET_A", "DATASET_B"))


# ---------------------------------------------------------------------------
# Robustness
# ---------------------------------------------------------------------------


def test_robustness_matrix_documents_every_transform():
    entries = robustness_matrix()
    names = {entry["name"] for entry in entries}
    assert {"jpeg_compression", "gaussian_noise", "frame_rate_resample", "av_desynchronization"} <= names
    for entry in entries:
        assert entry["parameter_range"]
        assert entry["preserves_semantic_label"] is True
        assert entry["limitation"]
        assert entry["description"]


def test_pixel_transforms_preserve_shape_and_dtype():
    frame = np.full((32, 40, 3), 128, dtype=np.uint8)
    for name in (
        "jpeg_compression",
        "resolution_scale",
        "brightness_shift",
        "contrast_scale",
        "gaussian_blur",
        "gaussian_noise",
        "center_crop",
    ):
        output = apply_robustness_transform(frame, name, seed=1)
        assert output.shape == frame.shape
        assert output.dtype == np.uint8


def test_robustness_noise_is_seeded_and_deterministic():
    frame = np.zeros((16, 16, 3), dtype=np.uint8)
    first = apply_robustness_transform(frame, "gaussian_noise", seed=7)
    second = apply_robustness_transform(frame, "gaussian_noise", seed=7)
    other = apply_robustness_transform(frame, "gaussian_noise", seed=8)
    assert np.array_equal(first, second)
    assert not np.array_equal(first, other)


def test_robustness_rejects_non_pixel_and_invalid_inputs():
    frame = np.zeros((8, 8, 3), dtype=np.uint8)
    with pytest.raises(RobustnessError):
        apply_robustness_transform(frame, "frame_rate_resample")
    with pytest.raises(RobustnessError):
        get_robustness_transform("unknown_transform")
    with pytest.raises(RobustnessError):
        apply_robustness_transform(frame.astype(np.float32), "jpeg_compression")
    with pytest.raises(RobustnessError):
        apply_robustness_transform(frame, "gaussian_noise", seed=-1)


# ---------------------------------------------------------------------------
# Group-aware bootstrap
# ---------------------------------------------------------------------------


LABELS = [1, 0, 1, 0, 1, 0]
SCORES = [0.9, 0.1, 0.8, 0.2, 0.7, 0.3]
GROUPS = ["g1", "g1", "g2", "g2", "g3", "g3"]


def test_group_bootstrap_is_deterministic_and_group_aware():
    first = group_bootstrap_ci(LABELS, SCORES, GROUPS, n_resamples=200, seed=42)
    second = group_bootstrap_ci(LABELS, SCORES, GROUPS, n_resamples=200, seed=42)
    assert first == second
    assert first["resampling_unit"] == "group"
    assert first["group_count"] == 3
    assert first["sample_count"] == 6
    assert first["ci_lower"] is not None and first["ci_upper"] is not None
    assert first["ci_lower"] <= first["ci_upper"]


def test_paired_group_bootstrap_difference_reports_no_significance():
    report = paired_group_bootstrap_difference(
        LABELS, SCORES, [0.8, 0.2, 0.7, 0.3, 0.6, 0.4], GROUPS,
        n_resamples=200, seed=42,
    )
    assert report["schema"] == "indicdeepguard_paired_group_bootstrap_v1"
    assert report["significance_claim"] is False
    assert report["resampling_unit"] == "group"
    assert "not a significance test" in " ".join(report["assumptions"])


def test_bootstrap_rejects_invalid_inputs():
    with pytest.raises(ProtocolError):
        group_bootstrap_ci([1, 0], [0.5, 0.5], ["only", "only"])
    with pytest.raises(ProtocolError):
        group_bootstrap_ci([1, 0], [0.5], ["g1", "g2"])
    with pytest.raises(ProtocolError):
        group_bootstrap_ci([1, 2], [0.5, 0.5], ["g1", "g2"])


# ---------------------------------------------------------------------------
# Research readiness gates
# ---------------------------------------------------------------------------


def test_current_research_status_is_data_blocked():
    assessment = current_research_status()
    assert assessment.status == "DATA_BLOCKED"
    assert assessment.research_ready is False
    assert any("dataset" in blocker for blocker in assessment.blockers)


def test_synthetic_fixtures_never_satisfy_research_gate():
    assessment = assess_research_claim(
        ResearchClaimEvidence(
            data_origin="synthetic_fixture",
            authorized_dataset=True,
            governance_verified=True,
            annotations_approved=True,
            leakage_safe_split=True,
            model_readiness="VALIDATED",
            trained_checkpoint_sha256="b" * 64,
            reproducible_config=True,
            independent_evaluation=True,
            calibration_satisfied=True,
            responsible_approval=True,
        )
    )
    assert assessment.status == "SOFTWARE_TEST_ONLY"
    assert assessment.research_ready is False


def _eligible_evidence(**overrides) -> ResearchClaimEvidence:
    values = dict(
        data_origin="real_authorized",
        authorized_dataset=True,
        governance_verified=True,
        annotations_approved=True,
        leakage_safe_split=True,
        model_readiness="VALIDATED",
        trained_checkpoint_sha256="b" * 64,
        reproducible_config=True,
        independent_evaluation=True,
        calibration_satisfied=True,
        responsible_approval=True,
    )
    values.update(overrides)
    return ResearchClaimEvidence(**values)


def test_research_gate_full_evidence_is_ready():
    assessment = assess_research_claim(_eligible_evidence())
    assert assessment.status == "RESEARCH_READY"
    assert assessment.research_ready is True


@pytest.mark.parametrize(
    "overrides, expected",
    [
        (dict(authorized_dataset=False), "DATA_BLOCKED"),
        (dict(governance_verified=False), "DATA_BLOCKED"),
        (dict(annotations_approved=False), "ANNOTATION_BLOCKED"),
        (dict(leakage_safe_split=False), "SPLIT_BLOCKED"),
        (dict(model_readiness="EXPERIMENTAL_UNTRAINED", trained_checkpoint_sha256=None), "EXPERIMENTAL_UNTRAINED"),
        (dict(model_readiness="LOCAL_CHECKPOINT_LOADED"), "LOCAL_CHECKPOINT_UNVALIDATED"),
        (dict(reproducible_config=False), "EVALUATION_BLOCKED"),
        (dict(independent_evaluation=False), "INDEPENDENT_VALIDATION_PENDING"),
        (dict(calibration_satisfied=False), "CALIBRATION_BLOCKED"),
        (dict(responsible_approval=False), "EVALUATION_BLOCKED"),
    ],
)
def test_research_gate_blocks_each_missing_prerequisite(overrides, expected):
    assessment = assess_research_claim(_eligible_evidence(**overrides))
    assert assessment.status == expected
    assert assessment.research_ready is False


def test_research_gate_rejects_untrained_model_with_checkpoint_identity():
    with pytest.raises(ReadinessError):
        assess_research_claim(
            _eligible_evidence(
                model_readiness="EXPERIMENTAL_UNTRAINED",
                trained_checkpoint_sha256="b" * 64,
            )
        )


def test_research_gate_rejects_invalid_evidence_types():
    with pytest.raises(ReadinessError):
        ResearchClaimEvidence(data_origin="imaginary")
    with pytest.raises(ReadinessError):
        ResearchClaimEvidence(model_readiness="PROBABLY_FINE")
    with pytest.raises(ReadinessError):
        ResearchClaimEvidence(trained_checkpoint_sha256="short")
    with pytest.raises(ReadinessError):
        ResearchClaimEvidence(authorized_dataset="yes")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# Evaluation report
# ---------------------------------------------------------------------------


def test_evaluation_report_serializes_deterministically():
    report = build_research_evaluation_report(
        "REPORT_0001",
        current_research_status(),
        {
            "metrics": {"status": "NOT_RUN", "values": None},
            "localization": {"status": "UNAVAILABLE", "values": None},
            "calibration": {"status": "BLOCKED", "values": None},
        },
        protocol_fingerprint=_protocol().fingerprint,
    )
    first = report.to_dict()
    second = report.to_dict()
    assert first == second
    assert first["schema"] == "indicdeepguard_evaluation_report_v1"
    assert first["research_claim"]["status"] == "DATA_BLOCKED"
    assert first["sections"]["metrics"]["status"] == "NOT_RUN"
    assert json.dumps(first)


def test_evaluation_report_rejects_invalid_sections():
    with pytest.raises(ReadinessError):
        EvaluationReport(
            report_id="R",
            research_claim=current_research_status(),
            sections={"metrics": {"status": "MAYBE"}},
        )
    with pytest.raises(ReadinessError):
        EvaluationReport(
            report_id="R",
            research_claim=current_research_status(),
            sections={},
        )


def test_report_status_distinguishes_missing_from_zero():
    report = build_research_evaluation_report(
        "REPORT_0002",
        current_research_status(),
        {"accuracy": {"status": "UNAVAILABLE", "value": None}},
    )
    payload = report.to_dict()
    assert payload["sections"]["accuracy"]["value"] is None
    assert payload["sections"]["accuracy"]["value"] != 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_json(path, payload):
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_evaluation_metrics(tmp_path, capsys):
    from data_engineering.cli import main

    samples = _write_json(
        tmp_path / "samples.json",
        {"labels": [1, 1, 0, 0], "scores": [0.9, 0.4, 0.6, 0.2]},
    )
    assert main(["evaluation-metrics", "--samples", str(samples)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["metrics"]["accuracy"] == 0.5
    output = tmp_path / "report.json"
    assert (
        main(
            [
                "evaluation-metrics",
                "--samples",
                str(samples),
                "--output",
                str(output),
            ]
        )
        == 0
    )
    assert output.is_file()
    capsys.readouterr()
    assert (
        main(
            [
                "evaluation-metrics",
                "--samples",
                str(samples),
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert "DATASET TOOLING BLOCKED" in capsys.readouterr().out


def test_cli_evaluation_calibration_rejects_test_split(tmp_path, capsys):
    from data_engineering.cli import main

    samples = _write_json(
        tmp_path / "logits.json",
        {"logits": [1.0, -1.0, 0.5, -0.5], "labels": [1, 0, 1, 0]},
    )
    base = [
        "evaluation-calibration",
        "--samples",
        str(samples),
        "--checkpoint-sha256",
        "a" * 64,
        "--model-id",
        "model",
    ]
    assert main(base + ["--split-role", "validation"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["artifact"]["fitted_on_split"] == "validation"
    assert main(base + ["--split-role", "test"]) == 2
    assert "held-out test" in capsys.readouterr().out


def test_cli_evaluation_readiness_fails_closed(tmp_path, capsys):
    from data_engineering.cli import main

    evidence = _write_json(tmp_path / "evidence.json", {})
    assert main(["evaluation-readiness", "--evidence", str(evidence)]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["assessment"]["status"] == "DATA_BLOCKED"
    synthetic = _write_json(
        tmp_path / "synthetic.json", {"data_origin": "synthetic_fixture"}
    )
    assert main(["evaluation-readiness", "--evidence", str(synthetic)]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["assessment"]["status"] == "SOFTWARE_TEST_ONLY"


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------


def test_regression_legacy_binary_metrics_unchanged():
    from core.metrics import binary_metrics

    report = binary_metrics([1, 1, 0, 0], [0.9, 0.4, 0.6, 0.2])
    assert report["accuracy"] == 0.5
    assert report["roc_auc"] == 0.75
    assert report["confusion_matrix"]["true_positive"] == 1


def test_regression_legacy_calibration_analysis_unchanged():
    from core.evaluation.metrics import calibration_analysis

    report = calibration_analysis([0, 1], [0.1, 0.9])
    assert report["brier_score"] == pytest.approx(0.01)
    assert "expected_calibration_error" in report


def test_regression_phase3i_annotation_contract():
    from data_engineering.temporal_annotations import interval_iou

    assert interval_iou(0.0, 2.0, 0.0, 2.0) == 1.0
    assert interval_iou(0.0, 2.0, 1.0, 3.0) == pytest.approx(1.0 / 3.0)


def test_regression_phase3h3_decoder():
    segments = decode_suspicious_segments(
        [5.0, -5.0, 5.0],
        frame_indices=[0, 4, 8],
        config=SegmentDecoderConfig(score_threshold=0.5),
    )
    assert [segment.frame_indices for segment in segments] == [(0,), (8,)]


def test_regression_phase3c_gate_importable():
    from core.experiments.gate import check_experiment_gate

    assert callable(check_experiment_gate)


def test_regression_canonical_schemas_unchanged():
    from data_engineering.manifest import SCHEMA_VERSION
    from data_engineering.registry import load_registry

    assert SCHEMA_VERSION == "1.0"
    assert load_registry()["registry_version"] == "2.0"
