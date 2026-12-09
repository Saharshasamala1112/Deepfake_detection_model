"""Phase 3I temporal annotation, governance, leakage and readiness tests.

Synthetic JSON fixtures only. No real dataset is read, acquired, modified or
evaluated, and no research eligibility is claimed.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from data_engineering.annotation_governance import (
    ANNOTATION_BUNDLE_SCHEMA,
    BASE_REQUIRED_ITEMS,
    GOVERNANCE_SCHEMA,
    GOVERNANCE_SCHEMA_VERSION,
    READINESS_STAGES,
    assess_annotation_bundle,
    assess_temporal_annotation_readiness,
    validate_governance_evidence,
)
from data_engineering.cli import main
from data_engineering.temporal_annotations import (
    ANNOTATION_SCHEMA,
    ANNOTATION_SCHEMA_VERSION,
    AnnotationMappingError,
    AnnotationValidationError,
    TemporalInterval,
    compare_annotation_sets,
    interval_iou,
    map_intervals_to_sampled_frames,
    summarize_annotation_quality,
    temporal_interval_iou,
    validate_annotation_document,
)
from data_engineering.temporal_leakage import (
    LeakageError,
    detect_annotation_leakage,
)

SHA = "a" * 64
_OPTIONAL_KEYS = {
    "identity_id",
    "dataset_origin",
    "fps",
    "frame_count",
    "label",
    "frame_width",
    "frame_height",
    "variable_frame_rate",
    "annotation_tool",
}


def _interval(**overrides):
    values = dict(
        interval_id="INT_0001",
        start_seconds=1.0,
        end_seconds=2.0,
        label="fake",
        annotation_source="human_annotation",
        evidence_reference="EVID_0001",
        uncertainty=0.1,
        review_status="approved",
    )
    values.update(overrides)
    return values


def _document(**overrides):
    values = dict(
        schema=ANNOTATION_SCHEMA,
        schema_version=ANNOTATION_SCHEMA_VERSION,
        annotation_id="ANN_0001",
        dataset_id="TEST_DATASET",
        source_video_id="VIDEO_0001",
        source_file_sha256=SHA,
        video_duration_seconds=10.0,
        frame_count=300,
        fps=30.0,
        timestamp_reference="original_video",
        annotation_source="human_annotation",
        annotator_id="ANNOTATOR_A",
        annotated_at="2026-12-09T00:00:00+00:00",
        granularity="segment",
        interval_convention="inclusive",
        review_status="approved",
        identity_id="SUBJECT_1",
        dataset_origin="TEST_DATASET",
        intervals=[_interval()],
    )
    for key, value in overrides.items():
        if value is None and key in _OPTIONAL_KEYS:
            values.pop(key, None)
        else:
            values[key] = value
    return values


def _annotation(annotation_id: str, **overrides):
    defaults = dict(annotation_id=annotation_id)
    defaults.update(overrides)
    return _document(**defaults)


def _governance_items(**overrides):
    items = {
        item_id: {"status": "VERIFIED", "reference": f"DOC_{item_id}"}
        for item_id in BASE_REQUIRED_ITEMS
    }
    items["retention"] = {"status": "VERIFIED", "reference": "DOC_retention"}
    items.update(overrides)
    return items


def _governance_document(**overrides):
    values = dict(
        schema=GOVERNANCE_SCHEMA,
        schema_version=GOVERNANCE_SCHEMA_VERSION,
        dataset_id="TEST_DATASET",
        items=_governance_items(),
    )
    values.update(overrides)
    return values


def _bundle(**overrides):
    values = dict(
        schema=ANNOTATION_BUNDLE_SCHEMA,
        dataset_id="TEST_DATASET",
        annotations=[_document()],
        governance=_governance_document(),
        splits={"train": ["ANN_0001"], "val": [], "test": []},
        group_policy="identity",
        experiment_gate={"status": "READY", "blockers": []},
    )
    values.update(overrides)
    return values


def _codes(result):
    return {finding.code for finding in result.findings}


def _stage_statuses(report):
    return {stage.stage: stage.status for stage in report.stages}


# ---------------------------------------------------------------------------
# Schema
# ---------------------------------------------------------------------------


def test_valid_video_level_annotation():
    result = validate_annotation_document(
        _document(granularity="video", label="fake", intervals=[])
    )
    assert result.valid
    assert result.summary["granularity"] == "video"
    assert result.summary["interval_count"] == 0


def test_valid_segment_level_annotation():
    result = validate_annotation_document(_document())
    assert result.valid
    assert result.normalized is not None


def test_valid_frame_level_annotation():
    result = validate_annotation_document(
        _document(
            granularity="frame",
            intervals=[
                _interval(
                    start_seconds=1.0,
                    end_seconds=1.0,
                    start_frame=30,
                    end_frame=30,
                )
            ],
        )
    )
    assert result.valid


def test_unsupported_schema_version_is_rejected():
    result = validate_annotation_document(_document(schema_version="9.9"))
    assert not result.valid
    assert "unsupported_schema_version" in _codes(result)


def test_missing_required_fields_are_reported():
    document = _document()
    del document["annotation_id"]
    del document["source_video_id"]
    result = validate_annotation_document(document)
    assert not result.valid
    missing = {
        finding.field
        for finding in result.findings
        if finding.code == "missing_field"
    }
    assert {"annotation_id", "source_video_id"} <= missing


def test_incorrect_types_are_rejected_not_coerced():
    assert not validate_annotation_document(
        _document(video_duration_seconds="ten")
    ).valid
    assert not validate_annotation_document(_document(fps=-1)).valid
    assert not validate_annotation_document(_document(intervals="none")).valid
    assert not validate_annotation_document(
        _document(review_status="probably_fine")
    ).valid


def test_invalid_identifiers_are_rejected():
    for field, value in (
        ("annotation_id", "bad id!"),
        ("dataset_id", ""),
        ("source_video_id", " "),
    ):
        result = validate_annotation_document(_document(**{field: value}))
        assert not result.valid
        assert "invalid_identifier" in _codes(result)


# ---------------------------------------------------------------------------
# Temporal integrity
# ---------------------------------------------------------------------------


def test_negative_timestamps_are_rejected():
    result = validate_annotation_document(
        _document(intervals=[_interval(start_seconds=-1.0, end_seconds=1.0)])
    )
    assert not result.valid
    assert "negative_timestamp" in _codes(result)


def test_reversed_intervals_are_rejected_without_crashing():
    result = validate_annotation_document(
        _document(
            intervals=[
                _interval(
                    start_seconds=3.0,
                    end_seconds=1.0,
                    start_frame=90,
                    end_frame=30,
                )
            ]
        )
    )
    assert not result.valid
    assert "reversed_interval" in _codes(result)


def test_intervals_beyond_video_duration_are_rejected():
    result = validate_annotation_document(
        _document(intervals=[_interval(start_seconds=9.0, end_seconds=11.0)])
    )
    assert not result.valid
    assert "interval_exceeds_duration" in _codes(result)


def test_invalid_frame_indices_are_rejected():
    negative = validate_annotation_document(
        _document(
            intervals=[_interval(start_frame=-1, end_frame=10)]
        )
    )
    assert not negative.valid
    beyond = validate_annotation_document(
        _document(
            intervals=[_interval(start_frame=0, end_frame=400)]
        )
    )
    assert not beyond.valid
    assert "invalid_frame_index" in _codes(beyond)


def test_duplicate_intervals_are_rejected():
    result = validate_annotation_document(
        _document(
            intervals=[
                _interval(interval_id="INT_0001"),
                _interval(interval_id="INT_0002"),
            ]
        )
    )
    assert not result.valid
    assert "duplicate_interval" in _codes(result)


def test_duplicate_interval_ids_are_rejected():
    result = validate_annotation_document(
        _document(
            intervals=[
                _interval(interval_id="INT_0001"),
                _interval(
                    interval_id="INT_0001", start_seconds=3.0, end_seconds=4.0
                ),
            ]
        )
    )
    assert not result.valid
    assert "duplicate_interval_id" in _codes(result)


def test_permitted_overlap_is_not_an_error():
    result = validate_annotation_document(
        _document(
            intervals=[
                _interval(
                    interval_id="INT_0001",
                    start_seconds=1.0,
                    end_seconds=3.0,
                    manipulation_category="face_swap",
                ),
                _interval(
                    interval_id="INT_0002",
                    start_seconds=2.0,
                    end_seconds=4.0,
                    manipulation_category="face_swap",
                ),
            ]
        )
    )
    assert result.valid
    assert "permitted_overlap" in _codes(result)


def test_conflicting_overlap_requires_adjudication():
    result = validate_annotation_document(
        _document(
            intervals=[
                _interval(interval_id="INT_0001", label="fake"),
                _interval(interval_id="INT_0002", start_seconds=1.5, end_seconds=3.0, label="real"),
            ]
        )
    )
    assert not result.valid
    assert "conflicting_label_overlap" in _codes(result)


def test_variable_fps_is_handled_explicitly():
    result = validate_annotation_document(
        _document(
            fps=25.0,
            variable_frame_rate=True,
            intervals=[
                _interval(
                    start_seconds=1.0,
                    end_seconds=2.0,
                    start_frame=30,
                    end_frame=60,
                )
            ],
        )
    )
    assert result.valid
    assert "frame_timestamp_inconsistency" in _codes(result)


def test_inclusive_and_half_open_boundary_behavior():
    inclusive = validate_annotation_document(
        _document(intervals=[_interval(start_seconds=1.0, end_seconds=1.0)])
    )
    assert inclusive.valid
    half_open_single = validate_annotation_document(
        _document(
            interval_convention="half_open",
            intervals=[_interval(start_seconds=1.0, end_seconds=1.0)],
        )
    )
    assert not half_open_single.valid
    assert "empty_half_open_interval" in _codes(half_open_single)
    half_open_valid = validate_annotation_document(
        _document(
            interval_convention="half_open",
            intervals=[
                _interval(
                    start_seconds=1.0,
                    end_seconds=2.0,
                    start_frame=30,
                    end_frame=60,
                )
            ],
        )
    )
    assert half_open_valid.valid


def test_irregular_timestamp_intervals_are_accepted():
    result = validate_annotation_document(
        _document(
            intervals=[
                _interval(
                    interval_id="INT_0001", start_seconds=0.0, end_seconds=0.5
                ),
                _interval(
                    interval_id="INT_0002", start_seconds=0.7, end_seconds=3.3
                ),
                _interval(
                    interval_id="INT_0003", start_seconds=4.0, end_seconds=4.2
                ),
            ]
        )
    )
    assert result.valid


def test_video_granularity_cannot_invent_intervals():
    result = validate_annotation_document(
        _document(granularity="video", label="fake", intervals=[_interval()])
    )
    assert not result.valid
    assert "video_granularity_invented_intervals" in _codes(result)


def test_frame_granularity_requires_frame_indices():
    result = validate_annotation_document(_document(granularity="frame"))
    assert not result.valid
    assert "frame_granularity_requires_frame_indices" in _codes(result)


def test_timestamp_reference_must_be_original_video():
    result = validate_annotation_document(
        _document(timestamp_reference="clip_relative")
    )
    assert not result.valid
    assert "unsupported_timestamp_reference" in _codes(result)


def test_missing_uncertainty_can_be_required():
    document = _document(intervals=[_interval(uncertainty=None)])
    optional = validate_annotation_document(document)
    assert optional.valid
    assert "uncertainty_not_provided" in _codes(optional)
    required = validate_annotation_document(document, require_uncertainty=True)
    assert not required.valid
    assert "missing_uncertainty" in _codes(required)


def test_normalization_is_explicit_and_never_repairs():
    document = _document(
        intervals=[
            _interval(interval_id="INT_0002", start_seconds=3.0, end_seconds=4.0),
            _interval(interval_id="INT_0001", start_seconds=1.0, end_seconds=2.0),
        ]
    )
    result = validate_annotation_document(document)
    assert [item["interval_id"] for item in result.normalized["intervals"]] == [
        "INT_0001",
        "INT_0002",
    ]
    from data_engineering.temporal_annotations import normalize_annotation_document

    with pytest.raises(AnnotationValidationError):
        normalize_annotation_document(_document(schema_version="9.9"))


# ---------------------------------------------------------------------------
# Quality and review
# ---------------------------------------------------------------------------


def test_quality_reports_review_state_and_unresolved_ids():
    unreviewed = summarize_annotation_quality(
        _document(
            review_status="unreviewed",
            intervals=[_interval(review_status="ambiguous")],
        )
    )
    assert unreviewed["review_status_counts"]["unreviewed"] == 1
    assert unreviewed["unresolved_ids"] == ["INT_0001"]
    approved = summarize_annotation_quality(_document())
    assert approved["unresolved_ids"] == []
    rejected = summarize_annotation_quality(
        _document(intervals=[_interval(review_status="rejected")])
    )
    assert rejected["unresolved_ids"] == ["INT_0001"]


def test_quality_coverage_uses_declared_duration():
    summary = summarize_annotation_quality(
        _document(intervals=[_interval(start_seconds=2.0, end_seconds=4.0)])
    )
    assert summary["coverage_fraction"] == 0.2


def test_independent_annotation_comparison_is_deterministic():
    reference = (
        TemporalInterval("REF_1", 0.0, 2.0, "fake", start_frame=0, end_frame=20),
        TemporalInterval("REF_2", 4.0, 6.0, "real", start_frame=40, end_frame=60),
    )
    candidate = (
        TemporalInterval("CAND_1", 0.5, 2.5, "fake", start_frame=5, end_frame=25),
        TemporalInterval("CAND_3", 8.0, 9.0, "fake", start_frame=80, end_frame=90),
    )
    first = compare_annotation_sets(reference, candidate)
    second = compare_annotation_sets(reference, candidate)
    assert first.to_dict() == second.to_dict()
    assert first.matched_count == 1
    assert first.matches[0].reference_id == "REF_1"
    assert first.matches[0].candidate_id == "CAND_1"
    assert first.matches[0].label_match is True
    assert first.missing_reference_ids == ("REF_2",)
    assert first.extra_candidate_ids == ("CAND_3",)
    assert first.mean_matched_iou == pytest.approx(0.6)
    assert "not a model-performance metric" in first.claim_boundary


def test_interval_iou_is_well_defined():
    assert interval_iou(0.0, 2.0, 0.0, 2.0) == 1.0
    assert interval_iou(0.0, 1.0, 2.0, 3.0) == 0.0
    assert interval_iou(0.0, 2.0, 1.0, 3.0) == pytest.approx(1.0 / 3.0)
    assert interval_iou(1.0, 1.0, 1.0, 1.0) == 1.0
    assert interval_iou(1.0, 1.0, 0.5, 1.5) == 0.0
    with pytest.raises(ValueError):
        interval_iou(2.0, 1.0, 0.0, 1.0)


def test_mixed_interval_conventions_are_rejected():
    inclusive = TemporalInterval("A", 0.0, 1.0, "fake", interval_convention="inclusive")
    half_open = TemporalInterval("B", 0.0, 1.0, "fake", interval_convention="half_open")
    with pytest.raises(AnnotationMappingError):
        temporal_interval_iou(inclusive, half_open)


def test_ground_truth_mapping_uses_frame_indices():
    mapped = map_intervals_to_sampled_frames(
        _document(
            intervals=[
                _interval(
                    start_seconds=1.0,
                    end_seconds=2.0,
                    start_frame=30,
                    end_frame=60,
                )
            ]
        ),
        [0, 30, 45, 60, 90],
    )
    assert mapped.labels == (None, "fake", "fake", "fake", None)
    assert mapped.covered == (False, True, True, True, False)
    assert mapped.unannotated_frame_indices == (0, 90)


def test_ground_truth_mapping_handles_irregular_timestamps():
    document = _document(
        fps=None,
        intervals=[
            _interval(
                start_seconds=1.0, end_seconds=2.0, start_frame=None, end_frame=None
            )
        ],
    )
    mapped = map_intervals_to_sampled_frames(
        document,
        [5, 10, 15, 25],
        sampled_timestamps_seconds=[0.5, 1.2, 1.8, 2.5],
    )
    assert mapped.labels == (None, "fake", "fake", None)


def test_ground_truth_mapping_requires_adjudicated_intervals():
    conflicting = _document(
        intervals=[
            _interval(interval_id="INT_0001", start_seconds=1.0, end_seconds=3.0, label="fake"),
            _interval(interval_id="INT_0002", start_seconds=2.0, end_seconds=4.0, label="real"),
        ]
    )
    with pytest.raises(AnnotationMappingError):
        map_intervals_to_sampled_frames(conflicting, [30, 60, 90])
    unmappable = map_intervals_to_sampled_frames(
        _document(
            fps=None,
            intervals=[
                _interval(
                    start_seconds=1.0, end_seconds=2.0, start_frame=None, end_frame=None
                )
            ],
        ),
        [10],
    )
    assert unmappable.unmappable_interval_ids == ("INT_0001",)
    assert unmappable.labels == (None,)


# ---------------------------------------------------------------------------
# Governance
# ---------------------------------------------------------------------------


def test_valid_governance_evidence_passes():
    result = validate_governance_evidence(_governance_document())
    assert result.valid
    assert result.blocked_reasons == ()


def test_missing_licence_blocks():
    document = _governance_document()
    del document["items"]["licence"]
    result = validate_governance_evidence(document)
    assert not result.valid
    assert "missing:licence" in result.blocked_reasons


def test_missing_provenance_blocks():
    document = _governance_document()
    del document["items"]["file_provenance"]
    result = validate_governance_evidence(document)
    assert "missing:file_provenance" in result.blocked_reasons


def test_missing_consent_blocks_when_required():
    result = validate_governance_evidence(
        _governance_document(), requires_consent=True
    )
    assert "missing:consent" in result.blocked_reasons
    not_required = validate_governance_evidence(_governance_document())
    assert "missing:consent" not in not_required.blocked_reasons


def test_missing_authorization_blocks():
    document = _governance_document()
    del document["items"]["annotation_authorization"]
    result = validate_governance_evidence(document)
    assert "missing:annotation_authorization" in result.blocked_reasons


def test_restricted_licence_state_blocks():
    result = validate_governance_evidence(
        _governance_document(items=_governance_items(licence={"status": "NOT_APPLICABLE"}))
    )
    assert not result.valid
    assert "not_applicable:licence" in result.blocked_reasons


def test_explicitly_denied_access_blocks():
    result = validate_governance_evidence(
        _governance_document(items=_governance_items(access_approval={"status": "DENIED"}))
    )
    assert not result.valid
    assert "denied:access_approval" in result.blocked_reasons


def test_unknown_access_status_blocks():
    result = validate_governance_evidence(
        _governance_document(
            items=_governance_items(access_approval={"status": "UNVERIFIED"})
        )
    )
    assert not result.valid
    assert "unverified:access_approval" in result.blocked_reasons


def test_software_test_only_evidence_cannot_authorize_research():
    result = validate_governance_evidence(
        _governance_document(
            items=_governance_items(
                licence={
                    "status": "VERIFIED",
                    "reference": "SOFTWARE_TEST_FIXTURE_LICENCE",
                }
            )
        )
    )
    assert not result.valid
    assert "software_test_evidence:licence" in result.blocked_reasons


def test_research_eligibility_is_blocked_without_governance():
    annotation = validate_annotation_document(_document())
    report = assess_temporal_annotation_readiness(
        annotation_results=(annotation,),
        governance_result=None,
        leakage_report=None,
        experiment_gate=None,
    )
    statuses = _stage_statuses(report)
    assert report.overall_status == "BLOCKED"
    assert report.research_eligible is False
    assert statuses["A_SCHEMA_VALID"] == "PASSED"
    assert statuses["C_PROVENANCE_VERIFIED"] == "BLOCKED"
    assert statuses["G_LEAKAGE_SAFE"] == "BLOCKED"
    assert statuses["I_EXPERIMENT_READY"] == "BLOCKED"


# ---------------------------------------------------------------------------
# Leakage
# ---------------------------------------------------------------------------


def test_same_source_video_across_splits_blocks():
    report = detect_annotation_leakage(
        [_annotation("ANN_0001"), _annotation("ANN_0002")],
        splits={"train": ["ANN_0001"], "test": ["ANN_0002"]},
    )
    assert report.status == "BLOCKED"
    assert "source_video_across_splits" in {
        finding.code for finding in report.findings
    }
    assert report.split_ready is False


def test_same_identity_across_splits_blocks():
    report = detect_annotation_leakage(
        [
            _annotation("ANN_0001", source_video_id="VIDEO_0001"),
            _annotation("ANN_0002", source_video_id="VIDEO_0002"),
        ],
        splits={"train": ["ANN_0001"], "test": ["ANN_0002"]},
    )
    assert "identity_across_splits" in {
        finding.code for finding in report.findings
    }


def test_duplicate_file_hashes_across_splits_block():
    report = detect_annotation_leakage(
        [
            _annotation("ANN_0001", source_video_id="VIDEO_0001", identity_id="SUBJECT_1"),
            _annotation("ANN_0002", source_video_id="VIDEO_0002", identity_id="SUBJECT_2"),
        ],
        splits={"train": ["ANN_0001"], "test": ["ANN_0002"]},
    )
    codes = {finding.code for finding in report.findings}
    assert "duplicate_hash_across_splits" in codes
    assert "duplicate_hash_group" in codes


def test_unknown_identity_is_reported_not_treated_as_distinct():
    report = detect_annotation_leakage(
        [_annotation("ANN_0001", identity_id=None)],
        splits={"train": ["ANN_0001"]},
    )
    assert report.unknown_identity_annotation_ids == ("ANN_0001",)
    assert "unknown_identity_group" in {finding.code for finding in report.findings}
    assert report.status == "BLOCKED"
    assert report.split_ready is False
    allowed = detect_annotation_leakage(
        [_annotation("ANN_0001", identity_id=None)],
        splits={"train": ["ANN_0001"]},
        allow_unknown_groups=True,
    )
    assert allowed.unknown_identity_annotation_ids == ("ANN_0001",)
    assert allowed.status == "CLEAN"


def test_dataset_origin_conflicts_are_reported():
    report = detect_annotation_leakage(
        [
            _annotation("ANN_0001", dataset_origin="DATASET_A"),
            _annotation("ANN_0002", dataset_origin="DATASET_B"),
        ],
        splits={"train": ["ANN_0001"], "test": ["ANN_0002"]},
    )
    assert report.dataset_origin_conflicts == ("VIDEO_0001",)
    assert "dataset_origin_conflict" in {
        finding.code for finding in report.findings
    }


def test_group_aware_split_validation():
    with pytest.raises(LeakageError):
        detect_annotation_leakage(
            [_annotation("ANN_0001")],
            splits={"train": ["ANN_UNKNOWN"]},
        )
    multiple = detect_annotation_leakage(
        [_annotation("ANN_0001")],
        splits={"train": ["ANN_0001"], "test": ["ANN_0001"]},
    )
    assert "annotation_in_multiple_splits" in {
        finding.code for finding in multiple.findings
    }
    unassigned = detect_annotation_leakage(
        [_annotation("ANN_0001"), _annotation("ANN_0002", source_video_id="VIDEO_0002", identity_id="SUBJECT_2")],
        splits={"train": ["ANN_0001"], "test": []},
    )
    assert unassigned.unassigned_annotation_ids == ("ANN_0002",)
    assert unassigned.split_ready is False


def test_clean_group_aware_split_is_ready():
    report = detect_annotation_leakage(
        [
            _annotation(
                "ANN_0001",
                source_video_id="VIDEO_0001",
                identity_id="SUBJECT_1",
                source_file_sha256="a" * 64,
            ),
            _annotation(
                "ANN_0002",
                source_video_id="VIDEO_0002",
                identity_id="SUBJECT_2",
                source_file_sha256="b" * 64,
            ),
        ],
        splits={"train": ["ANN_0001"], "test": ["ANN_0002"]},
    )
    assert report.status == "CLEAN"
    assert report.split_ready is True
    assert report.findings == ()


# ---------------------------------------------------------------------------
# Readiness gates
# ---------------------------------------------------------------------------


def test_all_stages_can_pass_only_with_every_evidence():
    annotation = validate_annotation_document(_document())
    governance = validate_governance_evidence(_governance_document())
    leakage = detect_annotation_leakage(
        [_document()], splits={"train": ["ANN_0001"], "val": [], "test": []}
    )
    report = assess_temporal_annotation_readiness(
        annotation_results=(annotation,),
        governance_result=governance,
        leakage_report=leakage,
        experiment_gate={"status": "READY", "blockers": []},
    )
    statuses = _stage_statuses(report)
    assert set(statuses) == set(READINESS_STAGES)
    assert all(status == "PASSED" for status in statuses.values())
    assert report.overall_status == "READY"
    assert report.research_eligible is True


def test_schema_valid_alone_is_not_research_eligible():
    annotation = validate_annotation_document(_document())
    report = assess_temporal_annotation_readiness(
        annotation_results=(annotation,),
        governance_result=None,
        leakage_report=None,
        experiment_gate=None,
    )
    assert _stage_statuses(report)["A_SCHEMA_VALID"] == "PASSED"
    assert report.research_eligible is False


def test_unapproved_review_blocks_stage_f():
    for status in ("unreviewed", "rejected", "ambiguous", "requires_adjudication"):
        annotation = validate_annotation_document(
            _document(review_status=status, intervals=[_interval(review_status=status)])
        )
        report = assess_temporal_annotation_readiness(
            annotation_results=(annotation,),
            governance_result=validate_governance_evidence(_governance_document()),
            leakage_report=detect_annotation_leakage(
                [_document(review_status=status)],
                splits={"train": ["ANN_0001"]},
            ),
            experiment_gate={"status": "READY"},
        )
        assert _stage_statuses(report)["F_ANNOTATION_REVIEWED"] == "BLOCKED"
        assert report.research_eligible is False


def test_blocked_experiment_gate_blocks_stage_i():
    annotation = validate_annotation_document(_document())
    governance = validate_governance_evidence(_governance_document())
    leakage = detect_annotation_leakage(
        [_document()], splits={"train": ["ANN_0001"]}
    )
    report = assess_temporal_annotation_readiness(
        annotation_results=(annotation,),
        governance_result=governance,
        leakage_report=leakage,
        experiment_gate={"status": "BLOCKED", "blockers": ["no authorization"]},
    )
    assert _stage_statuses(report)["I_EXPERIMENT_READY"] == "BLOCKED"
    assert report.overall_status == "BLOCKED"


def test_missing_experiment_gate_blocks_stage_i():
    annotation = validate_annotation_document(_document())
    report = assess_temporal_annotation_readiness(
        annotation_results=(annotation,),
        governance_result=validate_governance_evidence(_governance_document()),
        leakage_report=detect_annotation_leakage(
            [_document()], splits={"train": ["ANN_0001"]}
        ),
        experiment_gate=None,
    )
    assert _stage_statuses(report)["I_EXPERIMENT_READY"] == "BLOCKED"


def test_bundle_assessment_is_complete_and_blocked_without_authorization():
    ready = assess_annotation_bundle(_bundle())
    assert ready["schema"] == "indicdeepguard_temporal_annotation_readiness_v1"
    assert ready["readiness"]["overall_status"] == "READY"
    assert ready["governance"]["valid"] is True
    assert ready["leakage"]["split_ready"] is True

    blocked = assess_annotation_bundle(_bundle(experiment_gate=None))
    assert blocked["readiness"]["overall_status"] == "BLOCKED"
    assert blocked["readiness"]["research_eligible"] is False

    unlicensed = assess_annotation_bundle(
        _bundle(governance=_governance_document(items=_governance_items(licence={"status": "UNVERIFIED"})))
    )
    stages = {
        stage["stage"]: stage["status"] for stage in unlicensed["readiness"]["stages"]
    }
    assert stages["D_LICENCE_VERIFIED"] == "BLOCKED"


def test_bundle_structure_is_validated():
    with pytest.raises(ValueError):
        assess_annotation_bundle(_bundle(schema="wrong"))
    with pytest.raises(ValueError):
        assess_annotation_bundle(_bundle(annotations=[]))
    with pytest.raises(ValueError):
        assess_annotation_bundle(
            _bundle(annotations=[_document(source_video_id=None)])
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_annotation_validate(tmp_path: Path, capsys) -> None:
    valid = _write_json(tmp_path / "valid.json", _document())
    assert main(["annotation-validate", "--annotations", str(valid)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "VALID"
    invalid = _write_json(tmp_path / "invalid.json", _document(schema_version="9.9"))
    assert main(["annotation-validate", "--annotations", str(invalid)]) == 1
    payload = json.loads(capsys.readouterr().out)
    assert payload["status"] == "INVALID"


def test_cli_annotation_audit(tmp_path: Path, capsys) -> None:
    path = _write_json(tmp_path / "annotation.json", _document())
    assert main(["annotation-audit", "--annotations", str(path)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid_count"] == 1
    assert payload["quality"][0]["coverage_fraction"] == 0.1


def test_cli_annotation_readiness_and_output_protection(tmp_path: Path, capsys) -> None:
    bundle = _write_json(tmp_path / "bundle.json", _bundle())
    output = tmp_path / "report.json"
    assert (
        main(
            [
                "annotation-readiness",
                "--bundle",
                str(bundle),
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
                "annotation-readiness",
                "--bundle",
                str(bundle),
                "--output",
                str(output),
            ]
        )
        == 2
    )
    assert "DATASET TOOLING BLOCKED" in capsys.readouterr().out
    blocked_bundle = _write_json(
        tmp_path / "blocked.json", _bundle(experiment_gate=None)
    )
    assert (
        main(["annotation-readiness", "--bundle", str(blocked_bundle)]) == 2
    )


def test_cli_annotation_leakage(tmp_path: Path, capsys) -> None:
    bundle = _write_json(
        tmp_path / "bundle.json",
        _bundle(
            annotations=[
                _annotation("ANN_0001"),
                _annotation("ANN_0002"),
            ],
            splits={"train": ["ANN_0001"], "test": ["ANN_0002"]},
        ),
    )
    assert main(["annotation-leakage", "--bundle", str(bundle)]) == 2
    payload = json.loads(capsys.readouterr().out)
    assert payload["leakage"]["status"] == "BLOCKED"


def test_cli_help_is_available() -> None:
    for command in (
        "annotation-validate",
        "annotation-audit",
        "annotation-leakage",
        "annotation-readiness",
    ):
        with pytest.raises(SystemExit) as excinfo:
            main([command, "--help"])
        assert excinfo.value.code == 0


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------


def test_regression_manifest_and_registry_schemas():
    from data_engineering.manifest import SCHEMA_VERSION
    from data_engineering.registry import load_registry

    assert SCHEMA_VERSION == "1.0"
    assert load_registry()["registry_version"] == "2.0"


def test_regression_phase3c_experiment_gate_importable():
    from core.experiments.gate import ExperimentGateReport, check_experiment_gate

    assert callable(check_experiment_gate)
    assert ExperimentGateReport is not None


def test_regression_phase3g_adapters_importable():
    from data_engineering.adapters import get_adapter, list_adapters

    names = {entry["name"] for entry in list_adapters()}
    assert {"dfdc-preview", "forgerynet", "faceforensics++", "swecha"} <= names
    for name in ("dfdc-preview", "forgerynet", "faceforensics++", "swecha"):
        assert get_adapter(name) is not None


def test_regression_phase3h3_and_3h4_importable():
    from core.temporal import decode_suspicious_segments
    from pipelines.video_forensic_pipeline import analyze_video

    segments = decode_suspicious_segments([5.0, -5.0], frame_indices=[0, 4])
    assert segments[0].frame_indices == (0,)
    assert callable(analyze_video)
