import copy

from data_engineering.swecha import (
    ANNOTATED_FAKE,
    ANNOTATED_REAL,
    build_telugu_evaluation_protocol,
    validate_swecha_records,
)


def swecha_record(base, *, label="real", **updates):
    record = copy.deepcopy(base)
    record.update(
        dataset_source="SWECHA_COMMUNITY_CONTRIBUTION",
        consent_status="CONSENTED",
        license="SWECHA-TERMS-TEST",
        language="te",
        label=label,
        manipulation_type="NOT_APPLICABLE" if label == "real" else "SYNTHETIC_PATTERN",
        metadata={
            "synthetic": True,
            "source_video_id": "VID_SYN_01",
            "swecha_manipulation_label": ANNOTATED_REAL if label == "real" else ANNOTATED_FAKE,
        },
    )
    record.update(updates)
    return record


def test_authentic_swecha_record_is_eligible(synthetic_manifest):
    record = swecha_record(synthetic_manifest[1][0])
    result = validate_swecha_records([record])
    assert result["status"] == "COMPLETED"
    assert result["eligible_sample_ids"] == [record["sample_id"]]


def test_fake_swecha_record_without_explicit_annotation_is_blocked(synthetic_manifest):
    record = swecha_record(synthetic_manifest[1][0], label="fake")
    record["metadata"].pop("swecha_manipulation_label")
    result = validate_swecha_records([record])
    assert result["status"] == "BLOCKED"
    assert "ANNOTATED_FAKE" in result["blocked"][0]["reason"]


def test_synthetic_voice_flag_is_blocked(synthetic_manifest):
    record = swecha_record(synthetic_manifest[1][0])
    record["metadata"]["synthetic_voice_clone"] = True
    result = validate_swecha_records([record])
    assert result["status"] == "BLOCKED"
    assert "synthetic identity/voice" in result["blocked"][0]["reason"]


def test_missing_consent_blocks_swecha_record(synthetic_manifest):
    record = swecha_record(synthetic_manifest[1][0], consent_status="UNKNOWN")
    result = validate_swecha_records([record])
    assert result["status"] == "BLOCKED"
    assert "CONSENTED" in result["blocked"][0]["reason"]


def test_telugu_protocol_is_separate_and_does_not_fabricate_metrics(synthetic_manifest):
    telugu = swecha_record(synthetic_manifest[1][0])
    other_language = swecha_record(synthetic_manifest[1][1], language="en")

    protocol = build_telugu_evaluation_protocol([telugu, other_language])

    assert protocol["language"] == "te"
    assert protocol["eligible_sample_ids"] == [telugu["sample_id"]]
    assert any(item["sample_id"] == other_language["sample_id"] for item in protocol["excluded"])
    assert protocol["metrics"] is None
    assert "metrics_note" in protocol


def test_telugu_protocol_reports_group_overlap(synthetic_manifest):
    first = swecha_record(synthetic_manifest[1][0])
    second = swecha_record(synthetic_manifest[1][1])
    second["identity_id"] = first["identity_id"]
    second["sample_id"] = "SYN_TELUGU_LEAK"
    second["file_hash"] = "f" * 64
    second["metadata"]["source_video_id"] = "VID_OTHER"

    protocol = build_telugu_evaluation_protocol(
        [first, second],
        split_plan={"train": [first], "val": [second]},
    )

    assert any(item["field"] == "identity_id" for item in protocol["split_overlaps"])
