"""Phase 2 software checks. All fixtures are synthetic and local."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from core.dataset import ManifestImageDataset
from data_engineering.governance import validate_governance
from data_engineering.manifest import UNKNOWN, compute_file_hash
from data_engineering.protocols import (
    ProtocolError,
    prepare_split_scenario,
    validate_audio_video_pairs,
)
from data_engineering.readiness import check_manifest_loader_inputs, training_readiness_report
from data_engineering.registry import RegistryError, get_entry, load_registry
from data_engineering.research_report import build_research_readiness_report

EXTERNAL_DATASETS = (
    "faceforensics++",
    "celeb-df-v2",
    "dfdc",
    "dfdc-preview",
    "deeperforensics-1.0",
    "wilddeepfake",
    "forgerynet",
    "asvspoof-2019",
    "asvspoof-2021",
    "wavefake",
    "fakeavceleb",
    "lav-df",
    "swecha-corpus",
    "telugu-speech-resources",
)


def _identity_number(record: dict) -> int:
    return int(str(record["sample_id"]).split("_I")[1][:2])


def test_registry_is_valid_and_external_entries_are_blocked():
    registry = load_registry()
    statuses = {entry["id"]: entry["status"] for entry in registry["datasets"]}

    assert registry["registry_version"] == "2.0"
    assert statuses["synthetic_test_fixture"] == "IMPLEMENTED AND TESTED"
    assert all(statuses[name] == "BLOCKED" for name in EXTERNAL_DATASETS)
    assert all(entry["licence"]["accepted"] is False for entry in registry["datasets"])
    assert all(entry["status"] in registry["status_vocabulary"] for entry in registry["datasets"])
    assert get_entry(registry, "swecha-corpus")["research_use"]["allowed"] is False


def test_registry_rejects_an_invalid_final_status(tmp_path: Path):
    path = tmp_path / "bad_registry.json"
    payload = load_registry()
    payload["datasets"][0]["status"] = "PROBABLY_READY"
    path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(RegistryError, match="not an allowed final status"):
        load_registry(path)


def test_governance_marks_synthetic_fixtures_technical_only(synthetic_manifest):
    base, records = synthetic_manifest
    report = validate_governance(records, base_dir=base)

    assert report["analysis_status"] == "COMPLETED"
    assert report["research_readiness_status"] == "BLOCKED"
    assert report["counts"]["technically_valid"] == len(records)
    assert report["counts"]["research_eligible"] == 0
    assert report["rejected_ids"] == []
    assert all("software-test fixtures" in value[0] for value in report["reasons"].values())


def test_governance_detects_licence_consent_provenance_and_hash_issues(synthetic_manifest):
    base, records = synthetic_manifest
    records = copy.deepcopy(records[:6])
    records[0]["license"] = UNKNOWN
    records[1]["consent_status"] = "PENDING"
    records[2]["consent_status"] = "NOT_CONSENTED"
    records[3]["dataset_source"] = UNKNOWN
    records[4]["file_hash"] = "a" * 64

    report = validate_governance(records, base_dir=base)
    classification = report["primary_classification"]

    assert classification[records[0]["sample_id"]] == "licence_review"
    assert classification[records[1]["sample_id"]] == "consent_review"
    assert classification[records[2]["sample_id"]] == "rejected"
    assert classification[records[3]["sample_id"]] == "licence_review"
    assert classification[records[4]["sample_id"]] == "rejected"
    assert "missing_provenance" in report["reasons"][records[3]["sample_id"]]
    assert "hash_mismatch" in report["reasons"][records[4]["sample_id"]]


def test_governance_does_not_copy_raw_personal_values(synthetic_manifest):
    base, records = synthetic_manifest
    records = copy.deepcopy(records[:2])
    records[0]["metadata"]["full_name"] = "RAW_PERSONAL_NAME_XYZ"

    report = validate_governance(records, base_dir=base)
    serialized = json.dumps(report)

    assert "RAW_PERSONAL_NAME_XYZ" not in serialized
    assert "metadata" in report["reasons"][records[0]["sample_id"]][0]


def test_swecha_policy_block_propagates_to_governance(synthetic_manifest):
    base, records = synthetic_manifest
    record = copy.deepcopy(records[0])
    record["sample_id"] = "SWECHA_TEST_FAKE"
    record["dataset_source"] = "SWECHA_COMMUNITY_CONTRIBUTION"
    record["consent_status"] = "CONSENTED"
    record["license"] = "SWECHA-TERMS-TEST"
    record["label"] = "fake"
    record["manipulation_type"] = "ANNOTATED_TRANSFORMATION"
    record["metadata"] = {"synthetic": True, "source_video_id": "VID_SWECHA_TEST"}

    report = validate_governance([record], base_dir=base)

    assert report["swecha_policy"]["status"] == "BLOCKED"
    assert report["primary_classification"][record["sample_id"]] == "rejected"
    assert any("ANNOTATED_FAKE" in reason for reason in report["reasons"][record["sample_id"]])


def test_in_domain_protocol_is_group_disjoint_and_reproducible(synthetic_manifest):
    _, records = synthetic_manifest
    first = prepare_split_scenario(records, scenario="in_domain", seed=11)
    second = prepare_split_scenario(records, scenario="in_domain", seed=11)

    assert first["status"] == "COMPLETED"
    assert first["sample_ids"] == second["sample_ids"]
    assert sum(first["split_counts"].values()) == len(records)
    assert not [
        item for item in first["overlap_warnings"] if item["field"] in {"identity_id", "file_hash"}
    ]


def test_cross_dataset_protocol_requires_and_enforces_source_holdout(synthetic_manifest):
    _, records = synthetic_manifest
    records = copy.deepcopy(records)
    for record in records:
        if _identity_number(record) >= 5:
            record["dataset_source"] = "SECOND_SYNTHETIC_FIXTURE"

    report = prepare_split_scenario(
        records, scenario="cross_dataset", seed=7, ratios=(0.5, 0.25, 0.25)
    )

    assert report["status"] == "COMPLETED"
    assert report["holdout_dataset_source"] in {
        "SYNTHETIC_TEST_FIXTURE",
        "SECOND_SYNTHETIC_FIXTURE",
    }
    train_sources = {
        str(record["dataset_source"])
        for name in ("train", "val")
        for record in _records_for_ids(records, report["sample_ids"][name])
    }
    test_sources = {
        str(record["dataset_source"])
        for record in _records_for_ids(records, report["sample_ids"]["test"])
    }
    assert not train_sources & test_sources
    assert not [item for item in report["overlap_warnings"] if item["field"] == "file_hash"]


def _records_for_ids(records, sample_ids):
    wanted = set(sample_ids)
    return [record for record in records if record["sample_id"] in wanted]


def test_cross_dataset_protocol_blocks_single_source(synthetic_manifest):
    _, records = synthetic_manifest
    report = prepare_split_scenario(records, scenario="cross_dataset")

    assert report["status"] == "BLOCKED"
    assert any("two explicit dataset_source" in item for item in report["blockers"])


def test_cross_manipulation_protocol_holds_out_explicit_type(synthetic_manifest):
    _, records = synthetic_manifest
    records = copy.deepcopy(records)
    for record in records:
        if record["label"] == "fake" and _identity_number(record) % 2 == 0:
            record["manipulation_type"] = "SYNTHETIC_PATTERN_B"

    report = prepare_split_scenario(
        records, scenario="cross_manipulation", seed=3, ratios=(0.5, 0.25, 0.25)
    )

    assert report["status"] == "COMPLETED"
    assert report["holdout_manipulation_type"] == "SYNTHETIC_PATTERN_B"
    training_ids = report["sample_ids"]["train"] + report["sample_ids"]["val"]
    assert not any(
        record["manipulation_type"] == "SYNTHETIC_PATTERN_B"
        for record in _records_for_ids(records, training_ids)
    )
    assert not [
        item for item in report["overlap_warnings"] if item["field"] in {"identity_id", "file_hash"}
    ]


def test_speaker_disjoint_audio_protocol_and_telugu_filter(synthetic_manifest):
    _, records = synthetic_manifest
    audio_records = copy.deepcopy(records)
    for record in audio_records:
        record["modality"] = "audio"

    audio_report = prepare_split_scenario(audio_records, scenario="speaker_disjoint_audio", seed=5)
    assert audio_report["status"] == "COMPLETED"
    assert not [
        item for item in audio_report["overlap_warnings"] if item["field"] == "speaker_id"
    ]

    telugu = copy.deepcopy(records)
    telugu[0]["language"] = "en"
    telugu_report = prepare_split_scenario(telugu, scenario="telugu_holdout", seed=5)
    assert telugu_report["status"] == "COMPLETED"
    assert telugu_report["metrics"] is None
    assert any(item["sample_id"] == telugu[0]["sample_id"] for item in telugu_report["excluded"])

    no_telugu = copy.deepcopy(records)
    for record in no_telugu:
        record["language"] = "en"
    blocked = prepare_split_scenario(no_telugu, scenario="telugu_holdout")
    assert blocked["status"] == "BLOCKED"


def test_audio_video_pair_integrity_detects_mismatch_and_accepts_explicit_pair(synthetic_manifest, tmp_path):
    base, records = synthetic_manifest
    source_record = records[0]
    audio_path = base / "synthetic_audio.wav"
    video_path = base / "synthetic_video.mp4"
    audio_path.write_bytes(b"synthetic audio fixture")
    video_path.write_bytes(b"synthetic video fixture")

    audio = copy.deepcopy(source_record)
    video = copy.deepcopy(source_record)
    audio["sample_id"] = "AV_TEST_AUDIO"
    video["sample_id"] = "AV_TEST_VIDEO"
    audio["modality"] = "audio"
    video["modality"] = "video"
    audio["metadata"] = {
        "av_pair_id": "AV_TEST_PAIR",
        "audio_path": "synthetic_audio.wav",
        "video_path": "synthetic_video.mp4",
    }
    video["metadata"] = copy.deepcopy(audio["metadata"])

    bad_video = copy.deepcopy(video)
    bad_video["label"] = "fake"
    bad_video["manipulation_type"] = "ANNOTATED_TRANSFORMATION"
    bad = validate_audio_video_pairs([audio, bad_video], base_dir=base)
    assert bad["status"] == "BLOCKED"
    assert any("mismatched fields" in item for item in bad["errors"])

    good = validate_audio_video_pairs([audio, video], base_dir=base)
    assert good["status"] == "COMPLETED"
    assert good["pair_count"] == 1
    assert good["metrics"] is None

    scenario = prepare_split_scenario(
        [audio, video], scenario="audio_video_pair_integrity", base_dir=base
    )
    assert scenario["status"] == "COMPLETED"
    assert scenario["pair_integrity"]["pair_count"] == 1


def test_pair_integrity_without_pairs_is_blocked(synthetic_manifest):
    _, records = synthetic_manifest
    report = validate_audio_video_pairs(records[:2], check_files=False)

    assert report["status"] == "BLOCKED"
    assert report["pair_count"] == 0
    assert any("No explicit audio-video pairs" in item for item in report["errors"])


def test_training_readiness_checks_inputs_and_does_not_touch_checkpoints(synthetic_manifest):
    base, records = synthetic_manifest
    checkpoint_paths = [Path("best_model.pth"), Path("training/model.pth")]
    before = {str(path): compute_file_hash(path) for path in checkpoint_paths if path.is_file()}

    inputs = check_manifest_loader_inputs(records, base_dir=base)
    report = training_readiness_report(records, base_dir=base)

    assert inputs["status"] == "COMPLETED"
    assert report["phase_2_training_run"] == "NOT IMPLEMENTED"
    assert report["real_dataset_training"] == "BLOCKED"
    assert report["components"]["audio_model"] == "NOT IMPLEMENTED"
    assert report["components"]["multimodal_fusion"] == "NOT IMPLEMENTED"
    assert {str(path): compute_file_hash(path) for path in checkpoint_paths if path.is_file()} == before


def test_manifest_loader_smoke_does_not_optimize(synthetic_manifest):
    from torch.utils.data import DataLoader

    base, records = synthetic_manifest
    dataset = ManifestImageDataset(records, base_dir=base, verify_hash=True)
    batch = next(iter(DataLoader(dataset, batch_size=2)))

    assert dataset.class_counts() == {"real": 8, "fake": 8}
    assert batch[0].shape[0] == 2


def test_protocol_error_handling_is_explicit(synthetic_manifest):
    _, records = synthetic_manifest
    with pytest.raises(ProtocolError, match="Unknown scenario"):
        prepare_split_scenario(records, scenario="magic")
    with pytest.raises(KeyError, match="Unknown registry dataset id"):
        get_entry(load_registry(), "not-a-dataset")


def test_consolidated_research_report_is_blocked_reproducible_and_claim_free(synthetic_manifest):
    base, records = synthetic_manifest
    first = build_research_readiness_report(records, base_dir=base, seed=17)
    second = build_research_readiness_report(records, base_dir=base, seed=17)

    assert first["status"] == "BLOCKED"
    assert first["research_claims_allowed"] is False
    assert first["governance"]["counts"]["research_eligible"] == 0
    assert first["registry"]["status_counts"] == {
        "BLOCKED": len(EXTERNAL_DATASETS),
        "IMPLEMENTED AND TESTED": 1,
    }
    assert set(first["scenario_reports"]) == {
        "in_domain",
        "cross_dataset",
        "cross_manipulation",
        "telugu_holdout",
        "speaker_disjoint_audio",
        "audio_video_pair_integrity",
    }
    assert all(report["metrics"] is None for report in first["scenario_reports"].values())
    assert first["scenario_reports"] == second["scenario_reports"]
    assert first["training_readiness"]["phase_2_training_run"] == "NOT IMPLEMENTED"
    assert first["blockers"] == second["blockers"]

    with pytest.raises(ValueError, match="Unknown research scenarios"):
        build_research_readiness_report(records, scenarios=["magic"])
