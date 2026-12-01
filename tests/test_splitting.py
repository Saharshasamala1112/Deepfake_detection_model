import copy

import pytest

from data_engineering.manifest import UNKNOWN
from data_engineering.splitting import (
    SplitError,
    class_distribution,
    detect_split_overlaps,
    find_duplicate_hashes,
    split_manifest,
)


def test_split_is_reproducible_group_aware_and_balanced(synthetic_manifest):
    _, records = synthetic_manifest

    first = split_manifest(records, ratios=(0.5, 0.25, 0.25), seed=17, group_policy="identity")
    second = split_manifest(records, ratios=(0.5, 0.25, 0.25), seed=17, group_policy="identity")

    assert first.to_dict()["sample_ids"] == second.to_dict()["sample_ids"]
    assert sum(len(items) for items in first.splits.values()) == len(records)
    assert all(first.splits[name] for name in ("train", "val", "test"))

    overlaps = detect_split_overlaps(first.splits)
    assert not [item for item in overlaps if item["field"] in {"identity_id", "speaker_id", "source_video_id", "file_hash"}]

    distribution = class_distribution(first.splits)
    for counts in distribution.values():
        assert counts["unknown"] == 0
        assert counts["real"] > 0 and counts["fake"] > 0


def test_identity_leakage_is_detected(synthetic_manifest):
    _, records = synthetic_manifest
    train = records[:2]
    val = [copy.deepcopy(records[2]), copy.deepcopy(records[3])]
    val[0]["identity_id"] = train[0]["identity_id"]
    val[0]["sample_id"] = "SYN_LEAK_IDENTITY"
    val[0]["file_hash"] = "c" * 64

    warnings = detect_split_overlaps({"train": train, "val": val, "test": records[4:6]})
    assert any(item["field"] == "identity_id" for item in warnings)


def test_speaker_leakage_is_detected(synthetic_manifest):
    _, records = synthetic_manifest
    train = records[:2]
    val = [copy.deepcopy(records[2])]
    val[0]["speaker_id"] = train[0]["speaker_id"]
    val[0]["sample_id"] = "SYN_LEAK_SPEAKER"
    val[0]["file_hash"] = "d" * 64

    warnings = detect_split_overlaps({"train": train, "val": val, "test": records[4:6]})
    assert any(item["field"] == "speaker_id" for item in warnings)


def test_source_video_leakage_is_detected(synthetic_manifest):
    _, records = synthetic_manifest
    train = records[:2]
    val = [copy.deepcopy(records[2])]
    val[0]["metadata"]["source_video_id"] = train[0]["metadata"]["source_video_id"]
    val[0]["sample_id"] = "SYN_LEAK_SOURCE"
    val[0]["file_hash"] = "e" * 64

    warnings = detect_split_overlaps({"train": train, "val": val, "test": records[4:6]})
    assert any(item["field"] == "source_video_id" for item in warnings)


def test_missing_group_metadata_blocks_identity_policy(synthetic_manifest):
    _, records = synthetic_manifest
    records = [dict(record, identity_id=UNKNOWN) for record in records]
    with pytest.raises(SplitError, match="requires explicit group metadata"):
        split_manifest(records, group_policy="identity")


def test_unknown_labels_block_splitting(synthetic_manifest):
    _, records = synthetic_manifest
    records = [dict(record, label=UNKNOWN) for record in records]
    with pytest.raises(SplitError, match="UNKNOWN labels"):
        split_manifest(records, group_policy="identity")


def test_duplicate_hash_is_detected_and_kept_in_one_split(synthetic_manifest):
    _, records = synthetic_manifest
    duplicate = copy.deepcopy(records[0])
    duplicate["sample_id"] = "SYN_DUPLICATE"
    records.append(duplicate)

    assert "SYN_DUPLICATE" in list(find_duplicate_hashes(records).values())[0]
    plan = split_manifest(records, ratios=(0.5, 0.25, 0.25), seed=3, group_policy="identity")
    assert plan.report["duplicate_hashes"]
    locations = {
        split_name
        for split_name, split_records in plan.splits.items()
        if any(record["sample_id"] in {"SYN_I01_REAL", "SYN_DUPLICATE"} for record in split_records)
    }
    assert len(locations) == 1


def test_none_policy_is_explicit_and_warns(synthetic_manifest):
    _, records = synthetic_manifest
    plan = split_manifest(records, group_policy="none", seed=5)
    assert any("NOT prevented" in warning for warning in plan.report["warnings"])


def test_invalid_group_policy_is_rejected(synthetic_manifest):
    _, records = synthetic_manifest
    with pytest.raises(SplitError, match="Unknown group_policy"):
        split_manifest(records, group_policy="magic")
