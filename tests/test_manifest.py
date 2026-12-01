from pathlib import Path

import pytest

from data_engineering.manifest import (
    SCHEMA_VERSION,
    ManifestValidationError,
    load_manifest,
    read_manifest,
    validate_record,
    validate_records,
    write_manifest,
)


def base_record(sample_id: str = "SYN_001", file_path: str = "sample.png") -> dict:
    return {
        "schema_version": SCHEMA_VERSION,
        "sample_id": sample_id,
        "file_path": file_path,
        "modality": "image",
        "label": "real",
        "manipulation_type": "NOT_APPLICABLE",
        "dataset_source": "SYNTHETIC_TEST_FIXTURE",
        "original_source_id": "SRC_001",
        "identity_id": "ID_001",
        "speaker_id": "NOT_APPLICABLE",
        "language": "te",
        "dialect": "UNKNOWN",
        "license": "CC0-1.0-TEST-FIXTURE",
        "consent_status": "NOT_APPLICABLE",
        "collection_source": "GENERATED_FOR_TESTS",
        "split_group": "GROUP_001",
        "file_hash": "a" * 64,
        "metadata": {"synthetic": True},
    }


def test_validate_record_accepts_explicit_sentinels():
    record = base_record()
    record.update(
        identity_id="UNKNOWN",
        language="UNAVAILABLE",
        license="UNKNOWN",
        consent_status="UNKNOWN",
        file_hash="UNKNOWN",
    )
    assert validate_record(record)["sample_id"] == "SYN_001"


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("schema_version", "0.9"),
        ("modality", "speculation"),
        ("label", "probably_fake"),
        ("identity_id", "Saharsha's phone number"),
        ("language", "Telugu"),
        ("file_hash", "not-a-hash"),
        ("consent_status", "assumed"),
        ("metadata", {"full_name": "Raw PII"}),
    ],
)
def test_validate_record_rejects_invalid_values(field, value):
    record = base_record()
    record[field] = value
    with pytest.raises(ManifestValidationError):
        validate_record(record)


def test_validate_record_rejects_contradictory_label_and_manipulation():
    fake = base_record()
    fake.update(label="fake", manipulation_type="NOT_APPLICABLE")
    with pytest.raises(ManifestValidationError, match="fake label"):
        validate_record(fake)

    real = base_record()
    real["manipulation_type"] = "FACE_SWAP"
    with pytest.raises(ManifestValidationError, match="real samples"):
        validate_record(real)


def test_validate_records_rejects_duplicate_sample_ids():
    with pytest.raises(ManifestValidationError, match="Duplicate sample_id"):
        validate_records([base_record(), base_record()])


def test_write_read_and_load_manifest_roundtrip(tmp_path: Path):
    path = tmp_path / "manifest.jsonl"
    (tmp_path / "sample.png").write_bytes(b"test")
    record = base_record()
    record["file_hash"] = "b" * 64

    assert write_manifest([record], path) == path
    assert read_manifest(path) == [record]
    assert load_manifest(path) == [record]

    with pytest.raises(FileExistsError):
        write_manifest([record], path)


def test_load_manifest_reports_missing_referenced_files(tmp_path: Path):
    path = tmp_path / "manifest.jsonl"
    write_manifest([base_record()], path)
    with pytest.raises(FileNotFoundError, match="missing files"):
        load_manifest(path)
