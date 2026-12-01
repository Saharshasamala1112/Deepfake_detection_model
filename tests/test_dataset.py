from pathlib import Path

import pytest

from core.dataset import DeepfakeDataset, ManifestImageDataset
from data_engineering.manifest import read_manifest


def test_dataset_labels_and_class_counts(tiny_dataset):
    dataset = DeepfakeDataset(tiny_dataset / "train")
    assert len(dataset) == 4
    assert dataset.class_counts() == {"real": 2, "fake": 2}

    labels = {label for _, label in dataset.samples}
    assert labels == {0, 1}

    image, label = dataset[0]
    assert tuple(image.shape) == (3, 128, 128)
    assert label in (0, 1)


def test_dataset_reports_missing_folders(tmp_path):
    with pytest.raises(FileNotFoundError):
        DeepfakeDataset(tmp_path / "missing")


def test_manifest_dataset_uses_explicit_labels_and_paths():
    root = Path(__file__).resolve().parents[1] / "examples"
    records = read_manifest(root / "synthetic_manifest.jsonl")
    dataset = ManifestImageDataset(records, base_dir=root)

    assert len(dataset) == 12
    assert dataset.class_counts() == {"real": 6, "fake": 6}
    image, label = dataset[0]
    assert tuple(image.shape) == (3, 128, 128)
    assert label in (0, 1)


def test_manifest_dataset_rejects_unknown_label(tmp_path):
    root, records = tmp_path, []
    record = {
        "schema_version": "1.0",
        "sample_id": "SYN_UNKNOWN",
        "file_path": "x.png",
        "modality": "image",
        "label": "UNKNOWN",
        "manipulation_type": "UNKNOWN",
        "dataset_source": "SYNTHETIC_TEST_FIXTURE",
        "original_source_id": "SRC_001",
        "identity_id": "UNKNOWN",
        "speaker_id": "NOT_APPLICABLE",
        "language": "UNKNOWN",
        "dialect": "UNKNOWN",
        "license": "UNKNOWN",
        "consent_status": "NOT_APPLICABLE",
        "collection_source": "GENERATED_FOR_TESTS",
        "split_group": "GROUP_001",
        "file_hash": "a" * 64,
        "metadata": {},
    }
    with pytest.raises(ValueError, match="non-real/fake labels"):
        ManifestImageDataset([record], base_dir=root)
