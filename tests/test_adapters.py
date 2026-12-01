import json

from core.dataset import ManifestImageDataset
from data_engineering.adapters import (
    GenericFolderAdapter,
    get_adapter,
    list_adapters,
)
from data_engineering.manifest import read_manifest, write_manifest


def test_generic_folder_adapter_creates_valid_manifest_and_reports_missing_metadata(tiny_dataset, tmp_path):
    root = tiny_dataset / "train"
    adapter = GenericFolderAdapter(
        modality="image",
        dataset_source="SYNTHETIC_TEST_FIXTURE",
        consent_status="NOT_APPLICABLE",
    )

    assert adapter.detect(root)
    result = adapter.discover(root, base_dir=root)
    assert result.status == "COMPLETED"
    assert len(result.records) == 4
    assert {record["label"] for record in result.records} == {"real", "fake"}
    assert any("identity_id" in item for item in result.missing_metadata)

    manifest_path = write_manifest(result.records, tmp_path / "folder_manifest.jsonl")
    dataset = ManifestImageDataset(read_manifest(manifest_path), base_dir=root)
    assert dataset.class_counts() == {"real": 2, "fake": 2}


def test_generic_folder_adapter_reports_unsupported_formats(tiny_dataset):
    root = tiny_dataset / "train"
    (root / "real" / "notes.txt").write_text("not media", encoding="utf-8")
    result = GenericFolderAdapter().discover(root)
    assert any("notes.txt" in item for item in result.unsupported_formats)


def test_generic_folder_adapter_uses_only_explicit_annotations(tiny_dataset, tmp_path):
    root = tiny_dataset / "train"
    annotation_path = tmp_path / "annotations.jsonl"
    annotation_path.write_text(
        json.dumps(
            {
                "file_path": "real/real_0.png",
                "identity_id": "ID_ANNOTATED",
                "speaker_id": "NOT_APPLICABLE",
                "language": "te",
                "dialect": "SYNTHETIC",
                "manipulation_type": "NOT_APPLICABLE",
                "split_group": "GROUP_ANNOTATED",
                "metadata": {"synthetic": True, "source_video_id": "VID_ANNOTATED"},
            }
        )
        + "\n",
        encoding="utf-8",
    )

    result = GenericFolderAdapter(
        dataset_source="SYNTHETIC_TEST_FIXTURE",
        consent_status="NOT_APPLICABLE",
    ).discover(root, annotation_path=annotation_path)

    annotated = next(
        record for record in result.records if record["file_path"] == "real/real_0.png"
    )
    assert annotated["identity_id"] == "ID_ANNOTATED"
    assert annotated["language"] == "te"
    assert annotated["metadata"]["source_video_id"] == "VID_ANNOTATED"
    assert annotated["label"] == "real"


def test_unavailable_datasets_are_documented_and_blocked():
    names = [
        "faceforensics++",
        "celeb-df",
        "dfdc",
        "deeperforensics",
        "wilddeepfake",
        "forgerynet",
        "asvspoof",
        "wavefake",
        "fakeavceleb",
        "lav-df",
        "swecha",
    ]
    listed = {item["name"] for item in list_adapters()}
    assert set(names).issubset(listed)

    for name in names:
        adapter = get_adapter(name)
        result = adapter.discover(None)
        assert result.status == "BLOCKED"
        assert not result.records
        assert adapter.spec.expected_layout
        assert adapter.spec.required_metadata


def test_unknown_adapter_is_rejected():
    try:
        get_adapter("not-a-dataset")
    except KeyError as exc:
        assert "Unknown dataset adapter" in str(exc)
    else:
        raise AssertionError("Unknown adapter should raise KeyError")
