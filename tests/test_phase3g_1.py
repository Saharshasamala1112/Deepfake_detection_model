"""Phase 3G.1 synthetic-only FaceForensics++ onboarding tests.

Every video created here is a tiny locally generated software fixture. It is
not FaceForensics++ data, not research evidence and never leaves ``tmp_path``.
"""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch

from core.experiments.config import PREPROCESSING_PROFILE, VisualExperimentConfig
from core.experiments.gate import check_experiment_gate
from core.models import (
    UnsupportedArchitectureError,
    XceptionConfig,
    build_image_model,
    build_visual_model,
)
from core.training import PROTECTED_CHECKPOINTS, assert_writable_checkpoint_path
from data_engineering import (
    build_inventory,
    build_onboarding_audit,
    discover_dataset,
)
from data_engineering.adapters import get_adapter
from data_engineering.adapters import faceforensics as ff_module
from data_engineering.cli import build_parser
from data_engineering.manifest import (
    NOT_APPLICABLE,
    UNKNOWN,
    compute_file_hash,
    write_manifest,
)
from data_engineering.splitting import detect_split_overlaps, split_manifest
from data_engineering.video_frames import (
    FrameExtractionConfig,
    extract_frames,
)

VERSION = "synthetic_ff_v1"
SEQUENCES = ("00001", "00002", "00003", "00004")
FAKE_PAIRS = (
    ("00001", "00002"),
    ("00002", "00003"),
    ("00003", "00004"),
    ("00004", "00001"),
)


def _write_video(path: Path, *, tint: int, frames: int = 12) -> Path:
    """Write a tiny deterministic AVI/MJPG fixture video."""

    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (96, 64)
    )
    assert writer.isOpened(), f"could not open synthetic video writer for {path}"
    for index in range(frames):
        image = np.full((64, 96, 3), (tint + index * 11) % 256, dtype=np.uint8)
        writer.write(image)
    writer.release()
    assert path.is_file() and path.stat().st_size > 0
    return path


def _annotation(
    relative_path: str,
    *,
    target: str,
    source: str | None,
    fake: bool,
) -> dict[str, object]:
    """Build one explicit annotation; nothing is inferred from the file path."""

    return {
        "file_path": relative_path,
        "label": "fake" if fake else "real",
        "manipulation_type": "DEEPFAKES" if fake else NOT_APPLICABLE,
        "identity_id": f"FF_SYNTH_ID_{target}",
        "speaker_id": NOT_APPLICABLE,
        "language": UNKNOWN,
        "dialect": UNKNOWN,
        "license": "SYNTHETIC_TEST_ONLY",
        "consent_status": NOT_APPLICABLE,
        "collection_source": "SYNTHETIC_FIXTURE",
        "original_source_id": f"FF_SYNTH_{target}",
        "source_video_id": f"FF_SYNTH_VIDEO_{target}",
        "split_group": f"FF_SYNTH_GROUP_{target}",
        "dataset_version": VERSION,
        "annotation_provenance": "synthetic_test_fixture_only",
        "target_sequence_id": target,
        "metadata": {"fixture": True, "donor_sequence": source or NOT_APPLICABLE},
    }


@pytest.fixture
def synthetic_ff_root(tmp_path: Path) -> Path:
    """Create a recognized, fully annotated synthetic FaceForensics++ layout."""

    root = tmp_path / "FaceForensics++"
    original_dir = root / "original_sequences" / "youtube" / "c23" / "videos"
    manipulated_dir = root / "manipulated_sequences" / "Deepfakes" / "c23" / "videos"
    annotations: list[dict[str, object]] = []

    for tint, sequence in enumerate(SEQUENCES, start=1):
        relative = f"original_sequences/youtube/c23/videos/{sequence}.mp4"
        _write_video(original_dir / f"{sequence}.mp4", tint=tint * 20)
        annotations.append(
            _annotation(relative, target=sequence, source=None, fake=False)
        )

    for tint, (target, source) in enumerate(FAKE_PAIRS, start=5):
        filename = f"{target}_{source}.mp4"
        relative = f"manipulated_sequences/Deepfakes/c23/videos/{filename}"
        _write_video(manipulated_dir / filename, tint=tint * 20)
        annotations.append(
            _annotation(relative, target=target, source=source, fake=True)
        )

    annotation_path = tmp_path / "synthetic_annotations.jsonl"
    annotation_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in annotations),
        encoding="utf-8",
    )
    return root


@pytest.fixture
def synthetic_annotation_path(tmp_path: Path) -> Path:
    return tmp_path / "synthetic_annotations.jsonl"


@pytest.fixture
def synthetic_records(synthetic_ff_root: Path, synthetic_annotation_path: Path):
    result = get_adapter("faceforensics++").discover(
        synthetic_ff_root,
        annotation_path=synthetic_annotation_path,
        dataset_version=VERSION,
        media_subdir="videos",
        modality="video",
    )
    assert result.status == "COMPLETED", result.errors
    return result.records


def test_discovery_recognizes_only_explicit_layouts(
    synthetic_ff_root: Path, synthetic_annotation_path: Path, tmp_path: Path
) -> None:
    report = discover_dataset(synthetic_ff_root)
    assert report["status"] == "PRESENT"
    assert report["root"] == str(synthetic_ff_root.resolve())
    assert report["search_scope"] == (
        "explicit argument, environment variable and registry paths only"
    )

    nested = discover_dataset(synthetic_ff_root.parent)
    assert nested["status"] == "PRESENT"
    assert nested["root"] == str(synthetic_ff_root.resolve())

    adapter = get_adapter("faceforensics++")
    assert adapter.spec.name == "faceforensics++"
    assert "original_sequences" in adapter.spec.expected_layout
    assert "identity_id" in adapter.spec.required_metadata

    unknown = tmp_path / "unknown_layout"
    bad_method = (
        unknown
        / "manipulated_sequences"
        / "MysteryMethod"
        / "c23"
        / "videos"
        / "00001_00002.mp4"
    )
    _write_video(bad_method, tint=1)
    (unknown / "original_sequences").mkdir(parents=True, exist_ok=True)
    result = adapter.discover(
        unknown, annotation_path=synthetic_annotation_path, media_subdir="videos"
    )
    assert result.status == "BLOCKED"
    assert not result.records
    assert any("unknown manipulation method" in item for item in result.errors)


def test_missing_root_and_missing_annotations_are_blocked(
    synthetic_ff_root: Path,
    synthetic_annotation_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    adapter = get_adapter("faceforensics++")

    no_annotations = adapter.discover(synthetic_ff_root)
    assert no_annotations.status == "BLOCKED"
    assert no_annotations.records == []
    assert any("annotation file is required" in item for item in no_annotations.errors)

    monkeypatch.setenv(ff_module.ENV_ROOT, "")
    monkeypatch.setattr(ff_module, "load_registry", lambda: {"datasets": []})
    absent = adapter.discover(None, annotation_path=synthetic_annotation_path)
    assert absent.status == "BLOCKED"
    assert absent.records == []
    assert absent.details["discovery"]["status"] == "NOT_PRESENT"


def test_annotations_preserve_labels_sources_pairing_and_hashes(
    synthetic_ff_root: Path,
    synthetic_annotation_path: Path,
    synthetic_records: list[dict],
) -> None:
    by_path = {record["file_path"]: record for record in synthetic_records}
    assert len(by_path) == 8
    assert all(record["schema_version"] == "1.0" for record in synthetic_records)
    assert all(record["dataset_source"] == "FACEFORENSICS++" for record in synthetic_records)

    real = by_path["original_sequences/youtube/c23/videos/00001.mp4"]
    fake = by_path["manipulated_sequences/Deepfakes/c23/videos/00001_00002.mp4"]
    assert real["label"] == "real"
    assert real["manipulation_type"] == NOT_APPLICABLE
    assert real["identity_id"] == "FF_SYNTH_ID_00001"
    assert real["original_source_id"] == "FF_SYNTH_00001"
    assert real["metadata"]["target_sequence_id"] == "00001"
    assert real["metadata"]["source_video_id"] == "FF_SYNTH_VIDEO_00001"
    assert real["metadata"]["label_source"] == (
        "owner_annotation_cross_checked_with_official_layout"
    )

    assert fake["label"] == "fake"
    assert fake["manipulation_type"] == "DEEPFAKES"
    assert fake["identity_id"] == "FF_SYNTH_ID_00001"
    assert fake["original_source_id"] == "FF_SYNTH_00001"
    assert fake["metadata"]["target_sequence_id"] == "00001"
    assert fake["metadata"]["source_sequence_id"] == "00002"
    assert fake["metadata"]["source_video_id"] == "FF_SYNTH_VIDEO_00001"
    assert fake["metadata"]["sequence_role"] == "manipulated"

    for record in synthetic_records:
        assert record["file_hash"] == compute_file_hash(synthetic_ff_root / record["file_path"])

    original_ids = {record["original_source_id"] for record in synthetic_records}
    assert len(original_ids) == len(SEQUENCES)


def test_annotation_conflicts_are_rejected_instead_of_guessed(
    synthetic_ff_root: Path, tmp_path: Path
) -> None:
    annotations = json.loads(
        (tmp_path / "synthetic_annotations.jsonl").read_text(encoding="utf-8").splitlines()[0]
    )
    annotations["label"] = "fake"
    annotations["manipulation_type"] = "DEEPFAKES"
    conflicting = tmp_path / "conflicting.jsonl"
    conflicting.write_text(json.dumps(annotations) + "\n", encoding="utf-8")

    result = get_adapter("faceforensics++").discover(
        synthetic_ff_root,
        annotation_path=conflicting,
        dataset_version=VERSION,
        media_subdir="videos",
        modality="video",
    )
    assert result.status == "BLOCKED"
    assert any("conflicts with official layout role" in item for item in result.errors)
    assert result.records == []


def test_frames_are_deterministic_versioned_and_provenance_linked(
    synthetic_ff_root: Path, synthetic_records: list[dict], tmp_path: Path
) -> None:
    before_hashes = {
        record["sample_id"]: compute_file_hash(synthetic_ff_root / record["file_path"])
        for record in synthetic_records
    }
    config = FrameExtractionConfig(max_frames_per_video=3, version="synthetic_frame_v1")
    output_a = tmp_path / "frames_a"
    output_b = tmp_path / "frames_b"

    first = extract_frames(
        synthetic_records, config=config, output_dir=output_a, base_dir=synthetic_ff_root
    )
    second = extract_frames(
        synthetic_records, config=config, output_dir=output_b, base_dir=synthetic_ff_root
    )
    assert first.status == "COMPLETED"
    assert second.status == "COMPLETED"
    assert config.versioned_name() in str(first.report["versioned_output_dir"])
    assert first.report["config_hash"] == second.report["config_hash"]

    def keys(result):
        return {
            (item["metadata"]["source_sample_id"], item["metadata"]["frame_index"]): item
            for item in result.frames
        }

    first_frames = keys(first)
    second_frames = keys(second)
    assert first_frames.keys() == second_frames.keys()
    assert len(first_frames) == 24
    for key, frame in first_frames.items():
        replay = second_frames[key]
        assert frame["file_hash"] == replay["file_hash"]
        assert frame["label"] == replay["label"]
        assert frame["identity_id"] == replay["identity_id"]
        assert frame["split_group"] == replay["split_group"]
        assert frame["metadata"]["source_video_id"] == replay["metadata"]["source_video_id"]
        assert frame["metadata"]["timestamp_source"] in {
            "video_capture_msec",
            "frame_index_over_fps",
        }
        assert 0.0 <= frame["metadata"]["timestamp_seconds"] < 3.0
        assert frame["metadata"]["frame_config_hash"] == config.config_hash
        assert frame["metadata"]["source_duration_seconds"] > 0.0
        assert frame["metadata"]["source_file_hash"] == before_hashes[
            frame["metadata"]["source_sample_id"]
        ]

    after_hashes = {
        record["sample_id"]: compute_file_hash(synthetic_ff_root / record["file_path"])
        for record in synthetic_records
    }
    assert before_hashes == after_hashes

    repeat = extract_frames(
        synthetic_records, config=config, output_dir=output_a, base_dir=synthetic_ff_root
    )
    assert repeat.status == "BLOCKED"
    assert any("frame output exists" in item["reason"] for item in repeat.failures)


def test_group_split_is_disjoint_and_integrity_detects_problems(
    synthetic_records: list[dict], synthetic_ff_root: Path
) -> None:
    plan = split_manifest(
        synthetic_records,
        ratios=(0.5, 0.25, 0.25),
        seed=42,
        group_policy="source_video",
        allow_unknown_groups=False,
    )
    assert plan.report["status"] == "completed"
    assert plan.report["group_policy"] == "source_video"
    assert all(plan.splits[name] for name in ("train", "val", "test"))
    assert not detect_split_overlaps(plan.splits)

    per_group = {}
    for name, records in plan.splits.items():
        for record in records:
            group = record["metadata"]["source_video_id"]
            per_group.setdefault(group, set()).add(name)
    assert all(len(names) == 1 for names in per_group.values())
    for group, names in per_group.items():
        related = [
            record
            for record in synthetic_records
            if record["metadata"]["source_video_id"] == group
        ]
        assert {record["label"] for record in related} == {"real", "fake"}

    duplicate = dict(synthetic_records[0])
    duplicate["sample_id"] = "FF_SYNTHETIC_DUPLICATE"
    contradicted = dict(synthetic_records[1])
    contradicted["sample_id"] = "FF_SYNTHETIC_CONTRADICTION"
    contradicted["metadata"] = dict(contradicted["metadata"])
    contradicted["metadata"]["label_source"] = "filename_inference"
    manipulated = synthetic_records + [duplicate, contradicted]

    inventory = build_inventory(manipulated, base_dir=synthetic_ff_root, splits=plan.splits)
    assert inventory["integrity_status"] == "BLOCKED"
    assert inventory["issues"]["duplicate_hashes"]
    assert any(
        "not traceable to an explicit annotation" in item
        for item in inventory["issues"]["contradictions"]
    )
    assert inventory["original_manipulated_pair_groups"] == len(SEQUENCES)

    manifest_path = synthetic_ff_root.parent / "duplicate_manifest.jsonl"
    write_manifest(manipulated, manifest_path, overwrite=True)
    with pytest.raises(ValueError, match="Duplicate sample_id"):
        write_manifest(manipulated + [synthetic_records[0]], manifest_path, overwrite=True)


def test_governance_and_experiment_gate_remain_blocked_for_synthetic_fixture(
    synthetic_records: list[dict], synthetic_ff_root: Path
) -> None:
    audit = build_onboarding_audit(
        synthetic_records,
        base_dir=synthetic_ff_root,
        discovery={"status": "NOT_PRESENT", "errors": ["test fixture is not a local dataset"]},
    )
    assert audit["research_status"] == "BLOCKED"
    assert audit["training_readiness"]["training_status"] == "BLOCKED"
    assert audit["training_readiness"]["dataset_gate"]["status"] == "BLOCKED"
    assert audit["training_readiness"]["authorization_evidence"]["status"] == (
        "NOT_SUPPLIED"
    )
    assert audit["blockers"]
    assert any("No approved access" in item for item in audit["blockers"])

    config = VisualExperimentConfig(
        experiment_id="phase3g1_readiness_only",
        model_id="efficientnet_b0_v1",
        model_version="1.0.0",
        dataset_id="faceforensics_plus_plus",
        dataset_version=VERSION,
        manifest_path=str(synthetic_ff_root.parent / "missing_manifest.jsonl"),
        split_manifest_path=str(synthetic_ff_root.parent / "missing_split.jsonl"),
        split_id="synthetic_split_v1",
        group_policy="source_video",
    )
    report = check_experiment_gate(
        config,
        split_set=None,
        governance_report=None,
        dataset_gate_evidence=audit["training_readiness"]["dataset_gate_evidence"],
        authorization=None,
    )
    assert report.status == "BLOCKED"
    expected = {
        "no scoped TrainingAuthorization was supplied",
        "no verified ExperimentSplitSet was supplied",
        "no governance report was supplied",
        "explicit_training_approval is False in the experiment config",
        "dataset terms must be explicitly accepted and recorded by the data owner",
    }
    assert expected.issubset(set(report.blockers))


def test_model_and_checkpoint_compatibility_is_unchanged() -> None:
    preprocessing = PREPROCESSING_PROFILE
    assert "128x128" in preprocessing
    assert "ImageNet mean/std" in preprocessing

    inputs = torch.zeros(2, 3, 128, 128, dtype=torch.float32)
    for model_id in ("efficientnet_b0_v1", "xception_v1"):
        model = build_visual_model(model_id)
        model.eval()
        with torch.no_grad():
            output = model(inputs)
        assert tuple(output.shape) == (2, 1)

    small_xception = build_visual_model(
        "xception_v1", config=XceptionConfig(width_multiplier=0.25)
    )
    small_xception.eval()
    with torch.no_grad():
        assert tuple(small_xception(inputs).shape) == (2, 1)

    with pytest.raises(UnsupportedArchitectureError):
        build_image_model("xception_style")
    with pytest.raises(ValueError):
        build_visual_model("xception_v1", pretrained=True)
    for protected in PROTECTED_CHECKPOINTS:
        with pytest.raises(PermissionError, match="protected"):
            assert_writable_checkpoint_path(protected)


def test_cli_exposes_readiness_commands_without_running_them() -> None:
    commands = build_parser()._subparsers._group_actions[0].choices
    for name in ("ff-discover", "ff-audit", "ff-frames", "ff-split"):
        assert name in commands
