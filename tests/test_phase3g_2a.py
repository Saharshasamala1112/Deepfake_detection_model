"""Phase 3G.2A synthetic-only DFDC Preview onboarding tests.

Every video and metadata file created here is a tiny locally generated software
fixture. It is not DFDC Preview data, not research evidence and never leaves
``tmp_path``. No test downloads data, accepts terms, trains a model or writes a
protected checkpoint.
"""

from __future__ import annotations

import copy
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable

import cv2
import numpy as np
import pytest

from core.experiments.config import VisualExperimentConfig
from data_engineering.adapters import get_adapter, list_adapters
from data_engineering.adapters import dfdc_preview as dfdc_module
from data_engineering.cli import build_parser
from data_engineering.dfdc_preview_onboarding import (
    OFFICIAL_SOURCES,
    build_experiment_readiness as build_dfdc_experiment_readiness,
    build_inventory,
    build_onboarding_audit,
    discover_dataset,
)
from data_engineering.manifest import (
    NOT_APPLICABLE,
    UNKNOWN,
    compute_file_hash,
    is_sentinel,
)
from data_engineering.registry import find_entry_for_source, get_entry, load_registry
from data_engineering.splitting import detect_split_overlaps, split_manifest
from data_engineering.video_frames import FrameExtractionConfig, extract_frames

VERSION = "synthetic_dfdc_preview_v1"
ALLOWED_URLS = {
    "https://ai.meta.com/datasets/dfdc/",
    "https://arxiv.org/abs/1910.08854",
}
PAIRS = (
    ("S0001", "T0001", "V0001", "C01", "METHOD_A"),
    ("S0002", "T0002", "V0002", "C01", "METHOD_B"),
    ("S0003", "T0003", "V0003", "C01", "METHOD_A"),
    ("S0004", "T0004", "V0004", "C01", "METHOD_B"),
)


def _write_video(path: Path, *, tint: int, frames: int = 12) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (96, 64)
    )
    assert writer.isOpened(), f"could not open synthetic video writer for {path}"
    for index in range(frames):
        writer.write(
            np.full((64, 96, 3), (tint + index * 11) % 256, dtype=np.uint8)
        )
    writer.release()
    assert path.is_file() and path.stat().st_size > 0


def _official_item(
    *,
    label: str,
    method: str,
    target: str,
    swapped: str,
    target_video: str,
    clip: str,
    augmentation: str,
) -> dict[str, Any]:
    return {
        "label": label.upper(),
        "method": method,
        "target_identity_id": target,
        "swapped_identity_id": swapped,
        "target_video_id": target_video,
        "clip_id": clip,
        "augmentation": augmentation,
    }


def _annotation(
    relative: str,
    *,
    label: str,
    method: str,
    target: str,
    swapped: str,
    target_video: str,
    clip: str,
    split: str,
) -> dict[str, Any]:
    return {
        "file_path": relative,
        "label": label,
        "manipulation_type": method,
        "identity_id": target,
        "swapped_identity_id": swapped,
        "original_source_id": target_video,
        "source_video_id": target_video,
        "target_video_id": target_video,
        "clip_id": clip,
        "split_assignment": split,
        "split_group": f"SYNTH_GROUP_{target_video}",
        "license": "SYNTHETIC_TEST_ONLY",
        "consent_status": NOT_APPLICABLE,
        "collection_source": "SYNTHETIC_FIXTURE",
        "dataset_version": VERSION,
        "annotation_provenance": "synthetic_test_fixture_only",
        "target_sequence_id": target,
        "official_filename": Path(relative).name,
        "metadata": {"fixture": True, "software_test_only": True},
    }


def _write_metadata(
    root: Path,
    official: dict[str, Any],
    annotations: list[dict[str, Any]],
    annotation_path: Path,
) -> None:
    (root / "dataset.json").write_text(
        json.dumps(official, indent=2, sort_keys=True), encoding="utf-8"
    )
    annotation_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in annotations),
        encoding="utf-8",
    )


@pytest.fixture(scope="module")
def synthetic_bundle(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    base = tmp_path_factory.mktemp("phase3g2a_dfdc_preview")
    root = base / "DFDC Preview"
    official: dict[str, Any] = {"train": {}, "test": {}}
    annotations: list[dict[str, Any]] = []

    for index, (swapped, target, target_video, clip, method) in enumerate(
        PAIRS, start=1
    ):
        real_relative = f"videos/{target}_{target_video}_C00.mp4"
        fake_relative = f"videos/{swapped}_{target}_{target_video}_{clip}.mp4"
        split = "train" if index <= 2 else "test"
        _write_video(root / real_relative, tint=index * 15)
        _write_video(root / fake_relative, tint=50 + index * 15)
        official[split][real_relative] = _official_item(
            label="real",
            method="NOT_APPLICABLE",
            target=target,
            swapped="NOT_APPLICABLE",
            target_video=target_video,
            clip="C00",
            augmentation="NOT_APPLICABLE",
        )
        official[split][fake_relative] = _official_item(
            label="fake",
            method=method,
            target=target,
            swapped=swapped,
            target_video=target_video,
            clip=clip,
            augmentation="NONE",
        )
        annotations.append(
            _annotation(
                real_relative,
                label="real",
                method="NOT_APPLICABLE",
                target=target,
                swapped="NOT_APPLICABLE",
                target_video=target_video,
                clip="C00",
                split=split,
            )
        )
        annotations.append(
            _annotation(
                fake_relative,
                label="fake",
                method=method,
                target=target,
                swapped=swapped,
                target_video=target_video,
                clip=clip,
                split=split,
            )
        )

    annotation_path = base / "annotations.jsonl"
    _write_metadata(root, official, annotations, annotation_path)
    authorization_path = base / "authorization.json"
    authorization_path.write_text(
        json.dumps(
            {
                "evidence_id": "SOFTWARE_TEST_EVIDENCE",
                "source_url": "https://ai.meta.com/datasets/dfdc/",
                "accepted_by": "OWNER_OPAQUE_TOKEN",
                "permitted_use": "SOFTWARE_TEST_ONLY",
                "software_test_only": True,
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    return SimpleNamespace(
        base=base,
        root=root,
        official=official,
        annotations=annotations,
        annotation_path=annotation_path,
        authorization_path=authorization_path,
    )


@pytest.fixture
def synthetic_records(
    synthetic_bundle: SimpleNamespace,
) -> list[dict[str, Any]]:
    result = get_adapter("dfdc-preview").discover(
        synthetic_bundle.root,
        annotation_path=synthetic_bundle.annotation_path,
        dataset_version=VERSION,
    )
    assert result.errors == []
    assert len(result.records) == 8
    return result.records


def _mutated_bundle(
    synthetic_bundle: SimpleNamespace,
    tmp_path: Path,
    *,
    official_change: Callable[[dict[str, Any]], None] | None = None,
    annotation_change: Callable[[list[dict[str, Any]]], None] | None = None,
) -> tuple[Path, Path]:
    root = tmp_path / "mutated_root"
    shutil.copytree(synthetic_bundle.root, root)
    annotation_path = tmp_path / "mutated_annotations.jsonl"
    official = copy.deepcopy(synthetic_bundle.official)
    annotations = copy.deepcopy(synthetic_bundle.annotations)
    if official_change is not None:
        official_change(official)
    if annotation_change is not None:
        annotation_change(annotations)
    _write_metadata(root, official, annotations, annotation_path)
    return root, annotation_path


def _first_relative(official: dict[str, Any], split: str = "train") -> str:
    return next(iter(official[split]))


def test_registry_and_adapter_registration_are_additive_and_blocked() -> None:
    registry = load_registry()
    entry = get_entry(registry, "dfdc-preview")
    assert entry["status"] == "BLOCKED"
    assert entry["licence"]["accepted"] is False
    assert entry["local_availability"]["status"] == "NOT_PRESENT"
    assert find_entry_for_source(registry, "dfdc_preview")["id"] == "dfdc-preview"
    assert get_entry(registry, "dfdc")["status"] == "BLOCKED"
    assert get_entry(registry, "forgerynet")["status"] == "BLOCKED"

    names = {item["name"] for item in list_adapters()}
    assert {"dfdc", "dfdc-preview", "faceforensics++", "forgerynet"}.issubset(names)
    adapter = get_adapter("dfdc-preview")
    assert adapter.spec.name == "dfdc-preview"
    assert adapter.availability == "BLOCKED_NOT_AVAILABLE"

    commands = build_parser()._subparsers._group_actions[0].choices
    for name in (
        "ff-discover",
        "ff-audit",
        "ff-frames",
        "ff-split",
        "dfdc-discover",
        "dfdc-audit",
        "dfdc-frames",
        "dfdc-split",
        "dfdc-readiness",
    ):
        assert name in commands


def test_official_sources_are_limited_to_the_two_authoritative_urls() -> None:
    assert {item["url"] for item in OFFICIAL_SOURCES} == ALLOWED_URLS
    entry = get_entry(load_registry(), "dfdc-preview")
    assert {item["url"] for item in entry["official_sources"]} == ALLOWED_URLS
    assert dfdc_module.DATASET_ID == "dfdc-preview"
    assert dfdc_module.DATASET_SOURCE == "dfdc_preview"
    assert dfdc_module.OFFICIAL_METADATA_FILENAME == "dataset.json"
    spec_text = (
        f"{dfdc_module.DFDC_PREVIEW_SPEC.expected_layout} "
        f"{dfdc_module.DFDC_PREVIEW_SPEC.access_notes}"
    )
    assert "dataset.json" in spec_text


def test_discovery_is_scoped_and_reports_all_statuses(
    synthetic_bundle: SimpleNamespace, tmp_path: Path
) -> None:
    registry = load_registry()
    absent = discover_dataset(
        None, environ={"UNRELATED_ROOT": str(synthetic_bundle.root)}, registry=registry
    )
    assert absent["status"] == "NOT_PRESENT"
    assert absent["root"] is None
    assert "INDICDEEPGUARD_DFDC_PREVIEW_ROOT" in " ".join(absent["errors"])
    assert "explicit argument, environment variable and registry paths only" == absent[
        "search_scope"
    ]

    invalid_dir = tmp_path / "not_a_dataset"
    invalid_dir.mkdir()
    invalid = discover_dataset(invalid_dir, environ={}, registry=registry)
    assert invalid["status"] == "PRESENT_BUT_INVALID"
    assert "dataset.json" in " ".join(invalid["errors"])

    blocked = discover_dataset(synthetic_bundle.root, environ={}, registry=registry)
    assert blocked["status"] == "PRESENT_GOVERNANCE_BLOCKED"
    assert blocked["root"] == str(synthetic_bundle.root.resolve())
    assert blocked["governance_blockers"]

    ready_registry = load_registry()
    ready_entry = next(
        entry
        for entry in ready_registry["datasets"]
        if entry["id"] == "dfdc-preview"
    )
    ready_entry["status"] = "IMPLEMENTED AND TESTED"
    ready_entry["local_availability"] = {
        "status": "PRESENT",
        "paths": [str(synthetic_bundle.root)],
    }
    ready_entry["licence"] = {
        "status": "VERIFIED",
        "summary": "synthetic fixture only",
        "source_url": "https://ai.meta.com/datasets/dfdc/",
        "accepted": True,
    }
    ready_entry["research_use"] = {
        "allowed": True,
        "reason": "synthetic software test only",
    }
    present = discover_dataset(
        None,
        environ={"INDICDEEPGUARD_DFDC_PREVIEW_ROOT": str(synthetic_bundle.root)},
        registry=ready_registry,
    )
    assert present["status"] == "PRESENT"
    assert present["source"] == "environment"


def test_adapter_preserves_explicit_metadata_and_hashes(
    synthetic_bundle: SimpleNamespace, synthetic_records: list[dict[str, Any]]
) -> None:
    result = get_adapter("dfdc-preview").discover(
        synthetic_bundle.root,
        annotation_path=synthetic_bundle.annotation_path,
        authorization_path=synthetic_bundle.authorization_path,
        dataset_version=VERSION,
    )
    assert result.errors == []
    assert result.details["discovery"]["status"] == "PRESENT_GOVERNANCE_BLOCKED"
    assert result.details["official_metadata"]["split_counts"] == {
        "test": 4,
        "train": 4,
    }
    assert result.details["official_metadata"]["reference_count"] == 8
    assert result.details["official_manipulation_counts"] == {
        "METHOD_A": 2,
        "METHOD_B": 2,
        "NOT_APPLICABLE": 4,
    }
    assert result.details["authorization_evidence"]["status"] == "SOFTWARE_TEST_ONLY"
    assert any("SOFTWARE_TEST_ONLY" in item for item in result.warnings)
    assert result.missing_metadata == []

    labels = [record["label"] for record in synthetic_records]
    assert labels.count("real") == 4
    assert labels.count("fake") == 4
    for record in synthetic_records:
        assert record["file_hash"] == compute_file_hash(
            synthetic_bundle.root / record["file_path"]
        )
        assert record["dataset_source"] == "dfdc_preview"
        assert record["metadata"]["label_source"] == (
            "owner_annotation_cross_checked_with_official_metadata"
        )
        assert record["metadata"]["dataset_version"] == VERSION
        assert record["metadata"]["source_reference"] == NOT_APPLICABLE
        assert record["metadata"]["fixture"] is True
        assert record["speaker_id"] == NOT_APPLICABLE
        assert record["language"] == UNKNOWN
        assert record["license"] == "SYNTHETIC_TEST_ONLY"

        annotation = next(
            item
            for item in synthetic_bundle.annotations
            if item["file_path"] == record["file_path"]
        )
        assert record["metadata"]["target_identity_id"] == annotation["identity_id"]
        assert record["metadata"]["target_video_id"] == annotation["target_video_id"]
        assert record["metadata"]["clip_id"] == annotation["clip_id"]
        assert record["original_source_id"] == annotation["original_source_id"]
        assert record["split_group"] == annotation["split_group"]
        assert not is_sentinel(record["identity_id"])


def test_adapter_rejects_unknown_ambiguous_and_unauthorized_metadata(
    synthetic_bundle: SimpleNamespace, tmp_path: Path
) -> None:
    missing_annotation = get_adapter("dfdc-preview").discover(
        synthetic_bundle.root, annotation_path=None
    )
    assert missing_annotation.errors
    assert "annotation file is required" in " ".join(missing_annotation.errors)
    assert not missing_annotation.records

    unknown_root, unknown_ann = _mutated_bundle(
        synthetic_bundle,
        tmp_path / "unknown",
        official_change=lambda official: official["train"][
            _first_relative(official)
        ].update({"unexpected_field": "invented"}),
    )
    unknown = get_adapter("dfdc-preview").discover(
        unknown_root, annotation_path=unknown_ann
    )
    assert "unsupported official metadata fields" in " ".join(unknown.errors)
    assert not unknown.records

    conflict_relative = _first_relative(synthetic_bundle.official)
    conflicting_root, conflicting_ann = _mutated_bundle(
        synthetic_bundle,
        tmp_path / "conflict",
        annotation_change=lambda annotations: next(
            item for item in annotations if item["file_path"] == conflict_relative
        ).update({"label": "fake", "manipulation_type": "METHOD_A"}),
    )
    conflicting = get_adapter("dfdc-preview").discover(
        conflicting_root, annotation_path=conflicting_ann
    )
    assert any("conflicts with official label" in item for item in conflicting.errors)
    assert all(record["file_path"] != conflict_relative for record in conflicting.records)

    fake_relative = next(
        relative
        for relative, item in synthetic_bundle.official["train"].items()
        if item["label"] == "FAKE"
    )
    filename_root, filename_ann = _mutated_bundle(
        synthetic_bundle,
        tmp_path / "filename",
        official_change=lambda official: official["train"][fake_relative].update(
            {"swapped_identity_id": "S9999"}
        ),
        annotation_change=lambda annotations: next(
            item for item in annotations if item["file_path"] == fake_relative
        ).update({"swapped_identity_id": "S9999"}),
    )
    filename_result = get_adapter("dfdc-preview").discover(
        filename_root, annotation_path=filename_ann
    )
    assert any("omits official identifier" in item for item in filename_result.errors)

    traversal_root, traversal_ann = _mutated_bundle(
        synthetic_bundle,
        tmp_path / "traversal",
        official_change=lambda official: official["train"].update(
            {"../outside.mp4": official["train"].pop(_first_relative(official))}
        ),
    )
    traversal = get_adapter("dfdc-preview").discover(
        traversal_root, annotation_path=traversal_ann
    )
    assert any("safe relative path" in item for item in traversal.errors)

    override_root, override_ann = _mutated_bundle(
        synthetic_bundle,
        tmp_path / "override",
        annotation_change=lambda annotations: annotations[0]["metadata"].update(
            {"label_source": "invented", "official_label": "FAKE"}
        ),
    )
    override = get_adapter("dfdc-preview").discover(
        override_root, annotation_path=override_ann
    )
    assert any("cannot override controlled fields" in item for item in override.errors)


def test_frames_are_deterministic_versioned_and_non_destructive(
    synthetic_bundle: SimpleNamespace,
    synthetic_records: list[dict[str, Any]],
    tmp_path: Path,
) -> None:
    original_hashes = {
        record["sample_id"]: compute_file_hash(
            synthetic_bundle.root / record["file_path"]
        )
        for record in synthetic_records
    }
    config = FrameExtractionConfig(
        version="dfdc_preview_synthetic_frame_v1", max_frames_per_video=2
    )
    first = extract_frames(
        synthetic_records,
        config=config,
        output_dir=tmp_path / "frames_a",
        base_dir=synthetic_bundle.root,
    )
    second = extract_frames(
        synthetic_records,
        config=config,
        output_dir=tmp_path / "frames_b",
        base_dir=synthetic_bundle.root,
    )
    assert first.status == "COMPLETED"
    assert second.status == "COMPLETED"
    assert first.failures == second.failures == []
    assert len(first.frames) == len(second.frames) == 16
    assert (tmp_path / "frames_a" / config.versioned_name()).is_dir()

    def keyed(frames: list[dict[str, Any]]) -> dict[tuple[str, int], str]:
        return {
            (frame["metadata"]["source_sample_id"], frame["metadata"]["frame_index"]): (
                frame["file_hash"]
            )
            for frame in frames
        }

    assert keyed(first.frames) == keyed(second.frames)
    for frame in first.frames:
        metadata = frame["metadata"]
        assert metadata["source_video_id"] in {
            item["source_video_id"] for item in synthetic_bundle.annotations
        }
        assert metadata["frame_config_hash"] == config.config_hash
        assert metadata["frame_version"] == config.versioned_name()
        assert metadata["frame_dimensions"] == {"width": 96, "height": 64}
        assert metadata["timestamp_source"] in {
            "video_capture_msec",
            "frame_index_over_fps",
        }
        assert metadata["source_video_fps"] > 0
        assert metadata["source_duration_seconds"] > 0
        assert frame["metadata"]["label_source"] == (
            "inherited_from_annotated_source_video"
        )

    for sample_id, expected in original_hashes.items():
        record = next(item for item in synthetic_records if item["sample_id"] == sample_id)
        assert compute_file_hash(synthetic_bundle.root / record["file_path"]) == expected

    blocked = extract_frames(
        synthetic_records,
        config=config,
        output_dir=tmp_path / "frames_a",
        base_dir=synthetic_bundle.root,
    )
    assert blocked.status == "BLOCKED"
    assert any("frame output exists" in item["reason"] for item in blocked.failures)


def test_split_is_group_disjoint_and_missing_groups_are_blocked(
    synthetic_records: list[dict[str, Any]]
) -> None:
    plan = split_manifest(
        synthetic_records,
        ratios=(0.5, 0.25, 0.25),
        seed=42,
        group_policy="source_video",
        allow_unknown_groups=False,
    )
    assert plan.report["status"] == "completed"
    assert {name: len(records) for name, records in plan.splits.items()} == {
        "train": 4,
        "val": 2,
        "test": 2,
    }
    overlaps = detect_split_overlaps(plan.splits)
    assert not [
        item
        for item in overlaps
        if item["field"]
        in {"identity_id", "speaker_id", "source_video_id", "split_group", "file_hash"}
    ]
    inventory = build_inventory(synthetic_records, splits=plan.splits)
    assert inventory["integrity_status"] == "COMPLETED"
    assert inventory["split_leakage"]["status"] == "COMPLETED"
    assert inventory["issues"]["official_split_overlaps"] == []

    unknown_records = copy.deepcopy(synthetic_records)
    unknown_records[0]["metadata"]["source_video_id"] = UNKNOWN
    unknown_records[0]["original_source_id"] = UNKNOWN
    with pytest.raises(ValueError, match="requires explicit group metadata"):
        split_manifest(
            unknown_records,
            ratios=(0.5, 0.25, 0.25),
            seed=42,
            group_policy="source_video",
            allow_unknown_groups=False,
        )


def test_governance_and_gates_remain_blocked_with_all_twelve_checks(
    synthetic_bundle: SimpleNamespace, synthetic_records: list[dict[str, Any]]
) -> None:
    audit = build_onboarding_audit(
        synthetic_records,
        base_dir=synthetic_bundle.root,
        discovery=discover_dataset(synthetic_bundle.root),
        registry=load_registry(),
    )
    readiness = audit["training_readiness"]
    assert audit["research_status"] == "BLOCKED"
    assert readiness["training_status"] == "BLOCKED"
    assert readiness["dataset_gate"]["status"] == "BLOCKED"
    assert len(readiness["dataset_gate"]["checks"]) == 12
    required_evidence = (
        "authorized_local_dataset",
        "dataset_identity",
        "dataset_version",
        "licence_verified",
        "permitted_use",
        "consent_documented",
        "provenance_documented",
        "explicit_labels",
        "manipulation_labels_traceable",
        "identity_source_disjoint_splits",
        "duplicate_leakage_checks_pass",
        "held_out_test_protected",
    )
    assert set(required_evidence).issubset(readiness["dataset_gate_evidence"])
    assert readiness["authorization_evidence"]["status"] == "NOT_SUPPLIED"
    assert audit["governance"]["counts"]["research_eligible"] == 0
    assert audit["blockers"]
    assert "no TrainingAuthorization was created" in audit["claim_boundary"]

    empty_experiment = build_dfdc_experiment_readiness(
        None,
        governance_report=audit["governance"],
        dataset_gate_evidence=readiness["dataset_gate_evidence"],
    )
    assert empty_experiment["status"] == "BLOCKED"
    assert "no versioned VisualExperimentConfig was supplied" in empty_experiment[
        "blockers"
    ]

    config = VisualExperimentConfig(
        experiment_id="dfdc_preview_readiness_probe",
        model_id="efficientnet_b0_v1",
        model_version="1.0.0",
        dataset_id="dfdc_preview",
        dataset_version=VERSION,
        manifest_path=str(synthetic_bundle.base / "missing_manifest.jsonl"),
        split_manifest_path=str(synthetic_bundle.base / "missing_split.jsonl"),
        split_id="dfdc_preview_split_v1",
        group_policy="source_video",
    )
    experiment = build_dfdc_experiment_readiness(
        config,
        governance_report=audit["governance"],
        dataset_gate_evidence=readiness["dataset_gate_evidence"],
        registry=load_registry(),
        manifest_records=synthetic_records,
    )
    assert experiment["status"] == "BLOCKED"
    expected_blockers = {
        "no scoped TrainingAuthorization was supplied",
        "no verified ExperimentSplitSet was supplied",
        "governance report does not confirm a protected held-out split",
        "explicit_training_approval is False in the experiment config",
        "dataset terms must be explicitly accepted and recorded by the data owner",
    }
    assert expected_blockers.issubset(set(experiment["blockers"]))


def test_cli_commands_are_machine_readable_and_refuse_invalid_inputs(
    synthetic_bundle: SimpleNamespace, tmp_path: Path
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.pop("INDICDEEPGUARD_DFDC_PREVIEW_ROOT", None)
    output = tmp_path / "cli"

    def run(*arguments: str) -> tuple[int, dict[str, Any]]:
        completed = subprocess.run(
            [sys.executable, "-m", "data_engineering.cli", *arguments],
            cwd=repo_root,
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert completed.stdout.strip(), completed.stderr
        return completed.returncode, json.loads(completed.stdout)

    code, discovered = run(
        "dfdc-discover",
        "--root",
        str(synthetic_bundle.root),
        "--annotation-path",
        str(synthetic_bundle.annotation_path),
        "--dataset-version",
        VERSION,
        "--output-dir",
        str(output / "discover"),
        "--force",
    )
    assert code == 0
    assert discovered["status"] == "COMPLETED"
    assert Path(discovered["manifest_path"]).is_file()

    code, audited = run(
        "dfdc-audit",
        "--manifest",
        discovered["manifest_path"],
        "--base-dir",
        str(synthetic_bundle.root),
        "--root",
        str(synthetic_bundle.root),
        "--output-dir",
        str(output / "audit"),
        "--force",
    )
    assert code == 2
    assert audited["research_status"] == "BLOCKED"
    assert Path(audited["report_path"]).is_file()

    code, framed = run(
        "dfdc-frames",
        "--manifest",
        discovered["manifest_path"],
        "--base-dir",
        str(synthetic_bundle.root),
        "--output-dir",
        str(output / "frames"),
        "--max-frames",
        "2",
        "--version",
        "dfdc_preview_cli_frame_v1",
        "--force",
    )
    assert code == 0
    assert framed["status"] == "COMPLETED"
    assert framed["frame_count"] == 16

    code, split = run(
        "dfdc-split",
        "--manifest",
        discovered["manifest_path"],
        "--base-dir",
        str(synthetic_bundle.root),
        "--output-dir",
        str(output / "splits"),
        "--ratios",
        "0.5",
        "0.25",
        "0.25",
        "--group-policy",
        "source_video",
        "--force",
    )
    assert code == 0
    assert split["leakage"]["status"] == "COMPLETED"
    assert Path(split["leakage_report"]).is_file()

    readiness_output = output / "readiness.json"
    code, readiness = run(
        "dfdc-readiness",
        "--manifest",
        discovered["manifest_path"],
        "--base-dir",
        str(synthetic_bundle.root),
        "--root",
        str(synthetic_bundle.root),
        "--output",
        str(readiness_output),
        "--force",
    )
    assert code == 2
    assert readiness["research_status"] == "BLOCKED"
    assert readiness["experiment_gate"]["status"] == "BLOCKED"
    assert readiness_output.is_file()

    code, invalid = run(
        "dfdc-discover",
        "--root",
        str(tmp_path / "no_such_root"),
        "--annotation-path",
        str(synthetic_bundle.annotation_path),
        "--output-dir",
        str(output / "invalid"),
        "--force",
    )
    assert code == 2
    assert invalid["status"] == "BLOCKED"
    assert invalid["errors"]
