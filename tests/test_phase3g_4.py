"""Phase 3G.4 synthetic-only ForgeryNet readiness tests.

Every file created here is a tiny locally generated software fixture. It is not
ForgeryNet data, not research evidence and never leaves ``tmp_path``. No test
downloads data, accepts terms, trains a model or writes a protected checkpoint.
"""

from __future__ import annotations

import copy
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from data_engineering.adapters import get_adapter, list_adapters
from data_engineering.adapters import forgerynet as forgerynet_module
from data_engineering.cli import build_parser
from data_engineering.forgerynet_onboarding import (
    OFFICIAL_SOURCES,
    build_experiment_readiness,
    build_inventory,
    build_onboarding_audit,
    discover_dataset,
)
from data_engineering.manifest import NOT_APPLICABLE
from data_engineering.registry import get_entry, load_registry

VERSION = "synthetic_forgerynet_v1"
ALLOWED_URLS = {
    "https://yinanhe.github.io/projects/forgerynet",
    "https://github.com/yinanhe/ForgeryNet",
    "https://opendatalab.com/OpenDataLab/ForgeryNet",
    "https://arxiv.org/abs/2103.05630",
}


def _write(path: Path, content: bytes) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return hashlib.sha256(content).hexdigest()


def _annotation(
    relative: str,
    *,
    modality: str,
    label: str,
    binary: str,
    triple: str,
    cls16: str,
    method: str,
    identity: str,
    original_source: str,
    split: str,
    group: str,
    official_file: str,
    line: int,
    source_video: str | None = None,
) -> dict[str, Any]:
    item = {
        "file_path": relative,
        "modality": modality,
        "label": label,
        "official_binary_label": binary,
        "official_triple_label": triple,
        "official_16cls_label": cls16,
        "manipulation_type": method,
        "identity_id": identity,
        "original_source_id": original_source,
        "split_assignment": split,
        "split_group": group,
        "license": "SYNTHETIC_TEST_ONLY",
        "consent_status": NOT_APPLICABLE,
        "collection_source": "SYNTHETIC_FIXTURE",
        "dataset_version": VERSION,
        "annotation_provenance": "synthetic_test_fixture_only",
        "official_annotation_file": official_file,
        "official_annotation_line": line,
        "metadata": {"fixture": True, "software_test_only": True},
    }
    if source_video is not None:
        item["source_video_id"] = source_video
    return item


def _integrity_manifest(root: Path, relative_paths: list[str]) -> dict[str, Any]:
    return {
        "algorithm": "sha256",
        "files": {
            relative: hashlib.sha256((root / relative).read_bytes()).hexdigest()
            for relative in relative_paths
        },
    }


@pytest.fixture(scope="module")
def synthetic_bundle(tmp_path_factory: pytest.TempPathFactory) -> SimpleNamespace:
    base = tmp_path_factory.mktemp("phase3g4_forgerynet")
    root = base / "ForgeryNet"
    train_lines = [
        "images/real/real_0001.png 0 0 0",
        "images/FaceSwap/fake_0001.png 1 2 3",
        "1 videos/real/real_0002.mp4 0 0 0",
        "3 videos/FaceSwap/fake_0002.mp4 1 2 3",
    ]
    test_lines = [
        "images/real/real_0003.png 0 0 0",
        "images/FaceSwap/fake_0003.png 1 2 3",
    ]
    list_paths = {
        "Train/list_train.txt": "\n".join(train_lines) + "\n",
        "Test/list_test.txt": "\n".join(test_lines) + "\n",
    }
    media_paths = [
        "Train/images/real/real_0001.png",
        "Train/images/FaceSwap/fake_0001.png",
        "Train/videos/real/real_0002.mp4",
        "Train/videos/FaceSwap/fake_0002.mp4",
        "Test/images/real/real_0003.png",
        "Test/images/FaceSwap/fake_0003.png",
    ]
    for relative, content in list_paths.items():
        (root / relative).parent.mkdir(parents=True, exist_ok=True)
        (root / relative).write_text(content, encoding="utf-8")
    for index, relative in enumerate(media_paths, start=1):
        _write(root / relative, f"SYNTHETIC_FIXTURE_{index}".encode("utf-8"))

    annotations = [
        _annotation(
            "Train/images/real/real_0001.png",
            modality="image",
            label="real",
            binary="0",
            triple="0",
            cls16="0",
            method=NOT_APPLICABLE,
            identity="I0001",
            original_source="O0001",
            split="train",
            group="G0001",
            official_file="Train/list_train.txt",
            line=1,
        ),
        _annotation(
            "Train/images/FaceSwap/fake_0001.png",
            modality="image",
            label="fake",
            binary="1",
            triple="2",
            cls16="3",
            method="FACESWAP",
            identity="I0002",
            original_source="O0001",
            split="train",
            group="G0001",
            official_file="Train/list_train.txt",
            line=2,
        ),
        _annotation(
            "Train/videos/real/real_0002.mp4",
            modality="video",
            label="real",
            binary="0",
            triple="0",
            cls16="0",
            method=NOT_APPLICABLE,
            identity="I0003",
            original_source="O0002",
            split="train",
            group="G0002",
            official_file="Train/list_train.txt",
            line=3,
            source_video="V0002",
        ),
        _annotation(
            "Train/videos/FaceSwap/fake_0002.mp4",
            modality="video",
            label="fake",
            binary="1",
            triple="2",
            cls16="3",
            method="FACESWAP",
            identity="I0004",
            original_source="O0002",
            split="train",
            group="G0002",
            official_file="Train/list_train.txt",
            line=4,
            source_video="V0002",
        ),
        _annotation(
            "Test/images/real/real_0003.png",
            modality="image",
            label="real",
            binary="0",
            triple="0",
            cls16="0",
            method=NOT_APPLICABLE,
            identity="I0005",
            original_source="O0003",
            split="test",
            group="G0003",
            official_file="Test/list_test.txt",
            line=1,
        ),
        _annotation(
            "Test/images/FaceSwap/fake_0003.png",
            modality="image",
            label="fake",
            binary="1",
            triple="2",
            cls16="3",
            method="FACESWAP",
            identity="I0006",
            original_source="O0003",
            split="test",
            group="G0003",
            official_file="Test/list_test.txt",
            line=2,
        ),
    ]
    annotation_path = base / "annotations.jsonl"
    annotation_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in annotations),
        encoding="utf-8",
    )
    integrity = _integrity_manifest(root, [*list_paths, *media_paths])
    integrity_path = base / "integrity.json"
    integrity_path.write_text(json.dumps(integrity, indent=2, sort_keys=True), encoding="utf-8")

    access_pending = base / "access_pending.json"
    access_pending.write_text(
        json.dumps(
            {
                "status": "PENDING",
                "evidence_id": "SYNTHETIC_ACCESS_1",
                "source_url": "https://github.com/yinanhe/ForgeryNet",
                "recorded_by": "SYNTHETIC_OWNER",
                "recorded_at_utc": "2026-12-01T00:00:00Z",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    access_denied = base / "access_denied.json"
    access_denied.write_text(
        json.dumps(
            {
                "status": "DENIED",
                "evidence_id": "SYNTHETIC_ACCESS_2",
                "source_url": "https://github.com/yinanhe/ForgeryNet",
                "recorded_by": "SYNTHETIC_OWNER",
                "recorded_at_utc": "2026-12-01T00:00:00Z",
            },
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    authorization_path = base / "authorization.json"
    authorization_path.write_text(
        json.dumps(
            {
                "evidence_id": "SYNTHETIC_AUTHORIZATION",
                "source_url": "https://github.com/yinanhe/ForgeryNet",
                "accepted_by": "SYNTHETIC_OWNER",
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
        annotations=annotations,
        annotation_path=annotation_path,
        integrity=integrity,
        integrity_path=integrity_path,
        access_pending=access_pending,
        access_denied=access_denied,
        authorization_path=authorization_path,
    )


def _ready_registry(root: Path) -> dict[str, Any]:
    registry = copy.deepcopy(load_registry())
    entry = next(item for item in registry["datasets"] if item["id"] == "forgerynet")
    entry["status"] = "IMPLEMENTED AND TESTED"
    entry["local_availability"] = {"status": "PRESENT", "paths": [str(root)]}
    entry["licence"] = {
        "status": "VERIFIED",
        "summary": "synthetic fixture only",
        "source_url": "https://github.com/yinanhe/ForgeryNet",
        "accepted": True,
    }
    entry["research_use"] = {
        "allowed": True,
        "reason": "synthetic software test only",
    }
    return registry


@pytest.fixture(scope="module")
def synthetic_records(synthetic_bundle: SimpleNamespace) -> list[dict[str, Any]]:
    result = get_adapter("forgerynet").discover(
        synthetic_bundle.root,
        annotation_path=synthetic_bundle.annotation_path,
        integrity_path=synthetic_bundle.integrity_path,
        dataset_version=VERSION,
    )
    assert result.errors == []
    assert len(result.records) == 6
    return result.records


def test_registry_adapter_and_cli_surface_are_additive() -> None:
    registry = load_registry()
    entry = get_entry(registry, "forgerynet")
    assert entry["status"] == "BLOCKED"
    assert entry["licence"]["accepted"] is False
    assert entry["local_availability"]["status"] == "NOT_PRESENT"
    assert {item["url"] for item in entry["official_sources"]} == ALLOWED_URLS
    assert get_entry(registry, "dfdc-preview")["status"] == "BLOCKED"

    adapters = {item["name"]: item for item in list_adapters()}
    assert adapters["forgerynet"]["availability"] == "BLOCKED_NOT_AVAILABLE"
    assert adapters["forgerynet"]["modalities"] == ["image", "video"]
    assert get_adapter("forgerynet").__class__.__name__ == "ForgeryNetAdapter"

    commands = build_parser()._subparsers._group_actions[0].choices
    for name in ("forgerynet-discover", "forgerynet-audit", "forgerynet-readiness"):
        assert name in commands


def test_official_sources_cover_only_the_four_documented_urls() -> None:
    assert {item["url"] for item in OFFICIAL_SOURCES} == ALLOWED_URLS
    assert forgerynet_module.ENV_ROOT == "INDICDEEPGUARD_FORGERYNET_ROOT"
    assert forgerynet_module.DATASET_ID == "forgerynet"
    assert set(forgerynet_module.DISCOVERY_STATES) == {
        "NOT_CONFIGURED",
        "NOT_PRESENT",
        "PRESENT_GOVERNANCE_BLOCKED",
        "PRESENT_INTEGRITY_BLOCKED",
        "PRESENT_RESEARCH_ELIGIBLE",
        "ACCESS_PENDING",
        "ACCESS_DENIED",
    }


def test_discovery_reports_every_state_without_inference(
    synthetic_bundle: SimpleNamespace, tmp_path: Path
) -> None:
    registry = load_registry()

    not_configured = discover_dataset(None, environ={}, registry=registry)
    assert not_configured["status"] == "NOT_CONFIGURED"
    assert not_configured["root"] is None
    assert "INDICDEEPGUARD_FORGERYNET_ROOT" in " ".join(not_configured["errors"])

    not_present = discover_dataset(
        tmp_path / "no_such_root", environ={}, registry=registry
    )
    assert not_present["status"] == "NOT_PRESENT"
    assert not_present["root"] is None

    integrity_blocked = discover_dataset(
        synthetic_bundle.root, environ={}, registry=registry
    )
    assert integrity_blocked["status"] == "PRESENT_INTEGRITY_BLOCKED"
    assert integrity_blocked["root"] == str(synthetic_bundle.root.resolve())
    assert "no caller-supplied integrity manifest" in " ".join(integrity_blocked["errors"])

    bad_integrity = copy.deepcopy(synthetic_bundle.integrity)
    first = next(iter(bad_integrity["files"]))
    bad_integrity["files"][first] = "0" * 64
    bad_path = tmp_path / "bad_integrity.json"
    bad_path.write_text(json.dumps(bad_integrity), encoding="utf-8")
    mismatch = discover_dataset(
        synthetic_bundle.root,
        environ={},
        registry=registry,
        integrity_path=bad_path,
    )
    assert mismatch["status"] == "PRESENT_INTEGRITY_BLOCKED"
    assert mismatch["integrity"]["status"] == "MISMATCH"

    governance_blocked = discover_dataset(
        synthetic_bundle.root,
        environ={},
        registry=registry,
        integrity_path=synthetic_bundle.integrity_path,
    )
    assert governance_blocked["status"] == "PRESENT_GOVERNANCE_BLOCKED"
    assert governance_blocked["governance_blockers"]

    ready_registry = _ready_registry(synthetic_bundle.root)
    eligible = discover_dataset(
        None,
        environ={"INDICDEEPGUARD_FORGERYNET_ROOT": str(synthetic_bundle.root)},
        registry=ready_registry,
        integrity_path=synthetic_bundle.integrity_path,
    )
    assert eligible["status"] == "PRESENT_RESEARCH_ELIGIBLE"
    assert eligible["source"] == "environment"
    assert eligible["integrity"]["status"] == "VERIFIED"

    pending = discover_dataset(
        synthetic_bundle.root,
        environ={},
        registry=registry,
        integrity_path=synthetic_bundle.integrity_path,
        access_evidence_path=synthetic_bundle.access_pending,
    )
    assert pending["status"] == "ACCESS_PENDING"
    assert pending["access_evidence"]["status"] == "PENDING"

    denied = discover_dataset(
        None,
        environ={},
        registry=registry,
        access_evidence_path=synthetic_bundle.access_denied,
    )
    assert denied["status"] == "ACCESS_DENIED"
    assert denied["access_evidence"]["status"] == "DENIED"


def test_invalid_access_evidence_is_rejected_not_guessed(tmp_path: Path) -> None:
    invalid = tmp_path / "invalid_access.json"
    invalid.write_text(
        json.dumps(
            {
                "status": "GRANTED",
                "evidence_id": "SYNTHETIC",
                "source_url": "https://example.com/not-official",
                "recorded_by": "SYNTHETIC_OWNER",
            }
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="four documented official URLs"):
        discover_dataset(None, environ={}, registry=load_registry(), access_evidence_path=invalid)


def test_adapter_maps_only_explicit_official_list_lines(
    synthetic_bundle: SimpleNamespace,
    synthetic_records: list[dict[str, Any]],
) -> None:
    result = get_adapter("forgerynet").discover(
        synthetic_bundle.root,
        annotation_path=synthetic_bundle.annotation_path,
        integrity_path=synthetic_bundle.integrity_path,
        authorization_path=synthetic_bundle.authorization_path,
        dataset_version=VERSION,
    )
    assert result.errors == []
    assert result.details["discovery"]["status"] == "PRESENT_GOVERNANCE_BLOCKED"
    assert result.details["label_counts"] == {"fake": 3, "real": 3}
    assert result.details["modality_counts"] == {"image": 4, "video": 2}
    assert result.details["manipulation_counts"] == {
        "FACESWAP": 3,
        "NOT_APPLICABLE": 3,
    }
    assert result.details["authorization_evidence"]["status"] == "SOFTWARE_TEST_ONLY"
    assert any("SOFTWARE_TEST_ONLY" in item for item in result.warnings)

    for record in synthetic_records:
        assert record["dataset_source"] == "forgerynet"
        assert record["file_hash"] == hashlib.sha256(
            (synthetic_bundle.root / record["file_path"]).read_bytes()
        ).hexdigest()
        assert record["metadata"]["label_source"] == (
            "owner_annotation_traceable_to_official_list_line"
        )
        assert record["metadata"]["dataset_version"] == VERSION
        assert record["metadata"]["official_annotation_line"] >= 1
        assert record["metadata"]["fixture"] is True
        assert record["speaker_id"] == NOT_APPLICABLE


def test_adapter_rejects_missing_or_conflicting_evidence(
    synthetic_bundle: SimpleNamespace, tmp_path: Path
) -> None:
    missing = get_adapter("forgerynet").discover(
        synthetic_bundle.root,
        annotation_path=None,
        integrity_path=synthetic_bundle.integrity_path,
    )
    assert missing.status == "BLOCKED"
    assert any("annotation file is required" in item for item in missing.errors)

    without_integrity = get_adapter("forgerynet").discover(
        synthetic_bundle.root,
        annotation_path=synthetic_bundle.annotation_path,
    )
    assert without_integrity.status == "BLOCKED"
    assert without_integrity.records == []

    annotations = copy.deepcopy(synthetic_bundle.annotations)
    annotations[0]["label"] = "FAKE"
    annotations[0]["official_binary_label"] = "1"
    annotations[0]["manipulation_type"] = "FACESWAP"
    conflict_path = tmp_path / "conflict.jsonl"
    conflict_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in annotations),
        encoding="utf-8",
    )
    conflict = get_adapter("forgerynet").discover(
        synthetic_bundle.root,
        annotation_path=conflict_path,
        integrity_path=synthetic_bundle.integrity_path,
        dataset_version=VERSION,
    )
    assert conflict.status == "COMPLETED"
    assert any("official annotation labels" in item for item in conflict.errors)
    assert len(conflict.records) == 5

    annotations = copy.deepcopy(synthetic_bundle.annotations)
    annotations[0]["official_annotation_line"] = 99
    wrong_line_path = tmp_path / "wrong_line.jsonl"
    wrong_line_path.write_text(
        "".join(json.dumps(item, sort_keys=True) + "\n" for item in annotations),
        encoding="utf-8",
    )
    wrong_line = get_adapter("forgerynet").discover(
        synthetic_bundle.root,
        annotation_path=wrong_line_path,
        integrity_path=synthetic_bundle.integrity_path,
        dataset_version=VERSION,
    )
    assert any("exceeds" in item for item in wrong_line.errors)


def test_inventory_audit_and_gates_remain_blocked(
    synthetic_bundle: SimpleNamespace, synthetic_records: list[dict[str, Any]]
) -> None:
    inventory = build_inventory(synthetic_records, base_dir=synthetic_bundle.root)
    assert inventory["integrity_status"] == "COMPLETED"
    assert inventory["issues"]["duplicate_hashes"] == {}
    assert inventory["issues"]["official_split_overlaps"] == []
    assert inventory["label_counts"] == {"fake": 3, "real": 3}

    discovery = discover_dataset(
        synthetic_bundle.root,
        environ={},
        registry=load_registry(),
        integrity_path=synthetic_bundle.integrity_path,
    )
    audit = build_onboarding_audit(
        synthetic_records,
        base_dir=synthetic_bundle.root,
        discovery=discovery,
        adapter_result={
            "details": {
                "authorization_evidence": {
                    "status": "SOFTWARE_TEST_ONLY",
                    "software_test_only": True,
                }
            }
        },
    )
    assert audit["research_status"] == "BLOCKED"
    assert audit["blockers"]
    evidence = audit["training_readiness"]["dataset_gate_evidence"]
    assert set(evidence) >= {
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
    }
    assert evidence["explicit_labels"] is True
    assert evidence["manipulation_labels_traceable"] is True
    assert evidence["licence_verified"] is False
    assert evidence["permitted_use"] is False
    assert audit["training_readiness"]["dataset_gate"]["status"] == "BLOCKED"

    experiment = build_experiment_readiness(
        None,
        governance_report=audit["governance"],
        dataset_gate_evidence=evidence,
    )
    assert experiment["status"] == "BLOCKED"
    assert "no versioned VisualExperimentConfig" in " ".join(experiment["blockers"])


def test_cli_commands_are_machine_readable_and_block_research(
    synthetic_bundle: SimpleNamespace, tmp_path: Path
) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env.pop("INDICDEEPGUARD_FORGERYNET_ROOT", None)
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
        "forgerynet-discover",
        "--root",
        str(synthetic_bundle.root),
        "--annotation-path",
        str(synthetic_bundle.annotation_path),
        "--integrity-path",
        str(synthetic_bundle.integrity_path),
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
        "forgerynet-audit",
        "--manifest",
        discovered["manifest_path"],
        "--base-dir",
        str(synthetic_bundle.root),
        "--root",
        str(synthetic_bundle.root),
        "--integrity-path",
        str(synthetic_bundle.integrity_path),
        "--output-dir",
        str(output / "audit"),
        "--force",
    )
    assert code == 2
    assert audited["research_status"] == "BLOCKED"
    assert Path(audited["report_path"]).is_file()

    readiness_output = output / "readiness.json"
    code, readiness = run(
        "forgerynet-readiness",
        "--manifest",
        discovered["manifest_path"],
        "--base-dir",
        str(synthetic_bundle.root),
        "--root",
        str(synthetic_bundle.root),
        "--integrity-path",
        str(synthetic_bundle.integrity_path),
        "--output",
        str(readiness_output),
        "--force",
    )
    assert code == 2
    assert readiness["research_status"] == "BLOCKED"
    assert readiness["discovery_status"] == "PRESENT_GOVERNANCE_BLOCKED"
    assert readiness["experiment_gate"]["status"] == "BLOCKED"
    assert readiness_output.is_file()

    code, invalid = run(
        "forgerynet-discover",
        "--root",
        str(tmp_path / "no_such_root"),
        "--annotation-path",
        str(synthetic_bundle.annotation_path),
        "--integrity-path",
        str(synthetic_bundle.integrity_path),
        "--output-dir",
        str(output / "invalid"),
        "--force",
    )
    assert code == 2
    assert invalid["status"] == "BLOCKED"
