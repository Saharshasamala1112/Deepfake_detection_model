"""Phase 3G readiness and gate-refusal checks.

These tests use only synthetic fixtures, the existing registry and temporary
directories. They verify that the authorized benchmark stages remain BLOCKED;
they do not train a model, accept a licence, infer labels or create research
results. No original dataset file or protected checkpoint is modified.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pytest

from core.experiments import VisualExperimentConfig, check_experiment_gate
from core.models import (
    VISUAL_MODEL_SPECS,
    UnsupportedArchitectureError,
    build_image_model,
    build_visual_model,
)
from core.training import check_dataset_gate
from data_engineering.governance import validate_governance
from data_engineering.manifest import SCHEMA_VERSION, SENTINELS, read_manifest
from data_engineering.protocols import prepare_split_scenario
from data_engineering.registry import load_registry
from data_engineering.splitting import split_manifest, write_split_manifest
from data_engineering.swecha import build_telugu_evaluation_protocol

REPO_ROOT = Path(__file__).resolve().parents[1]
SYNTHETIC_MANIFEST = REPO_ROOT / "examples" / "synthetic_manifest.jsonl"
SYNTHETIC_BASE_DIR = REPO_ROOT / "examples"
PHASE3G_DOCS = (
    "docs/PHASE_3G_DATASET_ONBOARDING.md",
    "docs/PHASE_3G_DATA_GOVERNANCE.md",
    "docs/PHASE_3G_EXPERIMENT_PROTOCOL.md",
    "docs/PHASE_3G_BENCHMARK_RESULTS.md",
    "docs/PHASE_3G_IMPLEMENTATION_REPORT.md",
)
CANDIDATE_IDS = (
    "faceforensics++",
    "celeb-df-v2",
    "dfdc",
    "deeperforensics-1.0",
    "forgerynet",
    "wilddeepfake",
)
PROTECTED_HASHES = {
    "best_model.pth": (
        "acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb"
    ),
    "training/model.pth": (
        "17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008"
    ),
}


def _synthetic_records() -> list[dict]:
    return read_manifest(SYNTHETIC_MANIFEST)


def _real_data_config(tmp_path: Path) -> VisualExperimentConfig:
    return VisualExperimentConfig.from_mapping(
        {
            "experiment_id": "phase3g_readiness_probe",
            "model_id": "efficientnet_b0_v1",
            "model_version": "1.0.0",
            "dataset_id": "authorized_real_dataset",
            "dataset_version": "1.0",
            "manifest_path": str(tmp_path / "missing_manifest.jsonl"),
            "split_manifest_path": str(tmp_path / "missing_split_reference.json"),
            "split_id": "split_001",
            "group_policy": "identity",
            "seed": 20261129,
            "output_dir": str(tmp_path / "experiments"),
            "software_test": False,
        }
    )


def test_registry_versions_and_candidate_classification_are_preserved() -> None:
    registry = load_registry()
    assert registry["registry_version"] == "2.0"
    entries = {str(item["id"]): item for item in registry["datasets"]}
    assert set(CANDIDATE_IDS) <= set(entries)

    for dataset_id in CANDIDATE_IDS:
        entry = entries[dataset_id]
        assert entry["status"] == "BLOCKED"
        assert entry["local_availability"]["status"] == "NOT_PRESENT"
        assert entry["local_availability"]["paths"] == []
        assert entry["licence"]["accepted"] is False

    synthetic = entries["synthetic_test_fixture"]
    assert synthetic["local_availability"]["status"] == "PRESENT"
    assert synthetic["research_use"]["allowed"] is False


def test_manifest_schema_and_synthetic_fixture_metadata_are_not_misrepresented() -> None:
    records = _synthetic_records()
    assert SCHEMA_VERSION == "1.0"
    assert set(SENTINELS) == {"UNKNOWN", "UNAVAILABLE", "NOT_APPLICABLE"}
    assert len(records) == 12
    assert all(
        record["dataset_source"] == "SYNTHETIC_TEST_FIXTURE" for record in records
    )
    assert all(record["consent_status"] == "NOT_APPLICABLE" for record in records)
    assert all(record["license"] == "CC0-1.0-TEST-FIXTURE" for record in records)
    assert all(
        record["metadata"].get("synthetic") is True for record in records
    )


def test_governance_reports_zero_research_eligible_samples() -> None:
    report = validate_governance(
        _synthetic_records(), base_dir=SYNTHETIC_BASE_DIR, check_files=True
    )
    assert report["schema_version"] == "1.0"
    assert report["registry_version"] == "2.0"
    assert report["research_readiness_status"] == "BLOCKED"
    assert report["counts"]["research_eligible"] == 0
    assert report["counts"]["technically_valid"] == 12
    assert report["research_eligible_ids"] == []
    assert any("No sample is research-eligible" in item for item in report["blockers"])


def test_synthetic_split_is_reproducible_group_disjoint_and_tooling_only(
    tmp_path: Path,
) -> None:
    records = _synthetic_records()
    first = split_manifest(
        records,
        ratios=(0.5, 0.25, 0.25),
        seed=20261129,
        group_policy="identity",
        allow_unknown_groups=False,
    )
    second = split_manifest(
        records,
        ratios=(0.5, 0.25, 0.25),
        seed=20261129,
        group_policy="identity",
        allow_unknown_groups=False,
    )
    assert first.report["status"] == "completed"
    assert first.report["overlap_warnings"] == []
    assert first.to_dict() == second.to_dict()

    group_sets = {
        name: {record["identity_id"] for record in records_in_split}
        for name, records_in_split in first.splits.items()
    }
    names = sorted(group_sets)
    for index, name in enumerate(names):
        for other in names[index + 1 :]:
            assert group_sets[name].isdisjoint(group_sets[other])

    hashes = [
        record["file_hash"]
        for records_in_split in first.splits.values()
        for record in records_in_split
    ]
    assert len(hashes) == len(set(hashes))

    output_dir = tmp_path / "split"
    write_split_manifest(first, output_dir)
    written = {
        name: (output_dir / f"{name}_manifest.jsonl").read_text(encoding="utf-8")
        for name in ("train", "val", "test")
    }
    assert all(value.strip() for value in written.values())


def test_cross_dataset_and_telugu_protocols_remain_blocked() -> None:
    records = _synthetic_records()
    cross_dataset = prepare_split_scenario(
        records,
        scenario="cross_dataset",
        seed=20261129,
        base_dir=SYNTHETIC_BASE_DIR,
    )
    assert cross_dataset["status"] == "BLOCKED"
    assert cross_dataset["metrics"] is None
    assert any("dataset_source" in item for item in cross_dataset["blockers"])

    telugu = build_telugu_evaluation_protocol(records)
    assert telugu["status"] == "BLOCKED"
    assert telugu["eligible_sample_count"] == 0
    assert telugu["metrics"] is None
    assert "does not compute or fabricate" in telugu["metrics_note"]


def test_real_data_gate_blocks_before_writing_any_artifact(tmp_path: Path) -> None:
    config = _real_data_config(tmp_path)
    report = check_experiment_gate(
        config,
        split_set=None,
        governance_report=None,
        dataset_gate_evidence=None,
        authorization=None,
    )
    assert report.status == "BLOCKED"
    assert "no scoped TrainingAuthorization was supplied" in report.blockers
    assert "no verified ExperimentSplitSet was supplied" in report.blockers
    assert "no governance report was supplied" in report.blockers
    assert "explicit_training_approval is False in the experiment config" in report.blockers
    assert config.run_dir.exists() is False
    assert (tmp_path / "missing_manifest.jsonl").exists() is False


def test_dataset_gate_rejects_missing_evidence_and_synthetic_fixture() -> None:
    empty = check_dataset_gate(None)
    assert empty.status == "BLOCKED"
    assert len(empty.blockers) == 12

    synthetic = {"synthetic_fixture_only": True}
    blocked = check_dataset_gate(synthetic)
    assert blocked.status == "BLOCKED"
    assert any("Synthetic fixtures are software tests" in item for item in blocked.blockers)


def test_model_catalog_contracts_are_preserved() -> None:
    for model_id in ("efficientnet_b0_v1", "xception_v1"):
        spec = VISUAL_MODEL_SPECS[model_id]
        assert spec.kind == "classifier"
        assert spec.version == "1.0.0"
        assert spec.implementation_status == "IMPLEMENTED AND TESTED"

    with pytest.raises(UnsupportedArchitectureError):
        build_image_model("xception_style")

    with pytest.raises(ValueError, match="explicit, verified local pretrained_weights_path"):
        build_visual_model("efficientnet_b0_v1", pretrained=True)


def test_cli_blocked_results_have_explicit_exit_codes(tmp_path: Path) -> None:
    governance_output = tmp_path / "governance.json"
    governance = subprocess.run(
        [
            sys.executable,
            "-m",
            "data_engineering.cli",
            "governance",
            "--manifest",
            str(SYNTHETIC_MANIFEST),
            "--base-dir",
            str(SYNTHETIC_BASE_DIR),
            "--json-report",
            str(governance_output),
            "--force",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert governance.returncode == 2
    assert "research_readiness_status" in governance.stdout
    assert "BLOCKED" in governance.stdout

    protocol_output = tmp_path / "cross_dataset.json"
    protocol = subprocess.run(
        [
            sys.executable,
            "-m",
            "data_engineering.cli",
            "protocol",
            "--manifest",
            str(SYNTHETIC_MANIFEST),
            "--base-dir",
            str(SYNTHETIC_BASE_DIR),
            "--scenario",
            "cross_dataset",
            "--output",
            str(protocol_output),
            "--seed",
            "20261129",
            "--force",
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert protocol.returncode == 2
    assert '"status": "BLOCKED"' in protocol.stdout

    readiness = subprocess.run(
        [
            sys.executable,
            "-m",
            "data_engineering.cli",
            "training-readiness",
            "--manifest",
            str(SYNTHETIC_MANIFEST),
        ],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert readiness.returncode == 2
    readiness_report = json.loads(readiness.stdout)
    assert readiness_report["real_dataset_training"] == "BLOCKED"
    assert readiness_report["phase_2_training_run"] == "NOT IMPLEMENTED"


def test_phase3g_documentation_records_the_blocked_result() -> None:
    for relative_path in PHASE3G_DOCS:
        path = REPO_ROOT / relative_path
        assert path.is_file(), relative_path
        text = path.read_text(encoding="utf-8")
        assert "BLOCKED" in text
        assert "IMPLEMENTED AND TESTED" in text

    benchmark = (REPO_ROOT / PHASE3G_DOCS[3]).read_text(encoding="utf-8")
    assert "not a performance result table" in benchmark
    assert "No accuracy, precision, recall, F1" in benchmark

    experiment_root = REPO_ROOT / "experiments" / "visual"
    assert sorted(item.name for item in experiment_root.iterdir()) == ["README.md"]


@pytest.mark.parametrize("relative_path,expected_hash", PROTECTED_HASHES.items())
def test_protected_checkpoints_are_unchanged(relative_path: str, expected_hash: str) -> None:
    digest = hashlib.sha256((REPO_ROOT / relative_path).read_bytes()).hexdigest()
    assert digest == expected_hash
