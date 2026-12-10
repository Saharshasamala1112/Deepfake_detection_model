"""Phase 3L reproducibility, provenance, audit-trail and release-gate tests.

Synthetic fixtures only. No dataset, checkpoint or source artifact is modified.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from core.evaluation import CalibrationArtifact, current_research_status
from core.reproducibility import (
    AUDIT_EVENT_TYPES,
    GENESIS_PREVIOUS_HASH,
    PROVENANCE_SCHEMA,
    AuditEvent,
    AuditTrailError,
    CheckpointAuditError,
    ExperimentProvenanceManifest,
    ReleaseCheck,
    ReleaseGateError,
    ReleaseLevelAssessment,
    append_audit_event,
    assess_release_readiness,
    audit_chain_to_dict,
    audit_checkpoint,
    audit_reproducibility,
    current_release_readiness,
    inspect_audit_chain,
    load_audit_chain,
    validate_provenance_mapping,
    validate_provenance_payload,
    verify_audit_chain,
    write_audit_chain,
)

CHECKPOINT_SHA = "a" * 64
PROTECTED_BEST = "acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb"
PROTECTED_TRAINING = "17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008"
TIMESTAMP = "2026-12-10T00:00:00+00:00"


def _provenance(**overrides) -> dict:
    values = {
        "schema": PROVENANCE_SCHEMA,
        "schema_version": "1.0",
        "experiment_id": "EXP_0001",
        "created_at_utc": TIMESTAMP,
        "research_protocol_id": "PROTOCOL_0001",
        "research_protocol_version": "1.0",
        "datasets": [
            {
                "dataset_id": "DATASET_A",
                "registry_version": "2.0",
                "integrity_manifest_reference": "INTEGRITY_0001",
                "authorization_evidence_reference": "AUTH_0001",
            }
        ],
        "annotations": [
            {
                "annotation_package_id": "ANNOTATION_PKG_1",
                "annotation_package_version": "1.0",
                "approval_status": "APPROVED",
            }
        ],
        "split_manifest_reference": "SPLIT_0001",
        "group_isolation_evidence_reference": "GROUP_0001",
        "model_architecture_id": "TemporalTransformer-v1",
        "model_configuration": {"hidden_dim": 8, "layers": 1},
        "checkpoint_sha256": CHECKPOINT_SHA,
        "preprocessing_config_reference": "PREPROCESS_0001",
        "preprocessing_version": "1.0",
        "training_config_reference": "TRAINING_0001",
        "evaluation_protocol_reference": "EVALUATION_0001",
        "random_seeds": [42],
        "software_version": "0.1.0",
        "dependency_fingerprint": "fingerprint-v1",
        "hardware_runtime": {"device": "cpu", "python": "3.13"},
        "operator_reference": "OPERATOR_0001",
        "approval_reference": "APPROVAL_0001",
        "git_commit": "368a1a6",
        "working_tree_dirty": True,
    }
    values.update(overrides)
    return values


def _manifest(**overrides) -> ExperimentProvenanceManifest:
    return ExperimentProvenanceManifest.from_mapping(_provenance(**overrides))


def _artifact(checkpoint_sha: str = CHECKPOINT_SHA) -> CalibrationArtifact:
    return CalibrationArtifact(
        temperature=1.0,
        fitted_on_split="validation",
        sample_count=10,
        positive_count=5,
        model_id="model",
        checkpoint_sha256=checkpoint_sha,
        pre_calibration={},
        post_calibration={},
    )


def _chain() -> tuple[AuditEvent, ...]:
    events = append_audit_event(
        (),
        event_type="DATASET_INTAKE_APPROVED",
        payload={"dataset_id": "DATASET_A"},
        timestamp_utc=TIMESTAMP,
    )
    events = append_audit_event(
        events,
        event_type="CHECKPOINT_REGISTERED",
        payload={"artifact_id": "best_model.pth"},
        timestamp_utc="2026-12-10T00:01:00+00:00",
    )
    events = append_audit_event(
        events,
        event_type="EVALUATION_COMPLETED",
        payload={"experiment_id": "EXP_0001"},
        timestamp_utc="2026-12-10T00:02:00+00:00",
    )
    return events


# ---------------------------------------------------------------------------
# Provenance manifest
# ---------------------------------------------------------------------------


def test_provenance_manifest_round_trip_and_fingerprint():
    manifest = _manifest()
    restored = ExperimentProvenanceManifest.from_mapping(manifest.to_dict())
    assert restored == manifest
    assert restored.fingerprint == manifest.fingerprint
    changed = _manifest(random_seeds=(7,))
    assert changed.fingerprint != manifest.fingerprint
    json.dumps(manifest.to_dict())


def test_provenance_missing_required_fields():
    values = _provenance()
    del values["checkpoint_sha256"]
    del values["operator_reference"]
    errors = validate_provenance_mapping(values)
    assert any("checkpoint_sha256" in error for error in errors)
    assert any("operator_reference" in error for error in errors)


def test_provenance_unsupported_schema_and_version():
    assert validate_provenance_mapping(_provenance(schema="wrong")) 
    assert validate_provenance_mapping(_provenance(schema_version="9.9"))


def test_provenance_clean_tree_requires_commit():
    values = _provenance(working_tree_dirty=False, git_commit=None)
    errors = validate_provenance_mapping(values)
    assert any("clean working tree" in error for error in errors)


def test_provenance_invalid_checkpoint_hash():
    errors = validate_provenance_mapping(_provenance(checkpoint_sha256="not-a-hash"))
    assert any("checkpoint_sha256" in error for error in errors)


def test_provenance_timestamp_must_be_utc():
    assert validate_provenance_mapping(_provenance(created_at_utc="2026-12-10T00:00:00"))
    assert validate_provenance_mapping(_provenance(created_at_utc="2026-12-10T00:00:00+05:30"))
    assert not validate_provenance_mapping(_provenance(created_at_utc="2026-12-10T00:00:00Z"))


def test_provenance_rejects_secret_like_references():
    errors = validate_provenance_mapping(_provenance(operator_reference="secret-token"))
    assert errors


def test_provenance_rejects_duplicate_dataset_ids():
    duplicate = _provenance()["datasets"] * 2
    errors = validate_provenance_mapping(_provenance(datasets=duplicate))
    assert any("unique" in error for error in errors)


def test_provenance_rejects_invalid_annotation_status():
    errors = validate_provenance_mapping(
        _provenance(
            annotations=[
                {
                    "annotation_package_id": "ANNOTATION_PKG_1",
                    "annotation_package_version": "1.0",
                    "approval_status": "PROBABLY",
                }
            ]
        )
    )
    assert errors


def test_provenance_payload_result_structure():
    valid = validate_provenance_payload(_provenance())
    assert valid.valid is True
    assert valid.manifest is not None
    invalid = validate_provenance_payload(_provenance(checkpoint_sha256="x"))
    assert invalid.valid is False
    assert invalid.manifest is None
    assert invalid.to_dict()["experiment_id"] == "EXP_0001"


# ---------------------------------------------------------------------------
# Checkpoint provenance
# ---------------------------------------------------------------------------


def test_checkpoint_audit_protected_hash_match():
    audit = audit_checkpoint(
        "best_model.pth",
        base_dir=".",
        protected_hashes={"best_model.pth": PROTECTED_BEST},
    )
    assert audit.artifact_id == "best_model.pth"
    assert audit.sha256 == PROTECTED_BEST
    assert audit.integrity_status == "PROTECTED_HASH_MATCH"
    assert audit.protected_artifact is True
    assert audit.deserialized is False
    assert audit.model_validity == "NOT_ASSESSED"
    assert audit.trained_status == "NOT_INFERRED"
    assert audit.calibration_compatibility == "NOT_APPLICABLE"
    assert audit.file_size_bytes > 0


def test_checkpoint_audit_protected_hash_mismatch():
    audit = audit_checkpoint(
        "best_model.pth",
        protected_hashes={"best_model.pth": "f" * 64},
    )
    assert audit.integrity_status == "PROTECTED_HASH_MISMATCH"


def test_checkpoint_audit_never_modifies_the_file():
    from core.reproducibility.checkpoints import _sha256_file

    before = _sha256_file(Path("best_model.pth"))
    audit_checkpoint("best_model.pth", protected_hashes={"best_model.pth": PROTECTED_BEST})
    assert _sha256_file(Path("best_model.pth")) == before


def test_checkpoint_audit_calibration_compatibility():
    compatible = audit_checkpoint(
        "best_model.pth", calibration_artifact=_artifact(PROTECTED_BEST)
    )
    assert compatible.calibration_compatibility == "COMPATIBLE"
    assert compatible.validation_status == "CALIBRATION_COMPATIBLE"
    incompatible = audit_checkpoint(
        "best_model.pth", calibration_artifact=_artifact("b" * 64)
    )
    assert incompatible.calibration_compatibility == "INCOMPATIBLE"
    assert incompatible.validation_status == "CALIBRATION_INCOMPATIBLE"


def test_checkpoint_audit_missing_file(tmp_path: Path):
    with pytest.raises(CheckpointAuditError):
        audit_checkpoint(tmp_path / "missing.pth")


def test_checkpoint_audit_rejects_absolute_artifact_id():
    from core.reproducibility.checkpoints import CheckpointAudit

    with pytest.raises(CheckpointAuditError):
        CheckpointAudit(
            artifact_id="/home/user/best.pth",
            sha256=CHECKPOINT_SHA,
            file_size_bytes=1,
            integrity_status="HASH_VERIFIED",
            protected_artifact=False,
            calibration_compatibility="NOT_APPLICABLE",
            validation_status="NOT_ASSESSED",
        )


# ---------------------------------------------------------------------------
# Audit trail
# ---------------------------------------------------------------------------


def test_audit_chain_is_valid_and_genesis_linked():
    events = _chain()
    assert events[0].previous_event_sha256 == GENESIS_PREVIOUS_HASH
    assert events[0].sequence == 0
    assert events[1].previous_event_sha256 == events[0].event_sha256
    report = verify_audit_chain(events)
    assert report["valid"] is True
    assert report["status"] == "VALID"
    assert report["event_count"] == 3


def test_audit_chain_canonical_serialization_is_deterministic():
    first = audit_chain_to_dict(_chain())
    second = audit_chain_to_dict(_chain())
    assert first == second
    assert json.dumps(first, sort_keys=True) == json.dumps(second, sort_keys=True)


def test_audit_chain_detects_modification():
    events = _chain()
    tampered = AuditEvent.from_dict(
        {**events[1].to_dict(), "payload": {"artifact_id": "other.pth"}}
    )
    report = verify_audit_chain((events[0], tampered, events[2]))
    assert report["valid"] is False
    assert any("modified" in error for error in report["errors"])


def test_audit_chain_detects_deletion():
    events = _chain()
    report = verify_audit_chain((events[0], events[2]))
    assert report["valid"] is False
    assert any("sequence" in error for error in report["errors"])


def test_audit_chain_detects_duplication():
    events = _chain()
    report = verify_audit_chain((events[0], events[1], events[1], events[2]))
    assert report["valid"] is False
    assert any("duplicate" in error for error in report["errors"])


def test_audit_chain_detects_reordering():
    events = _chain()
    report = verify_audit_chain((events[1], events[0], events[2]))
    assert report["valid"] is False
    assert any("sequence" in error for error in report["errors"])


def test_audit_chain_trusted_root():
    events = _chain()
    assert verify_audit_chain(
        events, trusted_root=GENESIS_PREVIOUS_HASH
    )["valid"] is True
    assert verify_audit_chain(events, trusted_root="f" * 64)["valid"] is False


def test_audit_chain_empty_is_not_valid():
    report = verify_audit_chain(())
    assert report["valid"] is False
    assert report["status"] == "EMPTY"


def test_audit_event_rejects_invalid_type_and_secret_payload():
    with pytest.raises(AuditTrailError):
        append_audit_event(
            (),
            event_type="NOT_A_REAL_EVENT",
            payload={},
            timestamp_utc=TIMESTAMP,
        )
    assert "DATASET_INTAKE_APPROVED" in AUDIT_EVENT_TYPES
    with pytest.raises(AuditTrailError):
        append_audit_event(
            (),
            event_type="DATASET_INTAKE_APPROVED",
            payload={"api_key": "value"},
            timestamp_utc=TIMESTAMP,
        )


def test_audit_chain_write_and_load_round_trip(tmp_path: Path):
    events = _chain()
    destination = tmp_path / "audit_chain.json"
    written = write_audit_chain(events, destination)
    assert written == destination
    assert load_audit_chain(destination) == events
    with pytest.raises(FileExistsError):
        write_audit_chain(events, destination)
    write_audit_chain(events, destination, overwrite=True)


def test_audit_chain_load_refuses_tampered_file(tmp_path: Path):
    events = _chain()
    payload = audit_chain_to_dict(events)
    payload["events"][1]["payload"]["artifact_id"] = "other.pth"
    destination = tmp_path / "tampered.json"
    destination.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(AuditTrailError):
        load_audit_chain(destination)
    report = inspect_audit_chain(destination)
    assert report["valid"] is False
    assert report["status"] == "TAMPERED"


def test_audit_chain_declared_head_mismatch(tmp_path: Path):
    events = _chain()
    payload = audit_chain_to_dict(events)
    payload["chain_head_sha256"] = "f" * 64
    destination = tmp_path / "head.json"
    destination.write_text(json.dumps(payload), encoding="utf-8")
    report = inspect_audit_chain(destination)
    assert report["valid"] is False
    assert any("chain head" in error for error in report["errors"])


# ---------------------------------------------------------------------------
# Reproducibility auditor
# ---------------------------------------------------------------------------


def _real_audit():
    return audit_checkpoint("best_model.pth", base_dir=".")


def _full_audit(**manifest_overrides):
    audit = _real_audit()
    values = dict(
        checkpoint_sha256=audit.sha256,
        working_tree_dirty=False,
        git_commit="368a1a6",
    )
    values.update(manifest_overrides)
    manifest = _manifest(**values)
    return audit_reproducibility(
        manifest,
        checkpoint_audits=(audit,),
        dataset_readiness={"DATASET_A": "READY"},
        split_evidence={"status": "PASS"},
        annotation_status="APPROVED",
        software_fingerprint="fingerprint-v1",
        current_git_commit="368a1a6",
    )


def test_reproducibility_schema_valid_alone_is_not_reproducible():
    report = audit_reproducibility(_manifest())
    assert report.status == "CHECKPOINT_UNVERIFIED"
    assert report.checks["manifest_schema"] == "PASS"
    assert report.status != "REPRODUCIBLE"


def test_reproducibility_complete_evidence():
    report = _full_audit()
    assert report.status == "REPRODUCIBLE"
    assert set(report.checks.values()) <= {"PASS", "NOT_APPLICABLE"}


def test_reproducibility_dirty_tree_is_never_a_release():
    report = _full_audit(working_tree_dirty=True)
    assert report.status == "REPRODUCIBLE_WITH_WARNINGS"
    assert any("dirty" in warning for warning in report.warnings)


def test_reproducibility_dataset_blocked():
    audit = _real_audit()
    report = audit_reproducibility(
        _manifest(checkpoint_sha256=audit.sha256),
        checkpoint_audits=(audit,),
        dataset_readiness={"DATASET_A": "BLOCKED"},
        split_evidence={"status": "PASS"},
        annotation_status="APPROVED",
    )
    assert report.status == "DATASET_BLOCKED"


def test_reproducibility_split_blocked():
    audit = _real_audit()
    report = audit_reproducibility(
        _manifest(checkpoint_sha256=audit.sha256),
        checkpoint_audits=(audit,),
        dataset_readiness={"DATASET_A": "READY"},
        split_evidence={"status": "BLOCKED"},
        annotation_status="APPROVED",
    )
    assert report.status == "SPLIT_BLOCKED"


def test_reproducibility_checkpoint_mismatch():
    report = audit_reproducibility(
        _manifest(checkpoint_sha256="b" * 64),
        checkpoint_audits=(_real_audit(),),
        dataset_readiness={"DATASET_A": "READY"},
        split_evidence={"status": "PASS"},
        annotation_status="APPROVED",
    )
    assert report.status == "ARTIFACT_MISMATCH"


def test_reproducibility_calibration_incompatible():
    audit = _real_audit()
    incompatible = audit_checkpoint(
        "best_model.pth", calibration_artifact=_artifact("c" * 64)
    )
    report = audit_reproducibility(
        _manifest(
            checkpoint_sha256=audit.sha256,
            calibration_artifact_identity="CALIBRATION_0001",
        ),
        checkpoint_audits=(incompatible,),
        dataset_readiness={"DATASET_A": "READY"},
        split_evidence={"status": "PASS"},
        annotation_status="APPROVED",
    )
    assert report.status == "ARTIFACT_MISMATCH"


def test_reproducibility_software_fingerprint_mismatch():
    report = _full_audit()
    mismatch = audit_reproducibility(
        _manifest(
            checkpoint_sha256=_real_audit().sha256,
            working_tree_dirty=False,
        ),
        checkpoint_audits=(_real_audit(),),
        dataset_readiness={"DATASET_A": "READY"},
        split_evidence={"status": "PASS"},
        annotation_status="APPROVED",
        software_fingerprint="different-fingerprint",
        current_git_commit="368a1a6",
    )
    assert report.status == "REPRODUCIBLE"
    assert mismatch.status == "INCOMPLETE_PROVENANCE"


def test_reproducibility_invalid_manifest_mapping():
    report = audit_reproducibility({"schema": "wrong"})
    assert report.status == "SCHEMA_INVALID"
    assert report.findings


# ---------------------------------------------------------------------------
# Release gates
# ---------------------------------------------------------------------------


def test_current_release_levels_are_separate():
    report = current_release_readiness()
    assert report.level("SOFTWARE_RELEASE").status == "READY"
    assert report.level("RESEARCH_ARTIFACT_RELEASE").status == "BLOCKED"
    assert report.level("PRODUCTION_RELEASE").status == "BLOCKED"


def test_one_ready_level_does_not_imply_another():
    report = assess_release_readiness(
        software={item: True for item in (
            "tests_pass",
            "api_security_defaults_verified",
            "experimental_outputs_marked",
            "dependencies_and_configuration_documented",
            "known_software_limitations_disclosed",
        )},
        research={item: True for item in (
            "dataset_authorization_verified",
            "dataset_provenance_and_integrity_verified",
            "annotations_approved",
            "leakage_safe_split_approved",
            "checkpoint_provenance_established",
            "evaluation_and_calibration_completed",
            "reproducibility_audit_passed",
            "responsible_research_approval_recorded",
        )},
        production={},
    )
    assert report.level("SOFTWARE_RELEASE").status == "READY"
    assert report.level("RESEARCH_ARTIFACT_RELEASE").status == "READY"
    assert report.level("PRODUCTION_RELEASE").status == "BLOCKED"
    blockers = report.level("PRODUCTION_RELEASE").blockers
    assert any(blocker.startswith("unknown:") for blocker in blockers)


def test_release_missing_item_is_unknown_not_passed():
    report = assess_release_readiness(software={}, research={}, production={})
    software = report.level("SOFTWARE_RELEASE")
    assert software.status == "BLOCKED"
    assert all(check.status == "UNKNOWN" for check in software.checks)


def test_release_rejects_unknown_evidence_keys():
    with pytest.raises(ReleaseGateError):
        assess_release_readiness(
            software={"not_an_item": True}, research={}, production={}
        )


def test_release_ready_requires_every_item_passed():
    with pytest.raises(ReleaseGateError):
        ReleaseLevelAssessment(
            level="SOFTWARE_RELEASE",
            status="READY",
            checks=(ReleaseCheck(item="tests_pass", status="BLOCKED"),),
            blockers=(),
        )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _write_json(path: Path, payload) -> Path:
    path.write_text(json.dumps(payload), encoding="utf-8")
    return path


def test_cli_provenance_validate(tmp_path: Path, capsys) -> None:
    from data_engineering.cli import main

    valid = _write_json(tmp_path / "provenance.json", _provenance())
    assert main(["provenance-validate", "--manifest", str(valid)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    invalid = _write_json(
        tmp_path / "invalid.json", _provenance(checkpoint_sha256="bad")
    )
    assert main(["provenance-validate", "--manifest", str(invalid)]) == 2


def test_cli_checkpoint_audit(tmp_path: Path, capsys) -> None:
    from data_engineering.cli import main

    assert (
        main(
            [
                "checkpoint-audit",
                "--checkpoint",
                "best_model.pth",
                "--protected-sha256",
                PROTECTED_BEST,
            ]
        )
        == 0
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["audit"]["integrity_status"] == "PROTECTED_HASH_MATCH"
    assert payload["audit"]["deserialized"] is False


def test_cli_audit_chain_verify(tmp_path: Path, capsys) -> None:
    from data_engineering.cli import main

    chain = tmp_path / "chain.json"
    write_audit_chain(_chain(), chain)
    assert main(["audit-chain-verify", "--chain", str(chain)]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["verification"]["valid"] is True
    tampered = json.loads(chain.read_text(encoding="utf-8"))
    tampered["events"][0]["payload"]["dataset_id"] = "OTHER"
    bad = _write_json(tmp_path / "tampered.json", tampered)
    assert main(["audit-chain-verify", "--chain", str(bad)]) == 2


def test_cli_research_release_readiness(capsys) -> None:
    from data_engineering.cli import main

    assert main(["research-release-readiness"]) == 2
    payload = json.loads(capsys.readouterr().out)
    levels = {level["level"]: level["status"] for level in payload["levels"]}
    assert levels["SOFTWARE_RELEASE"] == "READY"
    assert levels["RESEARCH_ARTIFACT_RELEASE"] == "BLOCKED"
    assert levels["PRODUCTION_RELEASE"] == "BLOCKED"


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------


def test_regression_phase3k_research_state_unchanged():
    assert current_research_status().status == "DATA_BLOCKED"


def test_regression_phase3i_annotation_validator_importable():
    from data_engineering.temporal_annotations import validate_annotation_document

    assert callable(validate_annotation_document)


def test_regression_phase3h5_video_api_disabled_by_default():
    from core.config import get_settings

    settings = get_settings()
    assert settings.video_api_enabled is False
    assert settings.video_api_token is None


def test_regression_canonical_schemas_unchanged():
    from data_engineering.manifest import SCHEMA_VERSION
    from data_engineering.registry import load_registry

    assert SCHEMA_VERSION == "1.0"
    assert load_registry()["registry_version"] == "2.0"


def test_regression_forensic_evidence_contract():
    from core.interfaces.contracts import EvidenceItem, validate_evidence_item

    item = EvidenceItem(
        kind="frame_timestamp",
        modality="video",
        description="Caller-supplied frame timestamp",
        frame_index=10,
        timestamp_seconds=0.4,
        interval=(0.4, 0.8),
        provenance="ANNOTATOR_FIXTURE",
    )
    assert validate_evidence_item(item) == []
