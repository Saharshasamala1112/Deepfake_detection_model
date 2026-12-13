"""Phase 3N governance: review lifecycle, retention, audit, readiness."""

from __future__ import annotations

import sqlite3

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.persistence import record_analysis

VALID_SHA = "c" * 64
ADMIN = {"Authorization": "Bearer operator-secret"}


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("INDICDEEPGUARD_DB_PATH", str(tmp_path / "gov.db"))
    monkeypatch.setenv("INDICDEEPGUARD_PERSISTENCE_ENABLED", "true")
    monkeypatch.setenv("INDICDEEPGUARD_ADMIN_TOKEN", "operator-secret")
    yield


@pytest.fixture
def client():
    return TestClient(app)



def _evidence(client, evidence_type, uses=None):
    import hashlib

    digest = hashlib.sha256(f"{evidence_type}-{uses}".encode()).hexdigest()
    response = client.post(
        "/evidence-records",
        json={
            "evidence_type": evidence_type,
            "issuer": "Test issuer",
            "title": f"{evidence_type} evidence",
            "content_sha256": digest,
            "permitted_uses": uses or [],
        },
        headers=ADMIN,
    )
    assert response.status_code == 201, response.text
    return response.json()["id"]


def _contribution(client):
    response = client.post(
        "/research/contributions",
        json={
            "filename": "clip.mp4",
            "media_sha256": VALID_SHA,
            "licence": "Example licence",
            "consent_scope": "RESEARCH_CONTRIBUTION_ONLY",
            "label_source": "Publisher labels",
        },
    )
    assert response.status_code == 201
    return response.json()


def _review(client, cid, payload, headers=None):
    return client.post(
        f"/research/contributions/{cid}/review",
        json=payload,
        headers=headers if headers is not None else ADMIN,
    )


def test_approval_requires_evidence_refs_and_stays_ineligible(client):
    record = _contribution(client)
    missing = _review(
        client, record["id"], {"decision": "APPROVED", "reviewer": "reviewer-1"}
    )
    assert missing.status_code == 400

    provenance_ref = _evidence(client, "PROVENANCE")
    licence_ref = _evidence(client, "LICENCE", ["research", "training", "evaluation"])
    approved = _review(
        client,
        record["id"],
        {
            "decision": "APPROVED",
            "reviewer": "reviewer-1",
            "provenance_ref": provenance_ref,
            "licence_evidence_ref": licence_ref,
        },
    )
    assert approved.status_code == 200
    body = approved.json()
    assert body["status"] == "APPROVED"
    assert body["reviewed_by"] == "reviewer-1"
    assert body["training_eligible"] is False
    assert body["evaluation_eligible"] is False

    duplicate = _review(
        client,
        record["id"],
        {
            "decision": "APPROVED",
            "reviewer": "reviewer-1",
            "provenance_ref": provenance_ref,
            "licence_evidence_ref": licence_ref,
        },
    )
    assert duplicate.status_code == 409


def test_reject_and_withdraw_lifecycle(client):
    record = _contribution(client)
    no_reason = _review(
        client, record["id"], {"decision": "REJECTED", "reviewer": "reviewer-1"}
    )
    assert no_reason.status_code == 400

    needs_more = _review(
        client,
        record["id"],
        {"decision": "NEEDS_MORE_INFORMATION", "reviewer": "reviewer-1", "reason": "Missing licence text"},
    )
    assert needs_more.status_code == 200
    assert needs_more.json()["status"] == "NEEDS_MORE_INFORMATION"

    withdrawn = _review(
        client,
        record["id"],
        {"decision": "WITHDRAWN", "reviewer": "contributor"},
    )
    assert withdrawn.status_code == 200
    terminal = _review(
        client, record["id"], {"decision": "REJECTED", "reviewer": "r", "reason": "x"}
    )
    assert terminal.status_code == 409


def test_admin_gate_fails_closed(client, monkeypatch):
    record = _contribution(client)
    monkeypatch.delenv("INDICDEEPGUARD_ADMIN_TOKEN", raising=False)
    unset = _review(client, record["id"], {"decision": "WITHDRAWN", "reviewer": "r"})
    assert unset.status_code == 503
    assert unset.json()["error_type"] == "admin_not_configured"

    monkeypatch.setenv("INDICDEEPGUARD_ADMIN_TOKEN", "operator-secret")
    wrong = _review(
        client,
        record["id"],
        {"decision": "WITHDRAWN", "reviewer": "r"},
        headers={"Authorization": "Bearer wrong"},
    )
    assert wrong.status_code == 401


def _record_one():
    result = {
        "status": "success",
        "filename": "frame.png",
        "prediction": "REAL",
        "fake_probability": 0.2,
        "forensics": {
            "input_metadata": {"sha256": "d" * 64},
            "model_identity": {"model_id": "efficientnet_b0_v1"},
        },
    }
    record_id = record_analysis(kind="image", result=result)
    assert record_id
    return record_id


def test_retention_lifecycle_and_audit(client):
    record_id = _record_one()
    contribution = _contribution(client)

    archived = client.post(
        f"/investigations/{record_id}/retention",
        json={"action": "archive"},
        headers=ADMIN,
    )
    assert archived.status_code == 200
    assert archived.json()["retention_state"] == "ARCHIVED"

    restored = client.post(
        f"/investigations/{record_id}/retention",
        json={"action": "restore"},
        headers=ADMIN,
    )
    assert restored.status_code == 200
    assert restored.json()["retention_state"] == "ACTIVE"

    no_reason = client.post(
        f"/investigations/{record_id}/retention", json={"action": "delete"}, headers=ADMIN
    )
    assert no_reason.status_code == 400

    deleted = client.post(
        f"/investigations/{record_id}/retention",
        json={"action": "delete", "reason": "Retention expired"},
        headers=ADMIN,
    )
    assert deleted.status_code == 200
    assert deleted.json()["retention_state"] == "DELETED"
    assert deleted.json()["result"] is None

    listing = client.get("/investigations").json()["investigations"]
    assert all(item["id"] != record_id for item in listing)
    with_deleted = client.get("/investigations?include_deleted=true").json()["investigations"]
    assert any(item["id"] == record_id for item in with_deleted)

    again = client.post(
        f"/investigations/{record_id}/retention",
        json={"action": "delete", "reason": "again"},
        headers=ADMIN,
    )
    assert again.status_code == 409

    # Contributions are never touched by investigation deletion.
    contributions = client.get("/research/contributions").json()["contributions"]
    assert [item["id"] for item in contributions] == [contribution["id"]]

    events = client.get("/audit-events?entity_id=" + record_id).json()["events"]
    actions = {event["action"] for event in events}
    assert {"investigation.archive", "investigation.restore", "investigation.delete"} <= actions


def test_readiness_report_is_fail_closed(client):
    _contribution(client)
    response = client.get("/research/readiness")
    assert response.status_code == 200
    body = response.json()
    assert body["ready"] is False
    gates = {gate["id"]: gate for gate in body["gates"]}
    assert gates["ownership_and_source"]["status"] == "BLOCKED"
    assert gates["annotation_readiness"]["status"] == "BLOCKED"
    assert gates["identity_and_leakage"]["status"] == "BLOCKED"
    assert gates["research_authorization"]["status"] == "BLOCKED"
    assert gates["consent_and_ethics"]["status"] == "BLOCKED"
    assert body["contributions"]["total"] == 1
    snapshot = body["phase2_training_readiness"]["checkpoint_integrity_snapshot"]
    assert snapshot["best_model.pth"]["sha256"].startswith("acca0ecf")


def test_migration_from_pre_3n_schema(tmp_path, monkeypatch):
    from backend.persistence import list_investigations, list_research_contributions

    db = tmp_path / "old.db"
    connection = sqlite3.connect(str(db))
    sha = "e" * 64
    connection.executescript(
        f"""
        CREATE TABLE investigations (
            id TEXT PRIMARY KEY, kind TEXT, status TEXT, created_at TEXT,
            filename TEXT, media_sha256 TEXT, model_id TEXT,
            checkpoint_name TEXT, prediction TEXT, score REAL,
            error_type TEXT, result_json TEXT NOT NULL
        );
        INSERT INTO investigations VALUES (
            'INV-old', 'image', 'success', '2026-01-01T00:00:00+00:00',
            'old.png', '{sha}', 'efficientnet_b0_v1', 'best_model.pth',
            'REAL', 0.1, NULL, '{{"status": "success"}}'
        );
        CREATE TABLE research_contributions (
            id TEXT PRIMARY KEY, created_at TEXT, filename TEXT,
            media_sha256 TEXT, licence TEXT, consent_scope TEXT,
            label_source TEXT, status TEXT,
            training_eligible INTEGER DEFAULT 0,
            evaluation_eligible INTEGER DEFAULT 0, notes TEXT
        );
        """
    )
    connection.commit()
    connection.close()
    monkeypatch.setenv("INDICDEEPGUARD_DB_PATH", str(db))

    records = list_investigations()
    assert len(records) == 1
    assert records[0]["retention_state"] == "ACTIVE"
    assert list_research_contributions() == []
