"""Phase 3O: evidence verification, licence use, splits, authorization."""

from __future__ import annotations

import hashlib
import json

import pytest
from fastapi.testclient import TestClient

from backend.app import app

ADMIN = {"Authorization": "Bearer operator-secret"}
SHA = "c" * 64


@pytest.fixture(autouse=True)
def _isolated(tmp_path, monkeypatch):
    monkeypatch.setenv("INDICDEEPGUARD_DB_PATH", str(tmp_path / "ev.db"))
    monkeypatch.setenv("INDICDEEPGUARD_PERSISTENCE_ENABLED", "true")
    monkeypatch.setenv("INDICDEEPGUARD_ADMIN_TOKEN", "operator-secret")
    monkeypatch.setenv("INDICDEEPGUARD_EVIDENCE_DIR", str(tmp_path / "evidence"))
    monkeypatch.setenv("INDICDEEPGUARD_EXPERIMENTS_DIR", str(tmp_path / "experiments"))
    yield


@pytest.fixture
def client():
    return TestClient(app)


def _register(client, payload, headers=ADMIN):
    return client.post("/evidence-records", json=payload, headers=headers)


def _evidence(client, evidence_type, uses=None, **extra):
    digest = hashlib.sha256(f"{evidence_type}-{extra}".encode()).hexdigest()
    payload = {
        "evidence_type": evidence_type,
        "issuer": "Test issuer",
        "title": f"{evidence_type} evidence",
        "content_sha256": digest,
        "permitted_uses": uses or [],
    }
    payload.update(extra)
    response = _register(client, payload)
    assert response.status_code == 201, response.text
    return response.json()


def _contribution(client):
    response = client.post(
        "/research/contributions",
        json={
            "filename": "clip.mp4",
            "media_sha256": SHA,
            "licence": "Example licence",
            "consent_scope": "RESEARCH_CONTRIBUTION_ONLY",
            "label_source": "Publisher labels",
        },
    )
    assert response.status_code == 201
    return response.json()


def _approve(client, cid, provenance_ref, licence_ref):
    return client.post(
        f"/research/contributions/{cid}/review",
        json={
            "decision": "APPROVED",
            "reviewer": "reviewer-1",
            "provenance_ref": provenance_ref,
            "licence_evidence_ref": licence_ref,
        },
        headers=ADMIN,
    )


def test_unresolved_string_refs_fail_closed(client):
    record = _contribution(client)
    response = _approve(client, record["id"], "provenance/record-1", "licence/terms-v1")
    assert response.status_code == 400
    assert "does not resolve" in response.json()["error"]


def test_expired_evidence_cannot_approve(client):
    record = _contribution(client)
    provenance = _evidence(client, "PROVENANCE")
    expired = _evidence(
        client, "LICENCE", ["research", "training"], expires_at="2020-01-01"
    )
    assert expired["verification_status"] == "EXPIRED"
    response = _approve(client, record["id"], provenance["id"], expired["id"])
    assert response.status_code == 400
    assert "EXPIRED" in response.json()["error"]


def test_licence_without_training_use_cannot_approve(client):
    record = _contribution(client)
    provenance = _evidence(client, "PROVENANCE")
    research_only = _evidence(client, "LICENCE", ["research"])
    response = _approve(client, record["id"], provenance["id"], research_only["id"])
    assert response.status_code == 400
    assert "research and training" in response.json()["error"]


def test_local_evidence_hash_mismatch_detected(client, tmp_path):
    evidence_dir = tmp_path / "evidence"
    evidence_dir.mkdir(parents=True)
    doc = evidence_dir / "licence.txt"
    doc.write_text("licence v1", encoding="utf-8")
    good_hash = hashlib.sha256(b"licence v1").hexdigest()

    wrong = _register(
        client,
        {
            "evidence_type": "LICENCE",
            "issuer": "Test issuer",
            "title": "Licence",
            "content_sha256": "0" * 64,
            "permitted_uses": ["research", "training"],
            "local_path": "licence.txt",
        },
    )
    assert wrong.status_code == 400

    record = _evidence(
        client,
        "PROVENANCE",
        local_path="licence.txt",
        content_sha256=good_hash,
    )
    assert record["verification_status"] == "VERIFIED"

    doc.write_text("tampered", encoding="utf-8")
    tampered = _contribution(client)
    licence = _evidence(client, "LICENCE", ["research", "training"])
    response = _approve(client, tampered["id"], record["id"], licence["id"])
    assert response.status_code == 400
    assert "HASH_MISMATCH" in response.json()["error"]


def test_evidence_registration_requires_operator(client):
    payload = {
        "evidence_type": "PROVENANCE",
        "issuer": "Test issuer",
        "title": "Doc",
        "content_sha256": "a" * 64,
    }
    assert _register(client, payload, headers={}).status_code == 401


def _write_split(tmp_path, *, leak=False):
    experiments = tmp_path / "experiments" / "visual"
    experiments.mkdir(parents=True, exist_ok=True)
    payload = {
        "split_id": "split-001",
        "seed": 7,
        "group_policy": "identity",
        "train_ids": ["s1", "s2"],
        "val_ids": ["s3"],
        "test_ids": ["s4"],
        "sample_groups": {
            "s1": "g1",
            "s2": "g2",
            "s3": "g1" if leak else "g3",
            "s4": "g4",
        },
    }
    path = experiments / "split-001.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_split_manifest_and_experiment_authorization(tmp_path, client):
    split_hash = _write_split(tmp_path)
    readiness = client.get("/research/readiness").json()
    gates = {gate["id"]: gate["status"] for gate in readiness["gates"]}
    assert gates["split_manifest_integrity"] == "READY"
    assert gates["identity_and_leakage"] == "READY"

    created = client.post(
        "/experiments/authorize",
        json={
            "dataset_id": "example-dataset",
            "dataset_version": "1.0",
            "task": "image_classification",
            "modalities": ["image"],
            "permitted_uses": ["training", "evaluation"],
            "split_manifest_hash": split_hash,
            "architecture": "efficientnet_b0",
            "approver": "principal-investigator",
        },
        headers=ADMIN,
    )
    assert created.status_code == 201, created.text
    assert created.json()["status"] == "AUTHORIZED"

    readiness = client.get("/research/readiness").json()
    gates = {gate["id"]: gate["status"] for gate in readiness["gates"]}
    assert gates["research_authorization"] == "READY"
    assert readiness["ready"] is False  # other gates still block


def test_authorization_rejects_unknown_split_hash(tmp_path, client):
    _write_split(tmp_path)
    response = client.post(
        "/experiments/authorize",
        json={
            "dataset_id": "example-dataset",
            "dataset_version": "1.0",
            "task": "image_classification",
            "split_manifest_hash": "0" * 64,
            "approver": "principal-investigator",
        },
        headers=ADMIN,
    )
    assert response.status_code == 400


def test_leaking_split_is_rejected(tmp_path, client):
    split_hash = _write_split(tmp_path, leak=True)
    readiness = client.get("/research/readiness").json()
    gates = {gate["id"]: gate for gate in readiness["gates"]}
    assert gates["split_manifest_integrity"]["status"] == "BLOCKED"
    assert "leakage" in gates["identity_and_leakage"]["failure_reason"]

    response = client.post(
        "/experiments/authorize",
        json={
            "dataset_id": "example-dataset",
            "dataset_version": "1.0",
            "task": "image_classification",
            "split_manifest_hash": split_hash,
            "approver": "principal-investigator",
        },
        headers=ADMIN,
    )
    assert response.status_code == 400


def test_readiness_gates_have_evidence_shape(client):
    body = client.get("/research/readiness").json()
    assert body["ready"] is False
    ids = {gate["id"] for gate in body["gates"]}
    assert {
        "ownership_and_source",
        "licence_and_permitted_use",
        "consent_and_ethics",
        "media_integrity",
        "label_provenance",
        "annotation_readiness",
        "identity_and_leakage",
        "split_manifest_integrity",
        "research_authorization",
    } <= ids
    for gate in body["gates"]:
        assert gate["status"] in {"READY", "BLOCKED", "INCOMPLETE", "REJECTED", "EXPIRED", "UNVERIFIABLE"}
        assert gate["verification_method"]
        assert gate["checked_at"]
        if gate["status"] != "READY":
            assert gate["failure_reason"]
