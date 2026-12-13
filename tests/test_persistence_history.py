"""Persistence, history and research-consent ledger tests (software only)."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from backend.app import app
from core.config import get_settings

VALID_SHA = "a" * 64


@pytest.fixture(autouse=True)
def _isolated_db(tmp_path, monkeypatch):
    monkeypatch.setenv("INDICDEEPGUARD_DB_PATH", str(tmp_path / "history.db"))
    monkeypatch.setenv("INDICDEEPGUARD_PERSISTENCE_ENABLED", "true")
    yield


@pytest.fixture
def client():
    return TestClient(app)


def test_gradcam_artifact_is_serialized_for_frontend(synthetic_image, client):
    with open(synthetic_image, "rb") as handle:
        response = client.post(
            "/analyze?gradcam=true&forensics=true",
            files={"file": ("synthetic.png", handle, "image/png")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["explanation_status"] == "generated"
    gradcam = payload["forensics"]["gradcam"]
    assert gradcam["status"] == "SUCCESS"
    assert gradcam["url"].startswith("/artifacts/")
    artifact_path = get_settings().output_dir / gradcam["url"].split("/")[-1]
    assert artifact_path.exists()
    assert gradcam["local_path_disclosed"] is False


def test_image_analysis_is_persisted_without_local_paths(synthetic_image, client):
    with open(synthetic_image, "rb") as handle:
        response = client.post(
            "/analyze?gradcam=true&forensics=true",
            files={"file": ("synthetic.png", handle, "image/png")},
        )
    assert response.status_code == 200

    listing = client.get("/investigations?limit=5")
    assert listing.status_code == 200
    records = listing.json()["investigations"]
    assert len(records) == 1
    record = records[0]
    assert record["kind"] == "image"
    assert record["prediction"] in {"FAKE", "REAL"}
    assert record["media_sha256"]

    detail = client.get(f"/investigations/{record['id']}")
    assert detail.status_code == 200
    stored = detail.json()
    assert stored["result"]["prediction"] == record["prediction"]
    serialized = str(stored)
    assert "/home/" not in serialized
    assert str(get_settings().output_dir) not in serialized


def test_unknown_investigation_returns_404(client):
    response = client.get("/investigations/INV-does-not-exist")
    assert response.status_code == 404


def test_research_contribution_starts_ineligible(client):
    response = client.post(
        "/research/contributions",
        json={
            "filename": "clip_001.mp4",
            "media_sha256": VALID_SHA,
            "licence": "Example research licence v1",
            "consent_scope": "RESEARCH_CONTRIBUTION_ONLY",
            "label_source": "Dataset publisher labels, file X",
        },
    )
    assert response.status_code == 201
    record = response.json()
    assert record["status"] == "PENDING_REVIEW"
    assert record["training_eligible"] is False
    assert record["evaluation_eligible"] is False

    listing = client.get("/research/contributions?limit=5")
    assert listing.status_code == 200
    assert [item["id"] for item in listing.json()["contributions"]] == [record["id"]]


def test_duplicate_contribution_is_idempotent(client):
    payload = {
        "filename": "clip_001.mp4",
        "media_sha256": VALID_SHA,
        "licence": "Example research licence v1",
        "consent_scope": "RESEARCH_CONTRIBUTION_ONLY",
        "label_source": "Dataset publisher labels, file X",
    }
    first = client.post("/research/contributions", json=payload)
    second = client.post("/research/contributions", json=payload)
    assert first.status_code == 201
    assert second.status_code == 200
    assert second.json()["id"] == first.json()["id"]
    assert second.json()["training_eligible"] is False
    listing = client.get("/research/contributions?limit=5")
    assert len(listing.json()["contributions"]) == 1


def test_contribution_requires_provenance_fields(client):
    response = client.post(
        "/research/contributions",
        json={
            "filename": "clip_001.mp4",
            "media_sha256": VALID_SHA,
            "licence": "",
            "consent_scope": "RESEARCH_CONTRIBUTION_ONLY",
            "label_source": "Dataset publisher labels, file X",
        },
    )
    assert response.status_code == 400


def test_corrupt_database_returns_503_not_500(tmp_path, monkeypatch, client):
    bad = tmp_path / "bad.db"
    bad.write_bytes(b"this is not sqlite at all")
    monkeypatch.setenv("INDICDEEPGUARD_DB_PATH", str(bad))
    for path in ("/investigations", "/research/contributions"):
        response = client.get(path)
        assert response.status_code == 503
        assert response.json()["error_type"] == "persistence_unavailable"


def test_wal_mode_and_concurrent_writes(tmp_path, monkeypatch):
    import sqlite3
    import threading

    from backend.persistence import db_path, list_investigations, record_analysis

    monkeypatch.setenv("INDICDEEPGUARD_DB_PATH", str(tmp_path / "concurrent.db"))
    assert list_investigations() == []
    connection = sqlite3.connect(str(db_path()))
    try:
        mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        connection.close()
    assert mode.lower() == "wal"

    result = {
        "status": "success",
        "filename": "concurrent.png",
        "prediction": "REAL",
        "fake_probability": 0.1,
        "forensics": {
            "input_metadata": {"sha256": "b" * 64},
            "model_identity": {"model_id": "efficientnet_b0_v1"},
        },
    }
    threads = [
        threading.Thread(target=record_analysis, kwargs={"kind": "image", "result": result})
        for _ in range(12)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    records = list_investigations(limit=50)
    assert len(records) == 12
    assert len({record["id"] for record in records}) == 12


def test_research_contribution_rejects_invalid_sha(client):
    response = client.post(
        "/research/contributions",
        json={
            "filename": "clip_001.mp4",
            "media_sha256": "not-a-hash",
            "licence": "Example research licence v1",
            "consent_scope": "RESEARCH_CONTRIBUTION_ONLY",
            "label_source": "Dataset publisher labels, file X",
        },
    )
    assert response.status_code == 400
