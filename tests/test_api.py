from fastapi.testclient import TestClient

from backend.app import app

client = TestClient(app)


def test_health_endpoint():
    response = client.get("/health")
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "ok"
    assert payload["supported_capability"] == "image_deepfake_detection_baseline"
    assert isinstance(payload["checkpoint_exists"], bool)


def test_analyze_endpoint_with_valid_image(synthetic_image):
    with synthetic_image.open("rb") as handle:
        response = client.post(
            "/analyze?gradcam=false",
            files={"file": ("synthetic.png", handle, "image/png")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    assert payload["filename"] == "synthetic.png"
    assert payload["prediction"] in {"REAL", "FAKE"}
    assert 0.0 <= payload["fake_probability"] <= 1.0


def test_analyze_endpoint_rejects_unsupported_upload():
    response = client.post(
        "/analyze",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert response.status_code == 400
    payload = response.json()
    assert payload["status"] == "error"
    assert payload["error_type"] == "invalid_upload"


def test_analyze_endpoint_rejects_empty_upload():
    response = client.post(
        "/analyze",
        files={"file": ("empty.png", b"", "image/png")},
    )
    assert response.status_code == 400
    assert response.json()["error_type"] == "invalid_upload"
