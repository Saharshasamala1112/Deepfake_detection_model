"""Phase 3F integration tests (software tests only).

These tests use synthetic fixtures and local model weights only. They verify
wiring, status separation and contract preservation; they do not claim
detection accuracy, calibrated uncertainty, validated localization or a
robustness benchmark.
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

from backend.app import app
from backend.services.inference_service import (
    AnalysisOptionError,
    build_analysis_options,
    validate_image_signature,
)
from core.forensics import orchestrator
from core.forensics.orchestrator import (
    ForensicAnalysisError,
    ForensicAnalysisOptions,
    build_transform_spec,
    orchestration_capability_report,
    run_visual_forensics,
)
from core.interfaces.contracts import RUNTIME_STATUSES

client = TestClient(app)

PROTECTED_HASHES = {
    Path("best_model.pth"): (
        "acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb"
    ),
    Path("training/model.pth"): (
        "17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008"
    ),
}


def _synthetic_png(path: Path, *, size: tuple[int, int] = (96, 128)) -> Path:
    width, height = size
    image = np.zeros((height, width, 3), dtype=np.uint8)
    image[:, :, 0] = 120
    image[:, :, 1] = 80
    image[:, :, 2] = 40
    assert cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return path


# ---------------------------------------------------------------------------
# Orchestration layer
# ---------------------------------------------------------------------------


def test_pipeline_first_import_path_does_not_create_a_cycle():
    """CLI/legacy callers enter through system.inference before core.forensics."""

    root = str(Path(__file__).resolve().parents[1])
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            "import system.inference; "
            "import core.forensics.orchestrator as o; "
            "assert callable(o.run_visual_forensics); print('ok')",
        ],
        cwd=root,
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr
    assert completed.stdout.strip() == "ok"


def test_orchestration_capability_report_keeps_boundaries_explicit():
    report = orchestration_capability_report()
    assert report["schema"] == "indicdeepguard_phase3f_orchestration_capability_v1"
    assert report["model_generated_localization"]["implementation_status"] == "NOT IMPLEMENTED"
    assert report["robustness_metrics"]["implementation_status"] == "NOT IMPLEMENTED"
    assert report["end_to_end_image_forensics"]["claim_boundary"]


def test_orchestrator_builds_one_report_and_separates_runtime_status(synthetic_image):
    result = run_visual_forensics(
        synthetic_image,
        options=ForensicAnalysisOptions(include_gradcam=False, include_localization=True),
    )
    payload = result.to_dict()

    # Legacy decision fields remain authoritative and unchanged.
    assert payload["status"] == "success"
    assert payload["prediction"] in {"REAL", "FAKE"}
    assert 0.0 <= payload["fake_probability"] <= 1.0
    assert payload["real_probability"] + payload["fake_probability"] == pytest.approx(1.0)
    assert "heuristic_anomaly_score" not in payload
    assert "localization_mask" not in payload

    report = payload["forensics"]
    assert report["schema"] == "indicdeepguard_visual_forensics_v1"
    assert report["prediction"]["status"] == "SUCCESS"
    assert report["prediction"]["prediction"] == payload["prediction"]
    assert report["model_identity"]["model_id"] == "efficientnet_b0_v1"
    assert report["input_metadata"]["coordinate_space"] == "original_pixel"

    components = payload["components"]
    assert set(components) >= {
        "image_validation",
        "classifier",
        "suspicious_regions",
        "frequency_spatial_descriptors",
        "gradcam",
        "uncertainty_review",
        "model_localization",
        "robustness_preview",
    }
    assert all(item["status"] in RUNTIME_STATUSES for item in components.values())
    assert all(item["name"] == name for name, item in components.items())
    assert components["classifier"]["status"] == "SUCCESS"
    assert components["model_localization"]["status"] == "UNAVAILABLE"
    assert components["model_localization"]["implementation_status"] == "NOT IMPLEMENTED"
    assert components["gradcam"]["status"] == "NOT_SUPPORTED"
    assert components["robustness_preview"]["status"] == "NOT_SUPPORTED"

    assert report["uncertainty"]["calibrated"] is False
    assert report["uncertainty"]["calibration_status"] == "NOT IMPLEMENTED"
    assert "confidence" not in json.dumps(report["descriptors"])

    # Private filesystem paths must not be introduced in new sections.
    serialized = json.dumps(
        {
            "forensics": report,
            "components": components,
            "processing": payload["processing"],
            "limitations": payload["limitations"],
            "provenance": payload["provenance"],
        }
    )
    assert "/tmp/" not in serialized


def test_optional_component_failure_is_isolated_from_classifier(
    synthetic_image, monkeypatch
):
    def _raise(*_args, **_kwargs):
        raise RuntimeError("synthetic component failure")

    monkeypatch.setattr(orchestrator, "analyze_suspicious_regions", _raise)
    payload = run_visual_forensics(
        synthetic_image, options=ForensicAnalysisOptions(include_gradcam=False)
    ).to_dict()

    assert payload["status"] == "success"
    assert payload["prediction"] in {"REAL", "FAKE"}
    assert payload["components"]["classifier"]["status"] == "SUCCESS"
    assert payload["components"]["suspicious_regions"]["status"] == "UNAVAILABLE"
    assert payload["forensics"]["suspicious_regions"] == []


def test_image_geometry_limits_are_enforced_before_inference(tmp_path):
    tiny = _synthetic_png(tmp_path / "tiny.png", size=(8, 8))
    with pytest.raises(ForensicAnalysisError, match="at least") as exc_info:
        run_visual_forensics(tiny)
    assert exc_info.value.error_type == "invalid_image"


def test_one_cached_model_is_reused_for_repeated_orchestration(
    synthetic_image, monkeypatch
):
    from pipelines import model_cache

    checkpoint_loads = {"count": 0}
    original = model_cache.load_model_checkpoint

    def _counting_load(*args, **kwargs):
        checkpoint_loads["count"] += 1
        return original(*args, **kwargs)

    monkeypatch.setattr(model_cache, "load_model_checkpoint", _counting_load)
    options = ForensicAnalysisOptions(include_gradcam=False)
    for _ in range(2):
        assert run_visual_forensics(synthetic_image, options=options).to_dict()["status"] == "success"
    assert checkpoint_loads["count"] == 1


# ---------------------------------------------------------------------------
# Robustness preview
# ---------------------------------------------------------------------------


def test_transform_builder_is_allowlisted_and_deterministic():
    spec = build_transform_spec("jpeg", value=80, seed=11)
    assert spec.name == "jpeg"
    assert spec.quality == 80
    assert spec.seed == 11
    assert spec.to_dict()["quality"] == 80

    with pytest.raises(ValueError, match="unsupported"):
        build_transform_spec("unknown-transform")
    with pytest.raises(ValueError, match="seed"):
        build_transform_spec("blur", seed=-1)
    with pytest.raises(ValueError, match="include_robustness"):
        ForensicAnalysisOptions(compare_transformed_prediction=True)


def test_robustness_preview_reports_transforms_without_metrics(synthetic_image):
    options = ForensicAnalysisOptions(
        include_gradcam=False,
        include_robustness=True,
        robustness_specs=(build_transform_spec("jpeg", value=80, seed=7),),
        compare_transformed_prediction=True,
    )
    payload = run_visual_forensics(synthetic_image, options=options).to_dict()
    preview = payload["robustness_preview"]

    assert preview["status"] == "SUCCESS"
    assert preview["source_immutable"] is True
    assert preview["transform_count"] == 1
    assert preview["before_sha256"] != preview["after_sha256"]
    assert preview["transforms"][0]["name"] == "jpeg"
    assert preview["transforms"][0]["seed"] == 7
    assert preview["comparison"]["status"] == "COMPLETED"
    assert preview["comparison"]["transformed"]["prediction"] in {"REAL", "FAKE"}
    assert not any(
        key in preview for key in ("accuracy", "degradation", "metrics", "accuracy_delta")
    )
    assert payload["components"]["robustness_preview"]["status"] == "SUCCESS"


def test_service_options_reject_invalid_transform():
    with pytest.raises(AnalysisOptionError, match="unsupported"):
        build_analysis_options(
            generate_gradcam=False,
            threshold=None,
            forensics=True,
            include_regions=True,
            include_descriptors=True,
            include_uncertainty=True,
            include_localization=False,
            include_robustness=True,
            robustness_transform="not-a-transform",
            robustness_value=None,
            robustness_seed=0,
            compare_transformed_prediction=False,
        )


def test_signature_validation_rejects_spoofed_image():
    validate_image_signature(b"\x89PNG\r\n\x1a\nvalid", ".png")
    with pytest.raises(ValueError, match="does not match"):
        validate_image_signature(b"not an image", ".png")


# ---------------------------------------------------------------------------
# HTTP contract
# ---------------------------------------------------------------------------


def test_analyze_additive_response_preserves_legacy_fields(synthetic_image):
    with synthetic_image.open("rb") as handle:
        response = client.post(
            "/analyze?gradcam=false&include_localization=true",
            files={"file": ("synthetic.png", handle, "image/png")},
        )
    assert response.status_code == 200
    payload = response.json()

    assert payload["status"] == "success"
    assert payload["filename"] == "synthetic.png"
    assert payload["prediction"] in {"REAL", "FAKE"}
    assert 0.0 <= payload["fake_probability"] <= 1.0
    assert payload["model"] == "EfficientNet-B0"
    assert "reconstruction_error" not in payload
    assert "heuristic_anomaly_score" not in payload
    assert "localization_mask" not in payload

    assert payload["forensics"]["schema"] == "indicdeepguard_visual_forensics_v1"
    assert payload["forensics"]["status"] == "SUCCESS"
    assert payload["components"]["model_localization"]["implementation_status"] == "NOT IMPLEMENTED"
    assert payload["components"]["model_localization"]["status"] == "UNAVAILABLE"
    assert payload["processing"]["classifier_input_size"] == [128, 128]
    assert isinstance(payload["limitations"], list)


def test_analyze_can_disable_forensic_additions(synthetic_image):
    with synthetic_image.open("rb") as handle:
        response = client.post(
            "/analyze?gradcam=false&forensics=false",
            files={"file": ("synthetic.png", handle, "image/png")},
        )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "success"
    assert payload["prediction"] in {"REAL", "FAKE"}
    assert payload["forensics"] is None
    assert payload["components"] is None
    assert payload["robustness_preview"] is None


def test_analyze_robustness_preview_contract(synthetic_image):
    with synthetic_image.open("rb") as handle:
        response = client.post(
            "/analyze?gradcam=false&include_robustness=true&robustness_transform=jpeg"
            "&robustness_value=80&robustness_seed=7&compare_transformed_prediction=true",
            files={"file": ("synthetic.png", handle, "image/png")},
        )
    assert response.status_code == 200
    payload = response.json()
    preview = payload["robustness_preview"]
    assert preview["status"] == "SUCCESS"
    assert preview["source_immutable"] is True
    assert preview["comparison"]["kind"] == "exploratory_prediction_comparison"
    assert not any(
        key in preview for key in ("accuracy", "degradation", "metrics", "accuracy_delta")
    )


def test_analyze_error_contracts_are_preserved():
    unsupported = client.post(
        "/analyze",
        files={"file": ("notes.txt", b"hello", "text/plain")},
    )
    assert unsupported.status_code == 400
    assert unsupported.json()["error_type"] == "invalid_upload"

    spoofed = client.post(
        "/analyze",
        files={"file": ("fake.png", b"not an image", "image/png")},
    )
    assert spoofed.status_code == 400
    assert spoofed.json()["error_type"] == "invalid_upload"

    mismatch = client.post(
        "/analyze",
        files={"file": ("photo.png", b"\x89PNG\r\n\x1a\n", "image/jpeg")},
    )
    assert mismatch.status_code == 400
    assert mismatch.json()["error_type"] == "invalid_upload"

    bad_transform = client.post(
        "/analyze?robustness_transform=not-a-transform",
        files={"file": ("fake.png", b"\x89PNG\r\n\x1a\n", "image/png")},
    )
    assert bad_transform.status_code == 400
    assert bad_transform.json()["error_type"] == "invalid_options"

    health = client.get("/health").json()
    assert health["status"] == "ok"
    assert health["supported_capability"] == "image_deepfake_detection_baseline"


# ---------------------------------------------------------------------------
# Protected artifacts
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("relative_path,expected", PROTECTED_HASHES.items())
def test_protected_checkpoints_are_not_modified(relative_path: Path, expected: str):
    root = Path(__file__).resolve().parents[1]
    target = root / relative_path
    assert target.is_file()
    assert hashlib.sha256(target.read_bytes()).hexdigest() == expected
