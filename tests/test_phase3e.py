"""Phase 3E software checks.

All images are synthetic in-memory arrays or fixtures. No real dataset, weight
download, calibration, localization ground truth or research metric is used.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from backend.app import app
from core.forensics import (
    FORENSIC_FEATURES,
    TRANSFORM_NAMES,
    ForensicFeatureConfig,
    LocalizationInput,
    LocalizationMask,
    ModelIdentity,
    PatchGridConfig,
    PixelRegion,
    PredictionRecord,
    RobustnessResult,
    TransformSpec,
    UncertaintyAssessment,
    UncertaintyConfig,
    VisualForensicReport,
    analyze_suspicious_regions,
    apply_robustness_pipeline,
    apply_transform,
    assess_prediction_uncertainty,
    batch_forensic_descriptors,
    build_heuristic_visualization,
    build_localization_result,
    build_visual_forensic_report,
    evidence_from_suspicious_regions,
    extract_patch_descriptors,
    feature_keys,
    generate_patch_regions,
    input_metadata_from_image,
    localization_capability_report,
    model_identity_from_image_result,
    phase3e_component_availability,
    robustness_capability_report,
    unavailable_localization,
    unavailable_uncertainty,
    uncertainty_capability_report,
    write_visual_forensic_report,
)
from core.models import (
    XceptionConfig,
    build_image_model,
    build_visual_model,
)
from core.model import DeepfakeModel


def synthetic_patch() -> np.ndarray:
    image = np.zeros((32, 32, 3), dtype=np.uint8)
    image[8:16, 8:16] = (200, 120, 40)
    image[20:28, 20:28] = (30, 90, 180)
    return image


def synthetic_tensor(image: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(image.transpose(2, 0, 1)).unsqueeze(0).float() / 255.0


# ---------------------------------------------------------------------------
# Existing-contract compatibility
# ---------------------------------------------------------------------------


def test_phase3e_is_additive_to_api_and_model_contracts(synthetic_image: Path):
    payload = TestClient(app).get("/health").json()
    assert payload["status"] == "ok"
    assert payload["supported_capability"] == "image_deepfake_detection_baseline"

    with synthetic_image.open("rb") as handle:
        response = TestClient(app).post(
            "/analyze?gradcam=false",
            files={"file": ("synthetic.png", handle, "image/png")},
        )
    assert response.status_code == 200
    result = response.json()
    assert result["status"] == "success"
    assert result["prediction"] in {"REAL", "FAKE"}
    assert "heuristic_anomaly_score" not in result
    assert "localization_mask" not in result


def test_efficientnet_and_xception_forward_paths_still_work():
    efficientnet = build_image_model("efficientnet_b0")
    assert isinstance(efficientnet, DeepfakeModel)
    xception = build_visual_model(
        "xception_v1", config=XceptionConfig(width_multiplier=0.25)
    )
    batch = torch.zeros(1, 3, 64, 64, dtype=torch.float32)
    with torch.inference_mode():
        assert tuple(efficientnet(torch.zeros(1, 3, 128, 128)).shape) == (1, 1)
        assert tuple(xception(batch).shape) == (1, 1)


def test_capability_reports_state_missing_models_explicitly():
    localization = localization_capability_report()
    assert localization["model_generated_localization"]["implementation_status"] == "NOT IMPLEMENTED"
    assert localization["model_generated_localization"]["runtime_status"] == "UNAVAILABLE"
    assert localization["ground_truth_mask_generation"]["runtime_status"] == "UNAVAILABLE"
    assert localization["heuristic_visualization"]["runtime_status"] == "SUCCESS"

    robustness = robustness_capability_report()
    assert robustness["robustness_accuracy_or_degradation_metrics"]["runtime_status"] == "UNAVAILABLE"
    uncertainty = uncertainty_capability_report()
    assert uncertainty["calibrated_uncertainty"]["implementation_status"] == "NOT IMPLEMENTED"
    availability = phase3e_component_availability()
    assert availability["image_classifier"]["implementation_status"] == "IMPLEMENTED AND TESTED"


# ---------------------------------------------------------------------------
# Deterministic frequency-spatial descriptors
# ---------------------------------------------------------------------------


def test_forensic_feature_config_and_patch_descriptors_are_deterministic():
    image = synthetic_patch()
    config = ForensicFeatureConfig(features=("texture_inconsistency", "frequency_anomaly"))
    first = extract_patch_descriptors(image, config=config)
    second = extract_patch_descriptors(image, config=config)
    assert first == second
    assert set(first) == {"texture_mean", "texture_std", "high_frequency_ratio", "spectral_spread"}
    assert feature_keys(config) == tuple(first)
    assert "preprocessing_profile" in config.to_dict()

    with pytest.raises(ValueError, match="unknown forensic feature"):
        ForensicFeatureConfig(features=("magic",))
    with pytest.raises(ValueError, match="unique"):
        ForensicFeatureConfig(features=(FORENSIC_FEATURES[0], FORENSIC_FEATURES[0]))
    with pytest.raises(ValueError, match="4x4"):
        extract_patch_descriptors(np.zeros((3, 3, 3), dtype=np.uint8))
    with pytest.raises(ValueError, match="uint8"):
        extract_patch_descriptors(np.zeros((8, 8, 3), dtype=np.float32))


def test_batch_descriptors_wrap_existing_extractors_without_prediction_keys():
    payload = batch_forensic_descriptors(synthetic_tensor(synthetic_patch()))
    assert payload["status"] == "COMPLETED"
    assert set(payload["feature_names"]["frequency"]) >= {"fft_mean", "fft_std"}
    assert set(payload["feature_names"]["spatial"]) >= {"texture_mean", "texture_std"}
    assert "not model predictions" in payload["claim_boundary"]
    assert "fake_probability" not in payload


# ---------------------------------------------------------------------------
# Suspicious regions
# ---------------------------------------------------------------------------


def test_pixel_region_validation_and_original_coordinates():
    region = PixelRegion(x1=4, y1=6, x2=12, y2=18)
    payload = region.to_dict(image_width=20, image_height=30)
    assert payload["x1"] == 4 and payload["y2"] == 18
    assert payload["width"] == 8 and payload["height"] == 12
    assert payload["normalized"] == [0.2, 0.2, 0.6, 0.6]
    assert PixelRegion.from_mapping(payload) == region

    with pytest.raises(ValueError, match="x2 > x1"):
        PixelRegion(4, 4, 4, 8)
    with pytest.raises(ValueError, match="non-negative"):
        PixelRegion(-1, 0, 4, 4)
    with pytest.raises(ValueError, match="exceeds"):
        region.normalized(10, 10)


def test_patch_grid_is_deterministic_and_bounded():
    regions, truncated = generate_patch_regions(32, 32, PatchGridConfig(patch_size=16, stride=8))
    assert not truncated
    assert len(regions) == 9
    assert regions[0] == PixelRegion(0, 0, 16, 16)
    assert regions[-1] == PixelRegion(16, 16, 32, 32)
    assert generate_patch_regions(32, 32, PatchGridConfig())[0] == regions

    limited, truncated = generate_patch_regions(
        32, 32, PatchGridConfig(patch_size=16, stride=8, max_regions=2)
    )
    assert truncated and len(limited) == 2
    assert generate_patch_regions(8, 8)[0] == ()

    with pytest.raises(ValueError, match="stride"):
        PatchGridConfig(patch_size=8, stride=9)


def test_suspicious_region_analysis_is_heuristic_and_coordinate_preserving():
    image = synthetic_patch()
    config = PatchGridConfig(patch_size=16, stride=8, top_k=3)
    first = analyze_suspicious_regions(image, grid_config=config)
    second = analyze_suspicious_regions(image, grid_config=config)
    assert first == second
    assert first["status"] == "COMPLETED"
    assert first["image_height"] == 32 and first["image_width"] == 32
    assert first["patch_count"] == 9
    assert len(first["suspicious_regions"]) == 3
    assert first["coordinate_space"] == "original_pixel"
    assert first["preprocessing_profile"]
    assert "not model-generated localization masks" in first["claim_boundary"]
    for item in first["suspicious_regions"]:
        assert item["score_kind"] == "heuristic_anomaly_score"
        assert 0.0 <= item["heuristic_anomaly_score"] <= 1.0
        assert 0 <= item["region"]["x1"] < item["region"]["x2"] <= 32
        assert 0 <= item["region"]["y1"] < item["region"]["y2"] <= 32


def test_suspicious_region_evidence_never_claims_model_localization():
    analysis = analyze_suspicious_regions(synthetic_patch())
    items = evidence_from_suspicious_regions(analysis)
    assert len(items) == analysis["grid_config"]["top_k"]
    for item in items:
        assert item.kind == "suspicious_region"
        assert item.modality == "image"
        assert item.provenance.endswith("heuristic_patch_grid")
        assert "not a model-generated" in item.description
        assert 0.0 <= item.score <= 1.0
        assert len(item.region) == 4
        assert all(0.0 <= value <= 1.0 for value in item.region)


def test_invalid_images_are_rejected_by_region_analysis():
    with pytest.raises(ValueError, match="uint8"):
        analyze_suspicious_regions(np.zeros((16, 16, 3), dtype=np.float32))
    with pytest.raises(ValueError, match=r"\(H, W\) or \(H, W, 3\)"):
        analyze_suspicious_regions(np.zeros((16, 16, 4), dtype=np.uint8))
    blocked = analyze_suspicious_regions(
        np.zeros((8, 8, 3), dtype=np.uint8),
        grid_config=PatchGridConfig(patch_size=16, stride=8),
    )
    assert blocked["status"] == "BLOCKED"
    assert blocked["suspicious_regions"] == []


# ---------------------------------------------------------------------------
# Localization contracts
# ---------------------------------------------------------------------------


def test_localization_input_and_mask_validation():
    contract = LocalizationInput(32, 48, expected_model_id="m", expected_model_version="2")
    assert contract.image_height == 32 and contract.image_width == 48
    with pytest.raises(ValueError, match="positive integer"):
        LocalizationInput(0, 48)
    with pytest.raises(ValueError, match="together"):
        LocalizationInput(32, 48, expected_model_id="m")

    valid = LocalizationMask(
        np.array([[0, 1], [1, 0]], dtype=np.uint8),
        kind="heuristic_visualization",
        provenance="test",
    )
    assert valid.mask.flags.writeable is False
    assert valid.to_dict()["coverage"] == 0.5
    with pytest.raises(ValueError, match="2-D"):
        LocalizationMask(np.zeros((2, 2, 1), dtype=np.uint8), "heuristic_visualization", "test")
    with pytest.raises(ValueError, match="0 or 1"):
        LocalizationMask(np.array([[0, 2]], dtype=np.uint8), "heuristic_visualization", "test")
    with pytest.raises(ValueError, match="model_id"):
        LocalizationMask(np.zeros((2, 2), dtype=np.uint8), "model_generated_mask", "test")
    with pytest.raises(ValueError, match="must not carry model identity"):
        LocalizationMask(
            np.zeros((2, 2), dtype=np.uint8),
            "heuristic_visualization",
            "test",
            confidence=0.5,
        )


def test_model_mask_yields_multiple_bounded_regions_and_identity():
    mask_array = np.zeros((32, 32), dtype=np.uint8)
    mask_array[4:10, 4:10] = 1
    mask_array[20:28, 20:28] = 1
    contract = LocalizationInput(
        32, 32, expected_model_id="localization_v1", expected_model_version="1.0.0"
    )
    mask = LocalizationMask(
        mask_array,
        "model_generated_mask",
        "caller_supplied_external_model",
        model_id="localization_v1",
        model_version="1.0.0",
        confidence=0.73,
    )
    result = build_localization_result(contract, mask)
    payload = result.to_dict()
    assert result.status == "SUCCESS"
    assert len(result.regions) == 2
    assert payload["mask"]["model_id"] == "localization_v1"
    assert payload["mask"]["confidence"] == 0.73
    assert payload["mask"]["sha256"] == hashlib.sha256(mask_array.tobytes()).hexdigest()
    assert payload["regions"][0]["coordinate_space"] == "original_pixel"
    assert all(region.kind == "model_generated_mask" for region in result.regions)
    assert payload["capability_status"]["model_generated_localization"]["runtime_status"] == "SUCCESS"
    assert payload["capability_status"]["ground_truth_mask_generation"]["implementation_status"] == "NOT IMPLEMENTED"
    assert "not independently verified" in payload["claim_boundary"]

    wrong = LocalizationMask(
        mask_array,
        "model_generated_mask",
        "test",
        model_id="other",
        model_version="1.0.0",
    )
    with pytest.raises(ValueError, match="does not match"):
        build_localization_result(contract, wrong)


def test_mask_dimensions_must_match_input_exactly():
    contract = LocalizationInput(32, 32)
    mask = LocalizationMask(np.zeros((16, 32), dtype=np.uint8), "heuristic_visualization", "test")
    with pytest.raises(ValueError, match="mask shape"):
        build_localization_result(contract, mask)


def test_heuristic_visualization_is_not_a_model_mask():
    contract = LocalizationInput(32, 32)
    regions = [PixelRegion(2, 2, 10, 10), PixelRegion(20, 20, 28, 28)]
    result = build_heuristic_visualization(contract, regions)
    payload = result.to_dict()
    assert result.status == "SUCCESS"
    assert len(result.regions) == 2
    assert payload["mask"]["kind"] == "heuristic_visualization"
    assert payload["mask"]["model_id"] is None
    assert payload["mask"]["confidence"] is None
    assert payload["capability_status"]["heuristic_visualization"]["runtime_status"] == "SUCCESS"
    assert payload["capability_status"]["model_generated_localization"]["runtime_status"] == "UNAVAILABLE"
    assert "not a model-generated" in payload["claim_boundary"]
    with pytest.raises(ValueError, match="exceeds declared image boundaries"):
        build_heuristic_visualization(contract, [PixelRegion(30, 30, 40, 40)])


def test_missing_localization_models_report_unavailable_or_not_supported():
    for status in ("UNAVAILABLE", "NOT_SUPPORTED"):
        result = unavailable_localization("no local localization model", status=status)
        payload = result.to_dict()
        assert payload["status"] == status
        assert payload["mask"] is None
        assert payload["regions"] == []
        assert payload["capability_status"]["model_generated_localization"]["runtime_status"] == status
    with pytest.raises(ValueError, match="no-evidence"):
        unavailable_localization("bad", status="SUCCESS")


# ---------------------------------------------------------------------------
# Robustness transforms
# ---------------------------------------------------------------------------


def test_all_declared_transforms_run_and_are_deterministic():
    image = synthetic_patch()
    specs = {
        "jpeg": TransformSpec("jpeg", quality=80),
        "resize": TransformSpec("resize", size=(24, 20)),
        "downscale": TransformSpec("downscale", scale=0.5),
        "upscale": TransformSpec("upscale", scale=2.0),
        "blur": TransformSpec("blur", sigma=1.2),
        "noise": TransformSpec("noise", seed=7, noise_std=3.0),
        "brightness": TransformSpec("brightness", brightness_delta=12.0),
        "contrast": TransformSpec("contrast", contrast_factor=1.3),
        "sharpen": TransformSpec("sharpen", sharpen_strength=0.4),
    }
    assert set(specs) == set(TRANSFORM_NAMES)
    for name, spec in specs.items():
        result = apply_transform(image, spec)
        repeated = apply_transform(image, spec)
        assert np.array_equal(result.image, repeated.image)
        assert result.metadata["before_shape"] == [32, 32, 3]
        assert result.metadata["after_shape"] == list(result.image.shape)
        assert result.metadata["source_file_modified"] is False
        assert result.metadata["seed"] == spec.seed
        assert "robustness" in result.metadata["claim_boundary"].lower()
    assert apply_transform(image, specs["downscale"]).image.shape == (16, 16, 3)
    assert apply_transform(image, specs["upscale"]).image.shape == (64, 64, 3)
    assert apply_transform(image, specs["resize"]).image.shape == (20, 24, 3)


def test_noise_seed_control_and_source_immutability(tmp_path: Path):
    image = synthetic_patch()
    before = image.copy()
    source_path = tmp_path / "source.png"
    assert cv2.imwrite(str(source_path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    file_digest = hashlib.sha256(source_path.read_bytes()).hexdigest()

    result = apply_robustness_pipeline(
        image,
        [TransformSpec("noise", seed=11, noise_std=6.0), TransformSpec("jpeg", quality=90)],
    )
    assert isinstance(result, RobustnessResult)
    assert result.status == "COMPLETED"
    assert np.array_equal(image, before)
    assert hashlib.sha256(source_path.read_bytes()).hexdigest() == file_digest
    assert result.source_sha256 == hashlib.sha256(image.tobytes()).hexdigest()
    assert result.to_dict()["transform_count"] == 2
    assert "accuracy" in result.to_dict()["claim_boundary"].lower()

    first = apply_transform(image, TransformSpec("noise", seed=3, noise_std=6.0)).image
    same_seed = apply_transform(image, TransformSpec("noise", seed=3, noise_std=6.0)).image
    different_seed = apply_transform(image, TransformSpec("noise", seed=4, noise_std=6.0)).image
    assert np.array_equal(first, same_seed)
    assert not np.array_equal(first, different_seed)


def test_robustness_validation_and_empty_pipeline():
    with pytest.raises(ValueError, match="unknown|transform name"):
        TransformSpec("unknown")
    with pytest.raises(ValueError, match="downscale requires"):
        TransformSpec("downscale", scale=1.5)
    with pytest.raises(ValueError, match="uint8"):
        apply_transform(np.zeros((16, 16, 3), dtype=np.float32), TransformSpec("blur"))
    empty = apply_robustness_pipeline(synthetic_patch(), [])
    assert empty.status == "BLOCKED"
    assert empty.transforms == ()
    assert empty.to_dict()["transform_count"] == 0


# ---------------------------------------------------------------------------
# Uncertainty
# ---------------------------------------------------------------------------


def test_uncertainty_separates_confidence_from_review_signal():
    config = UncertaintyConfig(inconclusive_band=0.05, low_confidence_threshold=0.65)
    inconclusive = assess_prediction_uncertainty(0.52, threshold=0.5, config=config)
    assert inconclusive.outcome == "INCONCLUSIVE"
    assert inconclusive.classification_confidence == 0.52
    assert inconclusive.heuristic_uncertainty == 0.6
    assert inconclusive.to_dict()["calibrated"] is False
    assert inconclusive.to_dict()["uncertainty_kind"] == "heuristic_margin"

    review = assess_prediction_uncertainty(0.62, threshold=0.5, config=config)
    assert review.outcome == "REVIEW_RECOMMENDED"
    assert review.classification_confidence == 0.62

    decidable = assess_prediction_uncertainty(0.91, threshold=0.5, config=config)
    assert decidable.outcome == "DECIDABLE"
    assert decidable.classification_confidence == 0.91
    assert decidable.heuristic_uncertainty == 0.0
    assert "not calibrated" in decidable.to_dict()["claim_boundary"].lower()


def test_uncertainty_validation_and_unavailable_assessment():
    with pytest.raises(ValueError, match="between 0 and 1"):
        assess_prediction_uncertainty(1.2)
    with pytest.raises(ValueError, match="greater than 0"):
        UncertaintyConfig(inconclusive_band=0.0)
    unavailable = unavailable_uncertainty("no classifier score")
    assert unavailable.outcome == "UNAVAILABLE"
    assert unavailable.fake_probability is None
    assert unavailable.heuristic_uncertainty is None
    with pytest.raises(ValueError, match="must not carry scores"):
        UncertaintyAssessment("UNAVAILABLE", fake_probability=0.5)


# ---------------------------------------------------------------------------
# Unified forensic report
# ---------------------------------------------------------------------------


def build_report(synthetic_image: Path, *, descriptors=None, uncertainty=None, regions=None):
    image = cv2.cvtColor(cv2.imread(str(synthetic_image)), cv2.COLOR_BGR2RGB)
    analysis = analyze_suspicious_regions(image)
    result = model_identity_from_image_result(
        {"model": "EfficientNet-B0", "checkpoint": "best_model.pth"}
    )
    return build_visual_forensic_report(
        input_metadata=input_metadata_from_image(image, source_reference=synthetic_image.name),
        model_identity=result,
        prediction=PredictionRecord("SUCCESS", "FAKE", 0.8, 0.8, 0.5),
        suspicious_regions=regions if regions is not None else analysis["suspicious_regions"],
        descriptors=descriptors
        if descriptors is not None
        else {
            "status": "COMPLETED",
            "claim_boundary": "Descriptors are not predictions or manipulation proof.",
        },
        gradcam={"status": "NOT_REQUESTED", "path": None},
        uncertainty=uncertainty if uncertainty is not None else assess_prediction_uncertainty(0.8),
        processing_config={"threshold": 0.5, "input_size": [128, 128]},
        limitations=["Synthetic software verification only."],
    )


def test_visual_forensic_report_serializes_all_sections_deterministically(synthetic_image: Path):
    report = build_report(synthetic_image)
    payload = report.to_dict()
    assert payload["schema"] == "indicdeepguard_visual_forensics_v1"
    assert payload["status"] == "SUCCESS"
    assert payload["input_metadata"]["source_reference"] == synthetic_image.name
    assert payload["model_identity"]["model_id"] == "efficientnet_b0_v1"
    assert payload["model_identity"]["version"] == "1.0.0"
    assert payload["prediction"]["fake_probability"] == 0.8
    assert payload["suspicious_regions"]
    assert payload["descriptors"]["status"] == "COMPLETED"
    assert payload["gradcam"]["status"] == "NOT_REQUESTED"
    assert payload["uncertainty"]["outcome"] in {"DECIDABLE", "REVIEW_RECOMMENDED", "INCONCLUSIVE"}
    assert payload["processing_config"]["threshold"] == 0.5
    assert payload["component_availability"]["localization"]["ground_truth_mask_generation"]["runtime_status"] == "UNAVAILABLE"
    assert payload["provenance"]["external_upload"] is False
    assert "not predictions" in payload["claim_boundary"].lower()
    assert json.dumps(payload, sort_keys=True) == json.dumps(report.to_dict(), sort_keys=True)


def test_visual_report_writes_deterministic_json_and_refuses_overwrite(synthetic_image: Path, tmp_path: Path):
    report = build_report(synthetic_image)
    destination = tmp_path / "nested" / "report.json"
    assert write_visual_forensic_report(report, destination) == destination
    first = destination.read_text(encoding="utf-8")
    assert write_visual_forensic_report(report, destination, overwrite=True) == destination
    assert destination.read_text(encoding="utf-8") == first
    with pytest.raises(FileExistsError):
        write_visual_forensic_report(report, destination)


def test_visual_report_rejects_fabricated_decisions_and_unlabelled_regions(synthetic_image: Path):
    image = cv2.cvtColor(cv2.imread(str(synthetic_image)), cv2.COLOR_BGR2RGB)
    identity = ModelIdentity("efficientnet_b0_v1", "1.0.0")
    prediction = PredictionRecord("SUCCESS", "FAKE", 0.8, 0.8, 0.5)
    metadata = input_metadata_from_image(image, source_reference="synthetic")

    with pytest.raises(ValueError, match="decision key"):
        build_visual_forensic_report(
            input_metadata=metadata,
            model_identity=identity,
            prediction=prediction,
            descriptors={"fake_probability": 0.99},
        )
    with pytest.raises(ValueError, match="explicitly labelled as heuristic"):
        build_visual_forensic_report(
            input_metadata=metadata,
            model_identity=identity,
            prediction=prediction,
            suspicious_regions=[{"kind": "suspicious_region", "score": 0.7}],
        )
    with pytest.raises(ValueError, match="must not be declared calibrated"):
        build_visual_forensic_report(
            input_metadata=metadata,
            model_identity=identity,
            prediction=prediction,
            uncertainty={"calibrated": True},
        )
    with pytest.raises(ValueError, match="non-SUCCESS"):
        PredictionRecord("UNAVAILABLE", prediction="FAKE")

    unavailable_report = build_visual_forensic_report(
        input_metadata=metadata,
        model_identity=identity,
        prediction=PredictionRecord("UNAVAILABLE"),
        uncertainty=unavailable_uncertainty("no score"),
    )
    assert unavailable_report.to_dict()["status"] == "UNAVAILABLE"
    assert unavailable_report.to_dict()["prediction"]["fake_probability"] is None
    assert unavailable_report.to_dict()["uncertainty"]["outcome"] == "UNAVAILABLE"


def test_report_input_metadata_uses_original_dimensions(synthetic_image: Path):
    image = cv2.cvtColor(cv2.imread(str(synthetic_image)), cv2.COLOR_BGR2RGB)
    metadata = input_metadata_from_image(image, source_reference="fixture.png")
    assert metadata["height"] == image.shape[0]
    assert metadata["width"] == image.shape[1]
    assert metadata["sha256"] == hashlib.sha256(image.tobytes()).hexdigest()
    with pytest.raises(ValueError, match="source_reference"):
        input_metadata_from_image(image, source_reference=" ")
