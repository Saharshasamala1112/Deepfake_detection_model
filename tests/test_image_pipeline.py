from pathlib import Path

from core.model import DeepfakeModel
from pipelines.image_pipeline import process_image


def test_valid_image_returns_model_based_schema(synthetic_image, tmp_path):
    model = DeepfakeModel(pretrained=False)
    result = process_image(
        synthetic_image,
        model=model,
        output_dir=tmp_path / "artifacts",
        generate_gradcam=True,
    )

    assert result["status"] == "success"
    assert result["prediction"] in {"REAL", "FAKE"}
    assert abs(result["fake_probability"] + result["real_probability"] - 1.0) < 1e-6
    assert result["model"] == "EfficientNet-B0"
    assert "reconstruction_error" not in result
    assert result["explanation_status"] in {"generated", "unavailable"}
    if result["explanation_status"] == "generated":
        assert Path(result["gradcam_path"]).is_file()


def test_missing_and_corrupt_images_return_explicit_errors(tmp_path):
    missing = process_image(tmp_path / "missing.png", model=DeepfakeModel(pretrained=False))
    assert missing["status"] == "error"
    assert missing["error_type"] == "not_found"
    assert "prediction" not in missing

    corrupt = tmp_path / "corrupt.png"
    corrupt.write_bytes(b"not an image")
    bad = process_image(corrupt, model=DeepfakeModel(pretrained=False))
    assert bad["status"] == "error"
    assert bad["error_type"] == "invalid_image"
    assert "prediction" not in bad


def test_threshold_controls_prediction(synthetic_image, tmp_path):
    model = DeepfakeModel(pretrained=False)
    fake = process_image(
        synthetic_image,
        model=model,
        output_dir=tmp_path,
        generate_gradcam=False,
        threshold=0.0,
    )
    real = process_image(
        synthetic_image,
        model=model,
        output_dir=tmp_path,
        generate_gradcam=False,
        threshold=1.0,
    )
    assert fake["prediction"] == "FAKE"
    assert real["prediction"] == "REAL"
