"""Phase 3H.2 temporal deepfake detection architecture tests.

Synthetic tensors only. No datasets downloaded, no pretrained weights fetched,
no training performed, no research results claimed.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch
from torch import nn

from core.interfaces import CAPABILITIES
from core.model import DeepfakeModel
from core.models import (
    FeatureExtractionError,
    SpatialFeatureExtractor,
    SpatialFeatureExtractorConfig,
    TemporalGRUConfig,
    TemporalGRUDetector,
    TemporalModelError,
    TemporalTransformerConfig,
    TemporalTransformerDetector,
    UnsupportedArchitectureError,
    build_spatial_feature_extractor,
    build_temporal_model,
    build_visual_model,
    visual_model_catalog_report,
)
from core.temporal import (
    TemporalClipInferenceResult,
    run_temporal_batch_inference,
    run_temporal_clip_inference,
)
from core.video import VideoClip


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


PROTECTED_HASHES = {
    Path("best_model.pth"): "acca0ecfac056e15e95eb3c8e1a38e686920f1f7440bdecedd4707b84115b3cb",
    Path("training/model.pth"): "17ae07c1ebaa92caccfdbd6f64c5246c4449b942efd2f9381d677391688d0008",
}


# ---------------------------------------------------------------------------
# Architecture
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "config",
    [
        TemporalTransformerConfig(feature_dim=32, hidden_dim=16, num_heads=4, num_layers=2, feedforward_dim=32),
        TemporalGRUConfig(feature_dim=32, hidden_dim=16, num_layers=1),
    ],
)
def test_temporal_model_output_shape_and_semantics(config) -> None:
    model = build_temporal_model(config.model_id, config)
    x = torch.randn(2, 5, config.feature_dim)
    logits = model(x)
    assert logits.shape == (2, 1)
    assert torch.isfinite(logits).all()
    assert model.num_classes == 1


def test_temporal_transformer_supports_variable_batch_and_sequence_lengths() -> None:
    config = TemporalTransformerConfig(feature_dim=24, hidden_dim=12, num_heads=3, num_layers=2, feedforward_dim=24)
    model = build_temporal_model("temporal_transformer_v1", config)
    for batch, seq in [(1, 1), (3, 7), (4, 2)]:
        out = model(torch.randn(batch, seq, 24))
        assert out.shape == (batch, 1)


def test_temporal_gru_baseline_supports_variable_lengths() -> None:
    config = TemporalGRUConfig(feature_dim=16, hidden_dim=8, num_layers=1)
    model = build_temporal_model("temporal_gru_v1", config)
    for batch, seq in [(1, 1), (2, 9)]:
        out = model(torch.randn(batch, seq, 16))
        assert out.shape == (batch, 1)


def test_temporal_architecture_gradient_propagation() -> None:
    config = TemporalTransformerConfig(feature_dim=16, hidden_dim=8, num_heads=2, num_layers=1, feedforward_dim=16)
    model = build_temporal_model("temporal_transformer_v1", config)
    model.train()
    x = torch.randn(2, 4, 16, requires_grad=True)
    logits = model(x)
    loss = logits.mean()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert grads
    assert any(g is not None and torch.isfinite(g).all() and g.abs().sum() > 0 for g in grads)


# ---------------------------------------------------------------------------
# Masking and variable-length sequences
# ---------------------------------------------------------------------------


def test_temporal_padding_mask_ignores_padded_frames() -> None:
    torch.manual_seed(0)
    config = TemporalTransformerConfig(feature_dim=16, hidden_dim=8, num_heads=2, num_layers=2, feedforward_dim=16, dropout=0.0)
    model = build_temporal_model("temporal_transformer_v1", config)
    model.eval()
    base = torch.randn(1, 4, 16)
    padded = base.clone()
    padded[0, 3] = 999.0
    mask = torch.tensor([[True, True, True, False]])
    with torch.inference_mode():
        out1 = model(base[:, :3, :])
        out2 = model(padded, mask=mask)
    assert torch.allclose(out1, out2, atol=1e-5)


def test_temporal_lengths_and_mask_validation() -> None:
    config = TemporalGRUConfig(feature_dim=8, hidden_dim=8, num_layers=1)
    model = build_temporal_model("temporal_gru_v1", config)
    x = torch.randn(2, 4, 8)
    with pytest.raises(TemporalModelError):
        model(x, mask=torch.ones((2, 4), dtype=torch.bool), lengths=torch.tensor([2, 3]))
    with pytest.raises(TemporalModelError):
        model(x, mask=torch.zeros((2, 4), dtype=torch.bool))
    with pytest.raises(TemporalModelError):
        model(torch.randn(2, 0, 8))
    with pytest.raises(TemporalModelError):
        model(torch.randn(2, 4, 7))


# ---------------------------------------------------------------------------
# Feature extraction
# ---------------------------------------------------------------------------


def test_spatial_feature_extractor_efficientnet_contract() -> None:
    backbone = DeepfakeModel(pretrained=False)
    extractor = build_spatial_feature_extractor(
        backbone, backbone_id="efficientnet_b0_v1", trainable=False
    )
    x = torch.randn(2, 3, 3, 128, 128)
    features = extractor(x)
    assert features.shape == (2, 3, 1280)
    assert not any(p.requires_grad for p in extractor.backbone.parameters())


def test_spatial_feature_extractor_rejects_logits_and_bad_shapes() -> None:
    backbone = DeepfakeModel(pretrained=False)
    extractor = SpatialFeatureExtractor(backbone)
    with pytest.raises(ValueError):
        extractor(torch.randn(2, 3, 128, 128))
    with pytest.raises(FeatureExtractionError):
        SpatialFeatureExtractor(object())  # type: ignore[arg-type]


def test_spatial_feature_extractor_unsupported_backbone_error() -> None:
    class Bad(nn.Module):
        def forward(self, x):
            return x

    with pytest.raises(FeatureExtractionError):
        build_spatial_feature_extractor(Bad())


# ---------------------------------------------------------------------------
# Inference interface
# ---------------------------------------------------------------------------


def test_temporal_clip_inference_preserves_metadata() -> None:
    config = TemporalTransformerConfig(feature_dim=16, hidden_dim=8, num_heads=2, num_layers=1, feedforward_dim=16)
    model = build_temporal_model("temporal_transformer_v1", config)
    clip = VideoClip(
        clip_id="CLIP_TEST",
        source_video_id="VIDEO_TEST",
        source_file_hash="a" * 64,
        frame_indices=(0, 2, 4),
        timestamps_seconds=(0.0, 0.4, 0.8),
        start_seconds=0.0,
        end_seconds=1.0,
        frame_count=3,
        clip_length=3,
        stride=1,
        complete=True,
        sampling_config_hash="s",
        preprocessing_config_hash="p",
    )
    features = torch.randn(3, 16)
    result = run_temporal_clip_inference(model, features, clip=clip, return_attention=False)
    assert isinstance(result, TemporalClipInferenceResult)
    assert result.status == "SUCCESS"
    assert result.clip_id == "CLIP_TEST"
    assert result.video_id == "VIDEO_TEST"
    assert result.frame_indices == (0, 2, 4)
    assert result.timestamps_seconds == (0.0, 0.4, 0.8)
    assert result.valid_frame_count == 3
    assert result.model_id == "temporal_transformer_v1"
    assert isinstance(result.logit, float)
    assert isinstance(result.fake_probability, float)
    assert 0.0 <= result.fake_probability <= 1.0


def test_temporal_clip_inference_handles_unavailable_model_and_invalid_input() -> None:
    features = torch.randn(3, 16)
    result = run_temporal_clip_inference(None, features, frame_indices=[0, 1, 2])
    assert result.status == "NOT_SUPPORTED"
    assert result.logit is None
    assert result.fake_probability is None

    model = build_temporal_model(
        "temporal_gru_v1", TemporalGRUConfig(feature_dim=16, hidden_dim=8, num_layers=1)
    )
    bad = run_temporal_clip_inference(model, torch.randn(3, 8), frame_indices=[0, 1, 2])
    assert bad.status == "INVALID_INPUT"
    assert bad.logit is None


# ---------------------------------------------------------------------------
# Catalog / config / registry
# ---------------------------------------------------------------------------


def test_temporal_models_registered_in_catalog() -> None:
    report = visual_model_catalog_report()
    assert report["entries"]["temporal_transformer_v1"]["implementation_status"] == "IMPLEMENTED AND TESTED"
    assert report["entries"]["temporal_gru_v1"]["kind"] == "temporal_classifier"
    model = build_visual_model("temporal_transformer_v1")
    assert isinstance(model, TemporalTransformerDetector)
    with pytest.raises(UnsupportedArchitectureError):
        build_visual_model("temporal_transformer_v1", config=TemporalTransformerConfig(version="9.9.9"))


def test_temporal_config_validation() -> None:
    with pytest.raises(ValueError):
        TemporalTransformerConfig(hidden_dim=10, num_heads=4)
    with pytest.raises(ValueError):
        TemporalTransformerConfig(dropout=1.0)
    with pytest.raises(ValueError):
        TemporalGRUConfig(feature_dim=0)


# ---------------------------------------------------------------------------
# Regression / governance
# ---------------------------------------------------------------------------


def test_phase3h2_capability_declared() -> None:
    cap = CAPABILITIES["video_temporal_model"]
    assert cap.implementation_status == "IMPLEMENTED AND TESTED"
    assert cap.runtime_status == "NOT_SUPPORTED"
    assert "no real-data evaluation" in cap.claim_boundary.lower() or "No real-data evaluation" in cap.claim_boundary


def test_protected_checkpoints_unchanged() -> None:
    for path, expected in PROTECTED_HASHES.items():
        assert path.exists(), f"Missing protected checkpoint {path}"
        assert _sha256(path) == expected


# ---------------------------------------------------------------------------
# Regressions requested by Phase 3H.2 prompt
# ---------------------------------------------------------------------------


def test_regression_efficientnet_and_xception_contracts() -> None:
    from core.models import build_visual_model
    from core.model import DeepfakeModel

    eff = build_visual_model("efficientnet_b0_v1")
    xcp = build_visual_model("xception_v1")
    x = torch.randn(1, 3, 128, 128)
    e_out = eff(x)
    x_out = xcp(x)
    assert isinstance(eff, DeepfakeModel)
    assert e_out.shape == (1, 1)
    assert x_out.shape == (1, 1)


def test_regression_phase3h1_preprocess_video_still_works(tmp_path: Path) -> None:
    import cv2, numpy as np
    from core.video import preprocess_video, FrameSamplingConfig

    video = tmp_path / "tiny.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (64, 64), True)
    assert writer.isOpened()
    for i in range(6):
        writer.write(np.full((64, 64, 3), i * 20, dtype=np.uint8))
    writer.release()

    result = preprocess_video(video, sampling=FrameSamplingConfig(strategy="uniform", max_frames=4), clip_length=2, stride=2)
    assert result.status == "COMPLETED"
    assert len(result.frames) == 4
    assert len(result.clips) == 2


def test_regression_existing_experimental_video_pipeline_importable() -> None:
    from pipelines.video_pipeline import process_video
    assert callable(process_video)


def test_regression_forensic_evidence_contract_unchanged() -> None:
    from core.interfaces.contracts import EvidenceItem, ModalityResult

    item = EvidenceItem(kind="prediction", modality="image", description="ok", score=0.5)
    result = ModalityResult(
        modality="image", status="SUCCESS", prediction="FAKE", fake_probability=0.8, confidence=0.8, evidence=(item,)
    )
    d = result.to_dict()
    assert d["status"] == "SUCCESS"
    assert d["evidence"][0]["kind"] == "prediction"


def test_regression_phase3c_experiment_config_still_rejects_non_classifier() -> None:
    from core.experiments.config import VisualExperimentConfig
    from core.models import UnsupportedArchitectureError
    import pytest

    with pytest.raises((UnsupportedArchitectureError, ValueError)):
        VisualExperimentConfig.from_mapping(
            {
                "experiment_id": "exp_temporal",
                "model_id": "temporal_transformer_v1",
                "model_version": "1.0.0",
                "dataset_id": "ds",
                "dataset_version": "1",
                "manifest_path": "m.jsonl",
                "split_manifest_path": "s.json",
                "split_id": "split",
                "group_policy": "identity",
            }
        )


# ---------------------------------------------------------------------------
# Additional coverage: masking, checkpoint loading, batch and evidence
# ---------------------------------------------------------------------------


def _make_clip(index: int, frames: int = 3, *, complete: bool = True) -> VideoClip:
    indices = tuple(index * frames + offset for offset in range(frames))
    timestamps = tuple(round(0.2 * frame, 6) for frame in indices)
    return VideoClip(
        clip_id=f"CLIP_{index}",
        source_video_id=f"VIDEO_{index}",
        source_file_hash="a" * 64,
        frame_indices=indices,
        timestamps_seconds=timestamps,
        start_seconds=timestamps[0],
        end_seconds=timestamps[-1],
        frame_count=frames,
        clip_length=frames,
        stride=1,
        complete=complete,
        sampling_config_hash="s",
        preprocessing_config_hash="p",
    )


def test_temporal_gru_padding_invariance() -> None:
    torch.manual_seed(3)
    model = build_temporal_model(
        "temporal_gru_v1", TemporalGRUConfig(feature_dim=8, hidden_dim=8, num_layers=1)
    )
    model.eval()
    base = torch.randn(1, 3, 8)
    padded = torch.cat([base, torch.full((1, 1, 8), 999.0)], dim=1)
    mask = torch.tensor([[True, True, True, False]])
    with torch.inference_mode():
        out_short = model(base)
        out_padded = model(padded, mask=mask)
    assert torch.allclose(out_short, out_padded, atol=1e-5)


def test_temporal_model_rejects_non_finite_and_non_float_inputs() -> None:
    model = build_temporal_model(
        "temporal_transformer_v1",
        TemporalTransformerConfig(
            feature_dim=8, hidden_dim=8, num_heads=2, num_layers=1, feedforward_dim=8
        ),
    )
    bad = torch.randn(1, 3, 8)
    bad[0, 1, 1] = float("nan")
    with pytest.raises(TemporalModelError):
        model(bad)
    with pytest.raises(TemporalModelError):
        model(torch.ones(1, 3, 8, dtype=torch.int64))


def test_spatial_feature_extractor_xception_contract() -> None:
    backbone = build_visual_model("xception_v1")
    extractor = build_spatial_feature_extractor(
        backbone, backbone_id="xception_v1", trainable=False
    )
    features = extractor(torch.randn(1, 2, 3, 96, 96))
    assert features.shape == (1, 2, backbone.output_channels)
    assert not any(p.requires_grad for p in extractor.backbone.parameters())


def test_spatial_feature_extractor_explicit_local_checkpoint() -> None:
    checkpoint = Path("best_model.pth")
    assert checkpoint.exists()
    before = _sha256(checkpoint)
    extractor = build_spatial_feature_extractor(
        DeepfakeModel(pretrained=False),
        backbone_id="efficientnet_b0_v1",
        checkpoint_path=str(checkpoint),
    )
    assert _sha256(checkpoint) == before
    features = extractor(torch.randn(1, 1, 3, 128, 128))
    assert features.shape == (1, 1, 1280)


def test_spatial_feature_extractor_missing_checkpoint_is_rejected() -> None:
    with pytest.raises(FileNotFoundError):
        build_spatial_feature_extractor(
            DeepfakeModel(pretrained=False),
            checkpoint_path="does/not/exist.pth",
        )


def test_pretrained_request_without_local_path_never_downloads() -> None:
    with pytest.raises(ValueError):
        build_visual_model("efficientnet_b0_v1", pretrained=True)
    with pytest.raises(ValueError):
        build_visual_model("temporal_transformer_v1", pretrained=True)


def test_temporal_clip_inference_reports_mask_and_feature_dim() -> None:
    model = build_temporal_model(
        "temporal_transformer_v1",
        TemporalTransformerConfig(
            feature_dim=8, hidden_dim=8, num_heads=2, num_layers=1, feedforward_dim=8
        ),
    )
    mask = torch.tensor([[True, True, False, False]])
    result = run_temporal_clip_inference(model, torch.randn(1, 4, 8), mask=mask)
    assert result.status == "SUCCESS"
    assert result.temporal_feature_dim == 8
    assert result.sequence_mask == (True, True, False, False)
    assert result.valid_frame_count == 2


def test_temporal_clip_inference_rejects_batch_in_single_clip_mode() -> None:
    model = build_temporal_model(
        "temporal_gru_v1", TemporalGRUConfig(feature_dim=8, hidden_dim=8, num_layers=1)
    )
    result = run_temporal_clip_inference(model, torch.randn(2, 3, 8))
    assert result.status == "INVALID_INPUT"
    assert result.logit is None
    assert "batch" in (result.error or "").lower()


def test_temporal_inference_is_deterministic_and_enters_eval_mode() -> None:
    torch.manual_seed(7)
    model = build_temporal_model(
        "temporal_transformer_v1",
        TemporalTransformerConfig(
            feature_dim=8, hidden_dim=8, num_heads=2, num_layers=1,
            feedforward_dim=8, dropout=0.5,
        ),
    )
    model.train()
    features = torch.randn(1, 4, 8)
    first = run_temporal_clip_inference(model, features.clone())
    second = run_temporal_clip_inference(model, features.clone())
    assert first.status == second.status == "SUCCESS"
    assert first.logit == second.logit
    assert model.training is False


def test_temporal_clip_inference_returns_attention_evidence() -> None:
    model = build_temporal_model(
        "temporal_transformer_v1",
        TemporalTransformerConfig(
            feature_dim=8, hidden_dim=8, num_heads=2, num_layers=1, feedforward_dim=8
        ),
    )
    result = run_temporal_clip_inference(
        model, torch.randn(1, 4, 8), return_attention=True
    )
    assert result.status == "SUCCESS"
    evidence = result.temporal_evidence
    assert evidence is not None
    assert evidence["attention_weights_shape"] is not None
    assert len(evidence["frame_attention_weights"]) == 4
    assert "attention_claim_boundary" in evidence


def test_temporal_batch_inference_preserves_each_clip_metadata() -> None:
    model = build_temporal_model(
        "temporal_transformer_v1",
        TemporalTransformerConfig(
            feature_dim=8, hidden_dim=8, num_heads=2, num_layers=1, feedforward_dim=8
        ),
    )
    features = torch.randn(3, 4, 8)
    mask = torch.tensor(
        [
            [True, True, True, True],
            [True, True, False, False],
            [True, False, False, False],
        ]
    )
    clips = [_make_clip(index, frames=4) for index in range(3)]
    results = run_temporal_batch_inference(model, features, clips=clips, mask=mask)
    assert len(results) == 3
    expected_valid = (4, 2, 1)
    for index, result in enumerate(results):
        assert result.status == "SUCCESS"
        assert result.clip_id == f"CLIP_{index}"
        assert result.video_id == f"VIDEO_{index}"
        assert result.frame_indices == clips[index].frame_indices
        assert result.timestamps_seconds == clips[index].timestamps_seconds
        assert result.temporal_feature_dim == 8
        assert len(result.sequence_mask) == 4
        assert result.valid_frame_count == expected_valid[index]
        assert 0.0 <= result.fake_probability <= 1.0


def test_temporal_batch_inference_handles_unavailable_model() -> None:
    results = run_temporal_batch_inference(
        None,
        torch.randn(2, 3, 8),
        frame_indices=[[0, 1, 2], [3, 4, 5]],
        timestamps_seconds=[[0.0, 0.2, 0.4], [0.6, 0.8, 1.0]],
    )
    assert len(results) == 2
    assert all(result.status == "NOT_SUPPORTED" for result in results)
    assert all(result.logit is None for result in results)
    assert results[1].frame_indices == (3, 4, 5)


def test_temporal_batch_inference_rejects_metadata_length_mismatch() -> None:
    from core.temporal import TemporalInferenceError

    model = build_temporal_model(
        "temporal_gru_v1", TemporalGRUConfig(feature_dim=8, hidden_dim=8, num_layers=1)
    )
    with pytest.raises(TemporalInferenceError):
        run_temporal_batch_inference(
            model, torch.randn(2, 3, 8), clips=[_make_clip(0)]
        )


def test_temporal_result_to_dict_exposes_contract_fields() -> None:
    model = build_temporal_model(
        "temporal_gru_v1", TemporalGRUConfig(feature_dim=8, hidden_dim=8, num_layers=1)
    )
    result = run_temporal_clip_inference(model, torch.randn(1, 3, 8))
    payload = result.to_dict()
    assert payload["status"] == "SUCCESS"
    assert payload["sequence_mask"] == [True, True, True]
    assert payload["temporal_feature_dim"] == 8
    assert payload["claim_boundary"]


def test_regression_image_pipeline_importable() -> None:
    from pipelines.image_pipeline import process_image

    assert callable(process_image)


def test_regression_phase3g4_governance_importable() -> None:
    from data_engineering.forgerynet_onboarding import (
        build_experiment_readiness,
        build_inventory,
        discover_dataset,
    )

    assert callable(build_inventory)
    assert callable(build_experiment_readiness)
    assert callable(discover_dataset)
