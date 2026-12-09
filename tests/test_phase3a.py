"""Phase 3A software checks. All fixtures are synthetic; no accuracy is claimed."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest
import torch

from backend.app import app
from backend.schemas.inference import AnalyzeResponse
from core.checkpoint import load_model_checkpoint
from core.explainability import evidence_from_modality_result
from core.forensics import build_forensic_report, write_forensic_report
from core.fusion import fuse_modalities
from core.interfaces import (
    CAPABILITIES,
    EvidenceItem,
    ModalityResult,
    capability_report,
    no_evidence_result,
    unsupported_modality_result,
)
from core.model import DeepfakeModel, logits_to_fake_probability
from core.models import (
    UnsupportedArchitectureError,
    build_image_model,
    visual_architecture_report,
)
from core.modalities import (
    AudioFeatureConfig,
    VideoAnalysisConfig,
    audio_detection_result,
    audio_feature_plan,
    image_result_from_model,
    load_rgb_image,
    plan_video_analysis,
    summarize_video_frame_scores,
    temporal_video_result,
)
from core.preprocessing import build_eval_transform, image_to_batch
from core.temporal import (
    FrameObservation,
    FrameSamplingConfig,
    summarize_frame_scores,
)
from data_engineering.manifest import compute_file_hash
from fastapi.testclient import TestClient
from system.router import route_input

PHASE3A_MODULES = (
    "core.interfaces.contracts",
    "core.interfaces.capabilities",
    "core.models.catalog",
    "core.modalities.image",
    "core.modalities.video",
    "core.modalities.audio",
    "core.temporal.sampling",
    "core.temporal.aggregation",
    "core.fusion.interface",
    "core.explainability.evidence",
    "core.forensics.report",
)


@pytest.mark.parametrize("module_name", PHASE3A_MODULES)
def test_phase3a_modules_import(module_name):
    assert importlib.import_module(module_name) is not None


def test_capability_declarations_are_explicit_and_claim_free():
    report = capability_report()

    assert report["status_counts"]["IMPLEMENTED AND TESTED"] >= 3
    assert CAPABILITIES["audio_spoof_detection"].implementation_status == "NOT IMPLEMENTED"
    assert CAPABILITIES["video_temporal_model"].implementation_status == "IMPLEMENTED AND TESTED"
    assert CAPABILITIES["video_temporal_model"].runtime_status == "NOT_SUPPORTED"
    assert CAPABILITIES["fusion_interface"].implementation_status == "PARTIALLY IMPLEMENTED"
    assert (
        CAPABILITIES["validated_multimodal_fusion_model"].implementation_status
        == "NOT IMPLEMENTED"
    )
    assert "No detection accuracy" in report["claim_boundary"]
    assert all(
        capability.claim_boundary for capability in CAPABILITIES.values()
    )


def test_visual_catalog_builds_only_verified_efficientnet():
    model = build_image_model("efficientnet_b0")

    assert isinstance(model, DeepfakeModel)
    assert model.architecture == "EfficientNet-B0"
    assert visual_architecture_report()["entries"]["efficientnet_b0"][
        "implementation_status"
    ] == "IMPLEMENTED AND TESTED"
    with pytest.raises(UnsupportedArchitectureError, match="NOT IMPLEMENTED"):
        build_image_model("xception_style")
    with pytest.raises(UnsupportedArchitectureError, match="forbidden"):
        build_image_model("efficientnet_b0", pretrained=True)


def test_contract_and_configuration_validation_is_explicit():
    with pytest.raises(ValueError, match="region must satisfy"):
        EvidenceItem(
            kind="suspicious_region",
            modality="image",
            description="invalid box",
            region=(0.8, 0.2, 0.3, 0.9),
        )
    with pytest.raises(ValueError, match="SUCCESS requires fake_probability"):
        ModalityResult(
            modality="image", status="SUCCESS", prediction="FAKE", confidence=0.7
        )
    with pytest.raises(ValueError, match="strategy must be one of"):
        FrameSamplingConfig(strategy="random")
    with pytest.raises(ValueError, match="feature_method must be one of"):
        AudioFeatureConfig(feature_method="audio_energy")
    with pytest.raises(ValueError, match="threshold"):
        VideoAnalysisConfig(fake_threshold=1.5)


def test_modality_routing_matches_capability_declarations(tmp_path):
    routed = {
        "image": route_input(tmp_path / "frame.png"),
        "video": route_input(tmp_path / "clip.mp4"),
        "audio": route_input(tmp_path / "clip.wav"),
        "unknown": route_input(tmp_path / "notes.zip"),
    }

    assert routed == {
        "image": "image",
        "video": "video",
        "audio": "audio",
        "unknown": "unknown",
    }
    for modality, capability_id in (
        ("audio", "audio_spoof_detection"),
        ("video", "video_temporal_model"),
    ):
        result = (
            audio_detection_result(tmp_path / "clip.wav")
            if modality == "audio"
            else temporal_video_result(tmp_path / "clip.mp4")
        )
        assert result.status == "NOT_SUPPORTED"
        assert result.modality == modality
        assert result.prediction is None
        assert result.fake_probability is None
        assert any(capability_id in reason for reason in result.reasons)


def test_image_adapter_matches_baseline_and_does_not_touch_checkpoints(synthetic_image):
    checkpoints = [Path("best_model.pth"), Path("training/model.pth")]
    before = {str(path): compute_file_hash(path) for path in checkpoints}

    model = DeepfakeModel(pretrained=False)
    load_model_checkpoint(model, path="best_model.pth", device=torch.device("cpu"))
    rgb = load_rgb_image(synthetic_image)

    expected_batch = image_to_batch(rgb, transform=build_eval_transform())
    with torch.inference_mode():
        expected_probability = float(
            logits_to_fake_probability(model(expected_batch))[0].item()
        )
    result = image_result_from_model(model, rgb, threshold=0.5, sample_id="SYNTH_ONLY")

    assert result.status == "SUCCESS"
    assert result.model_name == "EfficientNet-B0"
    assert result.fake_probability == pytest.approx(expected_probability, abs=1e-6)
    assert result.prediction == ("FAKE" if expected_probability >= 0.5 else "REAL")
    assert result.reliability is None
    assert all(item.region is None for item in result.evidence)
    assert all(item.frame_index is None for item in result.evidence)
    assert all(item.interval is None for item in result.evidence)
    assert {str(path): compute_file_hash(path) for path in checkpoints} == before


def test_video_sampling_and_frame_aggregation_are_deterministic_and_not_temporal():
    config = VideoAnalysisConfig(
        sampling=FrameSamplingConfig(strategy="uniform", max_frames=5),
        fps=25.0,
        fake_threshold=0.6,
        min_reliability=0.5,
        inconsistency_threshold=0.3,
    )
    plan = plan_video_analysis(100, config=config)

    assert plan["status"] == "COMPLETED"
    assert plan["indices"] == [0, 25, 50, 74, 99]
    assert plan["timestamps_seconds"][1] == pytest.approx(1.0)
    assert plan["temporal_model_used"] is False
    assert plan_video_analysis(0, config=config)["indices"] == []

    observations = [
        FrameObservation(0, 0.1, reliability=0.9),
        FrameObservation(25, 0.8, reliability=0.9),
        FrameObservation(50, 0.7, reliability=0.2),
        FrameObservation(74, 0.65, reliability=0.8),
    ]
    summary = summarize_video_frame_scores(observations, config=config)
    payload = summary.to_dict()

    assert payload["status"] == "COMPLETED"
    assert payload["included_frame_indices"] == [0, 25, 74]
    assert payload["excluded_frame_indices"] == [50]
    assert payload["suspicious_frame_indices"] == [25, 74]
    assert payload["inconsistent_transition_indices"] == [25]
    assert payload["temporal_model_used"] is False
    assert payload["temporal_analysis"] is False
    assert "not temporal" in payload["claim_scope"]

    with pytest.raises(ValueError, match="unique"):
        summarize_frame_scores(
            [FrameObservation(0, 0.1), FrameObservation(0, 0.2)]
        )


def test_audio_feature_plan_and_result_never_classify(tmp_path):
    audio_path = tmp_path / "clip.wav"
    audio_path.write_bytes(b"synthetic fixture only")

    plan = audio_feature_plan(audio_path, config=AudioFeatureConfig("lfcc", "replay"))
    result = audio_detection_result(audio_path)

    assert plan["status"] == "PLAN_ONLY"
    assert plan["exists"] is True
    assert plan["config"]["feature_method"] == "lfcc"
    assert "audio energy threshold" in plan["rejected_classifiers"]
    assert result.status == "NOT_SUPPORTED"
    assert result.prediction is None
    assert result.fake_probability is None


def _success_result(modality: str, probability: float, reliability: float | None = None):
    return ModalityResult(
        modality=modality,
        status="SUCCESS",
        prediction="FAKE" if probability >= 0.5 else "REAL",
        fake_probability=probability,
        confidence=max(probability, 1.0 - probability),
        reliability=reliability,
        model_name="SYNTHETIC_CALLER_SUPPLIED",
        limitations=("Caller-supplied software fixture; no research evidence.",),
    )


def test_fusion_passes_through_one_modality_and_excludes_missing_results():
    image = _success_result("image", 0.8)
    missing_audio = no_evidence_result("audio", "MISSING", reason="not supplied")

    fused = fuse_modalities({"image": image, "audio": missing_audio})

    assert fused.status == "SUCCESS"
    assert fused.strategy == "single_modality_passthrough"
    assert fused.prediction == "FAKE"
    assert fused.fake_probability == 0.8
    assert fused.included_modalities == ("image",)
    assert fused.excluded_modalities[0].status == "MISSING"
    assert "No multimodal fusion was performed." in fused.limitations

    none = fuse_modalities([missing_audio])
    assert none.status == "NO_EVIDENCE"
    assert none.prediction is None
    assert none.fake_probability is None

    unsupported = fuse_modalities(
        [
            unsupported_modality_result("audio", capability_id="audio_spoof_detection"),
            unsupported_modality_result("video", capability_id="video_temporal_model"),
        ]
    )
    assert unsupported.status == "NOT_SUPPORTED"
    assert unsupported.prediction is None


def test_fusion_refuses_unvalidated_combination_and_unreliable_outputs():
    image = _success_result("image", 0.8, reliability=0.9)
    audio = _success_result("audio", 0.2, reliability=0.8)

    combined = fuse_modalities([image, audio])

    assert combined.status == "NOT_SUPPORTED"
    assert combined.prediction is None
    assert combined.fake_probability is None
    assert combined.confidence is None
    assert combined.included_modalities == ("audio", "image")
    assert any("No trained, calibrated" in reason for reason in combined.reasons)

    unreliable_audio = _success_result("audio", 0.2, reliability=0.1)
    single = fuse_modalities([image, unreliable_audio], min_reliability=0.5)
    assert single.status == "SUCCESS"
    assert single.included_modalities == ("image",)
    assert single.excluded_modalities[0].modality == "audio"

    missing_reliability = _success_result("audio", 0.2)
    missing = fuse_modalities([image, missing_reliability])
    assert missing.status == "NOT_SUPPORTED"
    assert any("Reliability is required" in reason for reason in missing.reasons)

    with pytest.raises(ValueError, match="duplicate modality"):
        fuse_modalities([image, _success_result("image", 0.4, reliability=0.9)])
    with pytest.raises(ValueError, match="min_reliability"):
        fuse_modalities([image], min_reliability=1.5)


def test_evidence_serialization_supports_fields_without_invention(tmp_path):
    image = _success_result("image", 0.8, reliability=0.9)
    fused = fuse_modalities([image])

    supplied_evidence = (
        EvidenceItem(
            kind="suspicious_region",
            modality="image",
            description="Caller-supplied bounding box from a real annotator",
            score=0.7,
            region=(0.1, 0.2, 0.4, 0.5),
            provenance="ANNOTATOR_FIXTURE",
        ),
        EvidenceItem(
            kind="frame_timestamp",
            modality="video",
            description="Caller-supplied frame timestamp",
            frame_index=12,
            timestamp_seconds=0.48,
            provenance="ANNOTATOR_FIXTURE",
        ),
        EvidenceItem(
            kind="audio_interval",
            modality="audio",
            description="Caller-supplied suspicious interval",
            interval=(1.0, 2.5),
            provenance="ANNOTATOR_FIXTURE",
        ),
    )
    report = build_forensic_report(
        fused,
        [image],
        supplied_evidence + evidence_from_modality_result(image),
        limitations=("Synthetic software fixture only.",),
    )
    destination = tmp_path / "forensic_report.json"
    written = write_forensic_report(report, destination)

    payload = json.loads(written.read_text(encoding="utf-8"))
    assert payload["status"] == "SUCCESS"
    assert payload["schema"] == "indicdeepguard_forensic_evidence_v1"
    assert "Synthetic software fixture only." in payload["limitations"]
    kinds = [item["kind"] for item in payload["evidence"]]
    assert "suspicious_region" in kinds
    assert "frame_timestamp" in kinds
    assert "audio_interval" in kinds
    assert "modality_confidence" in kinds

    prediction_evidence = [
        item for item in payload["evidence"] if item["kind"] == "prediction"
    ]
    assert prediction_evidence == []

    with pytest.raises(FileExistsError, match="already exists"):
        write_forensic_report(report, destination)
    with pytest.raises(ValueError, match="invalid evidence"):
        build_forensic_report(fused, [image], ["not evidence"])  # type: ignore[list-item]


def test_existing_api_schema_and_health_route_remain_compatible():
    payload = {
        "status": "success",
        "type": "image",
        "filename": "synthetic.png",
        "prediction": "REAL",
        "fake_probability": 0.1,
        "real_probability": 0.9,
        "confidence": 0.9,
        "threshold": 0.5,
        "model": "EfficientNet-B0",
    }
    response = AnalyzeResponse(**payload)

    assert response.status == "success"
    assert response.prediction == "REAL"

    client = TestClient(app)
    health = client.get("/health")
    assert health.status_code == 200
    assert health.json()["supported_capability"] == "image_deepfake_detection_baseline"
