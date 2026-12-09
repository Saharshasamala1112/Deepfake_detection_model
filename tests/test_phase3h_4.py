"""Phase 3H.4 end-to-end video forensic integration tests.

Every video is a tiny synthetic MJPG fixture generated in a pytest temporary
directory. The backbone is a tiny local module. No dataset, pretrained weight
download, training run or research claim is involved.
"""

from __future__ import annotations

import hashlib
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from torch import nn

import pipelines.video_forensic_pipeline as video_pipeline_module
from core.forensics.localization import (
    localization_capability_report,
    unavailable_localization,
)
from core.forensics.report import build_forensic_report
from core.fusion import fuse_modalities
from core.interfaces.capabilities import CAPABILITIES
from core.interfaces.contracts import EvidenceItem, ModalityResult, validate_evidence_item
from core.models import (
    TemporalGRUConfig,
    TemporalLocalizationConfig,
    TemporalTransformerConfig,
    build_spatial_feature_extractor,
    build_temporal_localizer,
    build_temporal_model,
    visual_model_catalog_report,
)
from core.temporal import (
    FrameSamplingConfig,
    SegmentDecoderConfig,
    TemporalLocalizationResult,
    decode_suspicious_segments,
    plan_frame_indices,
    run_temporal_clip_inference,
    run_temporal_localization_inference,
)
from core.video import (
    FramePreprocessingConfig,
    VideoLimits,
    preprocess_video,
)
from pipelines.video_forensic_pipeline import (
    CHECKPOINT_ROLES,
    VIDEO_ANALYSIS_SCHEMA,
    ModelReadinessRecord,
    VideoAnalysisError,
    VideoForensicAnalysisResult,
    analyze_video,
)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

SAMPLING = FrameSamplingConfig(max_frames=8)
PREPROCESSING = FramePreprocessingConfig(image_size=(64, 64))
CLIP_LENGTH = 4
STRIDE = 4


class TinyBackbone(nn.Module):
    """A deterministic 8-d local backbone; no pretrained weights exist."""

    feature_dim = 8

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).mean(dim=(2, 3))


class FailingBackbone(nn.Module):
    feature_dim = 8

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        raise RuntimeError("synthetic feature extraction failure")


def _write_video(
    path: Path,
    *,
    frames: int = 10,
    fps: float = 5.0,
    width: int = 96,
    height: int = 64,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height), True
    )
    assert writer.isOpened(), f"could not open writer for {path}"
    for index in range(frames):
        frame = np.full(
            (height, width, 3), (index * 17) % 255, dtype=np.uint8
        )
        writer.write(frame)
    writer.release()
    return path


def _localizer(kind: str = "transformer"):
    if kind == "transformer":
        return build_temporal_localizer(
            "temporal_transformer_v1",
            encoder_config=TemporalTransformerConfig(
                feature_dim=8,
                hidden_dim=8,
                num_heads=2,
                num_layers=1,
                feedforward_dim=16,
                dropout=0.0,
                max_sequence_length=16,
            ),
            localization_config=TemporalLocalizationConfig(
                embedding_dim=8, hidden_dim=8, dropout=0.0, max_sequence_length=16
            ),
        )
    return build_temporal_localizer(
        "temporal_gru_v1",
        encoder_config=TemporalGRUConfig(
            feature_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            max_sequence_length=16,
        ),
        localization_config=TemporalLocalizationConfig(
            embedding_dim=8, hidden_dim=8, dropout=0.0, max_sequence_length=16
        ),
    )


def _analyze(video: Path, **overrides):
    defaults = dict(
        spatial_backbone=TinyBackbone(),
        localization_model=_localizer(),
        sampling=SAMPLING,
        frame_preprocessing=PREPROCESSING,
        clip_length=CLIP_LENGTH,
        stride=STRIDE,
        decoder_config=SegmentDecoderConfig(score_threshold=0.5),
    )
    defaults.update(overrides)
    return analyze_video(video, **defaults)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@pytest.fixture()
def video(tmp_path: Path) -> Path:
    return _write_video(tmp_path / "synthetic_clip.avi")


# ---------------------------------------------------------------------------
# A. End-to-end orchestration
# ---------------------------------------------------------------------------


def test_end_to_end_transformer_success(video: Path) -> None:
    result = _analyze(video)
    assert result.status == "SUCCESS"
    assert result.errors == ()
    assert result.validation.status == "VALID"
    metadata = result.metadata
    assert metadata is not None
    assert metadata.video_id.startswith("VIDEO_")
    assert metadata.source_sha256 and len(metadata.source_sha256) == 64
    assert metadata.fps == 5.0
    assert metadata.frame_count == 10
    assert metadata.width == 96 and metadata.height == 64
    assert metadata.duration_seconds == 2.0
    assert metadata.status == "EXTRACTED"

    expected_indices = list(plan_frame_indices(10, config=SAMPLING))
    assert result.sampling["sampled_frame_indices"] == expected_indices

    assert result.clips
    for record in result.clips:
        clip = record.clip
        assert clip.source_video_id == metadata.video_id
        assert clip.frame_indices == tuple(
            index
            for index in result.sampling["sampled_frame_indices"]
            if index in clip.frame_indices
        )
        assert clip.start_seconds == clip.timestamps_seconds[0]
        assert clip.end_seconds == round(
            clip.timestamps_seconds[-1] + round(1.0 / 5.0, 6), 6
        )
        localization = record.localization
        assert localization.status == "SUCCESS"
        assert localization.sequence_mask == (True,) * len(clip.frame_indices)
        assert localization.frame_indices == clip.frame_indices
        assert localization.timestamps_seconds == clip.timestamps_seconds
        assert localization.temporal_feature_dim == 8
        assert localization.clip_logit is not None

    assert {record.role for record in result.models} == set(CHECKPOINT_ROLES)
    assert all(
        record.readiness == "EXPERIMENTAL_UNTRAINED" for record in result.models
    )
    assert any("EXPERIMENTAL_UNTRAINED" in warning for warning in result.warnings)
    payload = result.to_dict()
    assert payload["schema"] == VIDEO_ANALYSIS_SCHEMA
    assert payload["status"] == "SUCCESS"
    assert payload["claim_boundary"]


def test_end_to_end_gru_success(video: Path) -> None:
    result = _analyze(video, localization_model=_localizer("gru"))
    assert result.status == "SUCCESS"
    assert result.clips
    encoder = next(
        record for record in result.models if record.role == "temporal_encoder"
    )
    assert encoder.model_id == "temporal_gru_v1"


def test_end_to_end_is_deterministic(video: Path) -> None:
    backbone = TinyBackbone()
    model = _localizer()
    first = _analyze(video, spatial_backbone=backbone, localization_model=model)
    second = _analyze(video, spatial_backbone=backbone, localization_model=model)
    assert first.to_dict() == second.to_dict()


def test_clip_classification_and_localization_are_preserved(video: Path) -> None:
    backbone = TinyBackbone()
    model = _localizer()
    decoder = SegmentDecoderConfig(score_threshold=0.0)
    result = _analyze(
        video,
        spatial_backbone=backbone,
        localization_model=model,
        decoder_config=decoder,
    )
    ingestion = preprocess_video(
        video,
        sampling=SAMPLING,
        frame_preprocessing=PREPROCESSING,
        clip_length=CLIP_LENGTH,
        stride=STRIDE,
    )
    extractor = build_spatial_feature_extractor(backbone)
    tensor_by_index = {
        frame.frame_index: tensor
        for frame, tensor in zip(ingestion.frames, ingestion.frame_tensors)
    }
    clip = ingestion.clips[0]
    frames = torch.cat(
        [tensor_by_index[index] for index in clip.frame_indices], dim=0
    ).unsqueeze(0)
    features = extractor(frames)
    direct = run_temporal_localization_inference(
        model, features, clip=clip, decoder_config=decoder
    )
    record = result.clips[0]
    assert direct.status == "SUCCESS"
    assert direct.clip_logit == record.localization.clip_logit
    assert direct.clip_fake_probability == record.localization.clip_fake_probability
    assert direct.frame_logits == record.localization.frame_logits
    assert direct.segments == record.localization.segments


def test_evidence_adapter_integration(video: Path) -> None:
    result = _analyze(video, decoder_config=SegmentDecoderConfig(score_threshold=0.0))
    assert result.status == "SUCCESS"
    assert result.segments
    assert result.evidence
    for item in result.evidence:
        assert isinstance(item, EvidenceItem)
        assert validate_evidence_item(item) == []
    segment_items = [item for item in result.evidence if item.kind == "frame_timestamp"]
    assert len(segment_items) == len(result.segments)
    assert all(
        item.provenance.startswith("temporal_localization:") for item in segment_items
    )
    limitations = [item for item in result.evidence if item.kind == "limitation"]
    assert len(limitations) == 1  # deduplicated across clips
    assert result.decoder_config["score_threshold"] == 0.0


def test_no_suspicious_segments_is_not_an_authenticity_claim(video: Path) -> None:
    result = _analyze(video, decoder_config=SegmentDecoderConfig(score_threshold=1.0))
    assert result.status == "SUCCESS"
    assert result.segments == ()
    assert result.evidence == ()
    assert any("does not establish" in warning for warning in result.warnings)
    assert "authentic" in result.claim_boundary


def test_max_clips_cap_is_explicit(video: Path) -> None:
    uncapped = _analyze(video)
    assert len(uncapped.clips) == 2
    capped = _analyze(video, max_clips=1)
    assert len(capped.clips) == 1
    assert any("Only the first 1" in warning for warning in capped.warnings)


def test_incomplete_final_clip_is_analyzed(tmp_path: Path) -> None:
    video = _write_video(tmp_path / "nine.avi", frames=9)
    result = analyze_video(
        video,
        spatial_backbone=TinyBackbone(),
        localization_model=_localizer(),
        sampling=FrameSamplingConfig(max_frames=7),
        frame_preprocessing=PREPROCESSING,
        clip_length=CLIP_LENGTH,
        stride=STRIDE,
    )
    assert result.status == "SUCCESS"
    assert len(result.clips) == 2
    final = result.clips[-1]
    assert final.clip.complete is False
    assert len(final.clip.frame_indices) == 3
    assert final.localization.status == "SUCCESS"
    assert len(final.localization.sequence_mask) == 3


# ---------------------------------------------------------------------------
# B. Model readiness and checkpoint lifecycle
# ---------------------------------------------------------------------------


def test_default_models_are_experimental_untrained(video: Path) -> None:
    result = analyze_video(
        video,
        sampling=FrameSamplingConfig(max_frames=4),
        clip_length=4,
        stride=4,
    )
    assert result.status == "SUCCESS"
    assert {record.role for record in result.models} == set(CHECKPOINT_ROLES)
    for record in result.models:
        assert record.readiness == "EXPERIMENTAL_UNTRAINED"
        assert record.checkpoint_loaded is False
        assert record.trained_claim is False
        assert record.validated_claim is False
    assert result.clips[0].localization.clip_logit is not None


def test_local_checkpoint_loaded_status(tmp_path: Path, video: Path) -> None:
    backbone = TinyBackbone()
    checkpoint = tmp_path / "tiny_backbone.pth"
    torch.save({"model_state_dict": backbone.state_dict()}, checkpoint)
    before = _sha256(checkpoint)
    result = _analyze(
        video,
        spatial_backbone=TinyBackbone(),
        checkpoints={"spatial_backbone": checkpoint},
    )
    assert result.status == "SUCCESS"
    record = next(
        item for item in result.models if item.role == "spatial_backbone"
    )
    assert record.readiness == "LOCAL_CHECKPOINT_LOADED"
    assert record.checkpoint_loaded is True
    assert record.checkpoint_path == str(checkpoint)
    # A loaded checkpoint is still not a trained/validated claim.
    assert record.trained_claim is False
    assert record.validated_claim is False
    assert _sha256(checkpoint) == before  # never modified


def test_temporal_and_head_checkpoints_load(tmp_path: Path, video: Path) -> None:
    model = _localizer()
    encoder_checkpoint = tmp_path / "encoder.pth"
    head_checkpoint = tmp_path / "head.pth"
    torch.save(model.encoder.state_dict(), encoder_checkpoint)
    torch.save(model.head.state_dict(), head_checkpoint)
    result = _analyze(
        video,
        localization_model=model,
        checkpoints={
            "temporal_encoder": encoder_checkpoint,
            "localization_head": head_checkpoint,
        },
    )
    assert result.status == "SUCCESS"
    records = {record.role: record for record in result.models}
    assert records["temporal_encoder"].readiness == "LOCAL_CHECKPOINT_LOADED"
    assert records["localization_head"].readiness == "LOCAL_CHECKPOINT_LOADED"


def test_missing_checkpoint_blocks_without_fallback(
    tmp_path: Path, video: Path
) -> None:
    result = _analyze(
        video,
        checkpoints={"spatial_backbone": tmp_path / "missing.pth"},
    )
    assert result.status == "BLOCKED"
    assert result.clips == ()
    assert result.segments == ()
    assert result.evidence == ()
    assert result.errors
    assert result.errors[0]["stage"] == "model_initialization"
    assert result.errors[0]["error_type"] == "FileNotFoundError"


def test_incompatible_checkpoint_blocks_without_fallback(
    tmp_path: Path, video: Path
) -> None:
    checkpoint = tmp_path / "incompatible.pth"
    torch.save({"model_state_dict": {"unexpected.weight": torch.zeros(3)}}, checkpoint)
    result = _analyze(
        video, checkpoints={"spatial_backbone": checkpoint}
    )
    assert result.status == "BLOCKED"
    assert result.clips == ()
    assert result.errors[0]["stage"] == "model_initialization"
    assert result.errors[0]["error_type"] == "CheckpointError"


def test_url_checkpoint_is_never_downloaded(video: Path) -> None:
    result = _analyze(
        video,
        checkpoints={"spatial_backbone": "https://example.com/model.pth"},
    )
    assert result.status == "BLOCKED"
    assert result.clips == ()
    assert result.errors[0]["error_type"] == "FileNotFoundError"


def test_unknown_checkpoint_role_is_rejected(video: Path) -> None:
    with pytest.raises(VideoAnalysisError):
        _analyze(video, checkpoints={"classifier": "somewhere.pth"})


def test_invalid_orchestration_configuration_is_rejected(video: Path) -> None:
    with pytest.raises(VideoAnalysisError):
        analyze_video(video, temporal_encoder_id="temporal_lstm_v9")
    with pytest.raises(VideoAnalysisError):
        analyze_video(video, max_clips=0)
    with pytest.raises(VideoAnalysisError):
        analyze_video(video, sampling="uniform")  # type: ignore[arg-type]
    with pytest.raises(VideoAnalysisError):
        analyze_video(video, decoder_config={"score_threshold": 0.5})  # type: ignore[arg-type]
    with pytest.raises(VideoAnalysisError):
        analyze_video(video, spatial_backbone="not-a-module")  # type: ignore[arg-type]


def test_readiness_record_refuses_trained_claims() -> None:
    with pytest.raises(ValueError):
        ModelReadinessRecord(
            role="temporal_encoder",
            model_id="temporal_transformer_v1",
            architecture="TemporalTransformer-v1",
            architecture_available=True,
            instantiated=True,
            checkpoint_path=None,
            checkpoint_loaded=False,
            readiness="EXPERIMENTAL_UNTRAINED",
            trained_claim=True,
        )


# ---------------------------------------------------------------------------
# C. Failure paths
# ---------------------------------------------------------------------------


def test_missing_video_is_blocked(tmp_path: Path) -> None:
    result = _analyze(tmp_path / "does_not_exist.mp4")
    assert result.status == "BLOCKED"
    assert result.validation.status == "MISSING"
    assert result.metadata is None
    assert result.clips == ()
    assert result.errors[0]["stage"] == "video_ingestion"


def test_corrupted_video_is_blocked(tmp_path: Path) -> None:
    bad = tmp_path / "corrupted.mp4"
    bad.write_bytes(b"\x00" * 256)
    result = _analyze(bad)
    assert result.status == "BLOCKED"
    assert result.validation.status in {"CORRUPTED", "DECODE_FAILED"}
    assert result.clips == ()


def test_unsupported_extension_is_blocked(tmp_path: Path) -> None:
    path = tmp_path / "notes.txt"
    path.write_text("not a video", encoding="utf-8")
    result = _analyze(path)
    assert result.status == "BLOCKED"
    assert result.validation.status == "UNSUPPORTED_FORMAT"


def test_empty_file_is_blocked(tmp_path: Path) -> None:
    path = tmp_path / "empty.mp4"
    path.write_bytes(b"")
    result = _analyze(path)
    assert result.status == "BLOCKED"
    assert result.validation.status == "EMPTY"


def test_resource_limit_is_blocked(video: Path) -> None:
    result = _analyze(video, limits=VideoLimits(max_file_bytes=10))
    assert result.status == "BLOCKED"
    assert result.validation.status == "LIMITS_EXCEEDED"


def test_empty_sampling_output_is_blocked(video: Path) -> None:
    result = _analyze(
        video, sampling=FrameSamplingConfig(start_frame=9999)
    )
    assert result.status == "BLOCKED"
    assert result.clips == ()
    assert result.errors[0]["error_type"] == "empty_sampling"


def test_decode_failures_are_explicit_and_partial(
    video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingestion = preprocess_video(
        video,
        sampling=SAMPLING,
        frame_preprocessing=PREPROCESSING,
        clip_length=CLIP_LENGTH,
        stride=STRIDE,
    )
    assert ingestion.status == "COMPLETED"
    synthetic = replace(
        ingestion,
        failures=(
            {
                "frame_index": ingestion.frames[0].frame_index,
                "reason": "synthetic decode failure",
            },
        ),
    )
    monkeypatch.setattr(
        video_pipeline_module, "preprocess_video", lambda *a, **k: synthetic
    )
    result = analyze_video(
        video,
        spatial_backbone=TinyBackbone(),
        localization_model=_localizer(),
        sampling=SAMPLING,
        frame_preprocessing=PREPROCESSING,
        clip_length=CLIP_LENGTH,
        stride=STRIDE,
    )
    assert result.status == "PARTIAL"
    assert result.clips  # remaining frames were still analyzed
    assert any(entry["stage"] == "frame_decoding" for entry in result.errors)
    assert result.sampling["frame_failures"]


def test_feature_extraction_failure_is_blocked(video: Path) -> None:
    result = _analyze(video, spatial_backbone=FailingBackbone())
    assert result.status == "BLOCKED"
    assert result.clips == ()
    assert result.segments == ()
    assert all(
        entry["stage"] == "spatial_feature_extraction" for entry in result.errors
    )


def test_temporal_model_failure_is_blocked(video: Path) -> None:
    bad_localizer = build_temporal_localizer(
        "temporal_gru_v1",
        encoder_config=TemporalGRUConfig(
            feature_dim=4,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            max_sequence_length=16,
        ),
        localization_config=TemporalLocalizationConfig(
            embedding_dim=8, hidden_dim=8, dropout=0.0, max_sequence_length=16
        ),
    )
    result = _analyze(video, localization_model=bad_localizer)
    assert result.status == "BLOCKED"
    assert result.clips == ()
    assert result.errors[0]["stage"] == "temporal_localization"
    assert result.errors[0]["error_type"] == "invalid_input"


def test_localization_model_without_head_is_blocked(video: Path) -> None:
    plain_encoder = build_temporal_model(
        "temporal_gru_v1",
        TemporalGRUConfig(
            feature_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            max_sequence_length=16,
        ),
    )
    result = _analyze(video, localization_model=plain_encoder)
    assert result.status == "BLOCKED"
    assert result.clips == ()
    assert result.errors[0]["stage"] == "model_initialization"
    assert "localize" in result.errors[0]["error"]


def test_segment_decoding_failure_is_blocked(
    video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    failure = TemporalLocalizationResult(
        status="INVALID_INPUT",
        clip_id=None,
        video_id=None,
        frame_indices=(),
        timestamps_seconds=(),
        sequence_mask=(),
        frame_logits=(),
        frame_scores=(),
        clip_logit=None,
        clip_fake_probability=None,
        segments=(),
        model_id=None,
        model_version=None,
        model_config={},
        decoder_config={},
        temporal_feature_dim=None,
        error="synthetic segment decoding failure",
    )
    monkeypatch.setattr(
        video_pipeline_module,
        "run_temporal_localization_inference",
        lambda *a, **k: failure,
    )
    result = analyze_video(
        video,
        spatial_backbone=TinyBackbone(),
        localization_model=_localizer(),
        sampling=SAMPLING,
        frame_preprocessing=PREPROCESSING,
        clip_length=CLIP_LENGTH,
        stride=STRIDE,
    )
    assert result.status == "BLOCKED"
    assert result.clips == ()
    assert result.errors[0]["stage"] == "temporal_localization"
    assert result.errors[0]["error"] == "synthetic segment decoding failure"


def test_evidence_conversion_failure_keeps_internal_result(
    video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(_result):
        raise RuntimeError("synthetic evidence conversion failure")

    monkeypatch.setattr(video_pipeline_module, "temporal_localization_evidence", explode)
    result = _analyze(
        video, decoder_config=SegmentDecoderConfig(score_threshold=0.0)
    )
    assert result.status == "PARTIAL"
    assert result.evidence == ()
    assert result.clips  # internal localization remains available
    assert any(entry["stage"] == "evidence_conversion" for entry in result.errors)


def test_result_contract_rejects_inconsistent_states(video: Path) -> None:
    result = _analyze(video)
    with pytest.raises(ValueError):
        VideoForensicAnalysisResult(
            status="SUCCESS",
            validation=result.validation,
            metadata=result.metadata,
            sampling={},
            preprocessing={},
            clips=(),
            segments=(),
            evidence=(),
            models=(),
            decoder_config={},
            warnings=(),
            errors=({"stage": "x", "error_type": "y", "error": "z"},),
        )
    with pytest.raises(ValueError):
        VideoForensicAnalysisResult(
            status="BLOCKED",
            validation=result.validation,
            metadata=result.metadata,
            sampling={},
            preprocessing={},
            clips=result.clips,
            segments=(),
            evidence=(),
            models=(),
            decoder_config={},
            warnings=(),
            errors=(),
        )


# ---------------------------------------------------------------------------
# D. Compatibility regressions
# ---------------------------------------------------------------------------


def test_regression_phase3h1_ingestion(video: Path) -> None:
    ingestion = preprocess_video(
        video,
        sampling=SAMPLING,
        frame_preprocessing=PREPROCESSING,
        clip_length=CLIP_LENGTH,
        stride=STRIDE,
    )
    assert ingestion.status == "COMPLETED"
    assert ingestion.frames and ingestion.clips
    assert ingestion.validation.status == "VALID"


def test_regression_phase3h2_temporal_models() -> None:
    encoder = build_temporal_model(
        "temporal_gru_v1",
        TemporalGRUConfig(
            feature_dim=8,
            hidden_dim=8,
            num_layers=1,
            dropout=0.0,
            max_sequence_length=16,
        ),
    )
    result = run_temporal_clip_inference(encoder, torch.randn(1, 4, 8))
    assert result.status == "SUCCESS"
    assert result.logit is not None


def test_regression_phase3h3_localization() -> None:
    model = _localizer()
    model.eval()
    result = run_temporal_localization_inference(
        model, torch.randn(1, 4, 8), frame_indices=[0, 4, 8, 12],
        timestamps_seconds=[0.0, 0.4, 0.8, 1.2],
    )
    assert result.status == "SUCCESS"
    segments = decode_suspicious_segments(
        [5.0, -5.0, 5.0], frame_indices=[0, 4, 8]
    )
    assert [segment.frame_indices for segment in segments] == [(0,), (8,)]


def test_regression_phase3e_localization_contract() -> None:
    report = localization_capability_report()
    assert report["schema"] == "indicdeepguard_localization_capability_v1"
    assert (
        report["model_generated_localization"]["implementation_status"]
        == "NOT IMPLEMENTED"
    )
    assert report["ground_truth_mask_generation"]["runtime_status"] == "UNAVAILABLE"
    unavailable = unavailable_localization("no localization model")
    assert unavailable.status == "UNAVAILABLE"
    assert unavailable.mask is None


def test_regression_image_pipeline_importable() -> None:
    from pipelines.image_pipeline import process_image

    assert callable(process_image)


def test_regression_model_catalog_and_capabilities() -> None:
    entries = visual_model_catalog_report()["entries"]
    assert "temporal_transformer_v1" in entries
    assert "temporal_gru_v1" in entries
    declaration = CAPABILITIES["video_temporal_model"]
    assert declaration.implementation_status == "IMPLEMENTED AND TESTED"
    assert declaration.runtime_status == "NOT_SUPPORTED"


def test_regression_api_schema_unchanged() -> None:
    from backend.schemas.inference import AnalyzeResponse
    from core.config import get_settings

    fields = AnalyzeResponse.model_fields
    for name in (
        "status",
        "type",
        "filename",
        "prediction",
        "fake_probability",
        "real_probability",
        "confidence",
        "threshold",
        "model",
        "artifacts",
        "forensics",
        "components",
        "processing",
        "limitations",
        "provenance",
    ):
        assert name in fields
    legacy = AnalyzeResponse(
        status="success",
        type="image",
        filename="synthetic.png",
        prediction="REAL",
        fake_probability=0.1,
        real_probability=0.9,
        confidence=0.9,
        threshold=0.5,
        model="EfficientNet-B0",
    )
    assert legacy.status == "success"
    settings = get_settings()
    assert ".mp4" not in settings.allowed_image_extensions
    assert ".mp4" in settings.allowed_video_extensions


def test_regression_canonical_evidence_schema(video: Path) -> None:
    result = _analyze(video, decoder_config=SegmentDecoderConfig(score_threshold=0.0))
    image = ModalityResult(
        modality="image",
        status="SUCCESS",
        prediction="FAKE",
        fake_probability=0.8,
        confidence=0.8,
        model_name="SYNTHETIC_CALLER_SUPPLIED",
    )
    fused = fuse_modalities([image])
    report = build_forensic_report(fused, [image], result.evidence)
    payload = report.to_dict()
    assert payload["schema"] == "indicdeepguard_forensic_evidence_v1"
    kinds = [entry["kind"] for entry in payload["evidence"]]
    assert "frame_timestamp" in kinds
    assert "limitation" in kinds
