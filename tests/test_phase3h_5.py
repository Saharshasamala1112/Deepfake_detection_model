"""Phase 3H.5 experimental video API integration tests.

Synthetic videos and tiny local models only. No protected checkpoint, dataset,
pretrained weight or real-data inference is involved.
"""

from __future__ import annotations

import io
import tempfile
from pathlib import Path

import cv2
import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from starlette.datastructures import Headers, UploadFile
from torch import nn

import backend.routes.video as video_route
import backend.services.video_inference_service as video_service
from backend.app import app
from core.config import get_settings
from core.models import (
    TemporalGRUConfig,
    TemporalLocalizationConfig,
    TemporalTransformerConfig,
    build_temporal_localizer,
)
from core.temporal import FrameSamplingConfig, SegmentDecoderConfig

AUTH_TOKEN = "phase3h5-test-token"
AUTH_HEADERS = {"Authorization": f"Bearer {AUTH_TOKEN}"}


# ---------------------------------------------------------------------------
# Fixtures and helpers
# ---------------------------------------------------------------------------


class TinyBackbone(nn.Module):
    feature_dim = 8

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x).mean(dim=(2, 3))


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


def _write_video(path: Path, *, frames: int = 10) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (96, 64), True
    )
    assert writer.isOpened()
    for index in range(frames):
        writer.write(
            np.full((64, 96, 3), (index * 17) % 255, dtype=np.uint8)
        )
    writer.release()
    return path


@pytest.fixture()
def video(tmp_path: Path) -> Path:
    return _write_video(tmp_path / "synthetic_clip.avi")


@pytest.fixture()
def client() -> TestClient:
    return TestClient(app)


@pytest.fixture()
def video_api(monkeypatch: pytest.MonkeyPatch) -> str:
    monkeypatch.setenv("INDICDEEPGUARD_VIDEO_API_ENABLED", "true")
    monkeypatch.setenv("INDICDEEPGUARD_VIDEO_API_TOKEN", AUTH_TOKEN)
    return AUTH_TOKEN


def _upload(
    path: Path,
    *,
    filename: str | None = None,
    content_type: str = "video/x-msvideo",
    with_size: bool = True,
) -> UploadFile:
    data = path.read_bytes()
    return UploadFile(
        file=io.BytesIO(data),
        size=len(data) if with_size else None,
        filename=filename or path.name,
        headers=Headers({"content-type": content_type}),
    )


def _temp_uploads() -> set[Path]:
    return set(Path(tempfile.gettempdir()).glob("indicdeepguard_video_*"))


def _artifact_files() -> set[Path]:
    output_dir = get_settings().output_dir
    if not output_dir.exists():
        return set()
    return {path for path in output_dir.rglob("*") if path.is_file()}


def _post_video(client: TestClient, path: Path, query: str = "", **kwargs):
    with path.open("rb") as handle:
        return client.post(
            f"/analyze/video{query}",
            headers=AUTH_HEADERS,
            files={"file": (path.name, handle, "video/x-msvideo")},
            **kwargs,
        )


# ---------------------------------------------------------------------------
# API contracts
# ---------------------------------------------------------------------------


def test_video_endpoint_is_disabled_by_default(client: TestClient, video: Path) -> None:
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video",
            files={"file": (video.name, handle, "video/x-msvideo")},
        )
    assert response.status_code == 503
    assert response.json()["error_type"] == "video_api_disabled"


def test_video_endpoint_requires_configured_token(
    client: TestClient, video: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INDICDEEPGUARD_VIDEO_API_ENABLED", "true")
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video",
            files={"file": (video.name, handle, "video/x-msvideo")},
        )
    assert response.status_code == 503
    assert response.json()["error_type"] == "video_api_token_not_configured"


def test_video_endpoint_requires_bearer_token(
    client: TestClient, video: Path, video_api: str
) -> None:
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video",
            files={"file": (video.name, handle, "video/x-msvideo")},
        )
    assert response.status_code == 401
    assert response.json()["error_type"] == "unauthorized"


def test_video_endpoint_rejects_invalid_token(
    client: TestClient, video: Path, video_api: str
) -> None:
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video",
            headers={"Authorization": "Bearer wrong-token"},
            files={"file": (video.name, handle, "video/x-msvideo")},
        )
    assert response.status_code == 401


def test_video_endpoint_rejects_non_bearer_scheme(
    client: TestClient, video: Path, video_api: str
) -> None:
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video",
            headers={"Authorization": f"Basic {AUTH_TOKEN}"},
            files={"file": (video.name, handle, "video/x-msvideo")},
        )
    assert response.status_code == 401


def test_valid_video_upload_returns_experimental_response(
    client: TestClient, video: Path, video_api: str
) -> None:
    response = _post_video(
        client, video, "?max_frames=4&clip_length=4&stride=4"
    )
    assert response.status_code == 200
    payload = response.json()
    assert payload["status"] == "experimental"
    assert payload["type"] == "video"
    assert payload["analysis_mode"] == "experimental_video_forensics"
    assert payload["capability_status"] == "EXPERIMENTAL_UNTRAINED"
    assert payload["verdict_available"] is False
    assert "not trained" in payload["verdict_unavailable_reason"]
    assert len(payload["request_id"]) == 32
    for forbidden in ("prediction", "fake_probability", "confidence"):
        assert forbidden not in payload
    assert payload["video"]["video_id"].startswith("VIDEO_")
    assert "path" not in payload["video"]
    assert (
        payload["processing"]["sampling"]["sampling_config"]["max_frames"] == 4
    )
    assert len(payload["processing"]["sampling"]["sampled_frame_indices"]) <= 4
    assert (
        payload["temporal_detail"]["schema"]
        == "indicdeepguard_video_temporal_detail_v1"
    )
    assert payload["model_readiness"]
    assert all(
        record["trained_claim"] is False and record["validated_claim"] is False
        for record in payload["model_readiness"]
    )
    assert "artifacts" not in payload
    assert "/tmp" not in response.text
    assert "opencode" not in response.text


def test_missing_file_field_is_rejected(
    client: TestClient, video_api: str
) -> None:
    response = client.post("/analyze/video", headers=AUTH_HEADERS)
    assert response.status_code == 422


def test_empty_upload_is_rejected(
    client: TestClient, video_api: str
) -> None:
    response = client.post(
        "/analyze/video",
        headers=AUTH_HEADERS,
        files={"file": ("empty.avi", b"", "video/x-msvideo")},
    )
    assert response.status_code == 400
    assert response.json()["error_type"] == "empty_upload"


def test_invalid_request_parameters(
    client: TestClient, video: Path, video_api: str
) -> None:
    assert _post_video(client, video, "?max_frames=0").status_code == 422
    assert _post_video(client, video, "?max_frames=100000").status_code == 400
    assert _post_video(client, video, "?clip_length=100000").status_code == 400
    assert (
        _post_video(client, video, "?sampling_strategy=bogus").status_code == 400
    )


def test_unsupported_format_is_rejected(
    client: TestClient, tmp_path: Path, video_api: str
) -> None:
    notes = tmp_path / "notes.txt"
    notes.write_text("not a video", encoding="utf-8")
    with notes.open("rb") as handle:
        response = client.post(
            "/analyze/video",
            headers=AUTH_HEADERS,
            files={"file": ("notes.txt", handle, "text/plain")},
        )
    assert response.status_code == 415
    assert response.json()["error_type"] == "unsupported_format"


def test_corrupted_video_is_rejected(
    client: TestClient, video_api: str
) -> None:
    response = client.post(
        "/analyze/video",
        headers=AUTH_HEADERS,
        files={"file": ("corrupted.mp4", b"\x00" * 512, "video/mp4")},
    )
    assert response.status_code == 422
    assert response.json()["error_type"] == "corrupted_video"


def test_oversized_upload_is_rejected(
    client: TestClient, video: Path, video_api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INDICDEEPGUARD_VIDEO_API_MAX_UPLOAD_BYTES", "10")
    response = _post_video(client, video)
    assert response.status_code == 413
    assert response.json()["error_type"] == "upload_too_large"


def test_resource_limit_is_rejected(
    client: TestClient, video: Path, video_api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("INDICDEEPGUARD_MAX_VIDEO_DURATION_SECONDS", "0.001")
    response = _post_video(client, video)
    assert response.status_code == 422
    assert response.json()["error_type"] == "resource_limit"


def test_error_envelope_compatibility(
    client: TestClient, video: Path, video_api: str
) -> None:
    unauthorized = client.post(
        "/analyze/video",
        files={"file": (video.name, video.read_bytes(), "video/x-msvideo")},
    )
    for response in (unauthorized,):
        payload = response.json()
        assert payload["status"] == "error"
        assert payload["type"] == "api"
        assert payload["error_type"]
        assert payload["error"]


def test_busy_video_processing_returns_429(
    client: TestClient, video: Path, video_api: str
) -> None:
    assert video_route._VIDEO_SLOT.acquire(blocking=False)
    try:
        response = _post_video(client, video)
    finally:
        video_route._VIDEO_SLOT.release()
    assert response.status_code == 429
    assert response.json()["error_type"] == "busy"


def test_openapi_exposes_video_route() -> None:
    schema = app.openapi()
    assert "/analyze/video" in schema["paths"]
    assert "/analyze" in schema["paths"]
    assert "/health" in schema["paths"]
    post = schema["paths"]["/analyze/video"]["post"]
    assert post["responses"]


# ---------------------------------------------------------------------------
# Model readiness
# ---------------------------------------------------------------------------


def _service_call(video: Path, **overrides):
    defaults = dict(
        spatial_backbone=TinyBackbone(),
        localization_model=_localizer(),
        sampling=FrameSamplingConfig(max_frames=8),
        clip_length=4,
        stride=4,
        decoder_config=SegmentDecoderConfig(score_threshold=0.5),
    )
    defaults.update(overrides)
    return video_service.analyze_video_upload(_upload(video), **defaults)


def test_service_capability_is_experimental_untrained(video: Path) -> None:
    payload = _service_call(video)
    assert payload["capability_status"] == "EXPERIMENTAL_UNTRAINED"
    assert payload["verdict_available"] is False
    assert all(
        record["readiness"] == "EXPERIMENTAL_UNTRAINED"
        for record in payload["model_readiness"]
    )


def test_service_local_checkpoint_loaded_still_has_no_verdict(
    video: Path, tmp_path: Path
) -> None:
    backbone = TinyBackbone()
    model = _localizer()
    spatial_checkpoint = tmp_path / "tiny_backbone.pth"
    encoder_checkpoint = tmp_path / "encoder.pth"
    head_checkpoint = tmp_path / "head.pth"
    torch.save({"model_state_dict": backbone.state_dict()}, spatial_checkpoint)
    torch.save(model.encoder.state_dict(), encoder_checkpoint)
    torch.save(model.head.state_dict(), head_checkpoint)

    # Only the backbone checkpoint: the temporal models remain untrained, so the
    # composite capability cannot be upgraded.
    partial = _service_call(
        video,
        spatial_backbone=TinyBackbone(),
        checkpoints={"spatial_backbone": spatial_checkpoint},
    )
    assert partial["capability_status"] == "EXPERIMENTAL_UNTRAINED"
    spatial = next(
        record
        for record in partial["model_readiness"]
        if record["role"] == "spatial_backbone"
    )
    assert spatial["readiness"] == "LOCAL_CHECKPOINT_LOADED"

    # All roles loaded locally: still explicitly unvalidated and without verdict.
    complete = _service_call(
        video,
        spatial_backbone=TinyBackbone(),
        localization_model=model,
        checkpoints={
            "spatial_backbone": spatial_checkpoint,
            "temporal_encoder": encoder_checkpoint,
            "localization_head": head_checkpoint,
        },
    )
    assert (
        complete["capability_status"]
        == "EXPERIMENTAL_LOCAL_CHECKPOINT_UNVALIDATED"
    )
    assert complete["verdict_available"] is False
    assert all(
        record["readiness"] == "LOCAL_CHECKPOINT_LOADED"
        for record in complete["model_readiness"]
    )
    assert all(
        record["trained_claim"] is False and record["validated_claim"] is False
        for record in complete["model_readiness"]
    )


def test_service_missing_checkpoint_fails_explicitly(
    video: Path, tmp_path: Path
) -> None:
    with pytest.raises(video_service.VideoApiError) as excinfo:
        _service_call(
            video, checkpoints={"spatial_backbone": tmp_path / "missing.pth"}
        )
    assert excinfo.value.error_type == "model_unavailable"


def test_service_incompatible_checkpoint_fails_without_fallback(
    video: Path, tmp_path: Path
) -> None:
    checkpoint = tmp_path / "incompatible.pth"
    torch.save({"model_state_dict": {"unexpected.weight": torch.zeros(3)}}, checkpoint)
    with pytest.raises(video_service.VideoApiError) as excinfo:
        _service_call(video, checkpoints={"spatial_backbone": checkpoint})
    assert excinfo.value.error_type == "model_unavailable"


def test_service_url_checkpoint_is_never_downloaded(video: Path) -> None:
    with pytest.raises(video_service.VideoApiError) as excinfo:
        _service_call(
            video, checkpoints={"spatial_backbone": "https://example.com/model.pth"}
        )
    assert excinfo.value.error_type == "model_unavailable"


# ---------------------------------------------------------------------------
# Pipeline integration
# ---------------------------------------------------------------------------


def test_service_preserves_frames_timestamps_clips_and_segments(
    video: Path,
) -> None:
    payload = _service_call(
        video, decoder_config=SegmentDecoderConfig(score_threshold=0.0)
    )
    assert payload["status"] == "experimental"
    clips = payload["temporal_detail"]["clips"]
    assert clips
    clip_ids = [item["clip"]["clip_id"] for item in clips]
    assert len(set(clip_ids)) == len(clip_ids) == payload["processing"]["clip_count"]
    for item in clips:
        clip = item["clip"]
        localization = item["localization"]
        assert localization["status"] == "SUCCESS"
        assert localization["frame_indices"] == clip["frame_indices"]
        assert localization["timestamps_seconds"] == clip["timestamps_seconds"]
        assert localization["sequence_mask"] == [True] * len(clip["frame_indices"])
        assert localization["segments"]
    assert payload["processing"]["sampled_frame_count"] == len(
        payload["processing"]["sampling"]["sampled_frame_indices"]
    )
    assert payload["evidence"]
    for entry in payload["evidence"]:
        assert entry["kind"]
        assert entry["provenance"].startswith("temporal_localization:")
    assert any(
        entry["kind"] == "frame_timestamp" for entry in payload["evidence"]
    )


def test_service_sampling_configuration_propagates(video: Path) -> None:
    payload = _service_call(
        video, sampling=FrameSamplingConfig(max_frames=4, strategy="every_n_frames", step=2)
    )
    sampling = payload["processing"]["sampling"]
    assert sampling["sampling_config"]["max_frames"] == 4
    assert sampling["sampling_config"]["strategy"] == "every_n_frames"
    assert sampling["sampling_config"]["step"] == 2
    assert len(sampling["sampled_frame_indices"]) <= 4
    assert sampling["sampled_frame_indices"] == sorted(
        sampling["sampled_frame_indices"]
    )


def test_service_gru_localizer_integration(video: Path) -> None:
    payload = _service_call(video, localization_model=_localizer("gru"))
    encoder = next(
        record
        for record in payload["model_readiness"]
        if record["role"] == "temporal_encoder"
    )
    assert encoder["model_id"] == "temporal_gru_v1"
    assert payload["status"] == "experimental"


# ---------------------------------------------------------------------------
# Security
# ---------------------------------------------------------------------------


def test_filename_path_traversal_is_neutralized(
    client: TestClient, video: Path, video_api: str
) -> None:
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video?max_frames=2&clip_length=2&stride=2",
            headers=AUTH_HEADERS,
            files={"file": ("../../evil.avi", handle, "video/x-msvideo")},
        )
    assert response.status_code == 200
    assert response.json()["filename"] == "evil.avi"
    assert ".." not in response.json()["filename"]


def test_windows_style_path_traversal_is_neutralized(
    client: TestClient, video: Path, video_api: str
) -> None:
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video?max_frames=2&clip_length=2&stride=2",
            headers=AUTH_HEADERS,
            files={"file": ("..\\..\\evil.avi", handle, "video/x-msvideo")},
        )
    assert response.status_code == 200
    assert response.json()["filename"] == "evil.avi"


def test_mime_spoofing_is_rejected(
    client: TestClient, video: Path, video_api: str
) -> None:
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video",
            headers=AUTH_HEADERS,
            files={"file": (video.name, handle, "image/png")},
        )
    assert response.status_code == 400
    assert response.json()["error_type"] == "invalid_upload"


def test_temp_file_cleanup_on_success_and_failure(
    client: TestClient, video: Path, video_api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    before = _temp_uploads()
    assert _post_video(client, video, "?max_frames=2&clip_length=2&stride=2").status_code == 200
    assert _temp_uploads() == before

    def explode(*args, **kwargs):
        raise RuntimeError("synthetic pipeline failure")

    monkeypatch.setattr(video_service, "analyze_video", explode)
    response = _post_video(client, video)
    assert response.status_code == 500
    assert _temp_uploads() == before


def test_no_artifacts_are_written_by_the_video_route(
    client: TestClient, video: Path, video_api: str
) -> None:
    before = _artifact_files()
    response = _post_video(client, video, "?max_frames=2&clip_length=2&stride=2")
    assert response.status_code == 200
    assert _artifact_files() == before


def test_bounded_upload_streaming(video: Path, tmp_path: Path) -> None:
    before = _temp_uploads()
    with pytest.raises(video_service.VideoApiError) as excinfo:
        video_service.persist_upload_bounded(
            _upload(video, with_size=False), suffix=".avi", max_bytes=10
        )
    assert excinfo.value.error_type == "upload_too_large"
    assert _temp_uploads() == before
    exact = video_service.persist_upload_bounded(
        _upload(video, with_size=False), suffix=".avi", max_bytes=video.stat().st_size
    )
    try:
        assert exact.is_file()
        assert exact.stat().st_size == video.stat().st_size
    finally:
        exact.unlink(missing_ok=True)


def test_interrupted_stream_cleans_up(video: Path) -> None:
    class ExplodingStream(io.BytesIO):
        def __init__(self, data: bytes) -> None:
            super().__init__(data)
            self.reads = 0

        def read(self, size: int = -1) -> bytes:
            self.reads += 1
            if self.reads > 1:
                raise OSError("synthetic read failure")
            return super().read(size)

    before = _temp_uploads()
    upload = UploadFile(
        file=ExplodingStream(video.read_bytes() * 2),
        filename="clip.avi",
        headers=Headers({"content-type": "video/x-msvideo"}),
    )
    with pytest.raises(OSError):
        video_service.persist_upload_bounded(
            upload, suffix=".avi", max_bytes=10**9
        )
    assert _temp_uploads() == before


# ---------------------------------------------------------------------------
# Failure handling
# ---------------------------------------------------------------------------


def test_pipeline_exception_maps_to_generic_500(
    client: TestClient, video: Path, video_api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    def explode(*args, **kwargs):
        raise RuntimeError(f"internal failure at {Path(tempfile.gettempdir())}")

    monkeypatch.setattr(video_service, "analyze_video", explode)
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video",
            headers=AUTH_HEADERS,
            files={"file": (video.name, handle, "video/x-msvideo")},
        )
    assert response.status_code == 500
    payload = response.json()
    assert payload["error_type"] == "processing_error"
    assert "internal failure" not in response.text
    assert str(Path(tempfile.gettempdir())) not in response.text


def test_localization_failure_is_not_suppressed(video: Path) -> None:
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
    payload = _service_call(video, localization_model=bad_localizer)
    assert payload["status"] == "blocked"
    assert payload["clip_classification"] == []
    assert payload["temporal_detail"]["clips"] == []
    assert any(
        entry["stage"] == "temporal_localization" for entry in payload["errors"]
    )
    assert payload["verdict_available"] is False


def test_serialization_failure_maps_to_500(
    client: TestClient, video: Path, video_api: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(
        video_route,
        "analyze_video_upload",
        lambda *args, **kwargs: {"status": "experimental"},
    )
    with video.open("rb") as handle:
        response = client.post(
            "/analyze/video",
            headers=AUTH_HEADERS,
            files={"file": (video.name, handle, "video/x-msvideo")},
        )
    assert response.status_code == 500
    assert response.json()["error_type"] == "processing_error"


# ---------------------------------------------------------------------------
# Regressions
# ---------------------------------------------------------------------------


def test_regression_health_endpoint(client: TestClient) -> None:
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_regression_image_analyze_endpoint(
    client: TestClient, synthetic_image: Path
) -> None:
    with synthetic_image.open("rb") as handle:
        response = client.post(
            "/analyze?gradcam=false",
            files={"file": ("synthetic.png", handle, "image/png")},
        )
    assert response.status_code == 200
    assert response.json()["status"] == "success"


def test_regression_image_response_schema_unchanged() -> None:
    from backend.schemas.inference import AnalyzeResponse

    for name in (
        "status",
        "type",
        "filename",
        "prediction",
        "fake_probability",
        "confidence",
        "forensics",
        "components",
        "processing",
        "limitations",
        "provenance",
    ):
        assert name in AnalyzeResponse.model_fields


def test_regression_phase3h_and_3i_importable() -> None:
    from core.temporal import decode_suspicious_segments
    from data_engineering.annotation_governance import assess_annotation_bundle
    from pipelines.video_forensic_pipeline import analyze_video

    assert decode_suspicious_segments([5.0], frame_indices=[0])
    assert callable(analyze_video)
    assert callable(assess_annotation_bundle)


def test_regression_phase3e_3f_importable() -> None:
    from core.forensics.localization import localization_capability_report
    from core.forensics.orchestrator import run_visual_forensics

    assert localization_capability_report()["schema"] == (
        "indicdeepguard_localization_capability_v1"
    )
    assert callable(run_visual_forensics)
