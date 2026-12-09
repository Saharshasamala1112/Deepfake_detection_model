"""Phase 3H.1 video ingestion, deterministic sampling, preprocessing and clips tests.

These tests use tiny synthetic videos generated inside pytest temporary
directories. No external dataset is accessed and no real video is required.
"""

from __future__ import annotations

import hashlib

import cv2
import numpy as np
import pytest
import torch

from core.temporal.sampling import FrameSamplingConfig, plan_frame_indices, timestamp_seconds
from core.video import (
    FramePreprocessingConfig,
    VideoLimits,
    VideoMetadata,
    VideoValidationResult,
    build_clips,
    extract_video_metadata,
    preprocess_frame,
    preprocess_video,
    resize_frame,
    validate_video,
)


def _write_video(
    path,
    *,
    frames: int = 8,
    fps: float = 5.0,
    width: int = 96,
    height: int = 64,
    tint: int = 40,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (width, height), True)
    assert writer.isOpened(), f"could not open synthetic video writer for {path}"
    for index in range(frames):
        writer.write(np.full((height, width, 3), (tint + index * 11) % 256, dtype=np.uint8))
    writer.release()
    assert path.is_file() and path.stat().st_size > 0


def _sha256_of(path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while True:
            chunk = handle.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


def test_validation_reports_missing_video(tmp_path) -> None:
    result = validate_video(tmp_path / "missing.avi")
    assert result.status == "MISSING"
    assert result.is_valid() is False
    assert result.metadata is None
    assert any("not found" in error for error in result.errors)


def test_validation_reports_empty_file(tmp_path) -> None:
    empty = tmp_path / "empty.avi"
    empty.write_bytes(b"")
    result = validate_video(empty)
    assert result.status == "EMPTY"
    assert result.metadata is None


def test_validation_reports_unsupported_extension(tmp_path) -> None:
    unsupported = tmp_path / "video.txt"
    unsupported.write_bytes(b"not a video at all")
    result = validate_video(unsupported)
    assert result.status == "UNSUPPORTED_FORMAT"
    assert any("extension" in error for error in result.errors)


def test_validation_reports_corrupted_video(tmp_path) -> None:
    corrupted = tmp_path / "corrupt.avi"
    corrupted.write_bytes(b"RIFFxxxxWAVEjunkjunk" + b"\x00" * 64)
    result = validate_video(corrupted)
    assert result.status in {"CORRUPTED", "DECODE_FAILED"}


def test_validation_accepts_valid_video(tmp_path) -> None:
    video = tmp_path / "valid.avi"
    _write_video(video, frames=8, fps=5.0, width=96, height=64)
    result = validate_video(video)
    assert result.status == "VALID"
    assert result.errors == ()
    assert result.metadata is not None
    assert isinstance(result, VideoValidationResult)
    assert result.metadata.frame_count == 8
    assert result.metadata.fps == pytest.approx(5.0)
    assert result.metadata.duration_seconds == pytest.approx(8.0 / 5.0)
    assert result.metadata.width == 96
    assert result.metadata.height == 64
    assert result.metadata.source_sha256 == _sha256_of(video)
    assert result.metadata.status == "EXTRACTED"


def test_validation_respects_configured_limits(tmp_path) -> None:
    video = tmp_path / "limited.avi"
    _write_video(video, frames=8, fps=5.0, width=96, height=64)
    result = validate_video(video, limits=VideoLimits(max_duration_seconds=0.5))
    assert result.status == "LIMITS_EXCEEDED"
    assert any("duration" in error for error in result.errors)


# ---------------------------------------------------------------------------
# Metadata extraction
# ---------------------------------------------------------------------------


def test_metadata_extracts_structured_fields(tmp_path) -> None:
    video = tmp_path / "metadata.avi"
    _write_video(video, frames=6, fps=4.0, width=128, height=96)
    metadata: VideoMetadata = extract_video_metadata(video)
    assert metadata.status == "EXTRACTED"
    assert metadata.frame_count == 6
    assert metadata.fps == pytest.approx(4.0)
    assert metadata.duration_seconds == pytest.approx(6.0 / 4.0)
    assert metadata.width == 128
    assert metadata.height == 96
    assert metadata.file_size_bytes == video.stat().st_size
    assert len(metadata.source_sha256) == 64
    assert metadata.video_id.startswith("VIDEO_")


# ---------------------------------------------------------------------------
# Deterministic frame sampling
# ---------------------------------------------------------------------------


def test_uniform_sampling_is_deterministic() -> None:
    indices = plan_frame_indices(7, config=FrameSamplingConfig(strategy="uniform", max_frames=3))
    assert indices == (0, 3, 6)
    assert plan_frame_indices(7, config=FrameSamplingConfig()) == tuple(range(7))


def test_every_n_frames_sampling_is_deterministic() -> None:
    indices = plan_frame_indices(7, config=FrameSamplingConfig(strategy="every_n_frames", step=2, max_frames=3))
    assert indices == (0, 2, 4)
    assert timestamp_seconds(3, 5.0) == pytest.approx(0.6)


def test_frame_sampling_follows_config_in_pipeline(tmp_path) -> None:
    video = tmp_path / "sampling.avi"
    _write_video(video, frames=7, fps=5.0, width=96, height=64)
    result = preprocess_video(
        video, sampling=FrameSamplingConfig(strategy="uniform", max_frames=3)
    )
    assert result.status == "COMPLETED"
    assert [frame.frame_index for frame in result.frames] == [0, 3, 6]
    assert [frame.timestamp_seconds for frame in result.frames] == [0.0, 0.6, 1.2]


def test_sampling_respects_resource_limit(tmp_path) -> None:
    video = tmp_path / "limited_frames.avi"
    _write_video(video, frames=8, fps=5.0, width=96, height=64)
    result = preprocess_video(
        video,
        sampling=FrameSamplingConfig(strategy="uniform", max_frames=32),
        limits=VideoLimits(max_frames_per_pass=2),
    )
    assert result.status == "COMPLETED"
    assert [frame.frame_index for frame in result.frames] == [0, 1]


# ---------------------------------------------------------------------------
# Frame preprocessing
# ---------------------------------------------------------------------------


def test_frame_preprocessing_reuses_central_contract() -> None:
    frame = np.full((64, 96, 3), 90, dtype=np.uint8)
    tensor = preprocess_frame(frame, config=FramePreprocessingConfig())
    assert tuple(tensor.shape) == (1, 3, 128, 128)
    assert tensor.dtype == torch.float32
    assert bool(torch.isfinite(tensor).all())


def test_frame_preprocessing_respects_configured_size() -> None:
    frame = np.full((64, 96, 3), 90, dtype=np.uint8)
    tensor = preprocess_frame(
        frame,
        config=FramePreprocessingConfig(image_size=(96, 96), preserve_aspect_ratio=False, interpolation="area"),
    )
    assert tuple(tensor.shape) == (1, 3, 96, 96)


def test_frame_preprocessing_preserves_aspect_ratio() -> None:
    frame = np.zeros((64, 96, 3), dtype=np.uint8)
    resized = resize_frame(frame, config=FramePreprocessingConfig(image_size=(128, 128)))
    assert resized.shape == (128, 128, 3)


# ---------------------------------------------------------------------------
# Clip construction
# ---------------------------------------------------------------------------


def test_clips_group_frames_and_mark_incomplete_final_clip() -> None:
    clips = build_clips(
        [(0, 0.0), (2, 0.4), (4, 0.8)],
        source_video_id="VIDEO_TEST",
        source_file_hash="a" * 64,
        sampling_config=FrameSamplingConfig(strategy="every_n_frames", step=2, max_frames=3),
        clip_length=2,
        stride=1,
        fps=5.0,
    )
    assert len(clips) == 3
    assert clips[0].complete is True
    assert clips[0].frame_indices == (0, 2)
    assert clips[2].complete is False
    assert clips[2].frame_count == 1


# ---------------------------------------------------------------------------
# Pipeline integration and safety
# ---------------------------------------------------------------------------


def test_preprocess_video_blocked_for_missing_video(tmp_path) -> None:
    result = preprocess_video(tmp_path / "missing.avi")
    assert result.status == "BLOCKED"
    assert result.validation.status == "MISSING"
    assert result.frames == ()
    assert result.clips == ()


def test_preprocess_video_blocked_for_empty_video(tmp_path) -> None:
    video = tmp_path / "empty.avi"
    video.write_bytes(b"")
    result = preprocess_video(video)
    assert result.status == "BLOCKED"
    assert result.validation.status == "EMPTY"


def test_preprocess_video_completes_synthetic_video(tmp_path) -> None:
    video = tmp_path / "synthetic.avi"
    _write_video(video, frames=8, fps=5.0, width=96, height=64)
    result = preprocess_video(video)
    assert result.status == "COMPLETED"
    assert result.validation.status == "VALID"
    assert len(result.frames) == 8
    assert len(result.frame_tensors) == 8
    assert len(result.clips) == 8
    assert all(clip.complete for clip in result.clips)
    assert result.metadata is not None
    assert result.metadata.source_sha256 == _sha256_of(video)
    assert result.frames[0].source_file_hash == result.metadata.source_sha256


def test_preprocess_video_does_not_modify_source(tmp_path) -> None:
    video = tmp_path / "source.avi"
    _write_video(video, frames=4, fps=5.0, width=96, height=64)
    before_hash = _sha256_of(video)
    before_mtime = video.stat().st_mtime_ns
    result = preprocess_video(video)
    assert result.status == "COMPLETED"
    assert _sha256_of(video) == before_hash
    assert video.stat().st_mtime_ns == before_mtime
